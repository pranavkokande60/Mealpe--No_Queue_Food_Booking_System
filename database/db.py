from contextlib import contextmanager
import hashlib
import os
import sqlite3
import re
import secrets
import threading
import time
import uuid
from flask import g, current_app, has_app_context
from config import Config
from utils.logger import get_logger

logger = get_logger("mealpe.db")

# Track whether auto-migration has already run per backend/path
_MIGRATED_TARGETS = set()
_MIGRATE_LOCK = threading.Lock()
_PG_POOL_LOCK = threading.Lock()
_PG_POOLS = {}

# Optional PostgreSQL imports
try:
    import psycopg2
    import psycopg2.extras
    import psycopg2.pool
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False

# Optional MySQL imports
try:
    import pymysql
    import pymysql.cursors
    HAS_PYMYSQL = True
except ImportError:
    HAS_PYMYSQL = False

try:
    import mysql.connector
    HAS_MYSQL_CONNECTOR = True
except ImportError:
    HAS_MYSQL_CONNECTOR = False


def _get_effective_config():
    db_type = os.environ.get('MEALPE_DB_TYPE') or (
        current_app.config.get('DB_TYPE') if has_app_context() else None
    ) or Config.DB_TYPE
    sqlite_path = os.environ.get('MEALPE_SQLITE_PATH') or (
        current_app.config.get('SQLITE_PATH') if has_app_context() else None
    ) or Config.SQLITE_PATH
    return db_type.lower(), sqlite_path


def _get_postgres_pool():
    if not HAS_PSYCOPG2:
        return None
    pw = Config.PG_PASSWORD or ""
    pw_tag = hashlib.sha256(pw.encode("utf-8")).hexdigest()[:8]
    pool_key = (Config.PG_HOST, int(Config.PG_PORT), Config.PG_USER, Config.PG_DATABASE, pw_tag)
    with _PG_POOL_LOCK:
        pool = _PG_POOLS.get(pool_key)
        if pool is None:
            pool = psycopg2.pool.ThreadedConnectionPool(
                minconn=max(1, int(getattr(Config, "PG_POOL_MIN", 1))),
                maxconn=max(2, int(getattr(Config, "PG_POOL_MAX", 12))),
                host=Config.PG_HOST,
                port=Config.PG_PORT,
                user=Config.PG_USER,
                password=pw,
                dbname=Config.PG_DATABASE,
                connect_timeout=3,
            )
            _PG_POOLS[pool_key] = pool
        return pool


def _get_postgres_pooled_connection():
    """Acquires a verified pooled PostgreSQL connection for the current request context."""
    pool = _get_postgres_pool()
    if pool is None:
        return None, None
    conn = pool.getconn()
    try:
        if conn.closed:
            raise psycopg2.InterfaceError("Pooled connection already closed")
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
    except Exception:
        try:
            pool.putconn(conn, close=True)
        except Exception:
            pass
        conn = pool.getconn()
    cache_key = f"{Config.PG_HOST}:{Config.PG_PORT}/{Config.PG_DATABASE}"
    _migrate_database_schema(conn, 'postgres', cache_key=cache_key)
    return conn, pool


def get_db():
    """
    Returns an active database connection for the current Flask request context.
    Automatically detects PostgreSQL, MySQL, or SQLite based on configuration.
    """
    if 'db' not in g:
        db_type, sqlite_path = _get_effective_config()

        # 1. Try PostgreSQL if configured or in auto mode
        if db_type in ['postgres', 'postgresql']:
            try:
                conn, pool = _get_postgres_pooled_connection()
                if conn:
                    g.db = conn
                    g._pg_pool = pool
                    g.db_backend = 'postgres'
                    return g.db
            except Exception as exc:
                logger.warning("postgres_connect_failed", extra={"event": "postgres_connect_failed", "extra_data": {"error": type(exc).__name__}})
            raise ConnectionError("PostgreSQL connection failed. Please verify PG_PASSWORD and that PostgreSQL service is running.")

        if db_type == 'auto':
            try:
                conn, pool = _get_postgres_pooled_connection()
                if conn:
                    g.db = conn
                    g._pg_pool = pool
                    g.db_backend = 'postgres'
                    return g.db
            except Exception:
                pass
            conn = _try_mysql_connection()
            if conn:
                g.db = conn
                g.db_backend = 'mysql'
                return g.db

        # 2. Try MySQL
        if db_type == 'mysql':
            conn = _try_mysql_connection()
            if conn:
                g.db = conn
                g.db_backend = 'mysql'
                return g.db
            else:
                raise ConnectionError("MySQL connection failed. Please ensure MySQL server is running.")

        # 3. Fallback to SQLite (zero-config, high performance)
        g.db = _get_sqlite_connection(sqlite_path)
        g.db_backend = 'sqlite'

    return g.db

def _try_postgres_connection():
    """Attempts to establish a direct non-pooled connection to PostgreSQL / pgAdmin database."""
    if HAS_PSYCOPG2:
        try:
            conn = psycopg2.connect(
                host=Config.PG_HOST,
                port=Config.PG_PORT,
                user=Config.PG_USER,
                password=Config.PG_PASSWORD,
                dbname=Config.PG_DATABASE,
                connect_timeout=3
            )
            _migrate_database_schema(conn, 'postgres', cache_key=f"{Config.PG_HOST}:{Config.PG_PORT}/{Config.PG_DATABASE}")
            return conn
        except Exception:
            pass
    return None

def _try_mysql_connection():
    """Attempts to establish connection to MySQL database"""
    if HAS_PYMYSQL:
        try:
            conn = pymysql.connect(
                host=Config.MYSQL_HOST,
                port=Config.MYSQL_PORT,
                user=Config.MYSQL_USER,
                password=Config.MYSQL_PASSWORD,
                database=Config.MYSQL_DATABASE,
                cursorclass=pymysql.cursors.DictCursor,
                autocommit=False,
                charset='utf8mb4'
            )
            _migrate_database_schema(conn, 'mysql', cache_key=f"{Config.MYSQL_HOST}:{Config.MYSQL_PORT}/{Config.MYSQL_DATABASE}")
            return conn
        except Exception:
            pass

    if HAS_MYSQL_CONNECTOR:
        try:
            conn = mysql.connector.connect(
                host=Config.MYSQL_HOST,
                port=Config.MYSQL_PORT,
                user=Config.MYSQL_USER,
                password=Config.MYSQL_PASSWORD,
                database=Config.MYSQL_DATABASE,
                autocommit=False
            )
            _migrate_database_schema(conn, 'mysql', cache_key=f"{Config.MYSQL_HOST}:{Config.MYSQL_PORT}/{Config.MYSQL_DATABASE}")
            return conn
        except Exception:
            pass

    return None

_DATASET_MIGRATION_VERSION = "2026_12_real_world_dataset_collection"

_DATASET_COLUMNS_SPEC = {
    "users": [
        ("pseudo_user_id", "TEXT", "VARCHAR(36)"),
        ("is_active", "INTEGER NOT NULL DEFAULT 1", "SMALLINT NOT NULL DEFAULT 1"),
        ("archived_at", "TEXT", "TIMESTAMP NULL"),
    ],
    "food_items": [
        ("is_archived", "INTEGER NOT NULL DEFAULT 0", "SMALLINT NOT NULL DEFAULT 0"),
    ],
    "orders": [
        ("order_uuid", "TEXT", "VARCHAR(36)"),
        ("pseudo_user_id", "TEXT", "VARCHAR(36)"),
        ("scheduled_pickup_at", "TEXT", "TIMESTAMP NULL"),
        ("actual_pickup_at", "TEXT", "TIMESTAMP NULL"),
        ("total_wait_minutes", "REAL", "REAL NULL"),
        ("prep_timing_quality", "TEXT DEFAULT 'NONE'", "VARCHAR(30) DEFAULT 'NONE'"),
        ("payment_confirmed_at", "TEXT", "TIMESTAMP NULL"),
        ("payment_failed_at", "TEXT", "TIMESTAMP NULL"),
        ("payment_failure_reason", "TEXT", "VARCHAR(255) NULL"),
        ("tax_rate_applied", "REAL DEFAULT 0.05", "REAL DEFAULT 0.05"),
        ("is_advance_order", "INTEGER DEFAULT 0", "SMALLINT DEFAULT 0"),
        ("advance_slot_label", "TEXT", "VARCHAR(30) NULL"),
        ("seat_booking_id", "INTEGER", "INT NULL"),
        ("data_origin", "TEXT NOT NULL DEFAULT 'PRODUCTION'", "VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION'"),
        ("is_genuine_order", "INTEGER NOT NULL DEFAULT 1", "SMALLINT NOT NULL DEFAULT 1"),
        ("dataset_eligible", "INTEGER NOT NULL DEFAULT 0", "SMALLINT NOT NULL DEFAULT 0"),
    ],
    "order_items": [
        ("food_name_snapshot", "TEXT", "VARCHAR(120) NULL"),
        ("category_id_snapshot", "INTEGER", "INT NULL"),
        ("category_name_snapshot", "TEXT", "VARCHAR(80) NULL"),
    ],
    "payments": [
        ("transaction_type", "TEXT NOT NULL DEFAULT 'CHARGE'", "VARCHAR(24) NOT NULL DEFAULT 'CHARGE'"),
        ("idempotency_key", "TEXT", "VARCHAR(80) NULL"),
        ("failure_reason", "TEXT", "VARCHAR(255) NULL"),
        ("processed_at", "TEXT", "TIMESTAMP NULL"),
    ],
    "seat_bookings": [
        ("pseudo_user_id", "TEXT", "VARCHAR(36) NULL"),
        ("linked_order_id", "INTEGER", "INT NULL"),
        ("lead_time_minutes", "INTEGER", "INT NULL"),
        ("checked_in_at", "TEXT", "TIMESTAMP NULL"),
        ("completed_at", "TEXT", "TIMESTAMP NULL"),
        ("cancelled_at", "TEXT", "TIMESTAMP NULL"),
        ("cancellation_reason", "TEXT", "VARCHAR(255) NULL"),
        ("data_origin", "TEXT NOT NULL DEFAULT 'PRODUCTION'", "VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION'"),
    ],
    "crowd_observations": [
        ("observation_date", "TEXT", "DATE NULL"),
        ("active_counters_open", "INTEGER DEFAULT 2", "INT DEFAULT 2"),
        ("seating_occupied_count", "INTEGER", "INT NULL"),
        ("estimated_queue_wait_mins", "REAL", "REAL NULL"),
        ("observation_source", "TEXT DEFAULT 'STAFF_MANUAL'", "VARCHAR(32) DEFAULT 'STAFF_MANUAL'"),
        ("observer_pseudo_id", "TEXT", "VARCHAR(36) NULL"),
        ("data_origin", "TEXT NOT NULL DEFAULT 'PRODUCTION'", "VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION'"),
    ],
    "feedback": [
        ("pseudo_user_id", "TEXT", "VARCHAR(36) NULL"),
        ("food_id", "INTEGER", "INT NULL"),
        ("is_verified_purchase", "INTEGER NOT NULL DEFAULT 0", "SMALLINT NOT NULL DEFAULT 0"),
        ("signal_quality", "TEXT NOT NULL DEFAULT 'VALID'", "VARCHAR(20) NOT NULL DEFAULT 'VALID'"),
        ("data_origin", "TEXT NOT NULL DEFAULT 'PRODUCTION'", "VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION'"),
    ],
    "inventory_transactions": [
        ("order_id", "INTEGER", "INT NULL"),
        ("actor_user_id", "INTEGER", "INT NULL"),
        ("unit", "TEXT", "VARCHAR(20) NULL"),
        ("unit_cost", "REAL", "DECIMAL(10,2) NULL"),
        ("stock_before", "REAL", "DECIMAL(10,2) NULL"),
        ("stock_after", "REAL", "DECIMAL(10,2) NULL"),
        ("expiry_batch_date", "TEXT", "DATE NULL"),
    ],
    "food_rescue_offers": [
        ("source_type", "TEXT DEFAULT 'CANCELLED_PREP'", "VARCHAR(30) DEFAULT 'CANCELLED_PREP'"),
        ("food_category_name", "TEXT", "VARCHAR(80) NULL"),
        ("portion_weight_kg", "REAL DEFAULT 0.35", "DECIMAL(5,3) DEFAULT 0.350"),
        ("expired_at", "TEXT", "TIMESTAMP NULL"),
        ("data_origin", "TEXT NOT NULL DEFAULT 'PRODUCTION'", "VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION'"),
    ],
}

_PORTION_WEIGHT_BY_CAT = {
    "Main Course": 0.40,
    "Value Combos": 0.45,
    "Breakfast": 0.25,
    "Snacks & Quick Bites": 0.25,
    "Beverages & Shakes": 0.25,
    "Desserts & Bakery": 0.15,
}


def _apply_dataset_collection_migration(conn, backend):
    """
    Applies idempotent real-world dataset collection schema extensions, audit ledger tables,
    pseudonymous user identifiers, and strictly non-destructive historical provenance tagging.
    """
    ph = "?" if backend == "sqlite" else "%s"
    cur = conn.cursor()

    cur.execute(f"SELECT 1 FROM schema_migrations WHERE version = {ph}", (_DATASET_MIGRATION_VERSION,))
    already_backfilled = cur.fetchone() is not None

    # 1. New audit ledger tables (food_rescue_claims, menu_stock_transactions)
    if backend == "sqlite":
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS food_rescue_claims (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rescue_offer_id INTEGER NOT NULL,
                claim_order_id INTEGER NOT NULL UNIQUE,
                claimer_student_id INTEGER NOT NULL,
                claimer_pseudo_id TEXT,
                quantity_claimed INTEGER NOT NULL DEFAULT 1,
                unit_rescue_price REAL NOT NULL,
                total_paid REAL NOT NULL,
                claim_status TEXT NOT NULL DEFAULT 'CLAIMED',
                claimed_at TEXT DEFAULT CURRENT_TIMESTAMP,
                picked_up_at TEXT,
                cancelled_at TEXT,
                measured_waste_avoided_kg REAL DEFAULT 0.0,
                data_origin TEXT NOT NULL DEFAULT 'PRODUCTION',
                FOREIGN KEY (rescue_offer_id) REFERENCES food_rescue_offers(id) ON DELETE CASCADE,
                FOREIGN KEY (claim_order_id) REFERENCES orders(id) ON DELETE CASCADE,
                FOREIGN KEY (claimer_student_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS menu_stock_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                food_id INTEGER NOT NULL,
                transaction_type TEXT NOT NULL,
                qty_delta INTEGER NOT NULL,
                stock_before INTEGER,
                stock_after INTEGER,
                order_id INTEGER,
                actor_user_id INTEGER,
                reference_key TEXT,
                notes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (food_id) REFERENCES food_items(id)
            );
        """)
    elif backend == "postgres":
        cur.execute("""
            CREATE TABLE IF NOT EXISTS food_rescue_claims (
                id SERIAL PRIMARY KEY,
                rescue_offer_id INT NOT NULL,
                claim_order_id INT NOT NULL UNIQUE,
                claimer_student_id INT NOT NULL,
                claimer_pseudo_id VARCHAR(36),
                quantity_claimed INT NOT NULL DEFAULT 1,
                unit_rescue_price DECIMAL(10,2) NOT NULL,
                total_paid DECIMAL(10,2) NOT NULL,
                claim_status VARCHAR(24) NOT NULL DEFAULT 'CLAIMED',
                claimed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                picked_up_at TIMESTAMP NULL,
                cancelled_at TIMESTAMP NULL,
                measured_waste_avoided_kg DECIMAL(6,3) DEFAULT 0.000,
                data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION',
                FOREIGN KEY (rescue_offer_id) REFERENCES food_rescue_offers(id) ON DELETE CASCADE,
                FOREIGN KEY (claim_order_id) REFERENCES orders(id) ON DELETE CASCADE,
                FOREIGN KEY (claimer_student_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS menu_stock_transactions (
                id SERIAL PRIMARY KEY,
                food_id INT NOT NULL,
                transaction_type VARCHAR(30) NOT NULL,
                qty_delta INT NOT NULL,
                stock_before INT NULL,
                stock_after INT NULL,
                order_id INT NULL,
                actor_user_id INT NULL,
                reference_key VARCHAR(120) NULL,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (food_id) REFERENCES food_items(id)
            );
        """)
    else:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS food_rescue_claims (
                id INT AUTO_INCREMENT PRIMARY KEY,
                rescue_offer_id INT NOT NULL,
                claim_order_id INT NOT NULL UNIQUE,
                claimer_student_id INT NOT NULL,
                claimer_pseudo_id VARCHAR(36) NULL,
                quantity_claimed INT NOT NULL DEFAULT 1,
                unit_rescue_price DECIMAL(10,2) NOT NULL,
                total_paid DECIMAL(10,2) NOT NULL,
                claim_status VARCHAR(24) NOT NULL DEFAULT 'CLAIMED',
                claimed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                picked_up_at DATETIME NULL,
                cancelled_at DATETIME NULL,
                measured_waste_avoided_kg DECIMAL(6,3) DEFAULT 0.000,
                data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS menu_stock_transactions (
                id INT AUTO_INCREMENT PRIMARY KEY,
                food_id INT NOT NULL,
                transaction_type VARCHAR(30) NOT NULL,
                qty_delta INT NOT NULL,
                stock_before INT NULL,
                stock_after INT NULL,
                order_id INT NULL,
                actor_user_id INT NULL,
                reference_key VARCHAR(120) NULL,
                notes TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

    # 2. Additive column alterations cleanly across all 3 engines
    for tbl, col_specs in _DATASET_COLUMNS_SPEC.items():
        if backend == "sqlite":
            cur.execute(f"PRAGMA table_info({tbl})")
            existing_cols = {row[1] for row in cur.fetchall()}
            for col_name, sq_def, _ in col_specs:
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE {tbl} ADD COLUMN {col_name} {sq_def}")
        elif backend == "postgres":
            for col_name, _, pg_def in col_specs:
                cur.execute(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS {col_name} {pg_def}")
        else:
            for col_name, _, my_def in col_specs:
                try:
                    cur.execute(f"ALTER TABLE {tbl} ADD COLUMN {col_name} {my_def.replace('TIMESTAMP NULL', 'DATETIME NULL')}")
                except Exception:
                    pass

    # 3. One-time non-destructive backfill of pseudonymous IDs, item snapshots & provenance
    if not already_backfilled:
        cur.execute("SELECT id FROM users WHERE pseudo_user_id IS NULL")
        for (uid,) in cur.fetchall():
            cur.execute(
                f"UPDATE users SET pseudo_user_id = {ph} WHERE id = {ph} AND pseudo_user_id IS NULL",
                (f"USR-{secrets.token_hex(8).upper()}", uid),
            )

        cur.execute("SELECT id FROM orders WHERE order_uuid IS NULL")
        for (oid,) in cur.fetchall():
            cur.execute(
                f"UPDATE orders SET order_uuid = {ph} WHERE id = {ph} AND order_uuid IS NULL",
                (str(uuid.uuid4()), oid),
            )

        cur.execute("SELECT id, pseudo_user_id FROM users WHERE pseudo_user_id IS NOT NULL")
        pseudo_by_uid = {int(uid): puid for uid, puid in cur.fetchall()}

        cur.execute("SELECT id, student_id FROM orders WHERE pseudo_user_id IS NULL")
        for oid, sid in cur.fetchall():
            puid = pseudo_by_uid.get(int(sid)) if sid is not None else None
            if puid:
                cur.execute(f"UPDATE orders SET pseudo_user_id = {ph} WHERE id = {ph}", (puid, oid))

        for tbl_p in ("seat_bookings", "feedback"):
            cur.execute(f"SELECT id, student_id FROM {tbl_p} WHERE pseudo_user_id IS NULL")
            for rid, sid in cur.fetchall():
                puid = pseudo_by_uid.get(int(sid)) if sid is not None else None
                if puid:
                    cur.execute(f"UPDATE {tbl_p} SET pseudo_user_id = {ph} WHERE id = {ph}", (puid, rid))

        cur.execute("UPDATE orders SET scheduled_pickup_at = pickup_time WHERE scheduled_pickup_at IS NULL AND pickup_time IS NOT NULL")

        cur.execute("""
            SELECT f.id, f.name, f.category_id, COALESCE(c.name, 'Uncategorized')
            FROM food_items f
            LEFT JOIN food_categories c ON f.category_id = c.id
        """)
        food_meta = {int(r[0]): (r[1], int(r[2]), r[3]) for r in cur.fetchall()}
        cur.execute("SELECT id, food_id FROM order_items WHERE food_name_snapshot IS NULL")
        for oi_id, fid in cur.fetchall():
            meta = food_meta.get(int(fid))
            if meta:
                cur.execute(
                    f"UPDATE order_items SET food_name_snapshot = {ph}, category_id_snapshot = {ph}, category_name_snapshot = {ph} WHERE id = {ph}",
                    (meta[0], meta[1], meta[2], oi_id),
                )

        # Tag legacy/synthetic records non-destructively (never overwriting rows inserted afterward)
        if backend == "sqlite":
            cur.execute("""
                UPDATE orders
                SET data_origin = 'SYNTHETIC', is_genuine_order = 0, dataset_eligible = 0
                WHERE order_number GLOB 'ORD-[0-9][0-9][0-9][0-9]'
            """)
            cur.execute("""
                UPDATE orders
                SET data_origin = 'LEGACY_PRE_HARDENING', is_genuine_order = 0, dataset_eligible = 0
                WHERE data_origin = 'PRODUCTION'
            """)
        else:
            cur.execute("""
                UPDATE orders
                SET data_origin = 'LEGACY_PRE_HARDENING', is_genuine_order = 0, dataset_eligible = 0
            """)

        cur.execute("UPDATE seat_bookings SET data_origin = 'LEGACY_PRE_HARDENING'")
        cur.execute("UPDATE feedback SET data_origin = 'LEGACY_PRE_HARDENING'")
        cur.execute("UPDATE feedback SET is_verified_purchase = 1 WHERE order_id IN (SELECT id FROM orders WHERE order_status = 'COMPLETED')")

        # Enrich food_rescue_offers category weights & preserve legacy provenance
        cur.execute("SELECT id, food_id, offer_status, expires_at FROM food_rescue_offers")
        for ro_id, fid, ost, exp_at in cur.fetchall():
            meta = food_meta.get(int(fid))
            cat_name = meta[2] if meta else "General"
            wt_kg = _PORTION_WEIGHT_BY_CAT.get(cat_name, 0.35)
            cur.execute(
                f"UPDATE food_rescue_offers SET food_category_name = COALESCE(food_category_name, {ph}), portion_weight_kg = COALESCE(portion_weight_kg, {ph}), data_origin = 'LEGACY_PRE_HARDENING', expired_at = CASE WHEN {ph} = 'EXPIRED' AND expired_at IS NULL THEN {ph} ELSE expired_at END WHERE id = {ph}",
                (cat_name, wt_kg, ost, exp_at, ro_id),
            )

        # Backfill food_rescue_claims cleanly for historical rescue orders
        cur.execute("""
            SELECT o.id, o.rescue_offer_id, o.student_id, o.pseudo_user_id, o.order_status, o.created_at, o.final_amount,
                   COALESCE(oi.quantity, 1), COALESCE(oi.unit_price, o.final_amount), COALESCE(ro.portion_weight_kg, 0.35)
            FROM orders o
            LEFT JOIN order_items oi ON oi.order_id = o.id
            LEFT JOIN food_rescue_offers ro ON o.rescue_offer_id = ro.id
            WHERE COALESCE(o.is_rescue_order, 0) = 1 AND o.rescue_offer_id IS NOT NULL
        """)
        for oid, ro_id, sid, puid, ost, crt, famt, qty, upr, wt in cur.fetchall():
            c_status = "CANCELLED" if ost == "CANCELLED" else ("PICKED_UP" if ost == "COMPLETED" else "CLAIMED")
            avoided_kg = round(float(qty or 1) * float(wt or 0.35), 3) if c_status != "CANCELLED" else 0.0
            try:
                if backend == "postgres":
                    cur.execute("SAVEPOINT sp_frc_bf")
                cur.execute(
                    f"""INSERT INTO food_rescue_claims
                    (rescue_offer_id, claim_order_id, claimer_student_id, claimer_pseudo_id, quantity_claimed,
                     unit_rescue_price, total_paid, claim_status, claimed_at, measured_waste_avoided_kg, data_origin)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, 'LEGACY_PRE_HARDENING')""",
                    (ro_id, oid, sid, puid or pseudo_by_uid.get(int(sid)), int(qty or 1), float(upr or 0), float(famt or 0), c_status, crt, avoided_kg),
                )
                if backend == "postgres":
                    cur.execute("RELEASE SAVEPOINT sp_frc_bf")
            except Exception:
                if backend == "postgres":
                    cur.execute("ROLLBACK TO SAVEPOINT sp_frc_bf")

        mig_sql = (
            f"INSERT OR IGNORE INTO schema_migrations (version, description) VALUES ({ph}, {ph})"
            if backend == "sqlite"
            else (
                f"INSERT INTO schema_migrations (version, description) VALUES ({ph}, {ph}) ON CONFLICT (version) DO NOTHING"
                if backend == "postgres"
                else f"INSERT IGNORE INTO schema_migrations (version, description) VALUES ({ph}, {ph})"
            )
        )
        cur.execute(
            mig_sql,
            (_DATASET_MIGRATION_VERSION, "Real-world dataset collection schema, pseudonymous IDs, provenance & audit ledgers"),
        )

    # 4. Indexes & scoped unique constraints (created after provenance backfill)
    idx_statements = [
        "CREATE INDEX IF NOT EXISTS idx_orders_genuine_status ON orders(is_genuine_order, order_status, payment_status)",
        "CREATE INDEX IF NOT EXISTS idx_orders_origin ON orders(data_origin)",
        "CREATE INDEX IF NOT EXISTS idx_feedback_food ON feedback(food_id)",
        "CREATE INDEX IF NOT EXISTS idx_rescue_claims_offer ON food_rescue_claims(rescue_offer_id)",
        "CREATE INDEX IF NOT EXISTS idx_menu_stock_food ON menu_stock_transactions(food_id)",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_uuid ON orders(order_uuid) WHERE order_uuid IS NOT NULL",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_pseudo_id ON users(pseudo_user_id) WHERE pseudo_user_id IS NOT NULL",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_payments_idempotency ON payments(idempotency_key) WHERE idempotency_key IS NOT NULL",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_rescue_genuine_unique ON orders(student_id, rescue_offer_id) WHERE is_genuine_order = 1 AND is_rescue_order = 1 AND rescue_offer_id IS NOT NULL AND order_status != 'CANCELLED'",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_rescue_claims_genuine_unique ON food_rescue_claims(claimer_student_id, rescue_offer_id) WHERE claim_status != 'CANCELLED' AND data_origin = 'PRODUCTION'",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_menu_stock_ref ON menu_stock_transactions(food_id, reference_key) WHERE reference_key IS NOT NULL",
    ]
    if backend in ("sqlite", "postgres"):
        for i, stmt in enumerate(idx_statements):
            try:
                if backend == "postgres":
                    cur.execute(f"SAVEPOINT sp_ds_idx_{i}")
                cur.execute(stmt)
                if backend == "postgres":
                    cur.execute(f"RELEASE SAVEPOINT sp_ds_idx_{i}")
            except Exception as idx_err:
                if backend == "postgres":
                    cur.execute(f"ROLLBACK TO SAVEPOINT sp_ds_idx_{i}")
                logger.warning("dataset_index_warn", extra={"event": "dataset_index_warn", "extra_data": {"error": str(idx_err)}})

    if backend != "sqlite":
        cur.close()


def ensure_user_pseudo_id(student_id: int) -> str:
    """Returns or atomically assigns an irreversible pseudonymous research ID for a user."""
    row = query_db("SELECT pseudo_user_id FROM users WHERE id = %s", (int(student_id),), one=True)
    if row and row.get("pseudo_user_id"):
        return str(row["pseudo_user_id"])
    new_pid = f"USR-{secrets.token_hex(8).upper()}"
    execute_db(
        "UPDATE users SET pseudo_user_id = COALESCE(pseudo_user_id, %s) WHERE id = %s",
        (new_pid, int(student_id)),
    )
    refreshed = query_db("SELECT pseudo_user_id FROM users WHERE id = %s", (int(student_id),), one=True)
    return str((refreshed or {}).get("pseudo_user_id") or new_pid)


def _seed_smart_reference_data(conn, backend):
    """Seeds calendar events and recipe ingredient mappings once if empty."""
    try:
        cur = conn.cursor()
        # 1. Seed calendar_events if empty
        cur.execute("SELECT COUNT(*) FROM calendar_events")
        cnt_cal = cur.fetchone()[0]
        if cnt_cal == 0:
            import datetime
            today = datetime.date.today()
            sample_events = [
                ((today + datetime.timedelta(days=1)).strftime("%Y-%m-%d"), "EXAM", "Internal Assessment Period", 1.25),
                ((today + datetime.timedelta(days=2)).strftime("%Y-%m-%d"), "EXAM", "Internal Assessment Period", 1.25),
                ((today + datetime.timedelta(days=7)).strftime("%Y-%m-%d"), "FEST", "Tech Fest Campus Rush", 1.40),
                ("2026-01-26", "HOLIDAY", "Republic Day", 0.20),
                ("2026-08-15", "HOLIDAY", "Independence Day", 0.20),
                ("2026-10-02", "HOLIDAY", "Gandhi Jayanti", 0.20),
                ("2026-12-25", "HOLIDAY", "Christmas Holiday", 0.25),
            ]
            ph = "?" if backend == "sqlite" else "%s"
            for ev_dt, ev_type, title, mult in sample_events:
                try:
                    cur.execute(
                        f"INSERT INTO calendar_events (event_date, event_type, title, impact_multiplier) VALUES ({ph}, {ph}, {ph}, {ph})",
                        (ev_dt, ev_type, title, mult),
                    )
                except Exception:
                    pass

        # 2. Ensure culinary pantry items & complete 100% BOM coverage + realistic supplier_lead_days
        ph = "?" if backend == "sqlite" else "%s"
        cur.execute("SELECT COUNT(*) FROM inventory")
        cnt_inv = cur.fetchone()[0]
        if cnt_inv > 0:
            cur.execute("SELECT item_name FROM inventory")
            existing_inv_names = {r[0].lower() for r in cur.fetchall()}
            extra_ingredients = [
                ("Poha & Dry Staples", "Dry Grains", 25.0, "kg", 6.0, 60.0, 65.0, 45, 4),
                ("Fresh Lemons & Mint", "Produce", 12.0, "kg", 3.0, 30.0, 90.0, 4, 1),
                ("Dessert Flour & Sugar Mix", "Baking & Dry", 22.0, "kg", 5.0, 50.0, 75.0, 30, 4),
            ]
            for iname, icat, cstk, iunit, min_t, max_c, cpu, exp_d, lead_d in extra_ingredients:
                if iname.lower() not in existing_inv_names:
                    try:
                        cur.execute(
                            f"""INSERT INTO inventory
                            (item_name, category, current_stock, unit, min_threshold, max_capacity, cost_per_unit, expiry_days, supplier_lead_days, status)
                            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, 'IN_STOCK')""",
                            (iname, icat, cstk, iunit, min_t, max_c, cpu, exp_d, lead_d),
                        )
                    except Exception:
                        pass

            # Diversify supplier_lead_days for perishable (1d) & dry pantry (4d) items still at default 2
            cur.execute("SELECT id, item_name, COALESCE(supplier_lead_days, 2) FROM inventory")
            for iid, iname, cur_ld in cur.fetchall():
                il = iname.lower()
                if any(k in il for k in ("milk", "pav", "bread", "paneer", "lemon", "mint")):
                    ld = 1
                elif any(k in il for k in ("rice", "oil", "coffee", "tea", "poha", "dessert", "sugar", "flour")):
                    ld = 4
                else:
                    ld = 2
                if int(cur_ld) == 2 and ld != 2:
                    cur.execute(f"UPDATE inventory SET supplier_lead_days = {ph} WHERE id = {ph}", (ld, iid))

        # 3. Seed missing food_ingredient_map entries per unmapped dish
        cur.execute("SELECT id, name FROM food_items WHERE id NOT IN (SELECT DISTINCT food_id FROM food_ingredient_map)")
        unmapped_foods = cur.fetchall()
        if unmapped_foods:
            cur.execute("SELECT id, item_name FROM inventory")
            inv_items = cur.fetchall()
            inv_by_kw = {iname.lower(): iid for iid, iname in inv_items}

            def _find_inv(sub):
                for k, iid in inv_by_kw.items():
                    if sub in k:
                        return iid
                return None

            mappings = []
            for fid, fname in unmapped_foods:
                fn = fname.lower()
                item_links = []
                if "dosa" in fn or "idli" in fn or ("vada" in fn and "pav" not in fn):
                    iid = _find_inv("batter")
                    oil = _find_inv("oil")
                    if iid:
                        item_links.append((fid, iid, 0.22))
                    if oil:
                        item_links.append((fid, oil, 0.02))
                if "vada pav" in fn or "samosa" in fn or "fries" in fn or "burger" in fn:
                    pot = _find_inv("potato")
                    oil = _find_inv("oil")
                    if pot:
                        item_links.append((fid, pot, 0.12))
                    if oil:
                        item_links.append((fid, oil, 0.03))
                if "vada pav" in fn or "misal" in fn:
                    pav = _find_inv("pav")
                    if pav:
                        item_links.append((fid, pav, 1.0 if "combo" not in fn else 2.0))
                if "sandwich" in fn:
                    brd = _find_inv("bread")
                    chz = _find_inv("mozzarella")
                    if brd:
                        item_links.append((fid, brd, 0.25))
                    if chz:
                        item_links.append((fid, chz, 0.05))
                if "pizza" in fn:
                    chz = _find_inv("mozzarella")
                    tom = _find_inv("tomato")
                    if chz:
                        item_links.append((fid, chz, 0.12))
                    if tom:
                        item_links.append((fid, tom, 0.08))
                if "paneer" in fn or "thali" in fn:
                    pan = _find_inv("paneer")
                    if pan:
                        item_links.append((fid, pan, 0.12))
                if "biryani" in fn or "khichdi" in fn or "thali" in fn:
                    rice = _find_inv("rice")
                    if rice:
                        item_links.append((fid, rice, 0.18))
                if "poha" in fn:
                    poha = _find_inv("poha")
                    tom = _find_inv("tomato")
                    oil = _find_inv("oil")
                    if poha:
                        item_links.append((fid, poha, 0.12))
                    if tom:
                        item_links.append((fid, tom, 0.05))
                    if oil:
                        item_links.append((fid, oil, 0.015))
                if "chole" in fn or "bhature" in fn:
                    tom = _find_inv("tomato")
                    oil = _find_inv("oil")
                    if tom:
                        item_links.append((fid, tom, 0.08))
                    if oil:
                        item_links.append((fid, oil, 0.04))
                if "coffee" in fn:
                    cof = _find_inv("coffee")
                    mlk = _find_inv("milk")
                    if cof:
                        item_links.append((fid, cof, 0.02))
                    if mlk:
                        item_links.append((fid, mlk, 0.20))
                if "chai" in fn:
                    tea = _find_inv("tea")
                    mlk = _find_inv("milk")
                    if tea:
                        item_links.append((fid, tea, 0.015))
                    if mlk:
                        item_links.append((fid, mlk, 0.12))
                if "lassi" in fn:
                    mlk = _find_inv("milk")
                    if mlk:
                        item_links.append((fid, mlk, 0.25))
                if "lemonade" in fn or "mojito" in fn:
                    lem = _find_inv("lemon")
                    if lem:
                        item_links.append((fid, lem, 0.08))
                if "gulab jamun" in fn:
                    des = _find_inv("dessert")
                    oil = _find_inv("oil")
                    if des:
                        item_links.append((fid, des, 0.12))
                    if oil:
                        item_links.append((fid, oil, 0.025))
                if "brownie" in fn:
                    des = _find_inv("dessert")
                    mlk = _find_inv("milk")
                    if des:
                        item_links.append((fid, des, 0.15))
                    if mlk:
                        item_links.append((fid, mlk, 0.06))
                if not item_links:
                    oil = _find_inv("oil")
                    if oil:
                        item_links.append((fid, oil, 0.02))
                mappings.extend(item_links)

            for fid, iid, qty in mappings:
                try:
                    cur.execute(
                        f"INSERT INTO food_ingredient_map (food_id, inventory_id, quantity_per_unit) VALUES ({ph}, {ph}, {ph})",
                        (fid, iid, qty),
                    )
                except Exception:
                    pass
        conn.commit()
        cur.close()
    except Exception:
        pass


def _migrate_database_schema(conn, backend, cache_key=None):
    """Ensures extended schema tables, columns, indexes & migration records exist idempotently across backends."""
    key = (backend, cache_key or backend)
    with _MIGRATE_LOCK:
        if key in _MIGRATED_TARGETS:
            return
    try:
        if backend == 'sqlite':
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    description TEXT,
                    applied_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS food_rescue_offers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_order_id INTEGER,
                    original_student_id INTEGER NOT NULL,
                    food_id INTEGER NOT NULL,
                    food_name TEXT,
                    quantity_available INTEGER NOT NULL DEFAULT 1,
                    quantity_claimed INTEGER NOT NULL DEFAULT 0,
                    original_price REAL NOT NULL,
                    rescue_price REAL NOT NULL,
                    discount_percent INTEGER DEFAULT 10,
                    offer_status TEXT DEFAULT 'AVAILABLE',
                    collection_point TEXT DEFAULT 'College Canteen Central Counter',
                    expires_at TEXT NOT NULL,
                    safety_verified INTEGER DEFAULT 0,
                    safety_verified_by INTEGER,
                    safety_verified_at TEXT,
                    safety_notes TEXT,
                    predicted_claim_prob REAL DEFAULT 0.75,
                    recommended_window_minutes INTEGER DEFAULT 45,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (original_order_id) REFERENCES orders(id) ON DELETE CASCADE,
                    FOREIGN KEY (original_student_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS calendar_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_date TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    impact_multiplier REAL DEFAULT 1.0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS food_ingredient_map (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    food_id INTEGER NOT NULL,
                    inventory_id INTEGER NOT NULL,
                    quantity_per_unit REAL NOT NULL DEFAULT 0.1,
                    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE CASCADE,
                    FOREIGN KEY (inventory_id) REFERENCES inventory(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS crowd_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    time_slot TEXT NOT NULL,
                    observed_headcount INTEGER NOT NULL DEFAULT 0,
                    observed_queue_length INTEGER NOT NULL DEFAULT 0,
                    observed_level TEXT NOT NULL,
                    observer_id INTEGER,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS recommendation_interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    food_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    context_slot TEXT,
                    position INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS ai_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_key TEXT NOT NULL,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    recommendation_text TEXT NOT NULL,
                    explanation TEXT,
                    confidence REAL DEFAULT 0.75,
                    source_models TEXT,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    reviewed_by INTEGER,
                    reviewed_at TEXT,
                    review_notes TEXT,
                    outcome_notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur = conn.cursor()
            table_alterations = {
                "orders": [
                    ("cancellation_fee", "REAL DEFAULT 0.00"),
                    ("refund_amount", "REAL DEFAULT 0.00"),
                    ("cancellation_reason", "TEXT"),
                    ("cancelled_at", "TEXT"),
                    ("is_rescue_order", "INTEGER DEFAULT 0"),
                    ("rescue_offer_id", "INTEGER"),
                    ("collection_pin", "TEXT"),
                    ("accepted_at", "TEXT"),
                    ("preparing_at", "TEXT"),
                    ("ready_at", "TEXT"),
                    ("completed_at", "TEXT"),
                    ("actual_prep_minutes", "REAL"),
                    ("order_priority", "TEXT DEFAULT 'NORMAL'"),
                    ("idempotency_key", "TEXT"),
                ],
                "food_rescue_offers": [
                    ("safety_verified", "INTEGER DEFAULT 1"),
                    ("safety_verified_by", "INTEGER"),
                    ("safety_verified_at", "TEXT"),
                    ("safety_notes", "TEXT"),
                    ("predicted_claim_prob", "REAL DEFAULT 0.75"),
                    ("recommended_window_minutes", "INTEGER DEFAULT 45"),
                    ("strategy_variant", "TEXT DEFAULT 'adaptive_bayesian'"),
                ],
                "inventory": [
                    ("supplier_lead_days", "INTEGER DEFAULT 2"),
                ],
                "ai_predictions": [
                    ("model_version", "TEXT DEFAULT '2.0'"),
                    ("confidence", "REAL DEFAULT 0.8"),
                    ("latency_ms", "REAL DEFAULT 0.0"),
                ],
                "feedback": [
                    ("aspects_detected_json", "TEXT"),
                ],
                "inventory_transactions": [
                    ("reference_key", "TEXT"),
                ],
            }
            for tbl, cols in table_alterations.items():
                cur.execute(f"PRAGMA table_info({tbl})")
                existing_cols = {row[1] for row in cur.fetchall()}
                for col_name, col_def in cols:
                    if col_name not in existing_cols:
                        try:
                            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN {col_name} {col_def}")
                        except Exception:
                            pass
            # Ensure food_rescue_offers.original_order_id is nullable for proactive surplus deals
            cur.execute("PRAGMA table_info(food_rescue_offers)")
            fro_cols = cur.fetchall()
            needs_nullable_order = any(row[1] == "original_order_id" and int(row[3] or 0) == 1 for row in fro_cols)
            if needs_nullable_order:
                col_names = ", ".join(row[1] for row in fro_cols)
                conn.execute("PRAGMA foreign_keys = OFF")
                conn.executescript(f"""
                    CREATE TABLE food_rescue_offers_tmp (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        original_order_id INTEGER,
                        original_student_id INTEGER NOT NULL,
                        food_id INTEGER NOT NULL,
                        food_name TEXT,
                        quantity_available INTEGER NOT NULL DEFAULT 1,
                        quantity_claimed INTEGER NOT NULL DEFAULT 0,
                        original_price REAL NOT NULL,
                        rescue_price REAL NOT NULL,
                        discount_percent INTEGER DEFAULT 10,
                        offer_status TEXT DEFAULT 'AVAILABLE',
                        collection_point TEXT DEFAULT 'College Canteen Central Counter',
                        expires_at TEXT NOT NULL,
                        safety_verified INTEGER DEFAULT 0,
                        safety_verified_by INTEGER,
                        safety_verified_at TEXT,
                        safety_notes TEXT,
                        predicted_claim_prob REAL DEFAULT 0.75,
                        recommended_window_minutes INTEGER DEFAULT 45,
                        strategy_variant TEXT DEFAULT 'adaptive_bayesian',
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (original_order_id) REFERENCES orders(id) ON DELETE CASCADE,
                        FOREIGN KEY (original_student_id) REFERENCES users(id) ON DELETE CASCADE,
                        FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE CASCADE
                    );
                    INSERT INTO food_rescue_offers_tmp ({col_names}) SELECT {col_names} FROM food_rescue_offers;
                    DROP TABLE food_rescue_offers;
                    ALTER TABLE food_rescue_offers_tmp RENAME TO food_rescue_offers;
                """)
                conn.execute("PRAGMA foreign_keys = ON")

            for idx_sql in [
                "CREATE INDEX IF NOT EXISTS idx_orders_created ON orders(created_at)",
                "CREATE INDEX IF NOT EXISTS idx_orders_student_status ON orders(student_id, order_status)",
                "CREATE INDEX IF NOT EXISTS idx_order_items_order ON order_items(order_id)",
                "CREATE INDEX IF NOT EXISTS idx_order_items_food ON order_items(food_id)",
                "CREATE INDEX IF NOT EXISTS idx_notifications_user_read ON notifications(user_id, is_read)",
                "CREATE INDEX IF NOT EXISTS idx_payments_order ON payments(order_id)",
                "CREATE INDEX IF NOT EXISTS idx_feedback_order ON feedback(order_id)",
                "CREATE INDEX IF NOT EXISTS idx_food_ing_map_food ON food_ingredient_map(food_id)",
                "CREATE INDEX IF NOT EXISTS idx_rescue_offers_status_exp ON food_rescue_offers(offer_status, safety_verified, expires_at)",
                "CREATE INDEX IF NOT EXISTS idx_seat_bookings_lookup ON seat_bookings(booking_date, time_slot, status)",
                "CREATE INDEX IF NOT EXISTS idx_crowd_obs_at ON crowd_observations(observed_at)",
                "CREATE INDEX IF NOT EXISTS idx_rec_int_user_food ON recommendation_interactions(student_id, food_id)",
                "CREATE INDEX IF NOT EXISTS idx_ai_dec_status ON ai_decisions(status)",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_inv_tx_ref ON inventory_transactions(inventory_id, reference_key) WHERE reference_key IS NOT NULL",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_idempotency ON orders(idempotency_key) WHERE idempotency_key IS NOT NULL",
            ]:
                try:
                    conn.execute(idx_sql)
                except Exception as idx_exc:
                    logger.warning("sqlite_index_warn", extra={"event": "sqlite_index_warn", "extra_data": {"error": str(idx_exc)}})

            for uniq_sql in [
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_rescue_unique ON orders(student_id, rescue_offer_id) WHERE is_rescue_order = 1 AND rescue_offer_id IS NOT NULL AND order_status != 'CANCELLED'",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_seat_unique_slot ON seat_bookings(table_id, booking_date, time_slot) WHERE status = 'CONFIRMED'",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_seat_unique_student_slot ON seat_bookings(student_id, booking_date, time_slot) WHERE status = 'CONFIRMED'",
            ]:
                try:
                    conn.execute(uniq_sql)
                except Exception as u_exc:
                    logger.warning("sqlite_unique_idx_skipped", extra={"event": "sqlite_unique_idx_skipped", "extra_data": {"reason": str(u_exc)}})

            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, description) VALUES (?, ?)",
                ("2026_12_security_reliability_perf", "Added idempotency_key, performance indexes, concurrency unique constraints"),
            )
            _apply_dataset_collection_migration(conn, backend)
            conn.commit()
            _seed_smart_reference_data(conn, backend)
        elif backend == 'postgres':
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(64) PRIMARY KEY,
                    description VARCHAR(255),
                    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS food_rescue_offers (
                    id SERIAL PRIMARY KEY,
                    original_order_id INT,
                    original_student_id INT NOT NULL,
                    food_id INT NOT NULL,
                    food_name VARCHAR(120),
                    quantity_available INT NOT NULL DEFAULT 1,
                    quantity_claimed INT NOT NULL DEFAULT 0,
                    original_price DECIMAL(10,2) NOT NULL,
                    rescue_price DECIMAL(10,2) NOT NULL,
                    discount_percent INT DEFAULT 10,
                    offer_status VARCHAR(30) DEFAULT 'AVAILABLE',
                    collection_point VARCHAR(120) DEFAULT 'College Canteen Central Counter',
                    expires_at TIMESTAMP NOT NULL,
                    safety_verified INT DEFAULT 0,
                    safety_verified_by INT,
                    safety_verified_at TIMESTAMP,
                    safety_notes TEXT,
                    predicted_claim_prob REAL DEFAULT 0.75,
                    recommended_window_minutes INT DEFAULT 45,
                    strategy_variant VARCHAR(40) DEFAULT 'adaptive_bayesian',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (original_order_id) REFERENCES orders(id) ON DELETE CASCADE,
                    FOREIGN KEY (original_student_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS calendar_events (
                    id SERIAL PRIMARY KEY,
                    event_date DATE NOT NULL,
                    event_type VARCHAR(30) NOT NULL,
                    title VARCHAR(120) NOT NULL,
                    impact_multiplier REAL DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS food_ingredient_map (
                    id SERIAL PRIMARY KEY,
                    food_id INT NOT NULL,
                    inventory_id INT NOT NULL,
                    quantity_per_unit REAL NOT NULL DEFAULT 0.1,
                    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE CASCADE,
                    FOREIGN KEY (inventory_id) REFERENCES inventory(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS crowd_observations (
                    id SERIAL PRIMARY KEY,
                    observed_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    time_slot VARCHAR(30) NOT NULL,
                    observed_headcount INT NOT NULL DEFAULT 0,
                    observed_queue_length INT NOT NULL DEFAULT 0,
                    observed_level VARCHAR(20) NOT NULL,
                    observer_id INT,
                    notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS recommendation_interactions (
                    id SERIAL PRIMARY KEY,
                    student_id INT NOT NULL,
                    food_id INT NOT NULL,
                    event_type VARCHAR(30) NOT NULL,
                    context_slot VARCHAR(30),
                    position INT DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS ai_decisions (
                    id SERIAL PRIMARY KEY,
                    decision_key VARCHAR(120) NOT NULL,
                    category VARCHAR(40) NOT NULL,
                    title VARCHAR(180) NOT NULL,
                    recommendation_text TEXT NOT NULL,
                    explanation TEXT,
                    confidence REAL DEFAULT 0.75,
                    source_models VARCHAR(120),
                    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',
                    reviewed_by INT,
                    reviewed_at TIMESTAMP,
                    review_notes TEXT,
                    outcome_notes TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS cancellation_fee DECIMAL(10,2) DEFAULT 0.00;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS refund_amount DECIMAL(10,2) DEFAULT 0.00;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS cancellation_reason TEXT;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS cancelled_at TIMESTAMP;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS is_rescue_order INT DEFAULT 0;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS rescue_offer_id INT;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS collection_pin VARCHAR(20);
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS accepted_at TIMESTAMP;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS preparing_at TIMESTAMP;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS ready_at TIMESTAMP;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS completed_at TIMESTAMP;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS actual_prep_minutes REAL;
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS order_priority VARCHAR(20) DEFAULT 'NORMAL';
                ALTER TABLE orders ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(80);
                ALTER TABLE food_rescue_offers ADD COLUMN IF NOT EXISTS safety_verified INT DEFAULT 1;
                ALTER TABLE food_rescue_offers ADD COLUMN IF NOT EXISTS safety_verified_by INT;
                ALTER TABLE food_rescue_offers ADD COLUMN IF NOT EXISTS safety_verified_at TIMESTAMP;
                ALTER TABLE food_rescue_offers ADD COLUMN IF NOT EXISTS safety_notes TEXT;
                ALTER TABLE food_rescue_offers ADD COLUMN IF NOT EXISTS predicted_claim_prob REAL DEFAULT 0.75;
                ALTER TABLE food_rescue_offers ADD COLUMN IF NOT EXISTS recommended_window_minutes INT DEFAULT 45;
                ALTER TABLE food_rescue_offers ADD COLUMN IF NOT EXISTS strategy_variant VARCHAR(40) DEFAULT 'adaptive_bayesian';
                ALTER TABLE inventory ADD COLUMN IF NOT EXISTS supplier_lead_days INT DEFAULT 2;
                ALTER TABLE inventory_transactions ADD COLUMN IF NOT EXISTS reference_key VARCHAR(120);
                ALTER TABLE ai_predictions ADD COLUMN IF NOT EXISTS model_version VARCHAR(32) DEFAULT '2.0';
                ALTER TABLE ai_predictions ADD COLUMN IF NOT EXISTS confidence REAL DEFAULT 0.8;
                ALTER TABLE ai_predictions ADD COLUMN IF NOT EXISTS latency_ms REAL DEFAULT 0.0;
                ALTER TABLE feedback ADD COLUMN IF NOT EXISTS aspects_detected_json TEXT;
                ALTER TABLE food_rescue_offers ALTER COLUMN original_order_id DROP NOT NULL;
                CREATE INDEX IF NOT EXISTS idx_orders_created_pg ON orders(created_at);
                CREATE INDEX IF NOT EXISTS idx_orders_student_status_pg ON orders(student_id, order_status);
                CREATE INDEX IF NOT EXISTS idx_order_items_order_pg ON order_items(order_id);
                CREATE INDEX IF NOT EXISTS idx_order_items_food_pg ON order_items(food_id);
                CREATE INDEX IF NOT EXISTS idx_notifications_user_read_pg ON notifications(user_id, is_read);
                CREATE INDEX IF NOT EXISTS idx_payments_order_pg ON payments(order_id);
                CREATE INDEX IF NOT EXISTS idx_feedback_order_pg ON feedback(order_id);
                CREATE INDEX IF NOT EXISTS idx_food_ing_map_food_pg ON food_ingredient_map(food_id);
                CREATE INDEX IF NOT EXISTS idx_rescue_offers_status_exp_pg ON food_rescue_offers(offer_status, safety_verified, expires_at);
                CREATE INDEX IF NOT EXISTS idx_seat_bookings_lookup_pg ON seat_bookings(booking_date, time_slot, status);
                CREATE INDEX IF NOT EXISTS idx_crowd_obs_at_pg ON crowd_observations(observed_at);
                CREATE INDEX IF NOT EXISTS idx_rec_int_uf_pg ON recommendation_interactions(student_id, food_id);
                CREATE INDEX IF NOT EXISTS idx_ai_dec_status_pg ON ai_decisions(status);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_inv_tx_ref_pg ON inventory_transactions(inventory_id, reference_key) WHERE reference_key IS NOT NULL;
                CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_idempotency_pg ON orders(idempotency_key) WHERE idempotency_key IS NOT NULL;
            """)
            for idx_i, uniq_sql in enumerate([
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_seat_unique_slot_pg ON seat_bookings(table_id, booking_date, time_slot) WHERE status = 'CONFIRMED'",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_seat_unique_student_slot_pg ON seat_bookings(student_id, booking_date, time_slot) WHERE status = 'CONFIRMED'",
            ]):
                try:
                    cur.execute(f"SAVEPOINT sp_uidx_{idx_i}")
                    cur.execute(uniq_sql)
                    cur.execute(f"RELEASE SAVEPOINT sp_uidx_{idx_i}")
                except Exception as u_exc:
                    cur.execute(f"ROLLBACK TO SAVEPOINT sp_uidx_{idx_i}")
                    logger.warning("postgres_unique_idx_skipped", extra={"event": "postgres_unique_idx_skipped", "extra_data": {"reason": str(u_exc)}})

            cur.execute(
                "INSERT INTO schema_migrations (version, description) VALUES (%s, %s) ON CONFLICT (version) DO NOTHING",
                ("2026_12_security_reliability_perf", "Added idempotency_key, performance indexes, concurrency unique constraints"),
            )
            cur.close()
            _apply_dataset_collection_migration(conn, backend)
            conn.commit()
            _seed_smart_reference_data(conn, backend)
        elif backend == 'mysql':
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(64) PRIMARY KEY,
                    description VARCHAR(255),
                    applied_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            mysql_alterations = [
                ("orders", "idempotency_key", "VARCHAR(80) NULL"),
                ("orders", "order_priority", "VARCHAR(20) DEFAULT 'NORMAL'"),
                ("inventory_transactions", "reference_key", "VARCHAR(120) NULL"),
            ]
            for tbl, col, col_def in mysql_alterations:
                try:
                    cur.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {col_def}")
                except Exception:
                    pass
            cur.execute(
                "INSERT IGNORE INTO schema_migrations (version, description) VALUES (%s, %s)",
                ("2026_12_security_reliability_perf", "MySQL migration compatibility sync"),
            )
            cur.close()
            _apply_dataset_collection_migration(conn, backend)
            conn.commit()
        with _MIGRATE_LOCK:
            _MIGRATED_TARGETS.add(key)
    except Exception as exc:
        logger.exception("db_migration_failed", extra={"event": "db_migration_failed", "extra_data": {"backend": backend, "error": str(exc)}})
        try:
            conn.rollback()
        except Exception:
            pass

def _get_sqlite_connection(sqlite_path=None):
    """Connects to local SQLite database with DictRow factory and concurrency WAL pragmas."""
    target_path = sqlite_path or Config.SQLITE_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    conn = sqlite3.connect(target_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 15000")
    except Exception:
        pass
    conn.create_function("GREATEST", -1, max)
    conn.create_function("greatest", -1, max)
    conn.create_function("LEAST", -1, min)
    conn.create_function("least", -1, min)
    _migrate_database_schema(conn, 'sqlite', cache_key=target_path)
    return conn

def close_db(e=None):
    """Returns pooled PostgreSQL connection or closes standalone database connection at request teardown."""
    db = g.pop('db', None)
    pg_pool = g.pop('_pg_pool', None)
    backend = g.pop('db_backend', None)
    if db is not None:
        if pg_pool is not None and backend == 'postgres':
            try:
                is_broken = bool(getattr(db, 'closed', 0))
                if not is_broken:
                    try:
                        db.rollback()
                    except Exception:
                        is_broken = True
                pg_pool.putconn(db, close=is_broken)
                return
            except Exception:
                pass
        try:
            db.close()
        except Exception:
            pass

def _normalize_query(query, backend):
    """Translates SQL syntax between PostgreSQL, MySQL, and SQLite seamlessly"""
    if backend == 'sqlite':
        query = re.sub(r'(?<!%)(%s)', '?', query)
        query = query.replace('NOW()', "datetime('now', 'localtime')")
        query = query.replace('CURRENT_TIMESTAMP', "datetime('now', 'localtime')")
        query = query.replace('CURDATE()', "date('now', 'localtime')")
        query = re.sub(r'\bGREATEST\((.*?)\)', r'MAX(\1)', query, flags=re.IGNORECASE)
        query = re.sub(r'\bLEAST\((.*?)\)', r'MIN(\1)', query, flags=re.IGNORECASE)

        def _repl_concat(m):
            args_str = m.group(1)
            parts = [p.strip() for p in re.split(r",(?=(?:[^']*'[^']*')*[^']*$)", args_str)]
            return "(" + " || ".join(parts) + ")"
        query = re.sub(r'\bCONCAT\((.*?)\)', _repl_concat, query, flags=re.IGNORECASE)
        query = re.sub(r'\bGROUP_CONCAT\((.*?)\s+SEPARATOR\s+([\'"].*?[\'"])\)', r'GROUP_CONCAT(\1, \2)', query, flags=re.IGNORECASE)

    elif backend == 'postgres':
        query = query.replace('?', '%s')
        query = query.replace("DATE('now', 'localtime')", "CURRENT_DATE")
        query = query.replace("date('now', 'localtime')", "CURRENT_DATE")
        query = query.replace("datetime('now', 'localtime')", "CURRENT_TIMESTAMP")
        query = re.sub(r'\bCURDATE\(\)', 'CURRENT_DATE', query, flags=re.IGNORECASE)
        query = re.sub(r'\bNOW\(\)', 'CURRENT_TIMESTAMP', query, flags=re.IGNORECASE)
        query = re.sub(r"strftime\(['\"]%Y-%m['\"],\s*([^)]+)\)", r"TO_CHAR(\1, 'YYYY-MM')", query, flags=re.IGNORECASE)
        query = re.sub(r"strftime\(['\"]%Y-%m-%d['\"],\s*([^)]+)\)", r"TO_CHAR(\1, 'YYYY-MM-DD')", query, flags=re.IGNORECASE)

        def _repl_group_concat(m):
            expr = m.group(1).strip()
            sep = m.group(2).strip()
            return f"STRING_AGG(CAST({expr} AS TEXT), {sep})"
        query = re.sub(r'\bGROUP_CONCAT\((.*?)\s+SEPARATOR\s+([\'"].*?[\'"])\)', _repl_group_concat, query, flags=re.IGNORECASE)
        query = re.sub(r'\bGROUP_CONCAT\((.*?)\s*,\s*([\'"].*?[\'"])\)', _repl_group_concat, query, flags=re.IGNORECASE)
        query = re.sub(r'\bGROUP_CONCAT\((.*?)\)', r"STRING_AGG(CAST(\1 AS TEXT), ', ')", query, flags=re.IGNORECASE)

    elif backend == 'mysql':
        query = query.replace('?', '%s')
        query = query.replace("DATE('now', 'localtime')", "CURDATE()")
        query = query.replace("date('now', 'localtime')", "CURDATE()")
        query = query.replace("datetime('now', 'localtime')", "NOW()")
        query = re.sub(r"strftime\(['\"]%Y-%m['\"],\s*([^)]+)\)", r"DATE_FORMAT(\1, '%%Y-%%m')", query, flags=re.IGNORECASE)
        query = re.sub(r"strftime\(['\"]%Y-%m-%d['\"],\s*([^)]+)\)", r"DATE_FORMAT(\1, '%%Y-%%m-%%d')", query, flags=re.IGNORECASE)

    return query

def query_db(query, args=(), one=False):
    """Executes a SELECT query safely with rollback recovery on standalone failed queries."""
    conn = get_db()
    backend = getattr(g, 'db_backend', 'sqlite')
    norm_query = _normalize_query(query, backend)
    in_tx = getattr(g, '_in_transaction', False) if has_app_context() else False
    cur = None

    try:
        if backend == 'sqlite':
            cur = conn.cursor()
            cur.execute(norm_query, args)
            rv = cur.fetchall()
            res = [dict(row) for row in rv]
            return (res[0] if res else None) if one else res
        elif backend == 'postgres':
            cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cur.execute(norm_query, args)
            rv = cur.fetchall()
            res = [dict(row) for row in rv]
            return (res[0] if res else None) if one else res
        else:
            if HAS_PYMYSQL:
                cur = conn.cursor(pymysql.cursors.DictCursor)
            elif HAS_MYSQL_CONNECTOR:
                cur = conn.cursor(dictionary=True)
            else:
                cur = conn.cursor()
            cur.execute(norm_query, args)
            rv = cur.fetchall()
            return (rv[0] if rv else None) if one else rv
    except Exception as exc:
        if not in_tx and backend in ('postgres', 'mysql'):
            try:
                conn.rollback()
            except Exception:
                pass
        logger.error("db_query_error", extra={"event": "db_query_error", "extra_data": {"backend": backend, "error_type": type(exc).__name__}})
        raise
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass

def execute_db(query, args=(), commit=True):
    """Executes an INSERT / UPDATE / DELETE statement inside or outside active transaction."""
    conn = get_db()
    backend = getattr(g, 'db_backend', 'sqlite')
    norm_query = _normalize_query(query, backend)
    in_tx = getattr(g, '_in_transaction', False) if has_app_context() else False
    effective_commit = commit and not in_tx
    cur = None

    try:
        if backend == 'sqlite':
            cur = conn.cursor()
            cur.execute(norm_query, args)
            last_id = cur.lastrowid
            row_count = cur.rowcount
            if effective_commit:
                conn.commit()
            return last_id if last_id else row_count
        elif backend == 'postgres':
            is_insert = norm_query.strip().upper().startswith('INSERT')
            if is_insert and 'RETURNING' not in norm_query.upper():
                norm_query = norm_query.rstrip('; ') + ' RETURNING id;'

            cur = conn.cursor()
            cur.execute(norm_query, args)
            last_id = None
            if is_insert:
                try:
                    row = cur.fetchone()
                    if row:
                        last_id = row[0]
                except Exception:
                    pass
            row_count = cur.rowcount
            if effective_commit:
                conn.commit()
            return last_id if last_id is not None else row_count
        else:
            if HAS_PYMYSQL:
                cur = conn.cursor(pymysql.cursors.DictCursor)
            elif HAS_MYSQL_CONNECTOR:
                cur = conn.cursor(dictionary=True)
            else:
                cur = conn.cursor()
            cur.execute(norm_query, args)
            last_id = cur.lastrowid
            row_count = cur.rowcount
            if effective_commit:
                conn.commit()
            return last_id if last_id else row_count
    except Exception as exc:
        if not in_tx:
            try:
                conn.rollback()
            except Exception:
                pass
        logger.error("db_execute_error", extra={"event": "db_execute_error", "extra_data": {"backend": backend, "error_type": type(exc).__name__}})
        raise
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass


def executemany_db(query, args_list, commit=True):
    """Executes batch INSERT / UPDATE statements efficiently."""
    if not args_list:
        return 0
    conn = get_db()
    backend = getattr(g, 'db_backend', 'sqlite')
    norm_query = _normalize_query(query, backend)
    in_tx = getattr(g, '_in_transaction', False) if has_app_context() else False
    effective_commit = commit and not in_tx
    cur = None

    try:
        cur = conn.cursor()
        cur.executemany(norm_query, args_list)
        row_count = cur.rowcount
        if effective_commit:
            conn.commit()
        return row_count
    except Exception as exc:
        if not in_tx:
            try:
                conn.rollback()
            except Exception:
                pass
        logger.error("db_executemany_error", extra={"event": "db_executemany_error", "extra_data": {"backend": backend, "error_type": type(exc).__name__}})
        raise
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass


@contextmanager
def db_transaction():
    """
    Context manager for atomic database transactions across SQLite, PostgreSQL, and MySQL.
    Starts IMMEDIATE write transaction on SQLite top-level blocks and rolls back on any error.
    """
    conn = get_db()
    backend = getattr(g, 'db_backend', 'sqlite')
    prev = getattr(g, '_in_transaction', False) if has_app_context() else False
    if has_app_context():
        g._in_transaction = True
    try:
        if not prev and backend == 'sqlite' and not getattr(conn, 'in_transaction', False):
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        if not prev:
            conn.commit()
    except Exception:
        if not prev:
            try:
                conn.rollback()
            except Exception:
                pass
        raise
    finally:
        if has_app_context():
            g._in_transaction = prev


def check_db_health():
    """Performs fast liveness + schema readiness check without exposing connection credentials."""
    t0 = time.perf_counter()
    try:
        row = query_db("SELECT 1 AS ok", one=True)
        backend = getattr(g, 'db_backend', 'sqlite')
        mig = query_db("SELECT version FROM schema_migrations ORDER BY applied_at DESC LIMIT 1", one=True)
        return {
            "connected": bool(row and row.get("ok") == 1),
            "backend": backend,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "schema_version": mig.get("version") if mig else "base",
        }
    except Exception as exc:
        return {
            "connected": False,
            "backend": getattr(g, 'db_backend', 'unknown'),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": type(exc).__name__,
        }


def init_app(app):
    """Registers database teardown hooks with Flask app"""
    app.teardown_appcontext(close_db)

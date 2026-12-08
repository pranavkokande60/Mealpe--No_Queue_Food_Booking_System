from contextlib import contextmanager
import os
import sqlite3
import re
from flask import g, current_app, has_app_context
from config import Config

# Track whether auto-migration has already run per backend/path
_MIGRATED_TARGETS = set()

# Optional PostgreSQL imports
try:
    import psycopg2
    import psycopg2.extras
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


def get_db():
    """
    Returns an active database connection for the current Flask request context.
    Automatically detects PostgreSQL, MySQL, or SQLite based on configuration.
    """
    if 'db' not in g:
        db_type, sqlite_path = _get_effective_config()
        
        # 1. Try PostgreSQL if configured or in auto mode
        if db_type in ['postgres', 'postgresql']:
            conn = _try_postgres_connection()
            if conn:
                g.db = conn
                g.db_backend = 'postgres'
                return g.db
            else:
                raise ConnectionError("PostgreSQL connection failed. Please verify PG_PASSWORD and that PostgreSQL service is running.")
                
        if db_type == 'auto':
            # Check postgres first
            conn = _try_postgres_connection()
            if conn:
                g.db = conn
                g.db_backend = 'postgres'
                return g.db
            # Check mysql next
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
    """Attempts to establish connection to PostgreSQL / pgAdmin database"""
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
            _migrate_database_schema(conn, 'postgres')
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
            _migrate_database_schema(conn, 'mysql')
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
            _migrate_database_schema(conn, 'mysql')
            return conn
        except Exception:
            pass
            
    return None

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
    """Ensures extended schema tables & columns exist idempotently across backends."""
    key = (backend, cache_key or backend)
    if key in _MIGRATED_TARGETS:
        return
    try:
        if backend == 'sqlite':
            conn.executescript("""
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
                "CREATE INDEX IF NOT EXISTS idx_crowd_obs_at ON crowd_observations(observed_at)",
                "CREATE INDEX IF NOT EXISTS idx_rec_int_user_food ON recommendation_interactions(student_id, food_id)",
                "CREATE INDEX IF NOT EXISTS idx_ai_dec_status ON ai_decisions(status)",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_inv_tx_ref ON inventory_transactions(inventory_id, reference_key) WHERE reference_key IS NOT NULL",
            ]:
                try:
                    conn.execute(idx_sql)
                except Exception:
                    pass
            conn.commit()
            _seed_smart_reference_data(conn, backend)
        elif backend == 'postgres':
            cur = conn.cursor()
            cur.execute("""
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
                CREATE INDEX IF NOT EXISTS idx_crowd_obs_at_pg ON crowd_observations(observed_at);
                CREATE INDEX IF NOT EXISTS idx_rec_int_uf_pg ON recommendation_interactions(student_id, food_id);
                CREATE INDEX IF NOT EXISTS idx_ai_dec_status_pg ON ai_decisions(status);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_inv_tx_ref_pg ON inventory_transactions(inventory_id, reference_key) WHERE reference_key IS NOT NULL;
            """)
            conn.commit()
            _seed_smart_reference_data(conn, backend)
        _MIGRATED_TARGETS.add(key)
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass

def _get_sqlite_connection(sqlite_path=None):
    """Connects to local SQLite database with DictRow factory"""
    target_path = sqlite_path or Config.SQLITE_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
    except Exception:
        pass
    conn.create_function("GREATEST", -1, max)
    conn.create_function("greatest", -1, max)
    conn.create_function("LEAST", -1, min)
    conn.create_function("least", -1, min)
    _migrate_database_schema(conn, 'sqlite', cache_key=target_path)
    return conn

def close_db(e=None):
    """Closes database connection at end of request"""
    db = g.pop('db', None)
    if db is not None:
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
        # Replace SQLite ? placeholder with %s
        query = query.replace('?', '%s')
        
        # Replace SQLite/MySQL date functions with standard PostgreSQL functions
        query = query.replace("DATE('now', 'localtime')", "CURRENT_DATE")
        query = query.replace("date('now', 'localtime')", "CURRENT_DATE")
        query = query.replace("datetime('now', 'localtime')", "CURRENT_TIMESTAMP")
        query = re.sub(r'\bCURDATE\(\)', 'CURRENT_DATE', query, flags=re.IGNORECASE)
        query = re.sub(r'\bNOW\(\)', 'CURRENT_TIMESTAMP', query, flags=re.IGNORECASE)
        
        # Translate strftime('%Y-%m', expr) -> TO_CHAR(expr, 'YYYY-MM')
        query = re.sub(r"strftime\(['\"]%Y-%m['\"],\s*([^)]+)\)", r"TO_CHAR(\1, 'YYYY-MM')", query, flags=re.IGNORECASE)
        query = re.sub(r"strftime\(['\"]%Y-%m-%d['\"],\s*([^)]+)\)", r"TO_CHAR(\1, 'YYYY-MM-DD')", query, flags=re.IGNORECASE)
        
        # Translate GROUP_CONCAT(expr SEPARATOR sep) -> STRING_AGG(CAST(expr AS TEXT), sep)
        def _repl_group_concat(m):
            expr = m.group(1).strip()
            sep = m.group(2).strip()
            return f"STRING_AGG(CAST({expr} AS TEXT), {sep})"
        query = re.sub(r'\bGROUP_CONCAT\((.*?)\s+SEPARATOR\s+([\'"].*?[\'"])\)', _repl_group_concat, query, flags=re.IGNORECASE)
        query = re.sub(r'\bGROUP_CONCAT\((.*?)\s*,\s*([\'"].*?[\'"])\)', _repl_group_concat, query, flags=re.IGNORECASE)
        query = re.sub(r'\bGROUP_CONCAT\((.*?)\)', r"STRING_AGG(CAST(\1 AS TEXT), ', ')", query, flags=re.IGNORECASE)

    elif backend == 'mysql':
        query = query.replace('?', '%s')
        
    return query

def query_db(query, args=(), one=False):
    """
    Executes a SELECT query and returns results as dictionary objects.
    """
    conn = get_db()
    backend = getattr(g, 'db_backend', 'sqlite')
    norm_query = _normalize_query(query, backend)
    
    if backend == 'sqlite':
        cur = conn.cursor()
        cur.execute(norm_query, args)
        rv = cur.fetchall()
        cur.close()
        res = [dict(row) for row in rv]
        return (res[0] if res else None) if one else res
    elif backend == 'postgres':
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(norm_query, args)
        rv = cur.fetchall()
        cur.close()
        res = [dict(row) for row in rv]
        return (res[0] if res else None) if one else res
    else:
        # MySQL
        if HAS_PYMYSQL:
            cur = conn.cursor(pymysql.cursors.DictCursor)
        elif HAS_MYSQL_CONNECTOR:
            cur = conn.cursor(dictionary=True)
        else:
            cur = conn.cursor()
        cur.execute(norm_query, args)
        rv = cur.fetchall()
        cur.close()
        return (rv[0] if rv else None) if one else rv

def execute_db(query, args=(), commit=True):
    """
    Executes an INSERT / UPDATE / DELETE statement.
    Returns the last inserted row ID (if applicable) or affected rows count.
    """
    conn = get_db()
    backend = getattr(g, 'db_backend', 'sqlite')
    norm_query = _normalize_query(query, backend)
    in_tx = getattr(g, '_in_transaction', False) if has_app_context() else False
    effective_commit = commit and not in_tx

    if backend == 'sqlite':
        cur = conn.cursor()
        cur.execute(norm_query, args)
        last_id = cur.lastrowid
        row_count = cur.rowcount
        if effective_commit:
            conn.commit()
        cur.close()
        return last_id if last_id else row_count
    elif backend == 'postgres':
        # If insert and no returning id, add RETURNING id to get lastrowid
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
        cur.close()
        return last_id if last_id is not None else row_count
    else:
        # MySQL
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
        cur.close()
        return last_id if last_id else row_count


def executemany_db(query, args_list, commit=True):
    """Executes batch INSERT / UPDATE statements efficiently."""
    if not args_list:
        return 0
    conn = get_db()
    backend = getattr(g, 'db_backend', 'sqlite')
    norm_query = _normalize_query(query, backend)
    in_tx = getattr(g, '_in_transaction', False) if has_app_context() else False
    effective_commit = commit and not in_tx

    cur = conn.cursor()
    cur.executemany(norm_query, args_list)
    row_count = cur.rowcount
    if effective_commit:
        conn.commit()
    cur.close()
    return row_count


@contextmanager
def db_transaction():
    """
    Context manager for atomic database transactions across SQLite, PostgreSQL, and MySQL.
    Commits on clean exit, rolls back completely on any raised exception.
    """
    conn = get_db()
    prev = getattr(g, '_in_transaction', False) if has_app_context() else False
    if has_app_context():
        g._in_transaction = True
    try:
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


def init_app(app):
    """Registers database teardown hooks with Flask app"""
    app.teardown_appcontext(close_db)

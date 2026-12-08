# MealPe (Smart Canteen) — Security, Reliability & Production-Readiness Report

**Target Workspace:** `C:\Users\prana\.gemini\antigravity\scratch\smart_canteen`  
**Verification Standard:** Empirically measured against isolated SQLite test suites (`39/39` passing) and live PostgreSQL diagnostics, with zero secrets, passwords, tokens, or private configuration values disclosed.

---

## 1. Executive Summary

The MealPe Smart Canteen Flask platform was hardened across security, database concurrency/migrations, reliability/failover, lazy ML performance, and deployment readiness while preserving all working workflows (`test_app.py` 15/15 and `tests/test_advanced_ai.py` 13/13) and existing historical database records.

| Domain | Key Upgrade Delivered | Verified Evidence |
| :--- | :--- | :--- |
| **Credentials & Secrets** | Stripped exposed demo credentials from code/docs/SQL seeds; rotated `.env` `SECRET_KEY` (48-byte CSPRNG URL-safe token), 25/28 exposed SQLite accounts, and 20/22 exposed PostgreSQL accounts | `scripts/manage_credentials.py audit`: SQLite `28 total / 0 exposed`; PostgreSQL `22 total / 0 exposed` |
| **Authentication & Sessions** | SHA-256 pre-hashed `bcrypt` (`$mealpe-sha256-bcrypt$`) avoiding `bcrypt 5.0` >72-byte `ValueError`, seamless legacy hash rehash on login, password strength/blocklist check, fail-closed `get_verified_session_user()`, timing-safe CSRF on `POST`/`PUT`/`PATCH`/`DELETE`, sliding-window rate limits + account lockout, open-redirect guard | Verified in `tests/test_security_reliability.py` (`test_01`–`test_04`, `test_06`) |
| **Input, Export & XSS Safety** | ReportLab XML escaping (`escape_pdf_text`), DDE/CSV formula neutralization (`sanitize_csv_cell`), `secure_filename` + magic-byte upload confinement (`validate_upload_file`), client-side HTML escaping (`escapeHtml` / `safeImageUrl`) and double-submit guard, URL-scheme sanitization (`sanitize_image_url`) | Verified in `tests/test_security_reliability.py` (`test_05`) & DOM fixes in `main.js`, `chatbot.js`, `checkout.html` |
| **Database Integrity & Backups** | PostgreSQL `ThreadedConnectionPool`, SQLite `BEGIN IMMEDIATE` in `db_transaction()`, `FOR UPDATE` + conditional stock deduction, order `idempotency_key` deduplication, CSPRNG PINs/codes, savepoint-guarded partial unique indexes preserving legacy rows, atomic backup/SHA-256 verification/restore CLI | `test_07`–`test_09` passing; `scripts/backup_db.py` verified (`315,392` bytes, `checksum_verified=True`) |
| **Reliability & Real-Time** | Structured JSON rotating logs (`SensitiveDataFilter` redaction), `/health` + `/healthz` (`200`/`503`) + `/api/admin/system-health`, corrupted `.pkl` automatic archive fallback, lazy thread-safe AI loading | `test_10`–`test_11` passing; `/health` 200 on live PostgreSQL |
| **Performance** | Lazy `import shap` + lazy model unpickling, vectorized demand/crowd batch predictions, cached TF-IDF matrix & O(orders) datetime pre-parsing in `evaluate_offline`, SQL `GROUP BY` aggregations in `InventoryService` | `import app` reduced from `12,690 ms` to `2,083.6 ms` (`6.1x` faster); `/admin/ai-control-center` from `9,108.7 ms` to `300.6 ms` cold / `129.3 ms` warm (`30.3x` / `59.2x`) |

---

## 2. Security Remediation Details

### 2.1 Credential Hygiene & Secret Management
- Removed hardcoded demo passwords and example database passwords from [README.md](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/README.md), [init_db.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/init_db.py), [ai/synthetic_data.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/ai/synthetic_data.py), [setup_postgres.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/setup_postgres.py), [Pgadmin.sql](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/Pgadmin.sql), and [database/smart_canteen_pgadmin_all_in_one.sql](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/database/smart_canteen_pgadmin_all_in_one.sql). Seed SQL files now insert locked `!LOCKED_SET_VIA_MANAGE_CREDENTIALS!` placeholders that fail closed on login until explicitly provisioned via [scripts/manage_credentials.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/scripts/manage_credentials.py).
- Hardened [config.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/config.py):
  - Enforces fail-fast `RuntimeError` in `APP_ENV=production` when `SECRET_KEY` is in `KNOWN_INSECURE_SECRETS`, shorter than `32` characters, or has fewer than `8` distinct characters (`test_06` verified).
  - Removed hardcoded `'postgres'` fallback for `PG_PASSWORD`, added `DATABASE_URL` URI parsing, and forces `DEBUG=False` when `APP_ENV=production`.
  - Rotated local `.env` `SECRET_KEY` and rotated all exposed hashes in `database/smart_canteen.db` (`25/28` rotated -> `0` exposed) and live PostgreSQL `smart_canteen` (`20/22` rotated -> `0` exposed).

### 2.2 Authentication, Sessions, RBAC, CSRF & Rate Limiting
- **Password Hashing ([utils/security.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/utils/security.py)):** Uses SHA-256 hex pre-hashing (`$mealpe-sha256-bcrypt$`) prior to `bcrypt.hashpw` so >72-byte passphrases no longer raise `ValueError` under `bcrypt==5.0.0`. `verify_password()` verifies legacy `$2b$` hashes seamlessly and triggers automatic upgrade in [routes/auth_routes.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/routes/auth_routes.py).
- **Session & RBAC Fail-Closed ([routes/auth_routes.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/routes/auth_routes.py), [routes/api_routes.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/routes/api_routes.py)):** `get_verified_session_user()` re-verifies session user existence and synchronizes role from PostgreSQL/SQLite per protected request; deleted/missing users fail closed immediately (`test_03`). Session cookies enforce `HttpOnly=True`, `SameSite='Lax'`, `480`-minute lifetime, and `Secure` over HTTPS/production. `/auth/logout` and staff kitchen status updates are restricted to `POST` with CSRF checks.
- **CSRF, Lockout & Rate Limiting ([app.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/app.py), [utils/security.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/utils/security.py)):** Validates session-bound CSRF tokens via constant-time `secrets.compare_digest` across `POST`, `PUT`, `PATCH`, and `DELETE`, rotates CSRF token on login/register/password change, applies temporary lockouts on repeated auth failures (`429`), and enforces bounded sliding-window rate limits with `Retry-After` headers (`test_02`, `test_04`).

### 2.3 Injection, XSS, Uploads & Report Hardening
- **DOM XSS & Redirect Hardening:** Escaped dynamic names/HTML in [static/js/main.js](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/static/js/main.js), [static/js/chatbot.js](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/static/js/chatbot.js), and [templates/student/checkout.html](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/templates/student/checkout.html) (`escapeHtml` / `safeImageUrl` / safe relative `action_link` validation), and validated post-login `next` targets with `is_safe_redirect_url()`.
- **SQL, PDF, CSV & Upload Safety:** Eliminated dynamic unvalidated table interpolation in [view_db.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/view_db.py) via `sqlite_master` allowlist; escaped dynamic strings inside [services/pdf_service.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/services/pdf_service.py) using `escape_pdf_text()`; neutralized spreadsheet formulas in admin CSV exports via `sanitize_csv_cell()`; added `validate_upload_file()` enforcing `secure_filename`, extension/magic-byte verification, and `os.path.realpath` confinement (`test_05`). Added `Cache-Control: no-store, no-cache, must-revalidate, private` on auth, admin, staff, checkout, and PDF receipt responses.

---

## 3. Database Concurrency, Integrity & Backup Posture

- **Pooling & Transaction Atomicity ([database/db.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/database/db.py)):**
  - PostgreSQL connections now use thread-safe `ThreadedConnectionPool` with health verification and clean `putconn()` release inside `close_db()`, while standalone CLI scripts reuse `_try_postgres_connection()`.
  - SQLite `db_transaction()` issues `BEGIN IMMEDIATE` to prevent mid-transaction write upgrade deadlocks under multithreaded load.
- **Race Condition & Duplicate Protection ([services/order_service.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/services/order_service.py), [services/seat_service.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/services/seat_service.py), [services/rescue_service.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/services/rescue_service.py)):**
  - Orders aggregate duplicate cart quantities per `food_id`, enforce `idempotency_key` deduplication, use `FOR UPDATE` (Postgres/MySQL) + conditional `WHERE is_available=1 AND stock_quantity >= %s` updates, validate active coupon dates (`expiry_date >= CURDATE()`), and use CSPRNG PINs/identifiers.
  - Seat reservations normalize both 12h slots (`"01:00 - 01:30"`) and 24h aliases (`"13:00 - 13:30"`) canonically onto `AVAILABLE_TIME_SLOTS` inside `db_transaction()`, enforcing unique slot constraints and catching `IntegrityError`.
  - Migration added savepoint-guarded partial unique indexes (`idx_orders_idempotency`, `idx_orders_rescue_unique`, `idx_seat_unique_slot`, `idx_seat_unique_student_slot`) and new query performance indexes while preserving legacy data when a historical rescue row pair (`student_id=22, rescue_offer_id=17`) conflicted in PostgreSQL (logged cleanly as `postgres_unique_idx_skipped` without aborting startup).
- **Backup & Restore ([database/backup.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/database/backup.py), [scripts/backup_db.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/scripts/backup_db.py)):** Implements checksum-verified (`SHA-256` sidecar) backup/verify/restore. In local environment testing, `pg_dump` was not present on Windows `PATH`, so `scripts/backup_db.py backup --tag readiness` executed atomic `sqlite3_online_backup` (`315,392` bytes, `sha256=2ff4c3fa0d8d4310...`) and passed `scripts/backup_db.py verify` (`checksum_verified=True`). Production PostgreSQL deployments should include `postgresql-client` (`pg_dump`) on `PATH`.

---

## 4. Reliability, Observability & Real-Time Architecture

- **Structured Redacting Logs ([utils/logger.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/utils/logger.py)):** Writes single-line JSON logs to rotating log files (`logs/mealpe.log`) with `SensitiveDataFilter` redacting `password`, `secret`, `token`, `csrf`, `collection_pin`, `cookie`, and `Bearer` headers (`test_06`).
- **Health & Error Posture ([app.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/app.py), [routes/api_routes.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/routes/api_routes.py)):**
  - `GET /health` & `GET /healthz`: Return `200` with DB latency (`72.83 ms` on live PostgreSQL) or `503` when DB connectivity fails.
  - `GET /api/admin/system-health`: Admin-only JSON diagnostic verifying DB, active `.pkl` artifact integrity via `model_registry.verify_artifact_integrity()`, security flags, `cache_entries`, and active transport (`rest_json_polling`).
  - JSON API error handlers (`400`/`403`/`404`/`429`/`500`) prevent Flask HTML tracebacks from leaking on malformed API payloads (`test_10`).
- **Model Corruption Fallback ([ai/model_registry.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/ai/model_registry.py)):** Protected registry state with `RLock`; when an active `.pkl` is truncated or corrupted, `ModelRegistry.load_artifact()` automatically restores and loads the latest valid immutable snapshot from `ai/saved_models/archive/` (`test_10`).
- **Real-Time & Socket.IO Verification:** Codebase audit (`Select-String` across `.py`/`.js`/`.html`) and `pip check` confirm **Socket.IO / WebSockets are not installed or implemented** in the application runtime (`GET /socket.io/?EIO=4&transport=polling` returns `404` as expected). Live client updates run via **REST JSON polling** (`/api/rescue/active-offers`, `/api/kitchen/live-orders`, `/api/order/status/<id>`, `/api/notifications/unread-count`), which passed concurrent multi-threaded stress verification (`test_11`, `0%` errors) with `source_student_id` stripped from public rescue feeds.

---

## 5. Measured Performance Benchmarks (Before vs After Optimization)

All timings were measured directly against the live PostgreSQL database on localhost (`import app` measured in fresh Python subprocesses; routes measured via Flask `test_client`).

| Metric / Endpoint | Pre-Upgrade Baseline | Post-Upgrade (Cold / First Hit) | Post-Upgrade (Warm / Cached) | Speedup vs Baseline | Root Optimization Applied |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`import app`** | `12,690 ms` (`12.69s`) | `2,083.6 ms` (`2.08s`) | — | **`6.1x`** | Lazy `import shap`; deferred model `.pkl` loading + `TreeExplainer` init via thread-safe `_ensure_loaded()` |
| **`GET /` (anon `200`)** | `1,034.6 ms` | `176.9 ms` | `11.0 ms` | **`5.8x` cold / `94.1x` warm** | Lazy landing AI module evaluation (`ai.crowd_prediction` / `ai.recommendation` inside route) |
| **`GET /admin/dashboard`** | `8,055.5 ms` | `1,618.1 ms` | `24.4 ms` | **`5.0x` cold / `330.1x` warm** | Batched numpy/DataFrame model inference + SQL `GROUP BY` in `InventoryService` + `TTLCache` |
| **`GET /admin/ai-control-center`** | `9,108.7 ms` (`7,654.9 ms` 2nd hit) | `300.6 ms` | `129.3 ms` | **`30.3x` cold / `59.2x` warm** | Eliminated duplicate `decision_support` / `evaluate_offline` pass (`include_raw_snapshots=True`), pre-parsed order datetimes once in `evaluate_offline`, cached TF-IDF matrix |
| **`GET /api/admin/decision-support`** | `4,668.4 ms` | `101.1 ms` | `97.2 ms` | **`46.2x`** | Batched demand/crowd inference, cached feedback analytics, O(orders) datetime pre-parsing |

---

## 6. Verification & Deployment Checklist

### 6.1 Post-Edit Test & Verification Summary
1. **`python -m compileall -q ...`:** `EXIT=0` (all Python modules compile cleanly).
2. **`pip check`:** `EXIT=0` (`No broken requirements found.`).
3. **`python scripts/manage_credentials.py audit --target all`:**
   - SQLite (`database/smart_canteen.db`): `28` total users, `0` exposed (`rotated=25` earlier).
   - PostgreSQL (`smart_canteen`): `22` total users, `0` exposed (`rotated=20` earlier).
4. **`python -m unittest test_app.py -v`:** **15 / 15 OK** (`1.664s`, `EXIT_TEST_APP=0`).
5. **`python -m unittest tests\test_advanced_ai.py -v`:** **13 / 13 OK** (`34.147s`, `EXIT_ADV_AI=0`).
6. **`python -m unittest tests\test_security_reliability.py -v`:** **11 / 11 OK** (`11.867s`, `EXIT_SEC_REL=0`).

### 6.2 Production Deployment & Recovery Runbook
1. Copy `.env.example` to `.env` (never commit `.env`), set `APP_ENV=production`, a strong `>=32`-character random `SECRET_KEY`, database connection credentials (`DB_TYPE` / `PG_*` or `MYSQL_*` or `DATABASE_URL`), and `TRUST_PROXY_COUNT=1` when behind a reverse proxy (HTTPS termination).
2. Provision or rotate application user passwords before opening traffic (`python scripts/manage_credentials.py set-password --email ...` and `python scripts/manage_credentials.py audit`).
3. Run WSGI server via [Procfile](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/Procfile) and [gunicorn.conf.py](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/gunicorn.conf.py): `gunicorn -c gunicorn.conf.py app:app`.
4. Point platform liveness/readiness probes to `GET /health` (or `GET /healthz`).
5. Schedule periodic backups with `python scripts/backup_db.py backup` (ensure `pg_dump` is installed on `PATH` for PostgreSQL hosts) and verify snapshots using `python scripts/backup_db.py verify <backup_path>`.

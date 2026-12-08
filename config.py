import datetime
import os
from urllib.parse import urlparse
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

KNOWN_INSECURE_SECRETS = {
    "",
    "smart-canteen-super-secret-key-2026-xyz987",
    "change-me",
    "replace-with-strong-random-secret",
    "dev-secret-key",
}


def _parse_database_url(db_url: str):
    """Parses PostgreSQL / MySQL / SQLite DATABASE_URL overrides when provided."""
    if not db_url:
        return {}
    parsed = urlparse(db_url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme.startswith("postgres"):
        return {
            "db_type": "postgres",
            "host": parsed.hostname or "localhost",
            "port": parsed.port or 5432,
            "user": parsed.username or "",
            "password": parsed.password or "",
            "database": parsed.path.lstrip("/") or "smart_canteen",
        }
    if scheme.startswith("mysql"):
        return {
            "db_type": "mysql",
            "host": parsed.hostname or "localhost",
            "port": parsed.port or 3306,
            "user": parsed.username or "",
            "password": parsed.password or "",
            "database": parsed.path.lstrip("/") or "smart_canteen",
        }
    if scheme == "sqlite":
        return {"db_type": "sqlite", "sqlite_path": parsed.path}
    return {}


_DB_URL_PARSED = _parse_database_url(os.environ.get("DATABASE_URL", ""))
_APP_ENV = (os.environ.get("APP_ENV") or os.environ.get("FLASK_ENV") or "development").strip().lower()
_RAW_SECRET = os.environ.get("SECRET_KEY", "").strip()
_USING_EPHEMERAL_SECRET = False
_IS_WEAK_SECRET = (
    _RAW_SECRET.lower() in KNOWN_INSECURE_SECRETS
    or len(_RAW_SECRET) < 32
    or len(set(_RAW_SECRET)) < 8
)

if _IS_WEAK_SECRET:
    if _APP_ENV == "production":
        raise RuntimeError(
            "FATAL: SECRET_KEY environment variable must be at least 32 characters and non-default in production."
        )
    _EFFECTIVE_SECRET = os.urandom(32).hex()
    _USING_EPHEMERAL_SECRET = True
else:
    _EFFECTIVE_SECRET = _RAW_SECRET


class Config:
    """Smart Canteen System Configuration (Environment-Driven & Hardened)"""

    APP_ENV = _APP_ENV
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1" and _APP_ENV != "production"
    SECRET_KEY = _EFFECTIVE_SECRET
    USING_EPHEMERAL_SECRET = _USING_EPHEMERAL_SECRET

    # Session & Cookie Security
    SESSION_COOKIE_NAME = os.environ.get("SESSION_COOKIE_NAME", "mealpe_session")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = os.environ.get("SESSION_COOKIE_SAMESITE", "Lax")
    SESSION_COOKIE_SECURE = os.environ.get(
        "SESSION_COOKIE_SECURE",
        "1" if _APP_ENV == "production" else "0",
    ) == "1"
    PERMANENT_SESSION_LIFETIME = datetime.timedelta(
        minutes=int(os.environ.get("SESSION_LIFETIME_MINUTES", 480))
    )
    SESSION_REFRESH_EACH_REQUEST = True

    # CSRF, Auth Lockout, Password Hashing & Rate Limiting
    CSRF_ENABLED = os.environ.get("CSRF_ENABLED", "1") == "1"
    RATELIMIT_ENABLED = os.environ.get("RATELIMIT_ENABLED", "1") == "1"
    RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", 60))
    RATE_LIMIT_AUTH_MAX = int(os.environ.get("RATE_LIMIT_AUTH_MAX", 20))
    RATE_LIMIT_API_MAX = int(os.environ.get("RATE_LIMIT_API_MAX", 120))
    AUTH_LOCKOUT_MAX_ATTEMPTS = int(os.environ.get("AUTH_LOCKOUT_MAX_ATTEMPTS", 5))
    AUTH_LOCKOUT_SECONDS = int(os.environ.get("AUTH_LOCKOUT_SECONDS", 300))
    BCRYPT_LOG_ROUNDS = int(os.environ.get("BCRYPT_LOG_ROUNDS", 12))
    PASSWORD_MIN_LENGTH = int(os.environ.get("PASSWORD_MIN_LENGTH", 8))

    # Proxy & Payload Limits
    TRUST_PROXY_COUNT = int(os.environ.get("TRUST_PROXY_COUNT", 0))
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH_BYTES", 2 * 1024 * 1024))
    ALLOWED_UPLOAD_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "pdf"}

    # Caching & Performance
    INFERENCE_CACHE_TTL_SECONDS = int(os.environ.get("INFERENCE_CACHE_TTL_SECONDS", 90))

    # Database Configuration: 'postgres', 'mysql', 'sqlite', or 'auto'
    DB_TYPE = os.environ.get("DB_TYPE") or _DB_URL_PARSED.get("db_type") or "auto"

    # PostgreSQL / pgAdmin Settings (no hardcoded weak password defaults)
    PG_HOST = os.environ.get("PG_HOST") or (_DB_URL_PARSED.get("host") if _DB_URL_PARSED.get("db_type") == "postgres" else "localhost")
    PG_PORT = int(os.environ.get("PG_PORT") or (_DB_URL_PARSED.get("port") if _DB_URL_PARSED.get("db_type") == "postgres" else 5432))
    PG_USER = os.environ.get("PG_USER") or (_DB_URL_PARSED.get("user") if _DB_URL_PARSED.get("db_type") == "postgres" else "postgres")
    PG_PASSWORD = os.environ.get("PG_PASSWORD") or (_DB_URL_PARSED.get("password") if _DB_URL_PARSED.get("db_type") == "postgres" else "")
    PG_DATABASE = os.environ.get("PG_DATABASE") or (_DB_URL_PARSED.get("database") if _DB_URL_PARSED.get("db_type") == "postgres" else "smart_canteen")
    PG_POOL_MIN = int(os.environ.get("PG_POOL_MIN", 1))
    PG_POOL_MAX = int(os.environ.get("PG_POOL_MAX", 12))

    # MySQL Settings
    MYSQL_HOST = os.environ.get("MYSQL_HOST") or (_DB_URL_PARSED.get("host") if _DB_URL_PARSED.get("db_type") == "mysql" else "localhost")
    MYSQL_PORT = int(os.environ.get("MYSQL_PORT") or (_DB_URL_PARSED.get("port") if _DB_URL_PARSED.get("db_type") == "mysql" else 3306))
    MYSQL_USER = os.environ.get("MYSQL_USER") or (_DB_URL_PARSED.get("user") if _DB_URL_PARSED.get("db_type") == "mysql" else "root")
    MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD") or (_DB_URL_PARSED.get("password") if _DB_URL_PARSED.get("db_type") == "mysql" else "")
    MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE") or (_DB_URL_PARSED.get("database") if _DB_URL_PARSED.get("db_type") == "mysql" else "smart_canteen")

    # SQLite Path (supports isolated test database override)
    SQLITE_PATH = (
        os.environ.get("MEALPE_SQLITE_PATH")
        or _DB_URL_PARSED.get("sqlite_path")
        or os.path.join(BASE_DIR, "database", "smart_canteen.db")
    )

    # Paths & Logging
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
    REPORTS_FOLDER = os.path.join(BASE_DIR, "reports")
    AI_MODELS_DIR = os.path.join(BASE_DIR, "ai", "saved_models")
    LOG_DIR = os.environ.get("LOG_DIR") or os.path.join(BASE_DIR, "logs")
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
    BACKUP_DIR = os.environ.get("BACKUP_DIR") or os.path.join(BASE_DIR, "backups")

    # Business Rules
    TAX_RATE = 0.05
    PLATFORM_FEE = 0.0
    BASE_PREP_BUFFER = 3
    KITCHEN_STATIONS = 3
    CANCEL_REFUND_RATE = 0.80
    CANCEL_FEE_RATE = 0.20
    RESCUE_DISCOUNT_PERCENT = 10

    # Pagination
    ITEMS_PER_PAGE = 12

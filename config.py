import os
from dotenv import load_dotenv

# Load environment variables from .env file if available
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

class Config:
    """Smart Canteen System Configuration"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or os.urandom(32).hex()

    # Security & Rate Limiting
    CSRF_ENABLED = os.environ.get('CSRF_ENABLED', '1') == '1'
    RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get('RATE_LIMIT_WINDOW_SECONDS', 60))
    RATE_LIMIT_AUTH_MAX = int(os.environ.get('RATE_LIMIT_AUTH_MAX', 20))
    RATE_LIMIT_API_MAX = int(os.environ.get('RATE_LIMIT_API_MAX', 120))
    INFERENCE_CACHE_TTL_SECONDS = int(os.environ.get('INFERENCE_CACHE_TTL_SECONDS', 90))
    
    # Database Configuration: 'postgres', 'mysql', 'sqlite', or 'auto'
    DB_TYPE = os.environ.get('DB_TYPE', 'auto')
    
    # PostgreSQL / pgAdmin Settings
    PG_HOST = os.environ.get('PG_HOST', 'localhost')
    PG_PORT = int(os.environ.get('PG_PORT', 5432))
    PG_USER = os.environ.get('PG_USER', 'postgres')
    PG_PASSWORD = os.environ.get('PG_PASSWORD', 'postgres')
    PG_DATABASE = os.environ.get('PG_DATABASE', 'smart_canteen')
    
    # MySQL Settings
    MYSQL_HOST = os.environ.get('MYSQL_HOST', 'localhost')
    MYSQL_PORT = int(os.environ.get('MYSQL_PORT', 3306))
    MYSQL_USER = os.environ.get('MYSQL_USER', 'root')
    MYSQL_PASSWORD = os.environ.get('MYSQL_PASSWORD', '')
    MYSQL_DATABASE = os.environ.get('MYSQL_DATABASE', 'smart_canteen')
    
    # SQLite Path (supports isolated test database override)
    SQLITE_PATH = os.environ.get('MEALPE_SQLITE_PATH') or os.path.join(BASE_DIR, 'database', 'smart_canteen.db')

    # Paths
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    REPORTS_FOLDER = os.path.join(BASE_DIR, 'reports')
    AI_MODELS_DIR = os.path.join(BASE_DIR, 'ai', 'saved_models')

    # Business Rules
    TAX_RATE = 0.05       # 5% GST
    PLATFORM_FEE = 0.0    # No platform fee for students
    BASE_PREP_BUFFER = 3  # 3 minutes base safety buffer for orders
    KITCHEN_STATIONS = 3  # Parallel active kitchen preparation stations
    CANCEL_REFUND_RATE = 0.80
    CANCEL_FEE_RATE = 0.20
    RESCUE_DISCOUNT_PERCENT = 10

    # Pagination
    ITEMS_PER_PAGE = 12

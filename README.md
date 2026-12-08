# 🍽️ SMART CANTEEN – AI-Powered College Canteen Management System

An enterprise-grade, modern, AI-powered Smart Canteen Management Platform designed for educational and university campuses. Engineered with a **Zomato-inspired responsive UI/UX**, robust Python **Flask backend**, **PostgreSQL (pgAdmin) / MySQL / SQLite database layer**, and **explainable Machine Learning models** for daily demand forecasting, 30-minute crowd density classification, **Smart Food Rescue & Zero-Waste Resale System**, personalized contextual recommendations, feedback sentiment NLP, and an interactive conversational assistant.

---

## 🌟 Key Features

### 1. 🎓 Student Experience (Zomato-Style Responsive UI)
- **Visual Food Discovery:** High-res food cards with Veg/Non-Veg indicators, spice level badges, calories, preparation time, and dynamic quantity controls (`[-] 1 [+]`).
- **Contextual AI Recommendations:** Curated daily picks combining TF-IDF ingredient similarity, past student order history, time-of-day temporal boosting (Breakfast, Lunch, Evening Snacks), and student budget constraints.
- **Smart Queue & Prep Time Estimator:** Concurrency-aware algorithm estimating kitchen backlog based on active chef stations to predict accurate pickup times (e.g. *"Pickup at 12:55 PM"*).
- **Cart & Dynamic Discount Coupons:** Real-time 5% GST calculation and instant discount deductions for coupons (`WELCOME50`, `STUDENT10`, `HUNGRY20`, `CHAI5`).
- **Simulated Multi-Channel Payment System:** Instant UPI QR scanner, student dining wallet balance, debit/credit cards, and Cash on Pickup.
- **Live Visual Order Tracking:** Real-time step progress bar (`Placed` ➔ `Accepted` ➔ `Preparing` ➔ `Ready` ➔ `Completed`) with asynchronous polling and **downloadable PDF tax invoices**.
- **Flexible Order Cancellation Policy (80% Refund / 20% Cancellation Fee):**
  - Students can cancel orders across `PLACED`, `ACCEPTED`, `PREPARING`, and `READY` status (before food is collected from the counter).
  - Instant **80% refund** credited directly to the student's dining wallet balance.
  - A **20% cancellation fee** is retained by the canteen to offset preparation and raw material costs.
- **⚡ Smart Food Rescue Deals (10% Discount for Peer Students):**
  - Cancelled meals in `PREPARING` or `READY` status enter staff hygiene verification (`PENDING_SAFETY_CHECK`) and, once approved safe, publish as **Food Rescue Offers** at a **10% discount** (`Rescue Price = Original Price × 0.90`) with adaptive Bayesian freshness windows (`30–60 mins`).
  - Live notification broadcast via REST polling (`/api/rescue/active-offers`, `/api/notifications/unread-count`), audio chime, countdown timer, and 1-click **"⚡ Claim & Buy Now"** checkout.
  - Unique 4-digit Collection PIN for fast, contactless pickup at the counter.
- **Interactive 2D Seat Booking & Self-Service Cancellation:** Real-time table floor map with conflict-free slot locking (`Available`, `Booked`, `Selected`, `Your Reservation`) across 4 sections (*Window Bay, Main Hall, AC Corner, Outdoor Patio*) with 1-click booking cancellation.
- **Personalized Insights ("My Insights"):** Interactive Chart.js monthly spending trends, favorite dish consumption frequency, and category breakdown.
- **Aspect-Based Review Submission:** Submit ratings and detailed review comments parsed by an in-house NLP engine.
- **Floating AI Assistant:** Chatbot supporting natural queries (*"Under ₹80"*, *"Where is my order?"*, *"What should I eat today?"*, *"Current crowd"*).

---

### 2. 👑 Executive Admin Portal
- **Executive Analytics Dashboard:** Real-time revenue cards, today's order counts, 7-day revenue trend line charts, category sales distributions, and top 5 campus favorites.
- **Food Rescue & Cancellation Audits:** Track total meals saved, 20% cancellation fees collected, 80% refunds issued, and zero-waste impact metrics.
- **AI Control Center:** Tomorrow's machine learning demand predictions with confidence bands and SHAP feature explanations, actual-vs-predicted daily demand chart, predicted 30-min crowd density & surge alerts, kitchen workload monitoring, predictive BOM inventory reorders, customer sentiment synthesis, and registered model metrics.
- **Food Catalog & Menu CRUD:** Add, edit, or delete dishes, update ingredients, calories, prep-times, prices, and toggle live availability.
- **Smart Inventory & Stock Replenishment:** Demand-driven BOM consumption, predicted vs. actual historical sales usage, stockout risk & expiry alerts, waste-adjusted manual reorder recommendations, stock consistency audits, `EXPIRED`/`UNUSED`/`WASTED` trend tracking, and idempotent order deductions & cancellation restores.
- **Feedback Sentiment & Aspect NLP Analytics:** Aspect breakdown (*Taste, Price, Waiting Time, Quality, Cleanliness, Service, Quantity*) and sentiment distribution (% positive, % neutral, % negative).
- **Table Reservation Management:** Comprehensive schedule view of all active and upcoming seat reservations.
- **User & Role Management:** View all registered students, staff, and admins with wallet balance adjustments.
- **Official PDF & CSV Report Generator:** One-click downloads for itemized Sales Reports, Inventory Audits, and Spoilage logs.

---

### 3. 👨‍🍳 Kitchen Display System (KDS - Canteen Staff)
- **Live Kanban Kitchen Queue:** Auto-polling order tickets with congestion level badge (`LOW` / `MODERATE` / `CONGESTED`), station workload & bottleneck monitor (`Hot Kitchen & Mains`, `Grill, Fryer & Tawa`, `Beverage & Dessert Bar`), delayed order alerts (`DELAYED` / `AT RISK`), predicted vs. actual/elapsed prep comparison, estimated completion & pickup times, manual priority toggle, and 1-click status transitions (`Accept Order`, `Start Cooking`, `Mark Ready`, `Handover & Complete`).
- **Food Safety Confirmation Gate & Proactive Surplus (Food Rescue):** Cancelled prepared meals enter `PENDING_SAFETY_CHECK` so authorized staff can verify food hygiene/temperature before publishing deals; KDS also surfaces **AI Proactive Surplus Alerts** (`/staff/rescue/create-surplus`) to convert excess unsold stock at 10% off.
- **Food Rescue Resale Badges:** Cancelled orders that get claimed by another student dynamically update on the kitchen display with a **RESCUE ORDER** tag and the new buyer's pickup details.
- **AI Daily Prep Guide:** Pre-preparation portion forecasting for each dish to minimize student waiting queues during peak intervals.
- **Quick Stock & Availability Toggle:** 1-click counter toggle to adjust item stock and immediately prevent student over-ordering.

---

## 🧠 Local Explainable AI & MLOps Engine (`scikit-learn` + `SHAP`)

MealPe 2.0 runs **zero-external-dependency, locally trained scikit-learn & SciPy pipelines** persisted via `ai/model_registry.py` and monitored via `ai/mlops_monitor.py`:

- **Walk-Forward Demand Forecaster (`ai/demand_prediction.py`):** Evaluates `RidgeRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`, and `HistGradientBoostingRegressor` using 3-fold chronological walk-forward validation, p10/p90 quantile intervals, permutation/SHAP attribution, and meal-slot prep guidance.
- **Calibrated Crowd Density Classifier (`ai/crowd_prediction.py`):** Chronological day-grouped holdout classification (`Calibrated GradientBoostingClassifier`, `Brier score = 0.1181`) with Z-score surge alerts and independent `crowd_observations` logging.
- **Hybrid Contextual Recommender (`ai/recommendation.py`):** TF-IDF ingredient cosine similarity + `TruncatedSVD` collaborative signals + popularity debiasing + Maximal Marginal Relevance (MMR) category diversity, backed by live click/cart-add telemetry (`/api/recommendations/interact`).
- **Idiom-Resilient Aspect Sentiment NLP (`ai/feedback_analysis.py`):** Word + character `ngram` TF-IDF fused with negation/idiom/sarcasm lexicon features, fuzzy typo normalization, and persistent multi-aspect analytics (`aspects_detected_json`) across 7 operational dimensions.
- **Conversational Dining Assistant (`ai/chatbot.py`):** Low-latency rule/intent & live-DB query assistant supporting budget filtering, order tracking, crowd checks, and menu suggestions.

---

## 🛠️ Technology Stack

- **Backend:** Python 3.9+, Flask 3.0+ (Modular Blueprints: `auth`, `student`, `admin`, `staff`, `api`) with role-based API protection and atomic DB transactions (`db_transaction`)
- **Database Layer:** Universal DB abstraction supporting:
  - **PostgreSQL 14–18+** with **pgAdmin 4** (`psycopg2-binary`)
  - **MySQL 8.0+** (`pymysql` / `mysql-connector-python`)
  - **SQLite 3.37+** (Zero-configuration local auto-fallback)
- **Real-Time Communication:** REST Polling Endpoints (`/api/kitchen/live-orders`, `/api/rescue/active-offers`, `/api/notifications/unread-count`) for live food rescue popups and kitchen status sync.
- **Security:** `bcrypt` password hashing, parameterized SQL execution, session-bound CSRF protection, sliding-window rate limiting (`/auth/*`, `/api/*`), runtime-generated secret fallback, RBAC route & API guards.
- **MLOps & Reliability:** Versioned model snapshots & rollback (`ai/saved_models/archive/`), `TTLCache` inference caching, background non-blocking retraining thread, data/prediction drift monitoring, and `ai_predictions` telemetry logging.
- **Machine Learning & Data Science:** `scikit-learn` (`RandomForest`, `GradientBoosting`, `HistGradientBoosting`, `TruncatedSVD`, `LogisticRegression`, `LinearSVC`), `shap`, `pandas`, `numpy`, `scipy`.
- **Natural Language Processing:** Negation-tagged word + character n-gram TF-IDF fused with `LexiconSignalTransformer` & fuzzy spelling normalization.
- **Document Generation:** `reportlab` algorithmic PDF invoice and report engine.
- **Frontend:** HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3, FontAwesome 6, Chart.js 4.4, Animate.css.

---

## 🤖 AI & Machine Learning Architecture

| AI Component | Algorithm / Technique | Key Input Features | Output & Practical Benefit |
| :--- | :--- | :--- | :--- |
| **Demand Forecasting** | 3-fold Walk-Forward `HistGradientBoosting` / `GradientBoosting` / `RandomForest` + Quantile p10/p90 Bounds + SHAP (`ai/demand_prediction.py`) | Causal lags (`1d, 3d, 7d`), 7d/14d rolling stats, cyclical seasonality, `calendar_events`, advance bookings, price | Forecasts daily & slot-wise demand (`B`/`L`/`E`) with uncertainty bounds, anomaly alerts & SHAP prep plans |
| **Crowd Density Classifier** | Calibrated `GradientBoostingClassifier` (`CalibratedClassifierCV`) + Brier Check (`ai/crowd_prediction.py`) | Causal 30-min order & booking history, table occupancy %, kitchen workload & `crowd_observations` audits | Calibrated probability predictions (`LOW`–`VERY HIGH`), Z-score surges & operational staffing alerts |
| **Hybrid Food Recommender** | Debiased Content (`TfidfVectorizer`) + Sparse-Resilient Item/User CF + `TruncatedSVD` + MMR Diversity (`ai/recommendation.py`) | Orders, `feedback` star ratings, `recommendation_interactions`, dietary pref, budget profile, empirical meal-period slot & strict in-stock filter | Multi-signal personalized picks, cold-start slates, Complete-Your-Meal pairings & zero-leakage P@K / NDCG@K / Coverage / Cold-Start eval |
| **Aspect-Based Sentiment NLP** | Clause-Splitting Typo/Negation-Aware Word+Char TF-IDF + `LexiconSignalTransformer` + Balanced `LogisticRegression` vs `Calibrated LinearSVC` (`ai/feedback_analysis.py`) | Negation binding, typo/elongation repair, contrast clauses, short-text guard & 7 aspects (`Taste`, `Price`, `Waiting Time`, `Quality`, `Cleanliness`, `Service`, `Quantity`) | Untouched 20% holdout + 5-fold CV + 42 unseen manual independent reviews, Macro/Weighted F1, confusion matrices, satisfaction trends & problem clustering |
| **Food Rescue & Inventory Optimization** | Rule-Based Empirical Posterior (`<50` finalized offers) / Chronological ML LogisticRegression (`>=50`) + Urgency Ranking + Statistical Safety Stock (`ai/rescue_optimizer.py`, `services/rescue_service.py`, `services/inventory_service.py`) | Crowd, closing time, `actual_sales_today`, forecasted demand, remaining stock, category weight (`kg`) & BOM variance | Staff-verified rescue (80% refund / 20% fee / 10% off), measured food waste avoided (`kg`), concurrency-safe claims & stockout alerts |
| **Kitchen Prep & Queue AI** | Regression Selector (`Ridge` / `GradientBoosting` / `RandomForest` / `HistGradientBoosting`) + Multi-Station Queue & KDS Engine (`ai/prep_time_prediction.py`) | Dish complexity, BOM count, portions, active orders, station load, causal historical prep duration, order priority, crowd & demand forecasts | Expected prep, completion & pickup readiness times, calibrated delay probability (when $\ge 20$ real logs exist), bottleneck/overload alerts & KDS prioritization |
| **Unified AI Decision Support** | Human-in-the-Loop Fault-Isolated Orchestrator (`ai/decision_support.py`, `/api/admin/decision-support`) | Connects all 8 modules across 4 workflows (Food Preparation, Peak-Hour Management, Food Waste Prevention, Customer Experience) with versions, timestamps & confidence | Validates inputs/outputs, degrades gracefully on single-module failures, renders 8-module hub on `/admin/ai-control-center` & requires human sign-off (`ai_decisions`) |
| **Smart Conversational Bot** | Intent & Session DB Context Resolver (`ai/chatbot.py`) | Natural language student chat query + live order/crowd/recommendation state | Answers queries regarding budget dishes, personalized picks, live crowd/queue & table slots |

> **Reproducible Model Evaluation:** Run `python ai/train_and_evaluate.py` to execute chronological & cross-validated benchmarks and write empirical results to `reports/model_evaluation_report.md` and `ai/saved_models/registry.json`.

---

## 📂 Project Directory Structure

```
smart_canteen/
├── app.py                      # Application factory & entry point
├── config.py                   # Central configuration (PostgreSQL, MySQL, SQLite, business rules)
├── requirements.txt            # Python package dependencies
├── init_db.py                  # Database initializer and ML model training script
├── test_app.py                 # Automated unit & integration testing suite (15 test modules)
├── sql_shell.py                # Interactive terminal SQL console
├── view_db.py                  # CLI database table inspector
├── setup_postgres.py           # Interactive PostgreSQL / pgAdmin connection setup tool
├── create_paper_docx.py        # Standalone IEEE Word document generator script
├── Research_Paper_Smart_Canteen.md   # IEEE format academic research paper
├── Research_Paper_Smart_Canteen.docx # Microsoft Word research paper document
├── README.md                   # Comprehensive system documentation
│
├── database/
│   ├── db.py                   # Unified DB connection & query translation layer (PostgreSQL, MySQL, SQLite)
│   ├── schema.sql              # Clean relational schema with FKs, food_rescue_offers, and notifications
│   ├── seed.sql                # Initial seed data (25 dishes, demo users, inventory, tables)
│   ├── smart_canteen_pgadmin_all_in_one.sql # Single-click PostgreSQL/pgAdmin import script
│   └── smart_canteen.db        # High-performance zero-config local SQLite database
│
├── ai/
│   ├── model_registry.py       # Versioned snapshots, SHA-256 dataset fingerprints & rollback (`saved_models/archive/`)
│   ├── mlops_monitor.py        # TTLCache inference cache, Z-shift drift detection, data quality & async retrain
│   ├── decision_support.py     # Unified AI Decision Support coordinator with staff Approve/Reject persistence
│   ├── recommendation.py       # Debiased TF-IDF + SVD CF + MMR recommender + Coverage/Diversity eval
│   ├── demand_prediction.py    # Walk-forward demand forecaster with p10/p90 intervals, SHAP & slot prep plans
│   ├── crowd_prediction.py     # Calibrated 30-min crowd classifier + Brier score + `crowd_observations` audits
│   ├── prep_time_prediction.py # GradientBoosting prep-time estimator with ETA intervals & early delay alerts
│   ├── rescue_optimizer.py     # Beta-Binomial / ML-gated Rescue timing & controlled strategy experiments
│   ├── waste_prediction.py     # BOM-linked spoilage risk & actual rescue recovery analyzer
│   ├── feedback_analysis.py    # Clause-splitting TF-IDF + Lexicon ABSA classifier with error analysis
│   ├── chatbot.py              # Context-aware conversational AI assistant
│   ├── train_and_evaluate.py   # Reproducible model & 8-worker API latency benchmark pipeline
│   ├── datasets/               # Labelled ABSA evaluation benchmark dataset (`138` reviews)
│   └── synthetic_data.py       # Realistic multi-week order history bootstrap generator
│
├── reports/
│   ├── model_evaluation_report.md   # Empirical baseline vs improved benchmark comparison
│   └── model_evaluation_report.json # Machine-readable evaluation artifacts
│
├── tests/
│   └── test_advanced_ai.py     # Isolated temp-DB test suite covering upgraded ML, BOM, safety & RBAC
│
├── services/
│   ├── order_service.py        # Transactional order placement, AI prep-time, 80% refund / 20% cancellation fee
│   ├── rescue_service.py       # Staff-safety-gated Food Rescue workflow, 10% resale, duplicate-claim guard
│   ├── seat_service.py         # 2D table floor plan allocator, conflict prevention & cancellation
│   ├── inventory_service.py    # Atomic BOM consumption/restore, sales usage, expiry/stockout alerts & waste analytics
│   ├── pdf_service.py          # ReportLab PDF invoice and audit report builder
│   └── notification_service.py # Bulk & individual in-app notification dispatcher
│
├── routes/
│   ├── auth_routes.py          # Clean role-tabbed login, registration, logout, profile
│   ├── student_routes.py       # Dashboard, Menu, Cart, Checkout, Order Tracking, Food Rescue, Seats, Insights
│   ├── admin_routes.py         # Dashboard, AI Control Center, Inventory, Menu CRUD, Seats, Reports
│   ├── staff_routes.py         # Kitchen Display System (KDS), Daily Demand Guide, Stock toggle
│   └── api_routes.py           # REST API endpoints for Chatbot, Cart, Notifications & Live polling
│
├── static/
│   ├── css/
│   │   └── style.css           # Zomato Crimson (#E23744) CSS design system, cards, 2D seat map
│   └── js/
│       ├── main.js             # Slide-in cart management, toast alerts, dynamic prep-time calculator
│       ├── chatbot.js          # Floating AI chatbot widget
│       ├── seat_booking.js     # Interactive 2D floor plan table selector
│       └── kitchen_board.js    # Live Kitchen Display auto-poller
│
└── templates/
    ├── base.html               # Master layout with topbar, notification badge, cart badge, chatbot widget
    ├── index.html              # Hero landing showcase
    ├── 404.html & 500.html     # Custom responsive error pages
    ├── auth/                   # Clean role-tabbed login & registration templates
    ├── student/                # Dashboard, Menu, Cart, Checkout, Order Tracker, History, Seats, Insights
    ├── admin/                  # Dashboard, AI Control, Menu CRUD, Inventory, Seats, Users, Reports
    └── staff/                  # Kitchen Display Board (KDS), Daily Demand Guide, Quick Stock
```

---

## ⚡ Quick Start & Installation Guide

### Step 1: Clone or Navigate to Project Directory
```bash
cd smart_canteen
```

### Step 2: Create and Activate Virtual Environment
```bash
# Windows PowerShell
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

### Step 4: Database Configuration (Choose Any Option)

#### Option A: PostgreSQL / pgAdmin (Active Mode)
1. Open pgAdmin 4 and ensure PostgreSQL service is running on port 5432.
2. Copy `.env.example` to `.env`, set `SECRET_KEY` (at least 32 cryptographically random bytes) and PostgreSQL credentials, or run:
   ```bash
   python setup_postgres.py
   ```
3. Enter your database password interactively when prompted to configure `.env`.

#### Option B: Zero-Config Local Execution (SQLite Auto-Fallback)
Simply configure `SECRET_KEY` in `.env` (optional in `APP_ENV=development`) and run `python app.py`. If PostgreSQL/MySQL are not configured, the system initializes local SQLite automatically.

#### Option C: Production MySQL
Create database `smart_canteen` in MySQL and configure `.env`:
```env
APP_ENV=production
SECRET_KEY=<generate-via-python-secrets-token-urlsafe-48>
DB_TYPE=mysql
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=mealpe_app
MYSQL_PASSWORD=<strong-db-password>
MYSQL_DATABASE=smart_canteen
```

---

### Step 5: Credential Setup, Start & Production Deployment

1. **Provision or Rotate User Passwords** *(no default passwords ship enabled)*:
   ```bash
   python scripts/manage_credentials.py audit
   python scripts/manage_credentials.py set-password --email admin@smartcanteen.com
   python scripts/manage_credentials.py set-password --email staff@smartcanteen.com
   python scripts/manage_credentials.py set-password --email student@smartcanteen.com
   ```
2. **Start Development Server**:
   ```bash
   python app.py
   ```
   Open **`http://127.0.0.1:5000`**.
3. **Production WSGI Launch (Gunicorn + `ProxyFix`)**:
   ```bash
   gunicorn -c gunicorn.conf.py app:app
   ```
   - `APP_ENV=production` requires a strong non-default `SECRET_KEY`, enforces `DEBUG=False`, enables secure cookies (`HttpOnly`, `SameSite=Lax`, `Secure`), CSRF protection on all state-changing routes, auth brute-force lockouts, and sliding-window API/form rate limits.
   - Health & readiness endpoints: `GET /health` and `GET /healthz` (plus authenticated admin diagnostics `GET /api/admin/system-health`).
   - Live client updates (Food Rescue banners, Kitchen Display System, Order Tracker, Notifications) use authenticated **REST JSON polling**; WebSocket / `Socket.IO` push transport is not bundled in this server runtime.

---

## 🛠️ Database Backup, Verification & Recovery

```bash
# Atomic SQLite online backup or PostgreSQL pg_dump + SHA-256 verification
python scripts/backup_db.py backup

# Verify existing backups against SHA-256 checksums
python scripts/backup_db.py verify

# Inspect registered user exposure status cleanly (zero secrets printed)
python scripts/manage_credentials.py audit
```

---

## 🧪 Verification & Automated Testing

The complete system includes end-to-end integration tests (`test_app.py`), advanced AI & operational workflow tests (`tests/test_advanced_ai.py`), and security/reliability/concurrency regression tests (`tests/test_security_reliability.py`):
```bash
python -m unittest test_app.py -v
python -m unittest tests/test_advanced_ai.py -v
python -m unittest tests/test_security_reliability.py -v
python ai/train_and_evaluate.py
```

### Training & Evaluating the Demand Forecasting Model:
1. **CLI Training & Full Benchmark:**
   ```bash
   python ai/train_and_evaluate.py
   ```
   Generates [reports/model_evaluation_report.md](reports/model_evaluation_report.md) and [reports/model_evaluation_report.json](reports/model_evaluation_report.json) containing chronological Train/Validation/Test splits (`60/20/20` over real operating days), baseline comparison, feature ablation, per-item `MAE`/`RMSE`/`WAPE`, data quality audits, and SHAP/permutation importances.
2. **Programmatic / UI Retraining:** Trigger `POST /admin/retrain-models` (or click **Retrain Models** in `/admin/ai-control-center`) or run:
   ```python
   from app import create_app
   from ai.demand_prediction import demand_predictor
   app = create_app()
   with app.app_context():
       metrics = demand_predictor.train_model()
   ```

### Verified Test Coverage & Reports (`reports/security_production_readiness_report.md`):
- **Core System Suite (`test_app.py` — 15/15 Passing, isolated SQLite temp copy):** Auth, RBAC, DB seeding, recommendations, demand/crowd/waste/NLP/chatbot, prep time, 2D seats, 80%/20% cancellation refunds, staff-verified Food Rescue purchase, PDF receipts, and APIs.
- **MealPe 2.0 Advanced Suite (`tests/test_advanced_ai.py` — 13/13 Passing, isolated temp DB):** Strict real-history data quality & chronological Train/Val/Test demand splits (`WAPE`, `per_item_evaluation`, `feature_evaluation`, `demand_tier`, Admin Dashboard/AI Control rendering), calibrated crowd + `crowd_observations` + Brier score, MMR diversity + Catalog Coverage + interaction tracking, ABSA sarcasm/contrast/idiom/multi-aspect persistence, Rescue strategy experiments + proactive surplus + 25/25 BOM coverage + safety stock, ETA uncertainty + delay alerts + MLOps rollback + Decision Support approvals, CSRF (pre-session & authenticated) + wallet top-up validation, atomic/idempotent BOM order deductions + pre-prep cancellation restores + concurrency safety + `EXPIRED`/`UNUSED`/`WASTED` waste analytics, KDS station workloads + chronological prep-time regression + delay alerts + priority routing, zero-stock/dietary/budget recommendation filtering + cold-start evaluation + student/admin RecSys views, ABSA typo/elongation resilience + per-aspect clause attribution + Macro-F1/Confusion Matrix + 42-review independent evaluation + Admin trends/problems analytics, Food Rescue surplus sales integration + `<50` rule-vs-ML boundary + urgency ranking + multi-threaded concurrent claim safety + funnel KPIs, and Unified 8-module / 4-workflow Decision Support end-to-end APIs + simulated module failure degradation.
- **Security, Reliability & Concurrency Suite (`tests/test_security_reliability.py` — 11/11 Passing, isolated temp DB):** SHA-256 pre-hashed bcrypt (`>72` byte safety, legacy rehash, locked placeholder rejection, strength & exposed password filter), CSRF validation across `POST`/`PUT`/`PATCH`/`DELETE`, open redirect checks, RBAC/IDOR + deleted-session fail-closed checks, auth lockout + sliding rate limits with `Retry-After`, ReportLab XML escaping + CSV formula neutralization + magic-byte upload confinement, sensitive-data log redaction + production `SECRET_KEY` entropy fail-fast + zero leaked SQLite accounts, multi-threaded scarce-stock order locking + idempotency deduplication, multi-threaded seat & Food Rescue claim concurrency, SQLite online backup/SHA-256 verification/restore, `/health` (`200` / `503`) + malformed JSON `400` + corrupted `.pkl` automatic snapshot recovery, and concurrent REST polling / `/socket.io/` `404` checks.
- **Reproducible Empirical Validation (`reports/model_evaluation_report.md`):**
  - **Demand Forecasting (`HistGradientBoostingRegressor`, Chronological Train/Val/Test 6/2/2d + 5-fold Walk-Forward, `real_db_strict`, 10 real operating days / 250 food-day rows):**
    - *Held-Out Test (`2d`, 50 rows):* `MAE = 0.5023`, `WAPE = 114.16%`, `RMSE = 1.6553`, `R² = 0.2876` vs Baseline 5-feature RF (`MAE = 0.5300`, `WAPE = 120.45%`, `RMSE = 1.4936`, `R² = 0.4200`).
    - *5-Fold Walk-Forward:* `MAE = 0.7413`, `RMSE = 1.6692`, `WAPE = 109.02%` vs Baseline RF (`MAE = 1.0274`, `RMSE = 2.3141`, `WAPE = 151.09%`). `XGBRegressor` skipped (`xgboost` package not installed).
  - **Crowd Classification (`Calibrated GradientBoostingClassifier`, Day-Grouped Holdout):** `Accuracy = 0.9848`, `Precision = 0.9722`, `Recall = 0.9848`, `Weighted F1 = 0.9780`, `Macro F1 = 0.7273`, `Brier = 0.0303` vs Baseline RF `Accuracy = 0.8333`, `Weighted F1 = 0.7851`, `Macro F1 = 0.2273`, `Brier = 0.2971` (`0` independent `crowd_observations` in active DB yet; pre-service advance check without same-slot orders yields `Accuracy = 0.8636`, `Weighted F1 = 0.8004`).
  - **Kitchen Prep-Time Regression (`v3.2.0`, `RidgeRegressor`):** In live PostgreSQL (`0` non-null `actual_prep_minutes` recorded yet; historical orders lack ready timestamps), real chronological holdout is honestly flagged as `observed_validation.supported = False`, while the 20-feature queueing-calibration benchmark achieves `MAE = 0.809m`, `RMSE = 1.011m`, `R² = 0.9747` vs Legacy Queue Heuristic (`MAE = 3.381m`, `RMSE = 3.964m`, `R² = 0.6102`). Delay probability activates automatically once $\ge 20$ genuine completed prep durations accumulate.
  - **Recommendations (`Debiased Hybrid TF-IDF + Item/User CF + SVD + MMR`, zero-leakage causal leave-last-order-out, 7 repeat users):** `P@5 = 0.1714`, `R@5 = 0.4524`, `NDCG@5 = 0.4164`, `Cov@5 = 0.60`, `Div@5 = 0.9722` vs Train-Only Popularity Baseline (`P@5 = 0.0857`, `R@5 = 0.2857`, `NDCG@5 = 0.2857`, `Cov@5 = 0.20`, `Div@5 = 0.9701`). Zero-history **Cold-Start** (`11` first orders): `P@5 = 0.1091` (vs `0.0727` baseline), `R@5 = 0.4545`, `NDCG@5 = 0.2274` (vs `0.2561` baseline), `Cov@5 = 0.52`, `Div@5 = 0.9616`.
  - **Aspect Sentiment NLP (`Word+Char TF-IDF + Lexicon Balanced LogReg` vs `Calibrated LinearSVC`, 28/138 holdout + 5-fold CV + 42 independent manual reviews):** Holdout Sentiment `Accuracy = 0.9643`, `Weighted F1 = 0.9643`, `Macro F1 = 0.9683`, 5-fold `Macro F1 = 0.8635`, Aspect `Accuracy = 0.8929` / `Weighted F1 = 0.8929` vs Keyword Baseline (`Sent F1 = 0.8230`, `Macro F1 = 0.8201`); Independent 42-review evaluation achieves Sentiment `Accuracy = 0.9286`, `Macro F1 = 0.9277` (vs Baseline `0.8311`) and Aspect `Accuracy = 0.9762`, `Macro F1 = 0.9760`. Live DB holds `8` student reviews (`7` usable English + `1` gibberish).
  - **Food Rescue Funnel (Live PostgreSQL, `24` finalized offers < `50` ML threshold):** Uses transparent `rule_based_beta_binomial` estimator; `24` published offers, `17` claimed (`70.8%` offer conversion), `7` expired (`29.2%`), `18` rescued portions vs `9` unclaimed (`66.7%` portion recovery), `4.25 kg` measured food waste avoided (category-calibrated over claimed portions only, `₹1000.00` value / `₹900.00` rescue revenue).
  - **System Latency (8 concurrent workers):** `p50 = 132.10 ms`, `p95 = 252.99 ms`, `0.0%` error rate.

---



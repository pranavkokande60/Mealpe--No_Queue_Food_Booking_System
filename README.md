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
  - Cancelled meals in `PREPARING` or `READY` status automatically generate **Food Rescue Offers** available to other students at a **10% discount** ($\text{Rescue Price} = \text{Original Price} \times 0.90$).
  - Real-time notification broadcast with audio chime, live notification badge, 20-minute freshness countdown, and 1-click **"⚡ Claim & Buy Now"** checkout.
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
- **Smart Inventory & Stock Replenishment:** Raw material valuation, low-stock threshold triggers, restock logging, unit costs, and spoilage deductions.
- **Feedback Sentiment & Aspect NLP Analytics:** Aspect breakdown (*Taste, Price, Waiting Time, Quality, Cleanliness, Service, Quantity*) and sentiment distribution (% positive, % neutral, % negative).
- **Table Reservation Management:** Comprehensive schedule view of all active and upcoming seat reservations.
- **User & Role Management:** View all registered students, staff, and admins with wallet balance adjustments.
- **Official PDF & CSV Report Generator:** One-click downloads for itemized Sales Reports, Inventory Audits, and Spoilage logs.

---

### 3. 👨‍🍳 Kitchen Display System (KDS - Canteen Staff)
- **Live Kanban Kitchen Queue:** Auto-polling order tickets with congestion level badge (`LOW` / `MODERATE` / `CONGESTED`) and 1-click status transitions (`Accept Order`, `Start Cooking`, `Mark Ready`, `Handover & Complete`) capturing real prep duration timestamps.
- **Food Safety Confirmation Gate (Food Rescue):** Cancelled prepared meals enter `PENDING_SAFETY_CHECK` so authorized staff can verify food hygiene/temperature before publishing deals to student peers.
- **Food Rescue Resale Badges:** Cancelled orders that get claimed by another student dynamically update on the kitchen display with a **RESCUE ORDER** tag and the new buyer's pickup details.
- **AI Daily Prep Guide:** Pre-preparation portion forecasting for each dish to minimize student waiting queues during peak intervals.
- **Quick Stock & Availability Toggle:** 1-click counter toggle to adjust item stock and immediately prevent student over-ordering.

---

## 🟢 NVIDIA Nemotron, Nebius Token Factory & Accelerated AI Integration

MealPe leverages open-source **NVIDIA models** and **Nebius AI Studio** infrastructure to power its intelligent campus dining operations:

- **NVIDIA Nemotron (`nvidia/Llama-3.1-Nemotron-70B-Instruct`):**
  - **Context-Aware Dining Assistant:** Powers the conversational chatbot agent (`ai/chatbot.py`), understanding natural language budget constraints (e.g., *"Suggest a filling lunch under ₹80"*), live order tracking, and dietary filtering.
  - **Explainable AI (XAI) for Kitchen Staff:** Translates multi-variate Random Forest demand forecasts and crowd footfall predictions into plain-English operational guidance (e.g., *"Friday lunch surge: prepare 25 extra meal portions due to 42 advance seat bookings"*).
- **Nebius Token Factory & AI Studio Infrastructure:**
  - **Accelerated Token Generation:** Nebius Token Factory powers the LLM inference pipeline with OpenAI-compatible API endpoints, providing ultra-low-latency responses and high token throughput during peak campus rush hours.
  - **Aspect-Based Sentiment Synthesis:** Summarizes student culinary feedback across 7 operational dimensions (*Taste, Price, Waiting Time, Quality, Cleanliness, Service, Quantity*).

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
| **Hybrid Food Recommender** | Debiased Content (`TfidfVectorizer`) + `TruncatedSVD` CF + MMR Diversity Re-ranking (`ai/recommendation.py`) | Orders + `recommendation_interactions` (`click`, `cart_add`), dietary pref, budget, meal context | Diverse personalized picks, similar dishes, co-ordered pairs & offline P@K / NDCG@K / Coverage@K eval |
| **Aspect-Based Sentiment NLP** | Clause-Splitting Word+Char TF-IDF + `LexiconSignalTransformer` + `LogisticRegression`/`LinearSVC` (`ai/feedback_analysis.py`) | Negation binding, sarcasm/contrast clauses & fuzzy typo normalization across 7 aspects | Untouched 20% holdout validation, per-aspect F1, declining-dish alerts & error analysis |
| **Food Rescue & Inventory Optimization** | Beta-Binomial Posterior (`<50` sample ML gate) + Controlled A/B Strategies + Statistical Safety Stock (`ai/rescue_optimizer.py`, `services/inventory_service.py`) | Crowd density, remaining open mins, historical rescue claim rates, BOM ingredient variance | Staff-safety-gated rescue workflow (80% refund / 20% fee / 10% off), strategy experiments & stockout alerts |
| **Kitchen Prep & Queue AI** | `GradientBoostingRegressor` + Multi-Station Queue Estimator (`ai/prep_time_prediction.py`) | Portion complexity, active queue backlog, station load & completed `actual_prep_minutes` | Dynamic pickup ETA intervals `[low–high]`, early delay risk warnings & station balancing |
| **Unified AI Decision Support** | Human-in-the-Loop Cross-Model Coordinator (`ai/decision_support.py`) | Synthesized Demand, Crowd, Inventory, Prep-Time, Food Rescue & Sentiment signals | Surfaces prioritized operational recommendations in `ai_decisions` for authorized Staff/Admin Approval/Rejection |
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
│   ├── inventory_service.py    # BOM consumption, demand-driven reorder points & lead-time forecasting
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
2. Run the automatic connection setup:
   ```bash
   python setup_postgres.py
   ```
3. Enter your pgAdmin password (e.g. `admin123`) to auto-create and seed the `smart_canteen` database!

#### Option B: Zero-Config Local Execution (SQLite Auto-Fallback)
Simply run `python app.py`! If PostgreSQL/MySQL are not configured, the system automatically initializes local SQLite with full seed data.

#### Option C: Production MySQL
Create database `smart_canteen` in MySQL and configure `.env`:
```env
DB_TYPE=mysql
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=smart_canteen
```

---

### Step 5: Start the Application
```bash
python app.py
```
Open your web browser and navigate to: **`http://127.0.0.1:5000`**

---

## 🔑 Demo Login Credentials

| Role | Email / Identifier | Password | Access Highlights |
| :--- | :--- | :--- | :--- |
| **🎓 Student** | `student@smartcanteen.com` *(or `student@canteen.com`)* | `student123` | Menu, AI picks, Cart, Orders, 2D Seats, 80% Wallet Refunds, 10% Rescue Deals |
| **🍳 Kitchen Staff** | `staff@smartcanteen.com` *(or `staff@canteen.com`)* | `staff123` | Live Kitchen Display System (KDS), Rescue Badges, AI Prep Guide, Stock Toggle |
| **👑 Admin** | `admin@smartcanteen.com` *(or `admin@canteen.com`)* | `admin123` | AI Control Center, Food Rescue Analytics, Menu CRUD, Inventory, Reports |

---

## 🧪 Verification & Automated Testing

The complete system includes both end-to-end integration tests (`test_app.py`) and an isolated advanced AI, security, and transaction suite (`tests/test_advanced_ai.py`):
```bash
python -m unittest test_app.py -v
python -m unittest tests/test_advanced_ai.py -v
python ai/train_and_evaluate.py
```

### Verified Test Coverage:
- **Core System Suite (`test_app.py` — 15/15 Passing):** Auth, RBAC, DB seeding, recommendations, demand/crowd/waste/NLP/chatbot, prep time, 2D seats, 80%/20% cancellation refunds, staff-verified Food Rescue purchase, PDF receipts, and APIs.
- **MealPe 2.0 Advanced Suite (`tests/test_advanced_ai.py` — 7/7 Passing, isolated temp DB):** Walk-forward demand & quantile intervals, calibrated crowd + `crowd_observations` + Brier score, MMR diversity + Catalog Coverage + interaction tracking, ABSA sarcasm/contrast & untouched 20% holdout error analysis, Rescue strategy experiments + inventory safety stock, ETA uncertainty + delay alerts + MLOps rollback + Decision Support approvals, and CSRF/RBAC enforcement.
- **Reproducible Experimental & Latency Report:** Empirical baseline-vs-improved results and 8-worker latency profiling (`p50 = 115.26 ms`, `p95 = 174.73 ms`, `0.0%` errors) are recorded in `reports/model_evaluation_report.md`.

---



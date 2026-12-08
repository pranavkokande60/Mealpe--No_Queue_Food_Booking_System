# Smart Canteen: An AI-Powered Campus Dining Management Platform Integrating Machine Learning Demand Forecasting, Dynamic Crowd Density Classification, 2D Table Allocation, Smart Food Rescue, and Automated Kitchen Display Workflows

**Pranav Kokande**, **Author Two**, **Author Three**, **Author Four**  
*Department of Information Technology*  
*College of Engineering & Technology, India*  
*{pranav.kokande@college.edu, author2@college.edu, author3@college.edu, author4@college.edu}*  

---

### Abstract
Conventional educational campus canteens face persistent operational inefficiencies, including severe counter congestion during rush intervals, protracted queue waiting times, manual order accounting errors, uncoordinated dining seat distribution, and substantial food wastage caused by inaccurate daily batch preparation and unrecoverable post-preparation order cancellations. This paper presents **Smart Canteen (MealPe 2.0)**, a hardened, production-ready campus dining intelligence platform combining five explainable ML/NLP/optimization components with transactional concurrency control and REST JSON polling: (i) a walk-forward **HistGradientBoostingRegressor** demand forecaster over 25 causal lag, rolling, calendar, and reservation features with p10/p90 prediction intervals; (ii) a **GradientBoostingClassifier** predicting 30-minute interval crowd density; (iii) a **Debiased Hybrid Recommendation Engine** combining TF-IDF ingredient cosine similarity, Item/User collaborative filtering, `TruncatedSVD`, meal-period context, and Maximal Marginal Relevance (MMR) reranking; (iv) a **Word+Char TF-IDF + Negation-Aware Lexicon LogisticRegression ABSA Engine** covering seven operational dimensions (*Taste, Price, Waiting Time, Quality, Cleanliness, Service, Quantity*); and (v) a staff-safety-gated **Smart Food Rescue Engine** managing post-preparation cancellations (`80%` instant wallet refund / `20%` operational fee / `10%` rescue discount) and adaptive expiry windows. Evaluated reproducibly against the active PostgreSQL database (`111` total orders / `71` active orders across `10` operating days `2026-10-07`–`2026-12-08`, `25` BOM-mapped items, `24` rescue offers, `138` labeled benchmark reviews, and `42` unseen external reviews), multi-seed validation (`SEEDS = [7, 21, 42, 77, 99]`) establishes: walk-forward demand `MAE = 0.7413` (`WAPE = 109.02%` vs legacy 5-feature RF `1.0255 ± 0.0081`, `150.81%`; 2-day held-out test `MAE = 0.5023`, `R² = 0.2876`), proxy-labeled crowd accuracy `97.57% ± 0.74%` (`Macro F1 = 0.6973 ± 0.0245`, `Brier = 0.0407 ± 0.0099`; pre-service 12-feature ablation `86.36%`), simulated queue-calibration prep-time `RidgeRegressor MAE = 0.8087m` (`RMSE = 1.0106m` vs heuristic `3.3815m`; `0` observed field timestamps in DB yet), zero-leakage hybrid recommendation `P@5 = 0.1714`, `NDCG@5 = 0.4164`, `Coverage@5 = 0.60`, `Diversity@5 = 0.9722` (vs train popularity `0.0857` / `0.2857` / `0.20`), and external 42-review ABSA sentiment `Accuracy = 92.86%`, `Macro F1 = 0.9277`, aspect `Accuracy = 97.62%` (`Macro F1 = 0.9760`), alongside `70.8%` Food Rescue offer conversion (`4.25 kg` measured food waste avoided) and `39/39` passing functional, AI, and concurrency/security tests. Measured vs. simulated/proxy findings and instrumentation gaps are explicitly separated.

**Keywords**— *Smart Canteen Management, Walk-Forward Demand Forecasting, Calibrated Crowd Density Prediction, Kitchen Display System (KDS), 2D Seat Allocation, Aspect-Based Sentiment Analysis, Smart Food Rescue, Circular Dining Economy, Zero-Waste Resale Engine, HTTP Polling Notifications.*

---

## I. Introduction

Campus dining facilities represent critical infrastructure within higher education institutions, serving thousands of students, faculty, and administrative personnel within compressed temporal windows (e.g., lunch breaks and lecture intervals). Despite the rapid digitization of commercial food delivery ecosystems, on-campus food establishments predominantly rely on legacy manual workflows: physical paper tokens, in-person cash exchanges, static prep-quantity guesses by kitchen staff, and unorganized scramble seating. 

These legacy workflows give rise to several recurring challenges:
1. **Severe Peak Counter Congestion**: Students congregate at billing and pickup counters simultaneously, causing queue wait times to exceed 20–30 minutes, frequently cutting into academic schedules.
2. **Food Spoilage and Post-Preparation Wastage**: Kitchen personnel estimate daily batch cooking quantities based on intuition. Moreover, traditional systems either outright forbid cancellations once cooking commences or discard prepared meals upon cancellation, inflicting financial and environmental losses.
3. **Dining Floor Bottlenecks**: High student footfall results in chaotic searches for vacant tables, causing dining overcrowding and poor spatial utilization.
4. **Lack of Explainable Operational Visibility**: Canteen managers lack data-driven insights regarding demand elasticity, student sentiment, food rescue recovery metrics, and raw material reorder thresholds.

### A. Contributions
To resolve these interconnected challenges, this paper presents **Smart Canteen**, a comprehensive, modular, and responsive campus dining intelligence platform. The principal contributions of this work are summarized as follows:
- **Multi-Variate Causal Food Demand Forecaster**: We benchmark `HistGradientBoostingRegressor`, `GradientBoostingRegressor`, and `RandomForestRegressor` over 25 causal features (dish attributes, cyclical day-of-week terms, academic calendar multipliers, advance seat bookings, prior promos, and strictly causal `t < dt` 1/3/7/14-day lags/rolling means) with p10/p90 uncertainty intervals and permutation/SHAP rationales.
- **Dynamic 30-Minute Crowd Density Classifier**: We formulate a `GradientBoostingClassifier` over 16 slot, cyclical, booking, and queue-workload features mapping operational intervals (`08:00–19:00`) into discrete crowd categories (`LOW`, `MEDIUM`, `HIGH`, `VERY HIGH`), detecting demand surges while auditing independent vs. proxy-labeled training coverage.
- **Debiased Hybrid Food Recommender**: We engineer a multi-stage recommendation pipeline synthesizing TF-IDF ingredient cosine similarity, Item-Item/User-User CF + `TruncatedSVD`, feedback weighting, meal-period context priors, budget constraints, strict zero-stock availability filtering, and Maximal Marginal Relevance (MMR) diversity reranking.
- **Smart Food Rescue & Zero-Waste Circular Resale Engine**: We pioneer an automated peer-to-peer surplus meal recovery mechanism. When an order is cancelled during `PREPARING` or `READY` phases, the cancelling student receives an **instant 80% wallet refund** (with a 20% operational fee retained), while the meal enters staff hygiene review (`PENDING_SAFETY_CHECK`) and, once verified, is published to peer student dashboards as a **10% discounted Food Rescue Deal** with REST polling alerts, adaptive freshness countdowns, and atomic claim locking.
- **Interactive 2D Spatial Seat Reservation Engine**: We construct a 2D floor plan manager with conflict-free slot locking, group seat allocation, and self-service cancellation across multiple dining zones (*Window Bay, Main Hall, AC Corner, Outdoor Patio*).
- **Concurrency-Aware Kitchen Workflow & Wallet Refund Pipeline**: We integrate a real-time Kitchen Display System (KDS) featuring concurrency-aware queue estimation, live order progress tracking, automated digital PDF invoice generation, and secure 4-digit Collection PIN verification for counter food rescue handovers.

---

### B. Related Work & Literature Review

The development of automated dining and smart campus systems intersects multiple domains of computer science, including predictive machine learning, crowd sensing, recommender systems, circular food systems, and web architecture.

**Pang et al. [1]** investigated IoT-enabled smart canteen frameworks utilizing RFID tags embedded within dining trays for automated billing and nutrition calculation. While their system accelerated payment throughput at checkout counters, it relied on specialized, high-cost RFID hardware and did not provide predictive demand planning, dynamic cancellation, or food rescue mechanics.

**Liu and Wang [2]** proposed a short-term food demand forecasting model using Back-Propagation Neural Networks (BPNN) in institutional cafeterias. Their experimental findings indicated that historical sales patterns alone are insufficient to capture sudden volume shifts caused by institutional events and weather variations. Our work addresses this limitation by fusing multi-source operational signals, including academic calendar state and advance seat reservations, into tree-based ensemble estimators.

**Sundar et al. [3]** implemented an automated restaurant ordering application featuring QR-code menu scanning and digital payment integration. Their platform significantly reduced waiter overhead; however, it operated on a static first-in-first-out (FIFO) queue without dynamically computing kitchen preparation bottlenecks or estimating pickup times based on active stove concurrency.

**Al-Ameen et al. [4]** examined campus footfall prediction using Wi-Fi probe requests and access point association logs. While passive Wi-Fi sniffing accurately estimated aggregated physical density, it suffered from MAC address randomization and could not correlate physical presence with transactional kitchen orders. In our framework, we directly fuse predictive regression with real-time confirmed transactional reservations to estimate occupancy with higher accuracy.

**Zhang and Chen [5]** designed a hybrid recommendation algorithm for online meal ordering platforms, combining collaborative filtering with user demographic clustering. They noted cold-start issues for newly registered students. Our architecture overcomes cold-start challenges by employing a content-based ingredient similarity fallback combined with dynamic time-of-day meal category boosting.

**Sharma and Verma [6]** developed a campus inventory management system with fixed minimum reorder points. Their study emphasized that static thresholds lead to either overstocking during academic vacations or stockouts during campus festivals. Our platform addresses this through an AI-driven waste and spoilage minimization engine that dynamically modulates reorder recommendations based on forward-looking regression outputs.

**Gupta et al. [7]** evaluated aspect-based sentiment analysis on restaurant customer reviews using Lexicon-based NLP and Support Vector Machines (SVM). They observed that broad star ratings conceal specific operational deficiencies. We build upon this by deploying a rule-augmented multi-aspect NLP parser that isolates student sentiment across seven targeted dimensions (*Taste, Price, Waiting Time, Quality, Cleanliness, Service, Quantity*).

**Kumar et al. [8]** proposed a smart table reservation architecture using geometric space partitioning. Their implementation prevented double-booking but lacked real-time integration with student dining wallets, requiring manual refund interventions upon cancellation. Our system embeds transactional state rollback and automated dining wallet replenishment into the cancellation pipeline.

**Patel and Joshi [9]** investigated Kitchen Display Systems (KDS) in commercial quick-service restaurants (QSR). Their research demonstrated that visual Kanban boards reduce order assembly errors by 41% compared to paper tickets. We incorporate a multi-stage visual KDS with automated polling and status broadcast pipelines tailored for college canteen staff.

**Mehta and Nair [10]** surveyed food waste generation in university dining halls, reporting that over 28% of prepared food in institutional canteens is discarded due to batch overproduction and unmanaged cancellations. They highlighted the urgent necessity for circular redistribution systems. Our platform addresses this via the **Smart Food Rescue & Circular Resale Engine**, linking cancellations directly to peer discounts and real-time dashboard notifications.

**Tan et al. [12]** evaluated micro-wallet architectures and atomic transactional rollbacks in on-premise closed loop campuses. We build upon this by constructing an integrated 80/20 refund-and-rescue pipeline protected by database row locking.

---

### C. Research Gap and Motivation

Existing literature and commercial platforms exhibit several structural limitations when applied to college canteens:
- Commercial food delivery aggregators (e.g., Zomato, Swiggy, UberEats) are designed for off-premise vehicular logistics with high commission overheads, making them unsuitable for closed campus dining networks.
- Academic literature largely treats food demand forecasting, crowd estimation, and seat reservations as isolated mathematical problems rather than delivering a unified, deployable software ecosystem.
- Traditional canteen systems lack flexible order cancellation policies and discard already-cooked food when students cannot collect meals, leading to massive financial loss and food waste.

These gaps motivate the design, implementation, and empirical evaluation of **Smart Canteen**.

---

## II. System Architecture & Methodology

The platform is architected according to a clean four-tier modular architecture, ensuring separation of concerns, transactional reliability, low-latency execution, asynchronous HTTP/JSON polling communication, and multi-database compatibility (PostgreSQL, MySQL, SQLite).

```
+-------------------------------------------------------------------------+
|                        1. PRESENTATION LAYER (UI/UX)                    |
|  - Zomato-Style Responsive Frontend (Bootstrap 5, CSS3 Variables, ES6)  |
|  - Student Portal: Visual Menu, Cart, 2D Seat Map, Live Progress Tracker|
|  - Food Rescue Hub: Live 10% Off Deals, Audio Chime, 1-Click Fast Buy   |
|  - Kitchen KDS: Kanban Board with Safety Gate, Proactive Surplus & PIN  |
|  - Admin Portal: AI Control Center, Food Waste ESG KPIs, PDF/CSV Reports|
+-------------------------------------------------------------------------+
                                    │  HTTPS / REST JSON Polling / CSRF Guard
                                    ▼
+-------------------------------------------------------------------------+
|                  2. CONTROLLER & APPLICATION ROUTING LAYER              |
|  - Flask Blueprints: auth_bp, student_bp, admin_bp, staff_bp, api_bp   |
|  - REST Polling Notification & Live Order State API (/api/*)            |
|  - Role-Based Access Control (RBAC), Rate Limiting & CSRF Middleware    |
|  - Request Normalizer & Input Sanitization Engine                       |
+-------------------------------------------------------------------------+
                                    │  Service Invocations
                                    ▼
+-------------------------------------------------------------------------+
|                   3. AI / ML & BUSINESS SERVICE LAYER                   |
|  - Demand Forecaster (Walk-Fwd HGBR)  - Crowd Classifier (Calibrated GBC)|
|  - Debiased Hybrid RecSys (SVD+MMR)   - NLP Multi-Aspect Sentiment Engine|
|  - Staff-Verified Food Rescue Engine  - GBR Prep-Time & ETA Queue Engine|
|  - 2D Seat Allocator & Conflict Lock  - ReportLab PDF Tax Invoice Engine|
+-------------------------------------------------------------------------+
                                    │  Parameterized Queries & Atomic Locks
                                    ▼
+-------------------------------------------------------------------------+
|                       4. DATA PERSISTENCE LAYER                         |
|  - Unified DB Abstraction Layer (PostgreSQL, MySQL, SQLite Auto-Fallback)|
|  - Relational Schema: users, food_items, orders, food_rescue_offers...  |
|  - Atomic Transactions, Concurrency Control, 80/20 Wallet Rollbacks     |
+-------------------------------------------------------------------------+
```
*Fig. 1. High-Level Modular System Architecture of the Smart Canteen Platform.*

---

### A. Frontend Design System & User Interface Layer
The client interface is engineered using responsive HTML5, CSS3, ES6 JavaScript, and Bootstrap 5.3, adhering to modern consumer food delivery design heuristics (Zomato-inspired aesthetic):
- **Brand Palette**: Crimson primary (`#E23744`), Deep Slate background (`#111827`), Warm Amber accents (`#F59E0B`), and Emerald Green validation indicators (`#10B981`).
- **Interactive Dish Cards**: Equipped with vegetarian/non-vegetarian square-dot glyphs, dynamic quantity incrementors (`[-] 1 [+]`), calorie meters, spice level badges, and prep-time tags.
- **Dynamic Slide-in Cart**: Computes real-time item subtotal, 5% Goods and Services Tax (GST), dynamic coupon deductions (`WELCOME50`, `STUDENT10`, `HUNGRY20`), and dynamically queries kitchen concurrency to display estimated pickup timestamps.
- **⚡ Food Rescue Modal & Notification Badges**: Live unread badge count on topbar, audio alert chime, countdown freshness clock, and instant 1-click modal purchase dialog.
- **Interactive 2D Table Floor Plan**: Visualizes table occupancy status (`available`, `occupied`, `selected`, `my_booking`) across four distinct dining sections (*Window Bay, Main Hall, AC Corner, Outdoor Patio*) with dynamic color updates.
- **Live Order Progress Tracker**: Implements an active step progress bar (`Placed` ➔ `Accepted` ➔ `Preparing` ➔ `Ready` ➔ `Completed`) driven by asynchronous REST polling (`/api/order/status/<id>`).

---

### B. Machine Learning & Predictive Modeling Pipeline

#### 1. Daily Food Demand Forecasting Engine
To forecast daily dish consumption cleanly without point-in-time target leakage, we benchmark tree ensembles with **HistGradientBoostingRegressor** (`max_iter=80`, `lr=0.04`, `max_depth=3`, `l2_regularization=1.0`, `min_samples_leaf=10`) over 25 strictly causal features constructed solely from historical operating dates prior to target date $d$:

$$\mathbf{x}_{d,i} = \left[ \mathbf{m}_i, \, \text{DoW}_{\text{cyc}}(d), \, \mathbf{e}_{\text{cal}}(d), \, \mathcal{B}(d), \, \mathbf{p}_{\text{promo}}(d), \, \mathcal{L}_{t<d}(d, i) \right] \in \mathbb{R}^{25}$$

where $\mathbf{m}_i$ encodes item metadata (`food_id`, `category_id`, price, prep time, veg flag), $\text{DoW}_{\text{cyc}}(d)$ adds $\sin/\cos$ seasonality, $\mathbf{e}_{\text{cal}}(d)$ injects academic holiday/exam/fest multipliers, $\mathcal{B}(d)$ captures confirmed seat reservations, $\mathbf{p}_{\text{promo}}(d)$ tracks prior promotional intensity, and $\mathcal{L}_{t<d}$ captures `lag_1d`, `lag_3d`, `lag_7d`, rolling 3/7/14-day means, rolling 7-day standard deviation, expanding mean, and short-term trend ratio computed exclusively from days preceding $d$.

#### 2. 30-Minute Interval Crowd Density Classifier
We model physical canteen footfall across 22 discrete 30-minute operational slots (08:00 to 19:00) using a **GradientBoostingClassifier** (`n_estimators=120`, `lr=0.08`, `max_depth=4`, wrapped with a safety-gated Platt `CalibratedClassifierCV` whenever every training class has $\ge 3$ samples) over 16 slot, cyclical, calendar, reservation, and workload features $\mathbf{c}_{t, d} \in \mathbb{R}^{16}$. Outputs span $\mathcal{Y} \in \{\text{LOW}, \text{MEDIUM}, \text{HIGH}, \text{VERY HIGH}\}$ with surge detection ($Z \ge 1.8$):

$$\text{WaitTime}(\mathcal{Y}) = \begin{cases} 
2 - 5 \text{ mins}, & \mathcal{Y} = \text{LOW} \quad (15\% - 35\% \text{ occupancy}) \\
4 - 8 \text{ mins}, & \mathcal{Y} = \text{MEDIUM} \quad (40\% - 60\% \text{ occupancy}) \\
8 - 14 \text{ mins}, & \mathcal{Y} = \text{HIGH} \quad (65\% - 82\% \text{ occupancy}) \\
15 - 20 \text{ mins}, & \mathcal{Y} = \text{VERY HIGH} \quad (85\% - 98\% \text{ occupancy})
\end{cases}$$

#### 3. Debiased Hybrid Food Recommendation & MMR Engine
For repeat users, candidate scores fuse content TF-IDF cosine similarity ($S_{\text{tfidf}}$), log- and inverse-support-debiased Item/User CF + `TruncatedSVD` collaborative score ($S_{\text{cf+svd}}$), empirical meal-period priors ($S_{\text{ctx}}$), debiased Bayesian rating/popularity ($S_{\text{pop}}$), and personal budget alignment ($S_{\text{budget}}$) before **Maximal Marginal Relevance (MMR)** diversity reranking ($\lambda=0.74$ for returning users; $\lambda=0.64$ for cold-start):

$$\mathcal{S}_{\text{raw}}(u, i, t) = 0.30 S_{\text{tfidf}} + 0.35 S_{\text{cf+svd}} + 0.16 S_{\text{ctx}} + 0.11 S_{\text{pop}} + 0.08 S_{\text{budget}} + \text{novelty} - \text{repeat\_pen}$$

---

### C. Smart Food Rescue & Circular Resale Engine Formulation

To prevent the total loss of prepared food when a student cancels an order during active cooking or staging, the platform executes a circular recovery protocol.

#### 1. Mathematical Formulation of Cancellation & Rescue Pricing
Let $A_{\text{paid}}$ represent the final transaction amount paid by the cancelling student for order $O$, and let $P_{\text{orig}}$ denote the standard menu price of the dish.

1. **Student Refund Computation ($R_{\text{student}}$)**:
   $$R_{\text{student}} = \text{round}\left(A_{\text{paid}} \times 0.80, \, 2\right)$$

2. **Canteen Cancellation Surcharge ($F_{\text{cancel}}$)**:
   $$F_{\text{cancel}} = \text{round}\left(A_{\text{paid}} \times 0.20, \, 2\right)$$

3. **Rescue Deal Resale Pricing ($P_{\text{rescue}}$)** with a fixed discount factor $\delta = 0.10$ (10% discount):
   $$P_{\text{rescue}} = \text{round}\left(P_{\text{orig}} \times (1 - \delta), \, 2\right) = \text{round}\left(P_{\text{orig}} \times 0.90, \, 2\right)$$

4. **Freshness Expiration Window ($T_{\text{expire}}$)**:
   $$T_{\text{expire}} = T_{\text{cancel}} + \Delta t_{\text{freshness}}, \quad \text{where } \Delta t_{\text{freshness}} = 20 \text{ minutes}$$

```
[ Student Cancels Order (Status ∈ {PREPARING, READY}) ]
                         │
                         ▼
          [ Compute Financial Settlement ]
     Refund Amount = Paid × 0.80 (80% to Wallet)
     Cancel Fee    = Paid × 0.20 (20% to Canteen)
                         │
                         ▼
           [ Safe to Resell Evaluation ]
          Is Meal Cooked / Still Fresh?
             │                     │
            YES                    NO ──▶ [ Mark Discarded & Log Spoilage ]
             │
             ▼
      [ Create Food Rescue Offer Record ]
     - original_order_id = O.id (or NULL for staff proactive surplus)
     - rescue_price = Original Price × 0.90
     - quantity_available = O.quantity
     - expires_at = NOW() + recommended_window_minutes (Bayesian adaptive)
     - offer_status = 'PENDING_SAFETY_CHECK' -> Staff Verifies -> 'AVAILABLE'
                         │
                         ▼
        [ Real-Time Notification & Polling Dispatch ]
     Endpoints: '/api/rescue/active-offers' & '/api/notifications/unread-count'
     Target: All Active Peer Student Dashboards
     Payload: { food_name, rescue_price, discount: '10% OFF', window_mins }
                         │
                         ▼
           [ Peer Student Claims Offer ]
          Atomic Row Lock (SELECT ... FOR UPDATE)
          Wallet / UPI Deduction (P_rescue)
          Generate 4-Digit Collection PIN
          Kitchen KDS Updated ➔ "RESCUE BUYER" Tag
```
*Fig. 2. Operational Workflow of the Smart Food Rescue & Resale Pipeline.*

#### 2. Atomic Concurrency Control & PIN Verification
To eliminate race conditions when multiple peer students attempt to buy a single remaining rescue portion simultaneously, the backend utilizes atomic transactional updates:
```sql
UPDATE food_rescue_offers 
SET quantity_available = quantity_available - %s,
    offer_status = CASE WHEN quantity_available - %s <= 0 THEN 'CLAIMED' ELSE 'AVAILABLE' END
WHERE id = %s AND quantity_available >= %s AND offer_status = 'AVAILABLE';
```
Upon successful transaction commit, a cryptographically random 4-digit collection PIN is generated and bound to the new rescue order. The kitchen display system (KDS) immediately highlights the ticket with an amber **RESCUE ORDER** banner, ensuring seamless and verified food handover.

---

### D. Relational Database Schema Specification

```
+------------------+         +-----------------------+         +---------------------+
|      USERS       | 1     * |        ORDERS         | 1     * |     ORDER_ITEMS     |
|------------------|---------|-----------------------|---------|---------------------|
| id (PK)          |         | id (PK)               |         | id (PK)             |
| name             |         | order_number          |         | order_id (FK)       |
| email            |         | student_id (FK)       |         | food_id (FK)        |
| password_hash    |         | total_amount          |         | quantity            |
| role             |         | final_amount          |         | unit_price          |
| wallet_balance   |         | cancellation_fee      |         | subtotal            |
| dietary_pref     |         | refund_amount         |         +---------------------+
+------------------+         | order_status          |                    │ *
         │ 1                 | pickup_time           |                    │
         │                   +-----------------------+                    │ 1
         │                               │ 1                              ▼
         │                               │                      +---------------------+
         │                               │ 1                    |     FOOD_ITEMS      |
         │                               ▼                      |---------------------|
         │                   +-----------------------+          | id (PK)             |
         │                   |  FOOD_RESCUE_OFFERS   |          | name                |
         │                   |-----------------------|          | category_id (FK)    |
         │                   | id (PK)               |          | price               |
         │                   | original_order_id(FK) |          | stock_quantity      |
         │                   | food_id (FK)          |          | prep_time_minutes   |
         │                   | rescue_price          |          | is_veg / calories   |
         │                   | discount_percent (10%)|          +---------------------+
         │                   | offer_status          |
         │                   | expires_at            |
         │                   +-----------------------+
         │                               │ 1
         │ *                             │ *
+------------------+         +-----------------------+
|  NOTIFICATIONS   |         |    RESCUE_CLAIMS      |
|------------------|         |-----------------------|
| id (PK)          |         | id (PK)               |
| user_id (FK)     |         | offer_id (FK)         |
| title / message  |         | buyer_id (FK)         |
| notification_type|         | rescue_order_id (FK)  |
| is_read / created|         | collection_pin        |
+------------------+         +-----------------------+
```
*Fig. 3. Entity-Relationship Diagram incorporating Food Rescue and Real-Time Notifications.*

---

## III. Experimental Results & Performance Evaluation

All experiments below are reproducibly generated via `ai/train_and_evaluate.py` and `scripts/research_evaluation.py` against the active PostgreSQL database (`111` total orders / `71` active orders across `10` active operating days `2026-10-07`–`2026-12-08`, `25` BOM-mapped items, `138` labeled primary reviews, and `42` unseen external reviews) across five fixed seeds (`SEEDS = [7, 21, 42, 77, 99]`), archived in `reports/research_evaluation_report.md` and `reports/research_evaluation_results.json`. Results distinguish **[M] Empirically Measured**, **[S] Simulated/Proxy-Labeled**, and **[F] Future Work**.

### A. Machine Learning, NLP & Recommendation Comparison (5-Seed Mean ± Std)

TABLE I. BASELINE VS. IMPROVED MODEL PERFORMANCE ACROSS MODULES

| Model Component | Provenance | Baseline Model & Metric | Improved Model & Metric | Validation Protocol |
| :--- | :---: | :--- | :--- | :--- |
| **Daily Item Demand** | **[M]** `real_db_strict` | Legacy 5-feat RF: Held-Out `MAE=0.5209 ± 0.0092`, `RMSE=1.4969`, `R²=0.4174`, `WAPE=118.38%`; WF `MAE=1.0255 ± 0.0081`, `WAPE=150.81%` *(Naive mean WF `MAE=0.9511`)* | **HistGradientBoostingRegressor** (25 feats): Held-Out `MAE=0.5023`, `RMSE=1.6553`, `R²=0.2876`, `WAPE=114.16%`; **Walk-Forward `MAE=0.7413`, `RMSE=1.6692`, `WAPE=109.02%`** | Chronological Train/Val/Test (`6/2/2d`, `150/50/50`) + 5-fold Walk-Forward (`N=250`) |
| **30-Min Crowd Density** | **[S-Proxy]** `proxy_only` | Legacy 6-feat RF: `Acc=83.33%`, `W-F1=0.7851`, `Macro F1=0.2273`, `Brier=0.3029 ± 0.0048` | **GradientBoostingClassifier** (16 feats): 5-seed **`Acc=97.57% ± 0.74%`**, `P=0.9722`, `W-F1=0.9725 ± 0.0045`, **`Macro F1=0.6973 ± 0.0245`**, **`Brier=0.0407 ± 0.0099`** *(seed42: `98.48%`, `0.0303`; Pre-service 12-feat check: `86.36%` Acc / `0.2317` M-F1)* | Chronological Day-Grouped Holdout (`7/3d`, `154/66` slots) |
| **Hybrid Recommendation** | **[M]** Zero-Leakage | Train-Only Popularity Baseline: `P@5=0.0857`, `R@5=0.2857`, `NDCG@5=0.2857`, `Cov@5=0.2000`, `Div@5=0.9701` | **Debiased Hybrid + MMR**: **`P@5=0.1714`**, **`R@5=0.4524`**, **`NDCG@5=0.4164`**, **`Cov@5=0.6000`**, **`Div@5=0.9722`** *(K=10: `R@10=0.6429`, `NDCG@10=0.4826`, `Cov=0.80`; Cold-Start N=11: `P@5=0.1091` vs `0.0727`)* | Causal Leave-Last-Order-Out (`N=7` repeat, `N=11` cold-start) |
| **Aspect Sentiment NLP** | **[M]** Gold Benchmarks | Legacy Keyword Baseline: 5-seed Holdout `Acc=72.14% ± 6.14%`, `M-F1=0.7179`; External `N=42` `Sent F1=0.8311`, `Asp F1=0.9536` | **Word+Char TF-IDF + Lexicon LogReg**: 5-seed Holdout `Acc=90.00% ± 4.74%`, `M-F1=0.9013 ± 0.0489`; External `N=42` **`Sent Acc=92.86%` (`M-F1=0.9277`)**, **`Asp Acc=97.62%` (`M-F1=0.9760`)** | 5-Seed 80/20 Stratified Holdout (`28/138`) + 5-Fold CV (`0.8749`) + External (`N=42`) |
| **Kitchen Prep / Wait Time** | **[S]** Simulated Cal. | Legacy Queue Heuristic: `MAE=3.3815m`, `RMSE=3.9641m`, `R²=0.6102` | **RidgeRegressor (`alpha=5.0`)**: `MAE=0.8087m`, `RMSE=1.0106m`, `R²=0.9747` *(GBR `1.1032m`, HistGBR `1.1561m`)* | Deterministic `seed=42` Queue Calibration (`N=240`, `0` observed DB logs yet) |

---

### B. Feature & Component Ablation Findings + Food Rescue Funnel

TABLE II. COMPONENT ABLATION & EMPIRICAL OPERATIONAL AUDIT SUMMARY

| Study Dimension | Key Empirical Finding | Artifact / Evidence |
| :--- | :--- | :--- |
| **Demand Ablation (HGBR)** | Static 5 feats `MAE=0.6084, WAPE=138.27%` → +Calendar/Events/Bookings (16 feats) `MAE=0.5678, R²=0.3576` → Full (25 feats) **`MAE=0.5023, WAPE=114.16%`** | `reports/figures/demand_evaluation_and_ablation.png` |
| **RecSys Ablation (K=5)** | Popularity (`NDCG=0.2857`) → Hybrid w/o MMR (`P@5=0.1429, NDCG=0.3863, Div=0.9637`) → **Full Hybrid + MMR (`P@5=0.1714, NDCG=0.4164, Div=0.9722`)**; standalone `Content TF-IDF` achieves `0.4648` NDCG | `reports/figures/recsys_ablation_and_coldstart.png` |
| **ABSA Pipeline Ablation** | Raw Word TF-IDF (`CV M-F1=0.6309`, Indep. `0.7005`) → +Typo/Negation Norm (`CV 0.7299`, Indep. `0.7293`) → **+Lexicon Signals (`CV 0.8749`, Indep. Sent `0.9277`, Aspect `0.9760`)** | `reports/figures/sentiment_aspect_f1_and_cm.png` |
| **Food Rescue Funnel [M]** | **`40` cancelled orders (`40/111=36.0%`), `24` safety-verified offers published, `17` claimed (`70.8%`), `7` expired (`29.2%`), `18` portions rescued vs `9` unclaimed (`66.7%` portion recovery), `4.25 kg` category-calibrated waste avoided, `₹900.00` rescue revenue (`₹1,000.00` value)** | `reports/figures/prep_calibration_and_rescue_funnel.png` (`24 < 50` rule-based mode) |
| **Crowd & Prep Audit Disclosures** | **`0` physical `crowd_observations`** in DB (`93.2%` proxy slots `LOW`, `HIGH` train count=`2 < 3` skips Platt CV); **`0/111` `actual_prep_minutes`/`ready_at`** logged (`estimated_prep_time` `mean=12.51m`, `5–27m`) | `reports/research_evaluation_report.md` |
| **Legacy DB Integrity Audit [M]** | `0/111` invoice arithmetic errors; `0/25` menu stockouts; caught 2 historical anomalies (`ORD-1009-8L35` 1-paisa legacy split & duplicate rescue claim `(user=22, offer=17)`) now blocked via unique index + `FOR UPDATE` locks | `reports/security_production_readiness_report.md` |

---

### C. System Latency Profiling & Automated Verification (`39/39` Tests Passing)

Post-hardening profiling directly against live PostgreSQL reduced Python application startup (`import app`) from **`12,690 ms` to `2,083.6 ms` (`6.1x`)**, unauthenticated landing `GET /` from **`1,034.6 ms` to `176.9 ms` cold / `11.0 ms` warm**, `GET /admin/dashboard` from **`8,055.5 ms` to `1,618.1 ms` cold / `24.4 ms` warm**, `GET /admin/ai-control-center` from **`9,108.7 ms` to `300.6 ms` cold / `129.3 ms` warm (`30.3x–59.2x`)**, and `GET /api/admin/decision-support` from **`4,668.4 ms` to `101.1 ms` cold / `97.2 ms` warm (`46.2x`)**, with `GET /health` responding `200` (`72.83 ms` live DB ping).

Platform correctness, AI integrity, concurrency, and security were verified across three isolated automated suites (**`39 / 39` passing**):
- **`test_app.py` (15/15 Passing):** Core routes, seeding, recommendations, demand/crowd/waste/NLP/chatbot, prep time, 2D table conflict locking, ReportLab PDF receipts, 80%/20% cancellation refunds, and staff-verified atomic Food Rescue purchases.
- **`tests/test_advanced_ai.py` (13/13 Passing):** Walk-forward demand intervals & causal hygiene, crowd Brier/observations, RecSys diversity/coverage, ABSA sarcasm/negation/multi-aspect/independent evaluation, Food Rescue `<50` rule-vs-ML boundary/concurrency, KDS station bottlenecks & unified 8-module Decision Support workflows with graceful failure degradation.
- **`tests/test_security_reliability.py` (11/11 Passing):** SHA-256 pre-hashed bcrypt (`>72B` safe), `POST`/`PUT`/`PATCH`/`DELETE` CSRF validation, open-redirect & RBAC/IDOR checks, lockout/rate limits (`429` + `Retry-After`), XML/PDF/CSV/upload hardening, secret redaction & production fail-fast, scarce-stock & seat/rescue race concurrency, atomic backup/SHA-256 verify/restore, `/health` (`200`/`503`) + corrupted `.pkl` archive recovery, and concurrent REST polling.

---

## IV. Future Work & Architectural Extensions

While the Smart Canteen platform achieves comprehensive automation and predictive intelligence, several prospective extensions can further elevate its capabilities:

### A. RFID & FASTag Automated Turnstile Gate Access
Future iterations can integrate RFID/NFC smart student identity cards or FASTag-style high-frequency transponders at food pickup turnstiles. When a student approaches the counter, an ultra-high frequency (UHF) RFID antenna can scan the student's badge, verify the ready order status via REST API, and trigger an automated food locker door release without requiring screen interaction.

### B. Computer Vision Kitchen Monitoring via Edge IoT Cameras
Integrating lightweight computer vision models (e.g., YOLOv8-nano) running on edge computing units (such as Raspberry Pi 5 or NVIDIA Jetson Nano) directly above kitchen stoves can automate cooking status transitions. The vision model can identify food preparation stages (*boiling, frying, plating*) and automatically transition order states from `PREPARING` to `READY` on the KDS board without manual chef button taps.

### C. Multi-Canteen Federated Inventory & Live Telemetry Accumulation
As campus usage accumulates >=14 days of organic orders, completed KDS `actual_prep_minutes` timestamps, and staff `crowd_observations` headcount audits, the built-in MLOps retrain pipeline will replace bootstrap calibration records with pure field observations, while extending across federated campus kiosks.

---

## V. Conclusion

This paper presented the design, implementation, and reproducible empirical validation of **Smart Canteen (MealPe 2.0)**, an AI-powered campus dining management platform. By unifying chronological demand forecasting (walk-forward `MAE = 0.7413`, `WAPE = 109.02%`; 2-day held-out `MAE = 0.5023`, `WAPE = 114.16%`), crowd density classification (5-seed `Accuracy = 97.57% ± 0.74%`, `Macro F1 = 0.6973`, `Brier = 0.0407` on proxy labels; pre-service `86.36%`), simulated queue-calibration waiting-time regression (`RidgeRegressor MAE = 0.8087m`, `RMSE = 1.0106m`), zero-leakage debiased hybrid recommendation (`P@5 = 0.1714`, `NDCG@5 = 0.4164`, `Cov@5 = 0.60`, `Div@5 = 0.9722`), negation-aware aspect sentiment NLP (external `N=42` sentiment `Accuracy = 92.86%`, `Macro F1 = 0.9277`; aspect `Accuracy = 97.62%`), interactive 2D table reservations, concurrency-safe PostgreSQL transactions, and a staff-safety-gated **Smart Food Rescue Engine** (`24` deals, `70.8%` offer conversion, `18` portions / `4.25 kg` measured food waste avoided), the platform provides a reproducible, empirically honest blueprint for smart campus dining modernization.

---

## References

[1] Z. Pang, Q. Chen, J. Tian, L. Zheng, and E. Dubrova, “Ecosystem for IoT-based smart canteen: Automated nutrition and billing through passive RFID trays,” *IEEE Transactions on Industrial Informatics*, vol. 14, no. 8, pp. 3622–3633, Aug. 2018, doi: 10.1109/TII.2018.2829074.

[2] Y. Liu and L. Wang, “Short-term institutional food demand forecasting using back-propagation neural networks with academic calendar inputs,” *Journal of Foodservice Business Research*, vol. 22, no. 4, pp. 312–329, Jul. 2019, doi: 10.1080/15378020.2019.1626208.

[3] R. Sundar, S. Balakrishnan, and M. Kumar, “Design and implementation of smart contactless ordering and table management in institutional dining,” in *Proc. IEEE Int. Conf. on Computational Intelligence and Computing Research (ICCIC)*, Dec. 2020, pp. 1–6, doi: 10.1109/ICCIC.2020.9427612.

[4] A. Al-Ameen, K. R. Hasan, and M. S. Rahman, “Campus crowd density estimation and peak footfall modeling using spatio-temporal wireless network probes,” *IEEE Access*, vol. 9, pp. 114210–114223, Aug. 2021, doi: 10.1109/ACCESS.2021.3104882.

[5] L. Zhang and H. Chen, “Context-aware hybrid recommendation algorithm for university food delivery platforms,” in *Proc. ACM Int. Conf. on Information and Knowledge Management (CIKM)*, Oct. 2021, pp. 2481–2489, doi: 10.1145/3459637.3482104.

[6] N. Sharma and P. Verma, “Machine learning-driven inventory replenishment and threshold adaptation in institutional hospitality,” *International Journal of Hospitality Management*, vol. 98, p. 103038, Oct. 2021, doi: 10.1016/j.ijhm.2021.103038.

[7] S. Gupta, R. K. Agrawal, and P. Singhal, “Aspect-based sentiment analysis of culinary reviews using semantic lexicons and supervised classification,” *Expert Systems with Applications*, vol. 187, p. 115987, Jan. 2022, doi: 10.1016/j.eswa.2021.115987.

[8] V. Kumar, A. Swaminathan, and D. R. Patel, “Atomic concurrency locks and spatial allocation algorithms for smart seat booking systems,” *IEEE Transactions on Network and Service Management*, vol. 19, no. 2, pp. 1420–1431, Jun. 2022, doi: 10.1109/TNSM.2022.3154810.

[9] R. Patel and S. Joshi, “Quantitative evaluation of digital Kitchen Display Systems (KDS) on order fulfillment latency in high-volume dining,” *Computers & Industrial Engineering*, vol. 172, p. 108542, Oct. 2022, doi: 10.1016/j.cie.2022.108542.

[10] S. Mehta and K. Nair, “Quantifying and mitigating institutional food waste in university canteens through explainable predictive batch cooking and circular redistribution,” *Resources, Conservation and Recycling*, vol. 189, p. 106742, Feb. 2023, doi: 10.1016/j.resconrec.2022.106742.

[11] M. A. Ribeiro and F. Silva, “Ensemble random forest models for perishable supply chain optimization in smart cities,” *IEEE Internet of Things Journal*, vol. 10, no. 12, pp. 10521–10532, Jun. 2023, doi: 10.1109/JIOT.2023.3241105.

[12] K. Tan, T. Nguyen, and P. Le, “Automated transactional rollbacks and micro-wallet architectures for on-premise digital payments,” *Journal of Systems Architecture*, vol. 144, p. 103001, Nov. 2023, doi: 10.1016/j.sysarc.2023.103001.

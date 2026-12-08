# MealPe (Smart Canteen) — Research-Grade Experimental Evaluation & Operational Audit

**Generated:** `2026-12-08T17:22:40` | **Environment:** Python `3.9.13`, scikit-learn `1.6.1`, pandas `2.3.3`, numpy `2.0.2`, scipy `1.13.1`, Flask `3.1.3`, PostgreSQL (`smart_canteen`)  
**Machine-Readable Evidence:** [`reports/research_evaluation_results.json`](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/reports/research_evaluation_results.json), [`reports/model_evaluation_report.json`](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/reports/model_evaluation_report.json)  
**Reproducibility Script:** [`scripts/research_evaluation.py`](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/scripts/research_evaluation.py) & [`ai/train_and_evaluate.py`](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/ai/train_and_evaluate.py)

> **Evidence Integrity Disclosure:** This report separates **(M) Empirically Measured Results** from real database transactions/labeled benchmarks, **(S) Simulated / Rule-Derived Calibration Results** where live field instrumentation is currently absent, and **(F) Proposed Future Work**. Zero metrics, savings, or real-world accuracies are fabricated.

---

## 1. Dataset Documentation & Provenance Audit

All database observations were queried from the active PostgreSQL database (`smart_canteen`) covering **`2026-10-07`** through **`2026-12-08`** (`10` distinct active operating days).

| Module | Data Source & Type | Observations | Date Range | Feature Count & Schema | Missing Values / Drops | Preprocessing | Real vs. Proxy / Synthetic Breakdown |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Demand Forecasting** | Live PostgreSQL (`orders`, `order_items`, `food_items`, `calendar_events`, `seat_bookings`, `coupons`) **[M]** | `111` orders (`40` cancelled excluded) → `71` active orders, `160` lines, `39` clean daily food aggregates → **`250` food×day panel rows** (`25` items × `10` days) | `2026-10-07` to `2026-12-08` (`10` days) | `25`: item meta (`5`), dow cyclical (`4`), calendar/events (`4`), bookings/promos (`3`), causal lags/rolling/trends (`9`) | `0` missing values dropped, `0` non-positive qtys, `0` invalid timestamps, `0` duplicate line merges | Exclude `CANCELLED`; aggregate `(order_date, food_id)`; expand full `25 × 10` active-day panel (0-fill non-ordered dishes); compute strictly causal `t < dt` lags (`lag_1d`, `lag_3d`, `lag_7d`, rolling 3/7/14d) | **`100%` real observed operating days** (`bootstrap_panel_rows = 0`); flagged `LIMITED_REAL_HISTORY` (`10 < 14`-day threshold) |
| **Crowd Density Classification** | Live PostgreSQL (`orders`, `order_items`, `seat_bookings`, `seat_tables`, `calendar_events`, `crowd_observations`) **[M+S-Proxy]** | `220` slot rows (`22` 30-min slots `08:00–19:00` × `10` days) built from `71` non-cancelled orders & `13` seat bookings | `2026-10-07` to `2026-12-08` | `16`: slot time/cyclical (`3`), calendar/events (`6`), realized slot counts/bookings/occupancy/workload (`5`), causal prior slot means (`2`) | **`0` independent physical `crowd_observations`** rows logged (`100%` slots rule-labeled) | Aggregate non-cancelled orders into 30-min buckets; compute prior-day causal averages strictly after each date; label via `_density_score_to_label(ord*1.4 + port*0.5 + bk*0.35)` | Inputs from real DB transactions, **labels `100%` proxy-rule derived** (`LOW=205`, `MED=7`, `HIGH=3`, `V.HIGH=5`; zero independent headcounts) |
| **Waiting-Time & Kitchen Prep** | Queueing calibration generator (`seed=42`) **[S]** + PostgreSQL telemetry audit **[M]** | **`0` observed completed orders** with `actual_prep_minutes` or `ready_at`; `240` simulated calibration rows (`192` train / `48` test) | Real DB quoted ETAs `2026-10-07`..`2026-12-08`; calibration deterministic | `20`: recipe complexity (`6`), causal dish mean (`1`), queue/station concurrency (`3`), priority/time/calendar/crowd/demand (`10`) | `111/111` (`100%`) NULL `actual_prep_minutes`, `111/111` NULL `ready_at`; `103/111` NULL `preparing_at`; `0/111` NULL `estimated_prep_time` | Chronological extraction filters `1.5..60` mins when timestamps exist; fallback generates deterministic `seed=42` queueing-formula samples with `Normal(0,1)` noise | **`0` real field prep durations; `240` simulated queue calibration rows** (`source = queue_calibration_fallback`) |
| **Hybrid Recommendation** | Live PostgreSQL (`orders`, `order_items`, `food_items`, `food_categories`, `users`, `feedback`) **[M]** | `25` orderable dishes (`0` out-of-stock), `71` non-cancelled orders, `7` users with `>=2` orders, `11` total ordering users | `2026-10-07` to `2026-12-08` | Item TF-IDF over name, category, ingredients, desc, spice, veg, price tier; `User × Food` feedback-weighted matrix + TruncatedSVD + MMR | **`0` live rows** in `recommendation_interactions`; `8` DB feedback records linked via `order_id` | Filter `is_available=1 AND stock_quantity>0`; simultaneous leave-last-order-out holdout + causal `< holdout_dt` line filtering; log+IDF debiasing | **`100%` real DB transactions & catalog** (`0` synthetic users/orders) |
| **Aspect Sentiment (ABSA)** | Curated labeled benchmarks (`sentiment_eval_benchmark.json`, `sentiment_independent_eval.json`) + Live DB (`feedback`) **[M]** | Primary: **`138`** (`110` tr / `28` te); Independent external: **`42`** (`6×7` aspects, `14×3` sentiments); Live DB: **`8`** (`7` English, `1` gibberish) | Curated benchmark static JSON; DB `2026-10-08`..`2026-10-23` | Word TF-IDF `(1,2)`, char-wb TF-IDF `(3,5)`, custom 12-dim negation-aware `LexiconSignalTransformer` | `0` nulls in JSON datasets; `1/8` DB review `'wgdjwvdwh'` flagged as low-signal gibberish (`General`) | Contraction expansion, typo/elongation lookup + difflib fuzzy match, idiom phrases, 3-token resettable negation window (`not_*`) on clause delimiters | **Curated human-labeled JSON benchmarks** (`138 + 42`); live DB reviews (`8`) have no external gold aspect labels |
| **Food Rescue Funnel** | Live PostgreSQL (`food_rescue_offers`, `orders`, `food_items`, `food_categories`) **[M]** | `40` cancelled orders; `24` safety-verified offers (`17` claimed, `7` expired); `18` `RESCUE` orders | `2026-10-09` to `2026-12-08` | Price, category portion weights (`0.15..0.45 kg`), expiry window (`35..50m`), strategy variant, status | `0` unverified (`pending_safety=0`, `discarded=0`); `1` legacy dup offer `(user 22, offer 17)`; `1` legacy fee rounding row (`ORD-1009-8L35`) | `EXPIRED` sync on active window; measured waste computed strictly on `safety_verified=1 AND quantity_claimed > 0` | **`100%` real DB rescue records** (`24 < 50` ML threshold → transparent rule-based posterior active) |

---

## 2. Model Comparison & Multi-Seed Reproducibility Results

All stochastic models were evaluated across **5 fixed random seeds** (`SEEDS = [7, 21, 42, 77, 99]`) and reported as **Mean ± Std** alongside single canonical `seed=42` metrics in [`reports/model_evaluation_report.json`](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/reports/model_evaluation_report.json).

### 2.1 Daily Demand Forecasting **[M — 100% Real Operating Days, `N=250` Panel Rows]**
- **Split:** Chronological `6` train days (`2026-10-07`..`2026-10-22`, `150` rows) / `2` validation days (`2026-10-23`, `2026-11-04`, `50` rows) / `2` held-out test days (`2026-11-10`, `2026-12-08`, `50` rows) + expanding **5-fold Walk-Forward** over trailing operating days.
- **Note:** `XGBRegressor` skipped (`xgboost` package not installed in active Python `3.9.13` environment).

| Model | Features | Held-Out Test MAE | Held-Out Test RMSE | Held-Out Test R² | Held-Out Test WAPE (%) | Walk-Forward MAE | Walk-Forward RMSE | Walk-Forward WAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Per-Item Mean Baseline | 1 | `0.4733 ± 0.0000` | `1.4322 ± 0.0000` | `0.4667 ± 0.0000` | `107.58 ± 0.00` | `0.9511 ± 0.0000` | `1.8984 ± 0.0000` | `139.86 ± 0.00` |
| Baseline RandomForestRegressor (Legacy Static) | 5 | `0.5209 ± 0.0092` | `1.4969 ± 0.0227` | `0.4174 ± 0.0177` | `118.38 ± 2.08` | `1.0255 ± 0.0081` | `2.3112 ± 0.0114` | `150.81 ± 1.19` |
| RandomForestRegressor (Full) | 25 | `0.8053 ± 0.0601` | `1.5923 ± 0.0337` | `0.3405 ± 0.0278` | `183.01 ± 13.66` | `0.8797 ± 0.0237` | `1.7774 ± 0.0131` | `129.37 ± 3.49` |
| GradientBoostingRegressor (Full) | 25 | `0.9222 ± 0.0817` | `1.7734 ± 0.0214` | `0.1822 ± 0.0198` | `209.60 ± 18.57` | `0.8524 ± 0.0218` | `1.6374 ± 0.0146` | `125.35 ± 3.21` |
| **HistGradientBoostingRegressor (Selected)** | **25** | **`0.5023 ± 0.0000`** | `1.6553 ± 0.0000` | `0.2876 ± 0.0000` | `114.16 ± 0.00` | **`0.7413 ± 0.0000`** | `1.6692 ± 0.0000` | **`109.02 ± 0.00`** |

**Interpretation:** Under multi-fold expanding walk-forward evaluation, regularized `HistGradientBoostingRegressor` (`max_iter=80, lr=0.04, max_depth=3, l2_regularization=1.0, min_samples_leaf=10`) achieves the lowest walk-forward error (`MAE = 0.7413`, `WAPE = 109.02%`, zero seed variance) vs both Legacy RF (`1.0255`, `150.81%`) and Naive Mean (`0.9511`, `139.86%`). However, on the 2-day held-out slice (`11-10` had `2` units, `12-08` had `20` units concentrated in `Masala Dosa` and `Cold Coffee`), tree models under-predict session bursts (`R² = 0.2876` < Naive Mean `0.4667`).

![Demand Model Comparison, Feature Ablation, and OOS Daily Error](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/reports/figures/demand_evaluation_and_ablation.png)

---

### 2.2 Crowd Density Classification **[S-Proxy Labels over Real Orders, `N=220` Slots]**
- **Split:** Chronological day-grouped holdout: `7` train days (`154` slots: `LOW=148, MEDIUM=2, HIGH=2, VERY HIGH=2`) vs `3` test days (`66` slots: `LOW=57, MEDIUM=5, HIGH=1, VERY HIGH=3`).
- **Calibration Discovery:** Because `HIGH`/`MEDIUM`/`VERY HIGH` each contain only `2` samples in the `7`-day training window (`< 3`), `CalibratedClassifierCV` safely skipped Platt sigmoid scaling; thus calibrated and uncalibrated GBC report identical holdout scores until additional peak-day training data accumulates.

| Model | Accuracy | Precision (W) | Recall (W) | F1 (Weighted) | Macro F1 | Brier Score ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline RF (6 Legacy Features) | `0.8333 ± 0.0000` | `0.7422 ± 0.0000` | `0.8333 ± 0.0000` | `0.7851 ± 0.0000` | `0.2273 ± 0.0000` | `0.3029 ± 0.0048` |
| HistGradientBoostingClassifier (16 Feats) | `0.8030 ± 0.0000` | `0.7383 ± 0.0000` | `0.8030 ± 0.0000` | `0.7693 ± 0.0000` | `0.2227 ± 0.0000` | `0.3333 ± 0.0000` |
| RandomForest (16 Feats, balanced_subsample) | `0.9030 ± 0.0074` | `0.8219 ± 0.0060` | `0.9030 ± 0.0074` | `0.8595 ± 0.0078` | `0.4667 ± 0.0255` | `0.0962 ± 0.0048` |
| LogisticRegression (Scaled Balanced, 16 Feats) | `0.9091 ± 0.0000` | `0.8449 ± 0.0000` | `0.9091 ± 0.0000` | `0.8748 ± 0.0000` | `0.5749 ± 0.0000` | `0.1171 ± 0.0000` |
| GradientBoostingClassifier (Uncalibrated, 16 Feats) | `0.9757 ± 0.0074` | `0.9722 ± 0.0000` | `0.9757 ± 0.0074` | `0.9725 ± 0.0045` | `0.6973 ± 0.0245` | `0.0407 ± 0.0099` |
| **Calibrated GradientBoostingClassifier (Final)** | **`0.9757 ± 0.0074`** *(seed42: `0.9848`)* | **`0.9722 ± 0.0000`** | **`0.9757 ± 0.0074`** | **`0.9725 ± 0.0045`** *(seed42: `0.9780`)* | **`0.6973 ± 0.0245`** *(seed42: `0.7273`)* | **`0.0407 ± 0.0099`** *(seed42: `0.0303`)* |

**Test Confusion Matrix (`seed=42`, Rows = True Proxy Label, Cols = Predicted `[LOW, MED, HIGH, V.HIGH]`):**  
- **Legacy Baseline RF:** `[[55, 1, 0, 1], [5, 0, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0]]` (`0/9` peak/medium slots recalled)  
- **Improved GBC:** `[[57, 0, 0, 0], [0, 5, 0, 0], [0, 1, 0, 0], [0, 0, 0, 3]]` (`5/5` MEDIUM, `3/3` VERY HIGH recalled; `1` HIGH misclassified as MEDIUM)

![Crowd Classification Comparison and Confusion Matrices](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/reports/figures/crowd_comparison_and_cm.png)

---

### 2.3 Waiting-Time & Kitchen Preparation Prediction **[S — Simulated Queue Calibration (`0` Observed Timestamps)]**
- **Explicit Scope Warning:** Because `0` orders in PostgreSQL have `actual_prep_minutes` or `ready_at` completion timestamps, **`observed_validation.supported = False`**. All metrics below reflect `240` deterministic simulated queue-calibration records (`192` train / `48` test) measuring fidelity to the queue model rather than real stopwatch kitchen completion times.

| Model (Simulated Calibration Set, N=240) | MAE (mins) ↓ | RMSE (mins) ↓ | R² ↑ |
| :--- | :---: | :---: | :---: |
| Legacy Queue Heuristic | `3.3815 ± 0.0000` | `3.9641 ± 0.0000` | `0.6102 ± 0.0000` |
| **RidgeRegressor (`alpha=5.0`, Selected)** | **`0.8087 ± 0.0000`** | **`1.0106 ± 0.0000`** | **`0.9747 ± 0.0000`** |
| GradientBoostingRegressor | `1.1032 ± 0.0024` | `1.3270 ± 0.0036` | `0.9563 ± 0.0002` |
| HistGradientBoostingRegressor | `1.1561 ± 0.0000` | `1.3831 ± 0.0000` | `0.9526 ± 0.0000` |
| RandomForestRegressor | `1.5058 ± 0.0210` | `1.8320 ± 0.0293` | `0.9167 ± 0.0026` |

---

### 2.4 Hybrid Food Recommendation (`K = 3, 5, 10`) **[M — Zero-Leakage Causal Holdout]**
Evaluated across `7` eligible repeat users (simultaneous leave-last-order-out with strict `created_at < holdout_dt` filtering), `3` sparse users (`1–3` training orders), and `11` zero-history cold-start first orders against `25` orderable menu items:

| Cutoff K | Model / Slice | Precision@K | Recall@K | NDCG@K | Coverage@K | Diversity@K | Novelty@K |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **K=3** | Train-Only Popularity Baseline (N=7) | `0.1429` | `0.2857` | `0.2857` | `0.1200` | `0.9772` | `0.4762` |
| **K=3** | **Debiased Hybrid + MMR (Repeat N=7)** | **`0.1905`** | **`0.3333`** | **`0.3528`** | **`0.5200`** | `0.9748` | `0.2381` |
| **K=3** | Hybrid Cold-Start (First Order N=11 vs Pop) | `0.1212` *(Pop `0.0909`)* | `0.3182` | `0.1642` *(Pop `0.2170`)* | `0.2400` | `0.9767` | — |
| **K=5** | Train-Only Popularity Baseline (N=7) | `0.0857` | `0.2857` | `0.2857` | `0.2000` | `0.9701` | `0.5714` |
| **K=5** | **Debiased Hybrid + MMR (Repeat N=7)** | **`0.1714`** | **`0.4524`** | **`0.4164`** | **`0.6000`** | **`0.9722`** | `0.3429` |
| **K=5** | Hybrid Sparse Slice (N=3) | `0.1333` | `0.2222` | `0.2169` | — | — | — |
| **K=5** | Hybrid Cold-Start (First Order N=11 vs Pop) | **`0.1091`** *(Pop `0.0727`)* | `0.4545` | `0.2274` *(Pop `0.2561`)* | `0.5200` | `0.9616` | — |
| **K=10** | Train-Only Popularity Baseline (N=7) | `0.0571` | `0.3333` | `0.3069` | `0.4000` | `0.9707` | `0.6571` |
| **K=10** | **Debiased Hybrid + MMR (Repeat N=7)** | **`0.1143`** | **`0.6429`** | **`0.4826`** | **`0.8000`** | `0.9657` | `0.5571` |

**Note:** While Cold-Start improves `Precision@5` (`+50%` relative: `0.1091` vs `0.0727`) and reaches `52%` catalog coverage, Popularity retains slightly higher Cold-Start `NDCG@5` (`0.2561` vs `0.2274`) because top popular bestsellers (`Masala Dosa`, `Vada Pav`) dominate initial student exploration.

---

### 2.5 Aspect-Based Sentiment Analysis (7 Aspects, Multi-Seed & External Validation) **[M]**

#### A. Multi-Seed 80/20 Stratified Holdout (`N=28` test / `138` total, 5 Seeds `[7, 21, 42, 77, 99]`) & Single `seed=42` Benchmarks
- **Transformer Non-Selection Justification:** `transformers`/`torch` are not installed, and `N=138` (`<500` threshold) would risk severe parameter overfitting compared to balanced Word+Char TF-IDF + Lexicon classifiers (`<2 ms`/review CPU latency).

| Benchmark / Model | Sent Accuracy | Sent Weighted F1 | Sent Macro F1 | Aspect Accuracy | Aspect Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **5-Seed Holdout:** Legacy Keyword Baseline | `0.7214 ± 0.0614` | `0.7248 ± 0.0584` | `0.7179 ± 0.0585` | `0.9071 ± 0.0663` | `0.9022 ± 0.0750` |
| **5-Seed Holdout:** Word+Char TF-IDF + Lexicon + LinearSVC (Cal.) | `0.8857 ± 0.0417` | `0.8864 ± 0.0408` | `0.8872 ± 0.0410` | `0.8714 ± 0.0286` | `0.8718 ± 0.0330` |
| **5-Seed Holdout:** Word+Char TF-IDF + Lexicon + LogReg (Balanced) | **`0.9000 ± 0.0474`** | **`0.9005 ± 0.0469`** | **`0.9013 ± 0.0489`** | `0.8643 ± 0.0268` | `0.8641 ± 0.0300` |
| **Canonical (`seed=42`, N=28):** LogReg (`5-Fold CV M-F1 = 0.8635`) | `0.9643` | `0.9643` | `0.9683` | `0.8929` | `0.8759` |
| **Independent Manual Test (`N=42`, External):** Baseline Keyword | — | `0.8311` | `0.8311` | — | `0.9536` |
| **Independent Manual Test (`N=42`, External):** **Improved LogReg** | **`0.9286`** | **`0.9277`** | **`0.9277`** | **`0.9762`** | **`0.9760`** |

#### B. Aspect-Wise Precision, Recall & F1-Score Across All Seven MealPe Aspects

| Aspect | Holdout (`N=28`) Asp P | Holdout Asp R | Holdout Asp F1 | Holdout Sent Acc | Indep. (`N=42`) Asp P | Indep. Asp R | Indep. Asp F1 | Indep. Sent Acc (Support) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Taste** | `1.0000` | `0.7500` | `0.8571` | `1.0000` (`n=4`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`n=6`) |
| **Price** | `0.6667` | `0.6667` | `0.6667` | `1.0000` (`n=3`) | `0.8571` | `1.0000` | `0.9231` | `1.0000` (`n=6`) |
| **Waiting Time** | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`n=4`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`n=6`) |
| **Quality** | `0.7500` | `0.7500` | `0.7500` | `1.0000` (`n=4`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`n=6`) |
| **Cleanliness** | `1.0000` | `1.0000` | `1.0000` | `0.8333` (`n=6`) | `1.0000` | `1.0000` | `1.0000` | `0.8333` (`n=6`) |
| **Service** | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`n=4`) | `1.0000` | `1.0000` | `1.0000` | `0.6667` (`n=6`) |
| **Quantity** | `0.7500` | `1.0000` | `0.8571` | `1.0000` (`n=3`) | `1.0000` | `0.8333` | `0.9091` | `1.0000` (`n=6`) |

#### C. Confusion Matrices (`Independent N=42`, Zero Overlap With Training Set)
- **Sentiment 3×3 (`[POSITIVE, NEUTRAL, NEGATIVE]`):** `[[14, 0, 0], [3, 11, 0], [0, 0, 14]]` (`100%` recall on POSITIVE & NEGATIVE; `3/14` subtle NEUTRAL rows predicted POSITIVE — e.g. `"polite enough"`, `"kept quiet"`).
- **7-Aspect 7×7 (`[Taste, Price, Waiting, Quality, Cleanliness, Service, Quantity]`):** Diagonal `[6, 6, 6, 6, 6, 6, 5]` with `1` single off-diagonal error (`Quantity` predicted as `Price` for `"Standard two piece serving matching the menu description"`).

![Aspect-Wise Metrics, Component Ablation, and Sentiment/Aspect Confusion Matrices](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/reports/figures/sentiment_aspect_f1_and_cm.png)

---

### 2.6 Food Rescue Conversion & Measured Waste Avoided **[M — Live PostgreSQL]**

| Metric | Live Measured Value | Calculation / Governance Method |
| :--- | :---: | :--- |
| **Cancelled Orders / Total Orders** | **`40 / 111` (`36.0%`)** | All `order_status = 'CANCELLED'` records in DB (`26` with fee/refund, `14` zero fee/refund) |
| **Published Offers / Claimed / Expired** | **`24` / `17` / `7`** | `100%` staff safety-verified (`pending_safety=0`, `discarded=0`) |
| **Offer Claim Conversion Rate** | **`70.8%`** *(Expiry: `29.2%`)* | `17 / 24` published offers claimed before adaptive expiry (`35–50m`) |
| **Rescued Portions vs Unclaimed** | **`18` rescued / `9` unclaimed** | Portion recovery rate: **`66.7%`** (`18 / 27` total offered portions) |
| **Measured Food Waste Avoided** | **`4.25 kg`** | Strictly over claimed verified portions using category weights (`Main 0.40kg, Combos 0.45kg, Breakfast/Snacks/Bev 0.25kg, Desserts 0.15kg`; expired excluded) |
| **Rescue Revenue vs Retail Value Saved** | **`₹900.00` / `₹1,000.00`** | Enforced mandatory `10%` rescue discount; total cancellation fees `₹455.29`, refunds `₹2,147.80` |
| **Prediction Estimator Mode** | **`rule_based_beta_binomial`** | `24 < 50` finalized sample ML threshold (`minority=7/8`), transparently blocking premature ML classifier activation |

---

## 3. Systematic Ablation Studies

### 3.1 Demand Forecasting Feature Ablation (`HistGradientBoostingRegressor`, 5 Seeds)
| Feature Subset | Features | Held-Out Test MAE ↓ | Held-Out RMSE ↓ | Held-Out R² ↑ | Held-Out WAPE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A. Static Baseline | 5 | `0.6084` | `1.6891` | `0.2583` | `138.27%` |
| B. Static + Causal Lags & Rolling | 14 | `0.5707` | `1.7475` | `0.2061` | `129.70%` |
| C. Menu + Calendar + Events + Bookings + Promo | 16 | `0.5678` | **`1.5719`** | **`0.3576`** | `129.06%` |
| D. Full Feature Set (+ All Lags & Trends) | 25 | **`0.5023`** | `1.6553` | `0.2876` | **`114.16%`** |

### 3.2 Crowd Density Ablation (`GradientBoostingClassifier`, 5 Seeds)
| Variant | Features | Accuracy | Weighted F1 | Macro F1 | Brier ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A. Legacy Schedule + Bookings Only (RF) | 6 | `0.8333` | `0.7851` | `0.2273` | `0.3333` |
| B. Advance Pre-Service Signals Only (No current-slot orders) | 12 | `0.8636` | `0.8004` | `0.2317` | `0.2751 ± 0.0012` |
| C. Full 16 Features (+ Live slot orders/workload/queue) | 16 | **`0.9757 ± 0.0074`** | **`0.9725 ± 0.0045`** | **`0.6973 ± 0.0245`** | **`0.0407 ± 0.0099`** |

**Insight:** Removing concurrent realized order counts (`B`, pre-service advance check) drops `Macro F1` from `0.6973` to `0.2317` (`0` peak slots detected ahead of time) because seat bookings alone cover few days (`13` total bookings across `10` days).

### 3.3 Kitchen Prep-Time Feature Ablation (`RidgeRegressor`, Simulated Queue Calibration)
| Feature Subset | Features | MAE (mins) ↓ | RMSE (mins) ↓ | R² ↑ |
| :--- | :---: | :---: | :---: | :---: |
| A. Recipe Complexity Only | 6 | `4.744` | `5.523` | `0.2433` |
| B. + Kitchen & Station Queue Concurrency | 10 | `1.134` | `1.440` | `0.9485` |
| C. + Priority, Peak Timing, Bookings & Crowd/Demand Signals | 20 | **`0.809`** | **`1.011`** | **`0.9747`** |

### 3.4 Recommendation Component Ablation (`K=5`, Causal Leave-Last-Order-Out `N=7`)
| Variant | Precision@5 | Recall@5 | NDCG@5 | Coverage@5 | Diversity@5 | Novelty@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularity Baseline | `0.0857` | `0.2857` | `0.2857` | `0.2000` | `0.9701` | **`0.5714`** |
| Content TF-IDF Only | **`0.2000`** | `0.5000` | **`0.4648`** | `0.6400` | `0.9445` | `0.3429` |
| CF + SVD Only | `0.1714` | **`0.5476`** | `0.4520` | **`0.7600`** | `0.9638` | `0.3429` |
| Hybrid Without MMR | `0.1429` | `0.3810` | `0.3863` | `0.6800` | `0.9637` | `0.3429` |
| **Full Hybrid + MMR** | `0.1714` | `0.4524` | `0.4164` | `0.6000` | **`0.9722`** | `0.3429` |

**Insight:** Enabling MMR raises intra-list diversity (`0.9637 → 0.9722`, highest overall) while recovering ranking accuracy over `Hybrid Without MMR` (`NDCG@5: 0.3863 → 0.4164`, `P@5: 0.1429 → 0.1714`). `Content TF-IDF Only` edges the composite score on the `7` repeat users because users re-ordered closely related ingredients.

### 3.5 Aspect-Sentiment NLP Ablation (`LogReg Balanced`, `seed=42`)
| Pipeline Stage | 5-Fold CV Sent M-F1 (`N=138`) | Indep. (`N=42`) Sent Acc | Indep. Sent M-F1 | Indep. Aspect Acc | Indep. Aspect M-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Raw Text + Word TF-IDF `(1,2)` Only | `0.6309` | `0.7143` | `0.7005` | `0.9286` | `0.9282` |
| 2. + Typo/Elongation & Negation/Idiom Norm | `0.7299` | `0.7381` | `0.7293` | `0.9048` | `0.9058` |
| 3. + Character-wb N-grams `(3,5)` | `0.6905` | `0.7381` | `0.7293` | `0.9286` | `0.9298` |
| 4. **+ Negation-Aware Lexicon Signals (Full)** | **`0.8749`** | **`0.9286`** | **`0.9277`** | **`0.9762`** | **`0.9760`** |

**Insight:** Preprocessing normalization alone boosts 5-fold CV `Sentiment Macro-F1` by `+9.90 pts` (`0.6309 → 0.7299`), and adding `LexiconSignalTransformer` drives the decisive leap (`+18.44 pts` CV `0.6905 → 0.8749`, `+19.84 pts` Independent `0.7293 → 0.9277`).

---

## 4. Operational Evaluation & Error Analysis **[M — Live Database Audit]**

![Prep Calibration vs Food Rescue Operational Funnel](file:///C:/Users/prana/.gemini/antigravity/scratch/smart_canteen/reports/figures/prep_calibration_and_rescue_funnel.png)

1. **Actual vs. Predicted Daily Demand (Out-of-Sample Dates):**
   - Validation `2026-10-23`: Actual `1` portion vs Predicted `6.6` (`-5.61`, low single-test session).
   - Validation `2026-11-04`: Actual `61` portions vs Predicted `24.3` (`+36.69` under-forecast, `60.1%` day WAPE — dense batch test session).
   - Held-out `2026-11-10`: Actual `2` portions vs Predicted `6.1` (`-4.14`, `207.0%` WAPE).
   - Held-out `2026-12-08`: Actual `20` portions vs Predicted `5.9` (`+14.14` under-forecast, `70.7%` WAPE — concentrated `10` units each of `Masala Dosa` and `Cold Coffee`).
2. **Actual vs. Predicted Waiting Time & Preparation Delays:**
   - **Telemetry Gap:** `0/111` orders store `actual_prep_minutes` or `ready_at`; only `8/111` store `preparing_at`, and `111/111` store quoted `estimated_prep_time` (`min=5m, max=27m, mean=12.51m`). Therefore real-world ETA MAE/RMSE cannot yet be measured without KDS completion timestamp logging.
   - `5` orders remain in `PREPARING` and `5` in `READY` awaiting final counter handover completion.
3. **Stockout Events & Perishability:**
   - Live catalog shows `0/25` out-of-stock dishes (`min_stock=30, max_stock=197`), `0/15` depleted or below-threshold ingredients (`min_threshold`), and `5/15` perishable ingredients with `<=3` day shelf life (`Milk 2d`, `Batter 3d`, `Paneer 3d`, `Bread 3d`, etc.). Note: low historical inventory transactions (`33`: `32 USAGE`, `1 PURCHASE`) reflect partial recipe logging prior to atomic BOM enforcement.
4. **Order Financial Integrity & Legacy Discrepancies Caught by Audit:**
   - `0/111` orders have invoice arithmetic errors (`total_amount - discount_amount + tax_amount == final_amount`).
   - **2 Legacy Edge Cases Audited (Prior to Upgrade):** (i) Order `ORD-1009-8L35` (`id=35`, `final=₹236.25`) carries legacy 10%/90% rounded settlement (`fee=₹23.62`, `refund=₹212.62`, `1` paisa rounding delta); (ii) `student_id=22` claimed `rescue_offer_id=17` twice (`RESCUE-1104-D087`, `RESCUE-1104-8EA5`) before the unique partial index + `FOR UPDATE` locks were deployed in the security/DB upgrade (`test_07` & `test_08` verified zero post-upgrade duplicate claims).
5. **Sentiment Misclassification Error Analysis:**
   - Holdout `seed=42` (`4/28`): Mixed-clause sentence (`"Biryani spice was flavorful however rice quality felt slightly overcooked"` -> Aspect `Taste` vs `Quality`), one `"Plates were washed cleanly..."` false-negative on clean token interaction, `"Costly sandwich without enough cheese filling..."` (`Price` vs `Quantity`), and `"Undercooked rice..."` (`Quality` vs `Price`).
   - Independent `N=42` (`4/42`): `3/4` errors were polite/neutral wording misclassified as `POSITIVE` (`"polite enough"`, `"kept quiet and processed as expected"`, `"cluttered... though floor was clean"`), and `1` `Quantity→Price` overlap (`"Standard two piece serving..."`).

---

## 5. Limitations & Proposed Future Work

### Honest Limitations (Current Measured State)
1. **Small Longitudinal History (`10` days):** High session-to-session order variance limits `R²` (`0.2876`) despite lower walk-forward `MAE`/`WAPE`.
2. **Proxy Labels for Crowd Classification:** `0` physical `crowd_observations` entries exist; high proxy accuracy (`97.57%`) reflects fit to `_density_score_to_label` rather than ground-truth headcount sensors.
3. **Simulated Prep-Time Target (`0` Observed Completion Logs):** Ridge regression (`0.809m MAE`) validates linear learnability over the queueing formula (`[S]`), not true kitchen stove variance.
4. **Sparsity in Offline RecSys (`N=7` repeat, `N=11` cold-start) & `0` Click Telemetry:** Small user sample causes single-user swaps to move `@5` metrics noticeably.
5. **Rule-Based Food Rescue Estimator (`24 < 50` Offers):** Insufficient expired/claimed history to unlock supervised Logistic Regression cleanly.

### Proposed Future Work **[F]**
- Collect `>= 14–30` days of natural campus operations with staff KDS `ready_at` completion scans (activating live observed prep-time regression & delay probability) and `crowd_observations` headcount audits (decoupling crowd labels from transactional proxies).
- Accumulate `>= 50` finalized Food Rescue deals to transition automatically to the chronologically validated LogisticRegression claim predictor.
- Wire live frontend telemetry (`/api/recommendations/interact`) across student menu impressions/clicks to grow offline RecSys sample sizes, and add passive edge/RFID turnstile timing if hardware budget permits.

---

## 6. Reproducible Commands

```bash
# 1. Regenerate canonical model artifacts & summary report
python ai/train_and_evaluate.py

# 2. Run 5-seed stability, all-module ablations, operational audit & 300-DPI figures
python scripts/research_evaluation.py

# 3. Verify complete functional, AI, and security/concurrency test suites (39 tests total)
python -m unittest test_app.py -v
python -m unittest tests/test_advanced_ai.py -v
python -m unittest tests/test_security_reliability.py -v
```

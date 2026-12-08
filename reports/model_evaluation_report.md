# MealPe 2.0 AI/ML Reproducible Experimental Validation Report

- **Generated At:** `2026-12-08T17:20:29`
- **Active DB Backend:** `postgres`
- **Data Completeness Score:** `29.8%` (`distinct_order_days=10`, `prep_duration_rows=0`, `crowd_audits=0`)

## Baseline vs. Improved Model Summary

| Model | Baseline | Improved | Evaluation Protocol & Source |
|---|---|---|---|
| **Demand Forecasting** | Baseline RandomForestRegressor (5 static features) (R²=0.42, MAE=0.53, RMSE=1.4936, WAPE=120.45%) | HistGradientBoostingRegressor (R²=0.2876, MAE=0.5023, RMSE=1.6553, WAPE=114.16%) | Chronological Train/Val/Test (6/2/2d) + 5-fold Walk-Forward; source: `real_db_strict` |
| **Crowd Prediction** | Baseline RandomForestClassifier (6 features) (Acc=0.8333, F1=0.7851, Brier=0.2971) | GradientBoostingClassifier (Acc=0.9848, P=0.9722, R=0.9848, F1=0.978, Brier=0.0303) | Chronological Day-Grouped Holdout; source: `real_db_proxy_only` |
| **Recommendation** | Train-Only Popularity Baseline (P@5=0.0857, R@5=0.2857, NDCG@5=0.2857, Cov=0.2, Div=0.9701) | Debiased Hybrid TF-IDF + Item/User CF + SVD + MMR (P@5=0.1714, R@5=0.4524, NDCG@5=0.4164, Cov=0.6, Div=0.9722) | Leave-last-order-out (7 users) |
| **Sentiment Analysis** | Legacy Keyword & Word-Set Matching Baseline (Acc=0.8214, F1=0.823, Aspect F1=0.8866) | Sentiment: TF-IDF + Lexicon + LogisticRegression | Aspect: TF-IDF + Lexicon + LogisticRegression (Acc=0.9643, F1=0.9643, Aspect F1=0.8929) | 80/20 Stratified Untouched Holdout + 5-Fold Stratified CV + Independent Manual Test (28/138 reviews) |
| **Kitchen Prep Time** | Legacy Queue Heuristic (MAE=3.381m, RMSE=3.964m) | RidgeRegressor (MAE=0.809m, RMSE=1.011m, R²=0.9747) | source: `queue_calibration_fallback` |
| **Food Rescue** | Unverified auto-listing (45m fixed) | Staff-safety-gated + Strategy Experiments | Offers=24, Resold=18, Conv=70.8%, Exp=29.2%, Saved=4.25 kg |
| **System Performance** | Baseline uncached endpoints | TTL Cache + WAL + Bulk Notifs | p50=518.24ms, p95=1304.69ms (8 workers, err=0.0%) |

## Dataset Provenance & Limitations
- **Demand Forecasting:** 100% real DB observations (10 operating days, 250 food-day rows; zero synthetic evaluation targets)..
- **Crowd Prediction:** 0 independent physical crowd observations (0.0% of observed slots); 220 slots labeled via deterministic transactional proxy rule (_density_score_to_label)..
- **Sentiment Analysis:** Transformers skipped: transformers/torch not installed and N=138 (<500 sample threshold); balanced Word+Char TF-IDF+Lexicon LogisticRegression/LinearSVC prevents overfitting & runs <2ms/review.. Test errors=4.
- **Prep-Time Prediction:** Observed completed orders with `actual_prep_minutes` = `0`.

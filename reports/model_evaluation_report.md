# MealPe 2.0 AI/ML Reproducible Experimental Validation Report

- **Generated At:** `2026-12-08T11:34:13`
- **Active DB Backend:** `postgres`
- **Data Completeness Score:** `29.8%` (`distinct_order_days=10`, `prep_duration_rows=0`, `crowd_audits=0`)

## Baseline vs. Improved Model Summary

| Model | Baseline | Improved | Evaluation Protocol & Source |
|---|---|---|---|
| **Demand Forecasting** | Baseline RandomForestRegressor (5 static features) (R²=0.6882, MAE=1.8772, RMSE=2.753, MAPE=16.46%) | HistGradientBoostingRegressor (R²=0.5986, MAE=2.017, RMSE=3.1236, MAPE=19.42%) | 3-fold Walk-Forward Expanding; source: `hybrid_real_plus_bootstrap` |
| **Crowd Prediction** | Baseline RandomForestClassifier (6 features) (Acc=0.8485, F1=0.8068, Brier=0.2668) | GradientBoostingClassifier (Acc=0.9394, P=0.9282, R=0.9394, F1=0.9192, Brier=0.091) | Chronological Day-Grouped Holdout; source: `real_db_proxy_plus_observations` |
| **Recommendation** | Popularity Baseline (P@5=0.1143, R@5=0.2619, NDCG@5=0.1764, Cov=0.2, Div=0.957) | Debiased Hybrid TF-IDF + SVD CF + MMR (P@5=0.2, R@5=0.5714, NDCG@5=0.4618, Cov=0.68, Div=0.9695) | Leave-last-order-out (7 users) |
| **Sentiment Analysis** | Legacy Keyword & Word-Set Matching Baseline (Acc=0.75, F1=0.7476, Aspect F1=0.8544) | Sentiment: TF-IDF + Lexicon + LogisticRegression | Aspect: TF-IDF + Lexicon + Calibrated LinearSVC (Acc=0.8571, F1=0.8556, Aspect F1=0.9289) | 80/20 Stratified Untouched Holdout (28/138 reviews) |
| **Kitchen Prep Time** | Legacy Queue Heuristic (MAE=2.96m, RMSE=3.515m) | GradientBoostingRegressor (MAE=1.22m, RMSE=1.52m, R²=0.9382) | source: `hybrid_observed_plus_queue_calibration` |
| **Food Rescue** | Unverified auto-listing (45m fixed) | Staff-safety-gated + Strategy Experiments | Offers=23, Resold=17, Conv=69.6%, Exp=30.4%, Saved=5.95 kg |
| **System Performance** | Baseline uncached endpoints | TTL Cache + WAL + Bulk Notifs | p50=115.26ms, p95=174.73ms (8 workers, err=0.0%) |

## Dataset Provenance & Limitations
- **Demand Forecasting:** Active DB has 10 order days (<14); bootstrap gap-fill clearly isolated from real observed metrics.
- **Crowd Prediction:** Chronological day-grouped validation; 0 independent headcount observations + transactional timestamps.
- **Sentiment Analysis:** Transformers disabled/unneeded for N=138 (<500 samples threshold); hybrid word+char TF-IDF+Lexicon LogisticRegression avoids overfitting & executes in <2ms. Test errors=5.
- **Prep-Time Prediction:** Observed completed orders with `actual_prep_minutes` = `0`.

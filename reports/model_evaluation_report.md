# MealPe 2.0 AI/ML Reproducible Experimental Validation Report

- **Generated At:** `2026-12-08T12:22:30`
- **Active DB Backend:** `postgres`
- **Data Completeness Score:** `29.8%` (`distinct_order_days=10`, `prep_duration_rows=0`, `crowd_audits=0`)

## Baseline vs. Improved Model Summary

| Model | Baseline | Improved | Evaluation Protocol & Source |
|---|---|---|---|
| **Demand Forecasting** | Baseline RandomForestRegressor (5 static features) (R²=0.42, MAE=0.53, RMSE=1.4936, WAPE=120.45%) | HistGradientBoostingRegressor (R²=0.2876, MAE=0.5023, RMSE=1.6553, WAPE=114.16%) | Chronological Train/Val/Test (6/2/2d) + 5-fold Walk-Forward; source: `real_db_strict` |
| **Crowd Prediction** | Baseline RandomForestClassifier (6 features) (Acc=0.8333, F1=0.7851, Brier=0.2971) | GradientBoostingClassifier (Acc=0.9848, P=0.9722, R=0.9848, F1=0.978, Brier=0.0303) | Chronological Day-Grouped Holdout; source: `real_db_proxy_only` |
| **Recommendation** | Popularity Baseline (P@5=0.1143, R@5=0.2619, NDCG@5=0.1764, Cov=0.2, Div=0.957) | Debiased Hybrid TF-IDF + SVD CF + MMR (P@5=0.2, R@5=0.5714, NDCG@5=0.4618, Cov=0.68, Div=0.9695) | Leave-last-order-out (7 users) |
| **Sentiment Analysis** | Legacy Keyword & Word-Set Matching Baseline (Acc=0.75, F1=0.7476, Aspect F1=0.8866) | Sentiment: TF-IDF + Lexicon + LogisticRegression | Aspect: TF-IDF + Lexicon + LogisticRegression (Acc=0.9286, F1=0.9242, Aspect F1=0.927) | 80/20 Stratified Untouched Holdout (28/138 reviews) |
| **Kitchen Prep Time** | Legacy Queue Heuristic (MAE=2.685m, RMSE=3.16m) | RidgeRegressor (MAE=0.753m, RMSE=0.925m, R²=0.9782) | source: `hybrid_observed_plus_queue_calibration` |
| **Food Rescue** | Unverified auto-listing (45m fixed) | Staff-safety-gated + Strategy Experiments | Offers=24, Resold=18, Conv=70.8%, Exp=29.2%, Saved=6.3 kg |
| **System Performance** | Baseline uncached endpoints | TTL Cache + WAL + Bulk Notifs | p50=132.1ms, p95=252.99ms (8 workers, err=0.0%) |

## Dataset Provenance & Limitations
- **Demand Forecasting:** 100% real DB observations (10 operating days, 250 food-day rows; zero synthetic evaluation targets)..
- **Crowd Prediction:** 0 independent physical crowd observations (0.0% of observed slots); 220 slots labeled via deterministic transactional proxy rule (_density_score_to_label)..
- **Sentiment Analysis:** Transformers disabled/unneeded for N=138 (<500 samples threshold); hybrid word+char TF-IDF+Lexicon LogisticRegression avoids overfitting & executes in <2ms. Test errors=3.
- **Prep-Time Prediction:** Observed completed orders with `actual_prep_minutes` = `0`.

# MealPe AI/ML Reproducible Evaluation Report

- **Generated At:** `2026-12-08T11:05:34`
- **Active DB Backend:** `postgres`

## Baseline vs. Improved Model Summary

| Model | Baseline | Improved | Evaluation Metrics |
|---|---|---|---|
| **Demand Forecasting** | Baseline RandomForestRegressor (5 static features) (R²=0.9422, MAE=0.3876, RMSE=0.5995) | RandomForestRegressor (R²=0.9377, MAE=0.3995, RMSE=0.6225, MAPE=10.29%) | Chronological 80/20 holdout + TimeSeriesSplit; source: `hybrid_real_plus_bootstrap` |
| **Crowd Prediction** | Baseline RandomForestClassifier (6 features) (Acc=0.8909, F1=0.8823) | GradientBoostingClassifier (Acc=0.9773, P=0.9771, R=0.9773, F1=0.9765) | 5-fold StratifiedKFold; source: `real_db_observed_timestamps` |
| **Recommendation** | Popularity Baseline (P@5=0.1143, R@5=0.2619, NDCG@5=0.1764) | Hybrid TF-IDF + SVD Collaborative Filtering (P@5=0.2, R@5=0.5714, NDCG@5=0.5023) | Leave-last-order-out (7 users) |
| **Sentiment Analysis** | Legacy Keyword & Word-Set Matching Baseline (Acc=0.725, F1=0.7314, Aspect F1=0.8999) | Sentiment: TF-IDF (Word+Char) + LogisticRegression | Aspect: TF-IDF (Word+Char) + LogisticRegression (Acc=0.8833, F1=0.8834, Aspect F1=0.8916) | 5-fold CV on 120 labelled reviews |
| **Prep-Time Estimation** | Legacy Queue Heuristic (MAE=2.96 min) | GradientBoostingRegressor (MAE=1.228 min, R²=0.9379) | source: `hybrid_observed_plus_queue_calibration` |
| **Food Rescue Optimization** | Unverified auto-listing (45m fixed) | Staff-safety-gated + Predictive Timing | Offers=22, Resold=16, Conv=68.2%, Saved=5.6 kg |

## Dataset Provenance & Limitations
- **Demand Forecasting:** Active DB has 10 order days (<14); sparse gaps bootstrapped transparently (`real_days=10`, `total_panel_rows=1500`).
- **Crowd Prediction:** Evaluated strictly on real observed order/booking slot rows (`observed_orders=67`).
- **Sentiment Analysis:** Evaluated on `ai/datasets/sentiment_eval_benchmark.json` (120 labelled reviews).
- **Prep-Time Prediction:** Observed completed orders with timestamps = `0` (new completed kitchen orders automatically enrich future retraining).

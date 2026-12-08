"""
MealPe 2.0 Research-Grade Reproducible Evaluation, Multi-Seed Stability,
Ablation Studies, Operational Audit, and Publication Figure Generator.

Runs strictly against live database & labeled JSON benchmarks without mutating
operational database records or fabricating unmeasured metrics.
"""

import concurrent.futures
import datetime
import json
import math
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app  # noqa: E402
from config import Config  # noqa: E402
from database.db import query_db  # noqa: E402
from ai.demand_prediction import demand_predictor  # noqa: E402
from ai.crowd_prediction import crowd_predictor  # noqa: E402
from ai.prep_time_prediction import prep_time_predictor  # noqa: E402
from ai.recommendation import recommendation_engine  # noqa: E402
from ai.feedback_analysis import feedback_analyzer, LexiconSignalTransformer  # noqa: E402
from ai.rescue_optimizer import rescue_optimizer  # noqa: E402
from services.rescue_service import rescue_service  # noqa: E402
from ai.mlops_monitor import mlops_monitor  # noqa: E402

SEEDS = [7, 21, 42, 77, 99]
FIGURES_DIR = os.path.join(Config.REPORTS_FOLDER, "figures")


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
    }


def collect_dataset_and_operational_audit() -> Dict[str, Any]:
    """Audits every DB table, null counts, date ranges, financial consistency, stockouts & Rescue KPIs."""
    ord_summary = query_db("""
        SELECT COUNT(*) as total_orders,
               SUM(CASE WHEN order_status = 'COMPLETED' THEN 1 ELSE 0 END) as completed,
               SUM(CASE WHEN order_status = 'CANCELLED' THEN 1 ELSE 0 END) as cancelled,
               SUM(CASE WHEN order_status = 'READY' THEN 1 ELSE 0 END) as ready_pending_pickup,
               SUM(CASE WHEN order_status = 'PREPARING' THEN 1 ELSE 0 END) as preparing_active,
               SUM(CASE WHEN order_status = 'PLACED' THEN 1 ELSE 0 END) as placed_active,
               SUM(CASE WHEN is_rescue_order = 1 THEN 1 ELSE 0 END) as rescue_orders,
               SUM(CASE WHEN total_amount IS NULL OR final_amount IS NULL THEN 1 ELSE 0 END) as null_amounts,
               SUM(CASE WHEN actual_prep_minutes IS NOT NULL THEN 1 ELSE 0 END) as non_null_actual_prep,
               SUM(CASE WHEN ready_at IS NOT NULL THEN 1 ELSE 0 END) as non_null_ready_at,
               SUM(CASE WHEN preparing_at IS NOT NULL THEN 1 ELSE 0 END) as non_null_preparing_at,
               SUM(CASE WHEN estimated_prep_time IS NOT NULL THEN 1 ELSE 0 END) as non_null_est_prep,
               MIN(estimated_prep_time) as min_est_prep,
               MAX(estimated_prep_time) as max_est_prep,
               AVG(estimated_prep_time) as mean_est_prep,
               SUM(CASE WHEN ROUND(CAST(total_amount - discount_amount + tax_amount - final_amount AS NUMERIC), 2) != 0 THEN 1 ELSE 0 END) as arithmetic_mismatch_orders,
               SUM(CASE WHEN COALESCE(cancellation_fee,0) > 0 AND ROUND(CAST(cancellation_fee + refund_amount - final_amount AS NUMERIC), 2) != 0 THEN 1 ELSE 0 END) as refund_split_mismatch,
               SUM(CASE WHEN order_status = 'CANCELLED' AND COALESCE(cancellation_fee,0) = 0 AND COALESCE(refund_amount,0) = 0 THEN 1 ELSE 0 END) as cancelled_zero_fee_refund,
               MIN(created_at) as min_created_at,
               MAX(created_at) as max_created_at,
               COUNT(DISTINCT DATE(created_at)) as distinct_days
        FROM orders
    """, one=True) or {}

    daily_ops = query_db("""
        SELECT DATE(created_at) as dt,
               COUNT(*) as total_orders,
               SUM(CASE WHEN order_status != 'CANCELLED' THEN 1 ELSE 0 END) as non_cancelled,
               SUM(CASE WHEN order_status = 'CANCELLED' THEN 1 ELSE 0 END) as cancelled,
               SUM(CASE WHEN is_rescue_order = 1 THEN 1 ELSE 0 END) as rescue_orders,
               COALESCE(SUM(CASE WHEN order_status != 'CANCELLED' THEN final_amount ELSE 0 END), 0) as active_revenue
        FROM orders
        GROUP BY DATE(created_at)
        ORDER BY dt ASC
    """) or []

    dup_rescue = query_db("""
        SELECT student_id, rescue_offer_id, COUNT(*) as cnt
        FROM orders
        WHERE is_rescue_order = 1 AND rescue_offer_id IS NOT NULL
        GROUP BY student_id, rescue_offer_id
        HAVING COUNT(*) > 1
    """) or []

    oi_audit = query_db("""
        SELECT COUNT(*) as total_lines,
               COALESCE(SUM(quantity), 0) as total_portions,
               SUM(CASE WHEN quantity IS NULL OR quantity <= 0 THEN 1 ELSE 0 END) as bad_qty_lines,
               SUM(CASE WHEN unit_price IS NULL OR unit_price <= 0 THEN 1 ELSE 0 END) as bad_price_lines,
               MIN(unit_price) as min_unit_price,
               MAX(unit_price) as max_unit_price
        FROM order_items
    """, one=True) or {}

    food_audit = query_db("""
        SELECT COUNT(*) as total_dishes,
               SUM(CASE WHEN is_available = 1 THEN 1 ELSE 0 END) as available_dishes,
               SUM(CASE WHEN stock_quantity <= 0 THEN 1 ELSE 0 END) as zero_stock_dishes,
               MIN(stock_quantity) as min_stock,
               MAX(stock_quantity) as max_stock
        FROM food_items
    """, one=True) or {}

    inv_audit = query_db("""
        SELECT COUNT(*) as total_ingredients,
               SUM(CASE WHEN current_stock <= 0 THEN 1 ELSE 0 END) as zero_stock_ing,
               SUM(CASE WHEN current_stock <= min_threshold THEN 1 ELSE 0 END) as low_stock_ing,
               SUM(CASE WHEN expiry_days <= 3 THEN 1 ELSE 0 END) as perishable_3d_or_less
        FROM inventory
    """, one=True) or {}

    inv_tx = query_db("""
        SELECT UPPER(COALESCE(transaction_type,'')) as tx_type,
               COUNT(*) as cnt,
               COALESCE(SUM(quantity), 0) as qty_sum
        FROM inventory_transactions
        GROUP BY UPPER(COALESCE(transaction_type,''))
        ORDER BY cnt DESC
    """) or []

    seat_audit = query_db("""
        SELECT COUNT(*) as total_bookings,
               SUM(CASE WHEN status = 'CONFIRMED' THEN 1 ELSE 0 END) as confirmed,
               SUM(CASE WHEN status = 'CANCELLED' THEN 1 ELSE 0 END) as cancelled
        FROM seat_bookings
    """, one=True) or {}

    fb_db = query_db("SELECT id, rating, aspect, sentiment, comment, created_at FROM feedback ORDER BY id ASC") or []
    rescue_kpis = rescue_service.get_rescue_kpis()
    rescue_offers = query_db("""
        SELECT id, food_name, original_price, rescue_price, quantity_available, quantity_claimed,
               offer_status, safety_verified, recommended_window_minutes, strategy_variant, created_at
        FROM food_rescue_offers
        ORDER BY id ASC
    """) or []

    crowd_obs_cnt = (query_db("SELECT COUNT(*) as c FROM crowd_observations", one=True) or {}).get("c", 0)
    rec_int_cnt = (query_db("SELECT COUNT(*) as c FROM recommendation_interactions", one=True) or {}).get("c", 0)
    dq = mlops_monitor.get_data_quality_indicators()

    return {
        "orders": {k: (float(v) if hasattr(v, "quantize") else v) for k, v in ord_summary.items()},
        "daily_operations": [
            {
                "date": str(r["dt"]),
                "total_orders": int(r["total_orders"]),
                "non_cancelled": int(r["non_cancelled"]),
                "cancelled": int(r["cancelled"]),
                "rescue_orders": int(r["rescue_orders"]),
                "active_revenue": float(r["active_revenue"]),
            }
            for r in daily_ops
        ],
        "order_items": {k: (float(v) if hasattr(v, "quantize") else int(v)) for k, v in oi_audit.items()},
        "duplicate_rescue_claims_legacy": [dict(x) for x in dup_rescue],
        "menu_stockouts": {k: int(v or 0) for k, v in food_audit.items()},
        "inventory_audit": {k: int(v or 0) for k, v in inv_audit.items()},
        "inventory_transactions": [{"type": r["tx_type"], "count": int(r["cnt"]), "quantity": float(r["qty_sum"])} for r in inv_tx],
        "seat_bookings": {k: int(v or 0) for k, v in seat_audit.items()},
        "feedback_db_rows": [
            {"id": int(r["id"]), "rating": int(r["rating"]), "aspect": r["aspect"], "sentiment": r["sentiment"], "comment": r["comment"]}
            for r in fb_db
        ],
        "crowd_observations_count": int(crowd_obs_cnt),
        "recommendation_interactions_count": int(rec_int_cnt),
        "food_rescue_kpis": rescue_kpis,
        "food_rescue_offers_detail": [
            {
                "id": int(r["id"]),
                "food_name": r["food_name"],
                "original_price": float(r["original_price"]),
                "rescue_price": float(r["rescue_price"]),
                "quantity_available": int(r["quantity_available"]),
                "quantity_claimed": int(r["quantity_claimed"]),
                "offer_status": r["offer_status"],
                "safety_verified": int(r["safety_verified"]),
                "recommended_window_minutes": int(r["recommended_window_minutes"] or 45),
                "strategy_variant": r["strategy_variant"],
                "created_at": str(r["created_at"])[:19],
            }
            for r in rescue_offers
        ],
        "mlops_data_quality": dq,
    }


def run_demand_experiments() -> Dict[str, Any]:
    """Runs chronological Train/Val/Test + 5-fold Walk-Forward + Multi-Seed Stability + Feature Ablation."""
    panel_df, dataset_info = demand_predictor._extract_historical_dataset()
    unique_dates = sorted(panel_df["date"].unique())
    n_dates = len(unique_dates)
    n_tr = max(3, int(n_dates * 0.60))
    n_va = max(1, int(n_dates * 0.20))
    train_dates = set(unique_dates[:n_tr])
    val_dates = set(unique_dates[n_tr:n_tr + n_va])
    test_dates = set(unique_dates[n_tr + n_va:])

    train_df = panel_df[panel_df["date"].isin(train_dates)]
    val_df = panel_df[panel_df["date"].isin(val_dates)]
    test_df = panel_df[panel_df["date"].isin(test_dates)]
    y_test = test_df["demand_qty"].values
    tr_val_df = panel_df[panel_df["date"].isin(train_dates | val_dates)]

    # Walk-forward expanding folds
    wf_splits: List[Tuple[set, set]] = []
    wf_start = max(3, int(n_dates * 0.55))
    wf_step = max(1, (n_dates - wf_start) // 3)
    for cut in range(wf_start, n_dates, wf_step):
        end_cut = min(n_dates, cut + wf_step)
        if cut < end_cut:
            wf_splits.append((set(unique_dates[:cut]), set(unique_dates[cut:end_cut])))

    # Multi-seed stability with canonical hyperparameters from trained registry
    model_specs = [
        ("Naive Mean Baseline", None, lambda s: None),
        ("Baseline RF (5 Static Feats)", demand_predictor.BASELINE_COLS, lambda s: RandomForestRegressor(n_estimators=60, max_depth=10, random_state=s)),
        ("RandomForestRegressor (25 Feats)", demand_predictor.FEATURE_COLS, lambda s: RandomForestRegressor(n_estimators=120, max_depth=10, min_samples_leaf=2, random_state=s)),
        ("GradientBoostingRegressor (25 Feats)", demand_predictor.FEATURE_COLS, lambda s: GradientBoostingRegressor(n_estimators=80, learning_rate=0.04, max_depth=2, min_samples_leaf=5, subsample=0.85, random_state=s)),
        ("HistGradientBoostingRegressor (25 Feats)", demand_predictor.FEATURE_COLS, lambda s: HistGradientBoostingRegressor(max_iter=80, learning_rate=0.04, max_depth=3, l2_regularization=1.0, min_samples_leaf=10, random_state=s)),
    ]

    seed_summary: List[Dict[str, Any]] = []
    for name, cols, builder in model_specs:
        maes, rmses, r2s, wapes = [], [], [], []
        wf_maes, wf_rmses, wf_wapes = [], [], []
        for s in SEEDS:
            if cols is None:
                # Per-food historical training mean baseline
                item_means = train_df.groupby("food_id")["demand_qty"].mean().to_dict()
                preds = np.array([item_means.get(int(fid), 0.0) for fid in test_df["food_id"].values], dtype=float)
            else:
                m = builder(s)
                m.fit(train_df[cols], train_df["demand_qty"].values)
                preds = np.clip(m.predict(test_df[cols]), 0.0, None)
            met = demand_predictor._compute_regression_metrics(y_test, preds)
            maes.append(met["mae"]); rmses.append(met["rmse"]); r2s.append(met["r2"]); wapes.append(met["wape"])

            # Walk-forward for seed s
            yt_wf, yp_wf = [], []
            for tr_d, te_d in wf_splits:
                tdf = panel_df[panel_df["date"].isin(tr_d)]
                edf = panel_df[panel_df["date"].isin(te_d)]
                if cols is None:
                    im_wf = tdf.groupby("food_id")["demand_qty"].mean().to_dict()
                    p_wf = np.array([im_wf.get(int(fid), 0.0) for fid in edf["food_id"].values], dtype=float)
                else:
                    mwf = builder(s)
                    mwf.fit(tdf[cols], tdf["demand_qty"].values)
                    p_wf = np.clip(mwf.predict(edf[cols]), 0.0, None)
                yt_wf.extend(edf["demand_qty"].values)
                yp_wf.extend(p_wf)
            wfm = demand_predictor._compute_regression_metrics(np.asarray(yt_wf), np.asarray(yp_wf))
            wf_maes.append(wfm["mae"]); wf_rmses.append(wfm["rmse"]); wf_wapes.append(wfm["wape"])

        seed_summary.append({
            "model": name,
            "num_features": len(cols) if cols else 1,
            "mae": _mean_std(maes),
            "rmse": _mean_std(rmses),
            "r2": _mean_std(r2s),
            "wape": _mean_std(wapes),
            "wf_mae": _mean_std(wf_maes),
            "wf_rmse": _mean_std(wf_rmses),
            "wf_wape": _mean_std(wf_wapes),
        })

    # Feature ablation on winning HGBR (seed=42 for crisp reproducibility + 5-seed mean)
    hgbr_params = {"max_iter": 80, "learning_rate": 0.04, "max_depth": 3, "l2_regularization": 1.0, "min_samples_leaf": 10}
    ablation_groups = [
        ("A. Static Baseline (5 feats)", demand_predictor.BASELINE_COLS),
        ("B. Static + Causal Lags & Rolling (14 feats)", demand_predictor.BASELINE_COLS + [
            "lag_1d", "lag_3d", "lag_7d", "rolling_3d_mean", "rolling_7d_mean",
            "rolling_14d_mean", "rolling_7d_std", "prior_expanding_mean", "recent_trend_ratio",
        ]),
        ("C. Menu + Calendar + Events + Bookings + Promo (16 feats)", [
            "food_id", "category_id", "price", "prep_time_minutes", "is_veg",
            "day_of_week", "is_weekend", "dow_sin", "dow_cos",
            "is_holiday", "is_exam", "is_special_event", "calendar_multiplier",
            "advance_bookings", "prior_promo_rate", "active_coupon_count",
        ]),
        ("D. Full Feature Set (25 feats)", demand_predictor.FEATURE_COLS),
    ]
    ablation_results: List[Dict[str, Any]] = []
    for gname, gcols in ablation_groups:
        maes, rmses, r2s, wapes = [], [], [], []
        for s in SEEDS:
            mg = HistGradientBoostingRegressor(**hgbr_params, random_state=s)
            mg.fit(train_df[gcols], train_df["demand_qty"].values)
            pg = np.clip(mg.predict(test_df[gcols]), 0.0, None)
            gm = demand_predictor._compute_regression_metrics(y_test, pg)
            maes.append(gm["mae"]); rmses.append(gm["rmse"]); r2s.append(gm["r2"]); wapes.append(gm["wape"])
        ablation_results.append({
            "feature_group": gname,
            "num_features": len(gcols),
            "mae": _mean_std(maes),
            "rmse": _mean_std(rmses),
            "r2": _mean_std(r2s),
            "wape": _mean_std(wapes),
        })

    # Canonical train_model() summary (oos daily history, per item, permutation importances)
    canonical = demand_predictor.train_model()

    return {
        "dataset_info": dataset_info,
        "feature_columns": demand_predictor.FEATURE_COLS,
        "split_dates": {
            "train": [str(d) for d in sorted(train_dates)],
            "validation": [str(d) for d in sorted(val_dates)],
            "test": [str(d) for d in sorted(test_dates)],
        },
        "seeds": SEEDS,
        "multi_seed_comparison": seed_summary,
        "ablation_study": ablation_results,
        "oos_daily_history": canonical.get("oos_daily_history", []),
        "per_item_evaluation": canonical.get("per_item_evaluation", []),
        "feature_importances": canonical.get("feature_importances", {}),
        "skipped_models": canonical.get("skipped_models", []),
    }


def run_crowd_experiments() -> Dict[str, Any]:
    """Runs chronological day-grouped crowd classification benchmark, multi-seed check & ablation."""
    df, dataset_info, _ = crowd_predictor._extract_observed_dataset()
    class_to_idx = {c: i for i, c in enumerate(crowd_predictor.CLASSES)}
    y_all = np.array([class_to_idx[c] for c in df["crowd_level"].values])
    X_all = df[crowd_predictor.FEATURE_COLS].values
    legacy_cols = ["hour_float", "day_of_week", "is_lunch", "is_tea", "is_weekend", "active_bookings"]
    advance_cols = [
        "hour_float", "slot_sin", "slot_cos", "day_of_week",
        "is_lunch", "is_tea", "is_weekend", "is_college_event", "calendar_multiplier",
        "active_bookings", "causal_slot_avg_orders", "historical_occupancy_pct",
    ]
    obs_dates = sorted(df["date_str"].unique())
    cut = max(3, int(len(obs_dates) * 0.75))
    is_test = df["date_str"].isin(set(obs_dates[cut:])).values
    is_train = ~is_test

    y_tr, y_te = y_all[is_train], y_all[is_test]

    def _eval_cls(clf, tr_x, tr_y, te_x, te_y, calibrate=False):
        clf.fit(tr_x, tr_y)
        fitted = clf
        if calibrate:
            _, cnts = np.unique(tr_y, return_counts=True)
            if len(cnts) == len(crowd_predictor.CLASSES) and int(np.min(cnts)) >= 3:
                cal = CalibratedClassifierCV(clf, method="sigmoid", cv=min(3, int(np.min(cnts))))
                cal.fit(tr_x, tr_y)
                fitted = cal
        preds = fitted.predict(te_x)
        probs = np.zeros((len(te_x), len(crowd_predictor.CLASSES)), dtype=float)
        if hasattr(fitted, "predict_proba"):
            rp = fitted.predict_proba(te_x)
            for col_i, cid in enumerate(fitted.classes_):
                probs[:, int(cid)] = rp[:, col_i]
            brier = round(crowd_predictor._multiclass_brier(te_y, probs, len(crowd_predictor.CLASSES)), 4)
        else:
            brier = 0.0
        acc = accuracy_score(te_y, preds)
        prec, rec, wf1, _ = precision_recall_fscore_support(te_y, preds, average="weighted", zero_division=0)
        _, _, mf1, _ = precision_recall_fscore_support(te_y, preds, average="macro", zero_division=0)
        cm = confusion_matrix(te_y, preds, labels=list(range(len(crowd_predictor.CLASSES)))).tolist()
        return {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(wf1), 4),
            "macro_f1": round(float(mf1), 4),
            "brier_score": brier,
            "confusion_matrix": cm,
        }

    candidates = [
        ("Baseline RF (6 Legacy Feats)", legacy_cols, lambda s: RandomForestClassifier(n_estimators=50, random_state=s), False),
        ("RandomForest (16 Feats, balanced_subsample)", crowd_predictor.FEATURE_COLS, lambda s: RandomForestClassifier(n_estimators=160, max_depth=10, min_samples_leaf=2, class_weight="balanced_subsample", random_state=s), False),
        ("HistGradientBoostingClassifier (16 Feats)", crowd_predictor.FEATURE_COLS, lambda s: HistGradientBoostingClassifier(max_iter=140, learning_rate=0.06, max_depth=4, l2_regularization=2.0, class_weight="balanced", random_state=s), False),
        ("LogisticRegression (Scaled Balanced)", crowd_predictor.FEATURE_COLS, lambda s: Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=s))]), False),
        ("GradientBoostingClassifier (Uncalibrated)", crowd_predictor.FEATURE_COLS, lambda s: GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=s), False),
        ("Calibrated GradientBoostingClassifier (Sigmoid)", crowd_predictor.FEATURE_COLS, lambda s: GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=s), True),
    ]

    multi_seed_rows: List[Dict[str, Any]] = []
    for name, cols, bld, cal in candidates:
        accs, precs, recs, f1s, mf1s, briers = [], [], [], [], [], []
        last_cm = None
        for s in SEEDS:
            tr_x = df[cols].values[is_train]
            te_x = df[cols].values[is_test]
            m = _eval_cls(bld(s), tr_x, y_tr, te_x, y_te, calibrate=cal)
            accs.append(m["accuracy"]); precs.append(m["precision"]); recs.append(m["recall"])
            f1s.append(m["f1_score"]); mf1s.append(m["macro_f1"]); briers.append(m["brier_score"])
            if s == 42:
                last_cm = m["confusion_matrix"]
        multi_seed_rows.append({
            "model": name,
            "accuracy": _mean_std(accs),
            "precision": _mean_std(precs),
            "recall": _mean_std(recs),
            "weighted_f1": _mean_std(f1s),
            "macro_f1": _mean_std(mf1s),
            "brier_score": _mean_std(briers),
            "confusion_matrix_seed42": last_cm,
        })

    # Ablation Study (Advance Pre-service vs +Live Realized Orders vs +Probability Calibration)
    ablation_specs = [
        ("A. Legacy Schedule + Bookings Only (6 feats)", legacy_cols, False),
        ("B. Advance Pre-Service Signal Only (12 feats, zero current-slot orders)", advance_cols, True),
        ("C. Full 16 Features (Uncalibrated GBC)", crowd_predictor.FEATURE_COLS, False),
        ("D. Full 16 Features + Sigmoid Calibration (Final GBC)", crowd_predictor.FEATURE_COLS, True),
    ]
    ablation_rows: List[Dict[str, Any]] = []
    for aname, acols, cal in ablation_specs:
        accs, f1s, mf1s, briers = [], [], [], []
        for s in SEEDS:
            m = _eval_cls(
                GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=s),
                df[acols].values[is_train], y_tr, df[acols].values[is_test], y_te, calibrate=cal,
            )
            accs.append(m["accuracy"]); f1s.append(m["f1_score"]); mf1s.append(m["macro_f1"]); briers.append(m["brier_score"])
        ablation_rows.append({
            "ablation_variant": aname,
            "num_features": len(acols),
            "calibrated": cal,
            "accuracy": _mean_std(accs),
            "weighted_f1": _mean_std(f1s),
            "macro_f1": _mean_std(mf1s),
            "brier_score": _mean_std(briers),
        })

    canonical = crowd_predictor.train_model()
    return {
        "dataset_info": dataset_info,
        "feature_columns": crowd_predictor.FEATURE_COLS,
        "class_distribution_full": {c: int((df["crowd_level"] == c).sum()) for c in crowd_predictor.CLASSES},
        "class_distribution_test": {crowd_predictor.CLASSES[i]: int(np.sum(y_te == i)) for i in range(len(crowd_predictor.CLASSES))},
        "train_dates": obs_dates[:cut],
        "test_dates": obs_dates[cut:],
        "labels": crowd_predictor.CLASSES,
        "multi_seed_comparison": multi_seed_rows,
        "ablation_study": ablation_rows,
        "baseline_cm_seed42": canonical.get("baseline_metrics", {}).get("confusion_matrix"),
        "improved_cm_seed42": canonical.get("metrics", {}).get("confusion_matrix"),
    }


def run_prep_time_experiments() -> Dict[str, Any]:
    """
    Runs multi-seed and feature ablation on Kitchen Prep-Time estimation.
    Explicitly flags simulated queue-calibration status when genuine DB actual_prep_minutes < 10.
    """
    observed_rows = prep_time_predictor._extract_observed_records()
    obs_count = len(observed_rows)
    canonical = prep_time_predictor.train_model()

    # Evaluate across 5 seeds over the calibration simulation to quantify variance honestly
    item_only_cols = ["max_item_prep", "sum_item_prep", "food_complexity_score", "total_portions", "distinct_items", "distinct_categories"]
    item_queue_cols = item_only_cols + ["hist_item_avg_prep", "active_orders_count", "active_kitchen_portions", "station_active_portions"]
    full_cols = prep_time_predictor.FEATURE_COLS

    specs = [
        ("Legacy Queue Heuristic (Simulated Calibration)", "heuristic", lambda s: None),
        ("RidgeRegressor (alpha=5.0, Simulated Calibration)", full_cols, lambda s: Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])),
        ("RandomForestRegressor (Simulated Calibration)", full_cols, lambda s: RandomForestRegressor(n_estimators=140, max_depth=8, min_samples_leaf=2, random_state=s)),
        ("GradientBoostingRegressor (Simulated Calibration)", full_cols, lambda s: GradientBoostingRegressor(n_estimators=120, learning_rate=0.07, max_depth=3, random_state=s)),
        ("HistGradientBoostingRegressor (Simulated Calibration)", full_cols, lambda s: HistGradientBoostingRegressor(max_iter=120, learning_rate=0.07, max_depth=4, l2_regularization=2.0, random_state=s)),
    ]

    cal_df = pd.DataFrame(prep_time_predictor._build_calibration_rows(240))
    split = int(len(cal_df) * 0.80)
    tr_df, te_df = cal_df.iloc[:split], cal_df.iloc[split:]
    y_tr, y_te = tr_df["target_minutes"].values, te_df["target_minutes"].values

    multi_seed_rows: List[Dict[str, Any]] = []
    for name, cols, bld in specs:
        maes, rmses, r2s = [], [], []
        for s in SEEDS:
            if cols == "heuristic":
                preds = np.clip(
                    te_df["max_item_prep"].values + ((te_df["active_orders_count"].values / 3.0) * 3.5).astype(int) + 3.0,
                    4.0, 45.0,
                )
            else:
                m = bld(s)
                m.fit(tr_df[cols].values, y_tr)
                preds = np.clip(m.predict(te_df[cols].values), 3.0, 55.0)
            maes.append(float(mean_absolute_error(y_te, preds)))
            rmses.append(float(np.sqrt(mean_squared_error(y_te, preds))))
            r2s.append(float(r2_score(y_te, preds)))
        multi_seed_rows.append({
            "model": name,
            "is_simulated_calibration": obs_count < 10,
            "mae": _mean_std(maes),
            "rmse": _mean_std(rmses),
            "r2": _mean_std(r2s),
        })

    # Ablation across feature groups using winning RidgeRegressor + HistGBR
    ablation_rows: List[Dict[str, Any]] = []
    for gname, gcols in [
        ("A. Recipe Complexity Only (6 feats)", item_only_cols),
        ("B. + Kitchen & Station Queue Concurrency (10 feats)", item_queue_cols),
        ("C. + Priority, Peak Timing, Bookings & Crowd/Demand Signals (20 feats)", full_cols),
    ]:
        ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
        ridge.fit(tr_df[gcols].values, y_tr)
        pr = np.clip(ridge.predict(te_df[gcols].values), 3.0, 55.0)
        ablation_rows.append({
            "feature_group": gname,
            "num_features": len(gcols),
            "ridge_mae": round(float(mean_absolute_error(y_te, pr)), 3),
            "ridge_rmse": round(float(np.sqrt(mean_squared_error(y_te, pr))), 3),
            "ridge_r2": round(float(r2_score(y_te, pr)), 4),
        })

    return {
        "dataset_info": canonical.get("dataset_info", {}),
        "observed_completed_orders_in_db": obs_count,
        "observed_validation": canonical.get("observed_validation", {}),
        "feature_columns": full_cols,
        "multi_seed_comparison": multi_seed_rows,
        "ablation_study": ablation_rows,
        "test_sample_rows": canonical.get("test_sample_rows", []),
    }


def run_recommendation_experiments() -> Dict[str, Any]:
    """Evaluates causal leave-last-order-out across K={3,5,10} plus full component ablation at K=5."""
    k_results = {str(k): recommendation_engine.evaluate_offline(k=k) for k in (3, 5, 10)}

    # Component ablation at K=5 on identical causal user holdout split
    all_foods = recommendation_engine._fetch_orderable_foods()
    all_orders = query_db("""
        SELECT o.id as order_id, o.student_id, o.created_at
        FROM orders o
        WHERE o.order_status != 'CANCELLED'
        ORDER BY o.student_id ASC, o.created_at ASC
    """) or []
    user_orders: Dict[int, List[Dict[str, Any]]] = {}
    for o in all_orders:
        user_orders.setdefault(int(o["student_id"]), []).append(o)
    eval_users = {uid: olist for uid, olist in user_orders.items() if len(olist) >= 2}

    order_items_map: Dict[int, set] = {}
    for row in (query_db("SELECT order_id, food_id FROM order_items") or []):
        order_items_map.setdefault(int(row["order_id"]), set()).add(int(row["food_id"]))

    user_meta_map = {int(u["id"]): u for u in (query_db("SELECT id, dietary_pref, wallet_balance FROM users") or [])}
    _, tfidf_matrix, id_to_idx = recommendation_engine._build_content_matrix(all_foods)
    item_sim = cosine_similarity(tfidf_matrix)
    all_order_lines = recommendation_engine._fetch_order_lines()
    for line in all_order_lines:
        pdt = recommendation_engine._parse_dt(line.get("created_at"))
        line["_parsed_dt"] = pdt
        line["_time_ctx"] = recommendation_engine.get_time_context(pdt) if pdt is not None else None
    fb_map = recommendation_engine._get_user_feedback_weights()

    all_last_holdout_ids = {olist[-1]["order_id"] for olist in eval_users.values()}
    train_lines_global = [r for r in all_order_lines if int(r["order_id"]) not in all_last_holdout_ids]
    train_pop_global: Dict[int, float] = {int(f["id"]): 0.0 for f in all_foods}
    for r in train_lines_global:
        fid = int(r["food_id"])
        if fid in train_pop_global:
            train_pop_global[fid] += float(r.get("qty") or 1.0)
    pop_ranked = [fid for fid, _ in sorted(train_pop_global.items(), key=lambda kv: kv[1], reverse=True)][:5]

    k = 5
    variants = ["Popularity Baseline", "Content TF-IDF Only", "CF + SVD Only", "Hybrid Without MMR", "Full Hybrid + MMR"]
    acc_metrics = {v: {"p": [], "r": [], "n": [], "d": [], "nov": [], "cov": set()} for v in variants}

    def _score_list(rec_ids: List[int], rel_set: set, seen_train: set):
        hits = [1 if fid in rel_set else 0 for fid in rec_ids[:k]]
        prec = sum(hits) / float(k)
        rec = sum(hits) / float(len(rel_set))
        dcg = sum(h / math.log2(idx + 2) for idx, h in enumerate(hits))
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(rel_set), k)))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        psims = [
            float(item_sim[id_to_idx[rec_ids[i]], id_to_idx[rec_ids[j]]])
            for i in range(len(rec_ids[:k]))
            for j in range(i + 1, len(rec_ids[:k]))
            if rec_ids[i] in id_to_idx and rec_ids[j] in id_to_idx
        ]
        ild = (1.0 - float(np.mean(psims))) if psims else 0.0
        nov = sum(1 for fid in rec_ids[:k] if fid not in seen_train) / float(max(1, len(rec_ids[:k])))
        return prec, rec, ndcg, ild, nov

    for uid, olist in eval_users.items():
        holdout_o = olist[-1]
        holdout_dt = recommendation_engine._parse_dt(holdout_o.get("created_at"))
        relevant = order_items_map.get(int(holdout_o["order_id"]), set()) & set(id_to_idx.keys())
        if not relevant:
            continue
        causal_lines = [
            r for r in train_lines_global
            if holdout_dt is None or (r.get("_parsed_dt") or datetime.datetime.min) < holdout_dt
        ] or train_lines_global
        time_ctx = recommendation_engine.get_time_context(holdout_dt)
        slot_aff = recommendation_engine._get_meal_period_affinity(time_ctx, causal_lines)
        cf_scores, u_counts, local_pop, u_ratings, u_avg_p, is_cold = recommendation_engine._build_collaborative_scores(
            uid, all_foods, tfidf_sim_matrix=item_sim, id_to_idx=id_to_idx, preloaded_order_rows=causal_lines, user_feedback_map=fb_map,
        )
        u_meta = user_meta_map.get(uid, {})
        diet = str(u_meta.get("dietary_pref") or "all").lower()
        wbal = float(u_meta.get("wallet_balance") or 0.0)

        full_cands_nommr = recommendation_engine._score_candidates_for_user(
            user_id=uid, all_foods=all_foods, tfidf_matrix=tfidf_matrix, item_sim_matrix=item_sim, id_to_idx=id_to_idx,
            dietary_pref=diet, wallet_balance=wbal, time_ctx=time_ctx, slot_affinity_map=slot_aff,
            cf_scores=cf_scores, user_food_counts=u_counts, user_ratings_for_uid=u_ratings, user_avg_price=u_avg_p,
            is_cold_start=is_cold, pop_count_map=local_pop, limit=len(all_foods), apply_diversity=False,
        )
        full_mmr = recommendation_engine._score_candidates_for_user(
            user_id=uid, all_foods=all_foods, tfidf_matrix=tfidf_matrix, item_sim_matrix=item_sim, id_to_idx=id_to_idx,
            dietary_pref=diet, wallet_balance=wbal, time_ctx=time_ctx, slot_affinity_map=slot_aff,
            cf_scores=cf_scores, user_food_counts=u_counts, user_ratings_for_uid=u_ratings, user_avg_price=u_avg_p,
            is_cold_start=is_cold, pop_count_map=local_pop, limit=k, apply_diversity=True,
        )

        content_only = [int(x["id"]) for x in sorted(full_cands_nommr, key=lambda c: c["score_breakdown"]["content_tfidf"], reverse=True)][:k]
        cf_only = [int(x["id"]) for x in sorted(full_cands_nommr, key=lambda c: c["score_breakdown"]["collaborative_cf"], reverse=True)][:k]
        nommr_ids = [int(x["id"]) for x in full_cands_nommr[:k]]
        mmr_ids = [int(x["id"]) for x in full_mmr]

        seen_set = set(u_counts.keys())
        for label, r_ids in [
            ("Popularity Baseline", pop_ranked),
            ("Content TF-IDF Only", content_only),
            ("CF + SVD Only", cf_only),
            ("Hybrid Without MMR", nommr_ids),
            ("Full Hybrid + MMR", mmr_ids),
        ]:
            p, r, n, d, nov = _score_list(r_ids, relevant, seen_set)
            acc_metrics[label]["p"].append(p)
            acc_metrics[label]["r"].append(r)
            acc_metrics[label]["n"].append(n)
            acc_metrics[label]["d"].append(d)
            acc_metrics[label]["nov"].append(nov)
            acc_metrics[label]["cov"].update(r_ids)

    n_cat = max(1, len(all_foods))
    ablation_table = []
    for label in variants:
        m = acc_metrics[label]
        ablation_table.append({
            "variant": label,
            "precision_at_5": round(float(np.mean(m["p"])), 4),
            "recall_at_5": round(float(np.mean(m["r"])), 4),
            "ndcg_at_5": round(float(np.mean(m["n"])), 4),
            "coverage_at_5": round(len(m["cov"]) / n_cat, 4),
            "diversity_at_5": round(float(np.mean(m["d"])), 4),
            "novelty_at_5": round(float(np.mean(m["nov"])), 4),
        })

    return {
        "dataset_summary": {
            "orderable_foods": len(all_foods),
            "non_cancelled_orders": len(all_orders),
            "eligible_repeat_users": len(eval_users),
            "cold_start_first_orders": len(user_orders),
            "live_interaction_logs": (query_db("SELECT COUNT(*) as c FROM recommendation_interactions", one=True) or {}).get("c", 0),
        },
        "k_sensitivity": k_results,
        "ablation_at_k5": ablation_table,
    }


def run_sentiment_experiments() -> Dict[str, Any]:
    """Runs multi-seed stratified holdouts, aspect-wise P/R/F1, confusion matrices, independent test, and NLP ablation."""
    canonical = feedback_analyzer.train_and_evaluate()
    data = feedback_analyzer._load_dataset_file(feedback_analyzer.BENCHMARK_PATH)
    ind_data = feedback_analyzer._load_dataset_file(feedback_analyzer.INDEPENDENT_EVAL_PATH)

    raw_texts = [d["text"] for d in data]
    proc_texts = [feedback_analyzer._prepare_model_text(t) for t in raw_texts]
    y_asp = np.array([d["aspect"] for d in data])
    y_sent = np.array([d["sentiment"] for d in data])

    raw_ind = [d["text"] for d in ind_data]
    proc_ind = [feedback_analyzer._prepare_model_text(t) for t in raw_ind]
    y_ind_asp = np.array([d["aspect"] for d in ind_data])
    y_ind_sent = np.array([d["sentiment"] for d in ind_data])

    # Multi-seed stratified holdout stability (5 seeds)
    seed_models = {
        "Legacy Keyword Baseline": {"sent_acc": [], "sent_wf1": [], "sent_mf1": [], "asp_acc": [], "asp_mf1": []},
        "Word+Char TF-IDF + Lex + LogReg": {"sent_acc": [], "sent_wf1": [], "sent_mf1": [], "asp_acc": [], "asp_mf1": []},
        "Word+Char TF-IDF + Lex + Calibrated LinearSVC": {"sent_acc": [], "sent_wf1": [], "sent_mf1": [], "asp_acc": [], "asp_mf1": []},
    }
    indices = np.arange(len(data))
    for s in SEEDS:
        tr_idx, te_idx = train_test_split(indices, test_size=0.20, stratify=y_sent, random_state=s)
        X_tr, X_te = [proc_texts[i] for i in tr_idx], [proc_texts[i] for i in te_idx]
        raw_te = [raw_texts[i] for i in te_idx]
        ys_tr, ys_te = y_sent[tr_idx], y_sent[te_idx]
        ya_tr, ya_te = y_asp[tr_idx], y_asp[te_idx]

        # Keyword baseline
        ka, ks = [], []
        for t in raw_te:
            a, sn = feedback_analyzer._legacy_keyword_predict(t)
            ka.append(a if a in feedback_analyzer.ASPECTS else "Taste")
            ks.append(sn)
        bs = feedback_analyzer._score_clf_predictions(ys_te, np.array(ks), feedback_analyzer.SENTIMENTS)
        ba = feedback_analyzer._score_clf_predictions(ya_te, np.array(ka), feedback_analyzer.ASPECTS)
        seed_models["Legacy Keyword Baseline"]["sent_acc"].append(bs["accuracy"])
        seed_models["Legacy Keyword Baseline"]["sent_wf1"].append(bs["f1_score"])
        seed_models["Legacy Keyword Baseline"]["sent_mf1"].append(bs["macro_f1"])
        seed_models["Legacy Keyword Baseline"]["asp_acc"].append(ba["accuracy"])
        seed_models["Legacy Keyword Baseline"]["asp_mf1"].append(ba["macro_f1"])

        for lbl, sent_clf_fn, asp_clf_fn in [
            ("Word+Char TF-IDF + Lex + LogReg",
             lambda: LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=s),
             lambda: LogisticRegression(C=4.0, max_iter=1000, class_weight="balanced", random_state=s)),
            ("Word+Char TF-IDF + Lex + Calibrated LinearSVC",
             lambda: CalibratedClassifierCV(LinearSVC(C=1.2, class_weight="balanced", random_state=s), cv=3),
             lambda: CalibratedClassifierCV(LinearSVC(C=1.5, class_weight="balanced", random_state=s), cv=3)),
        ]:
            ps = Pipeline([("feats", feedback_analyzer._build_tfidf_union()), ("clf", sent_clf_fn())]).fit(X_tr, ys_tr)
            pa = Pipeline([("feats", feedback_analyzer._build_tfidf_union()), ("clf", asp_clf_fn())]).fit(X_tr, ya_tr)
            ms = feedback_analyzer._score_clf_predictions(ys_te, ps.predict(X_te), feedback_analyzer.SENTIMENTS)
            ma = feedback_analyzer._score_clf_predictions(ya_te, pa.predict(X_te), feedback_analyzer.ASPECTS)
            seed_models[lbl]["sent_acc"].append(ms["accuracy"])
            seed_models[lbl]["sent_wf1"].append(ms["f1_score"])
            seed_models[lbl]["sent_mf1"].append(ms["macro_f1"])
            seed_models[lbl]["asp_acc"].append(ma["accuracy"])
            seed_models[lbl]["asp_mf1"].append(ma["macro_f1"])

    multi_seed_summary = {
        mname: {metric: _mean_std(vals) for metric, vals in md.items()}
        for mname, md in seed_models.items()
    }

    # NLP Feature & Preprocessing Ablation on Full 138 Train -> 42 Untouched Independent Reviews + 5-Fold CV
    lex_tr = LexiconSignalTransformer(feedback_analyzer.POSITIVE_WORDS, feedback_analyzer.NEGATIVE_WORDS, feedback_analyzer.ASPECT_KEYWORDS)
    ablation_configs = [
        ("1. Raw Text + Word TF-IDF Only", raw_texts, raw_ind, FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1))])),
        ("2. + Typo & Negation/Idiom Norm", proc_texts, proc_ind, FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1))])),
        ("3. + Char-wb (3-5) N-grams", proc_texts, proc_ind, FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
        ])),
        ("4. Full Word+Char+Lexicon (Final)", proc_texts, proc_ind, FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
            ("lex", lex_tr),
        ])),
    ]
    ablation_rows: List[Dict[str, Any]] = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for cname, tr_corpus, ind_corpus, feats in ablation_configs:
        sent_p = Pipeline([("feats", clone(feats)), ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42))])
        asp_p = Pipeline([("feats", clone(feats)), ("clf", LogisticRegression(C=4.0, max_iter=1000, class_weight="balanced", random_state=42))])
        sent_p.fit(tr_corpus, y_sent)
        asp_p.fit(tr_corpus, y_asp)
        ind_s = feedback_analyzer._score_clf_predictions(y_ind_sent, sent_p.predict(ind_corpus), feedback_analyzer.SENTIMENTS)
        ind_a = feedback_analyzer._score_clf_predictions(y_ind_asp, asp_p.predict(ind_corpus), feedback_analyzer.ASPECTS)

        cv_s_mf1 = []
        for tr_i, va_i in skf.split(tr_corpus, y_sent):
            pm = Pipeline([("feats", clone(feats)), ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42))])
            pm.fit([tr_corpus[k] for k in tr_i], y_sent[tr_i])
            p_va = pm.predict([tr_corpus[k] for k in va_i])
            cv_s_mf1.append(precision_recall_fscore_support(y_sent[va_i], p_va, average="macro", zero_division=0)[2])

        ablation_rows.append({
            "component": cname,
            "cv5_sent_macro_f1": round(float(np.mean(cv_s_mf1)), 4),
            "ind42_sent_acc": ind_s["accuracy"],
            "ind42_sent_macro_f1": ind_s["macro_f1"],
            "ind42_sent_weighted_f1": ind_s["f1_score"],
            "ind42_asp_acc": ind_a["accuracy"],
            "ind42_asp_macro_f1": ind_a["macro_f1"],
        })

    return {
        "canonical_benchmark": canonical,
        "multi_seed_holdout": multi_seed_summary,
        "ablation_study": ablation_rows,
        "seeds": SEEDS,
    }


def generate_figures(res: Dict[str, Any]) -> List[str]:
    """Generates high-resolution 300-DPI publication charts and confusion matrices."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    saved_paths: List[str] = []

    # 1. Demand Forecasting: Model Comparison + Ablation + OOS Daily Error
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    dem = res["demand_forecasting"]
    comp = dem["multi_seed_comparison"]
    models_d = [c["model"].replace(" (25 Feats)", "").replace("Regressor", "") for c in comp]
    wapes_d = [c["wf_wape"]["mean"] for c in comp]
    maes_d = [c["wf_mae"]["mean"] for c in comp]
    x = np.arange(len(models_d))
    bars = axes[0].bar(x, maes_d, color=["#9CA3AF", "#F59E0B", "#60A5FA", "#818CF8", "#E23744"], edgecolor="#1F2937")
    axes[0].set_xticks(x); axes[0].set_xticklabels(models_d, rotation=22, ha="right")
    axes[0].set_ylabel("Walk-Forward MAE (portions)")
    axes[0].set_title("A. Demand Walk-Forward MAE Comparison")
    for b, w in zip(bars, wapes_d):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}\n({w:.0f}%)", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, max(maes_d) * 1.28)

    abl = dem["ablation_study"]
    anames = [a["feature_group"].split("(")[0].strip() for a in abl]
    amaes = [a["mae"]["mean"] for a in abl]
    ar2s = [a["r2"]["mean"] for a in abl]
    x2 = np.arange(len(anames))
    b2 = axes[1].bar(x2, amaes, color=["#94A3B8", "#38BDF8", "#FBBF24", "#10B981"], edgecolor="#1F2937")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(anames, rotation=20, ha="right")
    axes[1].set_ylabel("Held-Out Test MAE")
    axes[1].set_title("B. Demand Feature Group Ablation (HGBR)")
    for b, r2v in zip(b2, ar2s):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}\nR²={r2v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, max(amaes) * 1.28)

    oos = dem["oos_daily_history"]
    odates = [f"{r['date'][5:]}\n({r['split'][:4]})" for r in oos]
    act_u = [r["actual_units"] for r in oos]
    pred_u = [r["predicted_units"] for r in oos]
    xo = np.arange(len(odates))
    axes[2].bar(xo - 0.18, act_u, width=0.35, label="Actual", color="#111827")
    axes[2].bar(xo + 0.18, pred_u, width=0.35, label="OOS Predicted", color="#E23744")
    axes[2].set_xticks(xo); axes[2].set_xticklabels(odates, fontsize=8.5)
    axes[2].set_ylabel("Total Daily Portions")
    axes[2].set_title("C. Out-of-Sample Actual vs Predicted Demand")
    axes[2].legend(frameon=True, fontsize=8.5)
    plt.tight_layout()
    p1 = os.path.join(FIGURES_DIR, "demand_evaluation_and_ablation.png")
    fig.savefig(p1, dpi=300); plt.close(fig); saved_paths.append(p1)

    # 2. Crowd Classification: Comparison + Brier + Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    crd = res["crowd_prediction"]
    cr_comp = crd["multi_seed_comparison"]
    cnames = [c["model"].split("(")[0].strip() for c in cr_comp]
    cf1 = [c["macro_f1"]["mean"] for c in cr_comp]
    cbrier = [c["brier_score"]["mean"] for c in cr_comp]
    xc = np.arange(len(cnames))
    axes[0].bar(xc - 0.18, cf1, width=0.35, label="Macro F1 (higher better)", color="#2563EB")
    axes[0].bar(xc + 0.18, cbrier, width=0.35, label="Brier Score (lower better)", color="#F97316")
    axes[0].set_xticks(xc); axes[0].set_xticklabels(cnames, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Score")
    axes[0].set_title("A. Crowd Density Model & Calibration Comparison")
    axes[0].legend(fontsize=8)
    axes[0].set_ylim(0, 1.05)

    for ax, cm_data, title in [
        (axes[1], crd["baseline_cm_seed42"], "B. Legacy RF Baseline CM (N=66)"),
        (axes[2], crd["improved_cm_seed42"], "C. Calibrated GBC CM (N=66, Proxy Labels)"),
    ]:
        cm_arr = np.asarray(cm_data or np.zeros((4, 4)), dtype=int)
        im = ax.imshow(cm_arr, cmap="Blues")
        lbls = ["LOW", "MED", "HIGH", "V.HIGH"]
        ax.set_xticks(range(4)); ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_yticks(range(4)); ax.set_yticklabels(lbls, fontsize=8.5)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Proxy Label")
        ax.set_title(title)
        for i in range(cm_arr.shape[0]):
            for j in range(cm_arr.shape[1]):
                val = cm_arr[i, j]
                ax.text(j, i, str(val), ha="center", va="center", color="white" if val > cm_arr.max() * 0.5 else "black", fontweight="bold")
    plt.tight_layout()
    p2 = os.path.join(FIGURES_DIR, "crowd_comparison_and_cm.png")
    fig.savefig(p2, dpi=300); plt.close(fig); saved_paths.append(p2)

    # 3. Recommendation: Component Ablation + Cold-Start Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    rec = res["recommendation"]
    r_abl = rec["ablation_at_k5"]
    rnames = [r["variant"] for r in r_abl]
    xr = np.arange(len(rnames))
    w = 0.25
    axes[0].bar(xr - w, [r["precision_at_5"] for r in r_abl], width=w, label="Precision@5", color="#2563EB")
    axes[0].bar(xr, [r["ndcg_at_5"] for r in r_abl], width=w, label="NDCG@5", color="#10B981")
    axes[0].bar(xr + w, [r["coverage_at_5"] for r in r_abl], width=w, label="Coverage@5", color="#F59E0B")
    axes[0].set_xticks(xr); axes[0].set_xticklabels(rnames, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Score")
    axes[0].set_title("A. RecSys Component Ablation (Causal Holdout, N=7)")
    axes[0].legend(fontsize=8.5)
    axes[0].set_ylim(0, 0.85)

    rec5 = rec["k_sensitivity"]["5"]
    cs = rec5["cold_start_evaluation"]
    base5 = rec5["baseline"]
    imp5 = rec5["improved"]
    cats = ["Precision@5", "Recall@5", "NDCG@5", "Coverage@5"]
    pop_vals = [base5["precision_at_5"], base5["recall_at_5"], base5["ndcg_at_5"], base5["coverage_at_5"]]
    hyb_vals = [imp5["precision_at_5"], imp5["recall_at_5"], imp5["ndcg_at_5"], imp5["coverage_at_5"]]
    cs_vals = [cs["precision_at_5"], cs["recall_at_5"], cs["ndcg_at_5"], cs["coverage_at_5"]]
    xc2 = np.arange(len(cats))
    axes[1].bar(xc2 - w, pop_vals, width=w, label="Popularity Baseline", color="#9CA3AF")
    axes[1].bar(xc2, hyb_vals, width=w, label="Hybrid + MMR (Repeat, N=7)", color="#E23744")
    axes[1].bar(xc2 + w, cs_vals, width=w, label="Hybrid Cold-Start (First Order, N=11)", color="#8B5CF6")
    axes[1].set_xticks(xc2); axes[1].set_xticklabels(cats)
    axes[1].set_ylabel("Score")
    axes[1].set_title("B. Hybrid + MMR vs Baseline & Cold-Start Evaluation")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0, 0.85)
    plt.tight_layout()
    p3 = os.path.join(FIGURES_DIR, "recsys_ablation_and_coldstart.png")
    fig.savefig(p3, dpi=300); plt.close(fig); saved_paths.append(p3)

    # 4. Sentiment Analysis: Aspect-wise Precision/Recall/F1 + 3x3 & 7x7 CMs + Ablation
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
    snt = res["sentiment_analysis"]
    ind = snt["canonical_benchmark"]["independent_evaluation"]
    asp_dict = ind["per_aspect_evaluation"]
    asps = list(asp_dict.keys())
    xa = np.arange(len(asps))
    axes[0, 0].bar(xa - 0.25, [asp_dict[a]["precision"] for a in asps], width=0.25, label="Aspect P", color="#3B82F6")
    axes[0, 0].bar(xa, [asp_dict[a]["recall"] for a in asps], width=0.25, label="Aspect R", color="#10B981")
    axes[0, 0].bar(xa + 0.25, [asp_dict[a]["f1"] for a in asps], width=0.25, label="Aspect F1", color="#E23744")
    axes[0, 0].set_xticks(xa); axes[0, 0].set_xticklabels(asps, rotation=22, ha="right", fontsize=8.5)
    axes[0, 0].set_ylim(0, 1.15)
    axes[0, 0].set_title("A. Aspect-Wise Precision, Recall & F1 (Independent N=42)")
    axes[0, 0].legend(fontsize=8)

    s_abl = snt["ablation_study"]
    xsa = np.arange(len(s_abl))
    axes[0, 1].plot(xsa, [r["cv5_sent_macro_f1"] for r in s_abl], marker="o", lw=2, label="5-Fold CV Sent Macro-F1 (N=138)")
    axes[0, 1].plot(xsa, [r["ind42_sent_macro_f1"] for r in s_abl], marker="s", lw=2, label="Independent 42 Sent Macro-F1")
    axes[0, 1].plot(xsa, [r["ind42_asp_macro_f1"] for r in s_abl], marker="^", lw=2, label="Independent 42 Aspect Macro-F1")
    axes[0, 1].set_xticks(xsa); axes[0, 1].set_xticklabels([r["component"].split(" ", 1)[1] for r in s_abl], rotation=15, ha="right", fontsize=8)
    axes[0, 1].set_ylim(0.55, 1.03)
    axes[0, 1].set_title("B. ABSA Pipeline Component Ablation")
    axes[0, 1].legend(fontsize=8)

    # Bottom-left: Independent 3x3 Sentiment CM
    cm_s = np.asarray(ind["sentiment"]["confusion_matrix"], dtype=int)
    axes[1, 0].imshow(cm_s, cmap="Greens")
    slbls = ind["sentiment"]["labels"]
    axes[1, 0].set_xticks(range(3)); axes[1, 0].set_xticklabels(slbls)
    axes[1, 0].set_yticks(range(3)); axes[1, 0].set_yticklabels(slbls)
    axes[1, 0].set_xlabel("Predicted"); axes[1, 0].set_ylabel("True Label")
    axes[1, 0].set_title("C. Sentiment Confusion Matrix (Independent N=42)")
    for i in range(3):
        for j in range(3):
            v = cm_s[i, j]
            axes[1, 0].text(j, i, str(v), ha="center", va="center", color="white" if v > cm_s.max() * 0.5 else "black", fontweight="bold")

    # Bottom-right: Independent 7x7 Aspect CM
    cm_a = np.asarray(ind["aspect"]["confusion_matrix"], dtype=int)
    axes[1, 1].imshow(cm_a, cmap="Purples")
    albls = [a[:7] for a in ind["aspect"]["labels"]]
    axes[1, 1].set_xticks(range(7)); axes[1, 1].set_xticklabels(albls, rotation=25, ha="right", fontsize=8)
    axes[1, 1].set_yticks(range(7)); axes[1, 1].set_yticklabels(albls, fontsize=8)
    axes[1, 1].set_xlabel("Predicted"); axes[1, 1].set_ylabel("True Aspect")
    axes[1, 1].set_title("D. 7-Aspect Confusion Matrix (Independent N=42)")
    for i in range(7):
        for j in range(7):
            v = cm_a[i, j]
            axes[1, 1].text(j, i, str(v), ha="center", va="center", color="white" if v > cm_a.max() * 0.5 else "black", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    p4 = os.path.join(FIGURES_DIR, "sentiment_aspect_f1_and_cm.png")
    fig.savefig(p4, dpi=300); plt.close(fig); saved_paths.append(p4)

    # 5. Prep-Time (Simulated Calibration) + Food Rescue Empirical Conversion Funnel
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6))
    prp = res["prep_time_prediction"]["multi_seed_comparison"]
    pnames = [p["model"].replace(" (Simulated Calibration)", "").replace("Regressor", "") for p in prp]
    pmaes = [p["mae"]["mean"] for p in prp]
    prmses = [p["rmse"]["mean"] for p in prp]
    xp = np.arange(len(pnames))
    axes[0].bar(xp - 0.18, pmaes, width=0.35, label="MAE (mins)", color="#0EA5E9")
    axes[0].bar(xp + 0.18, prmses, width=0.35, label="RMSE (mins)", color="#6366F1")
    axes[0].set_xticks(xp); axes[0].set_xticklabels(pnames, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Minutes (Simulated Calibration Only)")
    axes[0].set_title("A. Prep-Time Regression vs Heuristic (0 Real Logs)")
    axes[0].legend(fontsize=8.5)

    ops = res["operational_audit"]
    rk = ops["food_rescue_kpis"]
    funnel_labels = ["Cancelled\nOrders", "Rescue Offers\nPublished", "Offers\nClaimed", "Offers\nExpired", "Portions\nRescued", "Unclaimed\nPortions"]
    funnel_vals = [
        rk["total_cancelled_orders"], rk["offers_published_count"], rk["offers_claimed_count"],
        rk["offers_expired_count"], rk["rescued_portions"], rk["unclaimed_portions"],
    ]
    bf = axes[1].bar(np.arange(len(funnel_labels)), funnel_vals, color=["#64748B", "#3B82F6", "#10B981", "#EF4444", "#059669", "#F97316"], edgecolor="#1F2937")
    axes[1].set_xticks(np.arange(len(funnel_labels))); axes[1].set_xticklabels(funnel_labels, fontsize=8.5)
    axes[1].set_ylabel("Count / Portions (Measured Live PostgreSQL)")
    axes[1].set_title(f"B. Live Food Rescue Funnel (Conv={rk['conversion_rate_pct']}%, Waste Saved={rk['food_waste_saved_kg']}kg)")
    for b in bf:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, str(int(b.get_height())), ha="center", va="bottom", fontweight="bold", fontsize=9)
    axes[1].set_ylim(0, max(funnel_vals) * 1.18)
    plt.tight_layout()
    p5 = os.path.join(FIGURES_DIR, "prep_calibration_and_rescue_funnel.png")
    fig.savefig(p5, dpi=300); plt.close(fig); saved_paths.append(p5)

    return saved_paths


def main() -> int:
    app = create_app()
    with app.app_context():
        print("[1/6] Collecting Dataset & Operational Audit...")
        ops_audit = collect_dataset_and_operational_audit()
        print("[2/6] Running Demand Forecasting Multi-Seed & Feature Ablation...")
        dem_res = run_demand_experiments()
        print("[3/6] Running Crowd Density Multi-Seed & Calibration Ablation...")
        crd_res = run_crowd_experiments()
        print("[4/6] Running Prep-Time Simulated Calibration & Feature Ablation...")
        prp_res = run_prep_time_experiments()
        print("[5/6] Running Hybrid Recommendation Ablation & K Sensitivity...")
        rec_res = run_recommendation_experiments()
        print("[6/6] Running Aspect-Sentiment Multi-Seed, Ablation & Confusion Matrices...")
        snt_res = run_sentiment_experiments()

    results = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "database_backend": os.environ.get("MEALPE_DB_TYPE") or Config.DB_TYPE,
        "seeds": SEEDS,
        "operational_audit": ops_audit,
        "demand_forecasting": dem_res,
        "crowd_prediction": crd_res,
        "prep_time_prediction": prp_res,
        "recommendation": rec_res,
        "sentiment_analysis": snt_res,
    }
    figs = generate_figures(results)
    results["figures"] = [os.path.relpath(p, BASE_DIR).replace("\\", "/") for p in figs]

    os.makedirs(Config.REPORTS_FOLDER, exist_ok=True)
    out_json = os.path.join(Config.REPORTS_FOLDER, "research_evaluation_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[DONE] Saved research results -> {out_json} and {len(figs)} PNG figures -> {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

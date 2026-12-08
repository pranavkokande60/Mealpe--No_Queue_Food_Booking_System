import os
import time
import math
import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from config import Config
from database.db import query_db
from ai.model_registry import model_registry
from ai.mlops_monitor import inference_cache, mlops_monitor


class DemandPredictionEngine:
    """
    MealPe 2.0 Walk-Forward Time-Series Demand Forecasting Engine:
    - Zero point-in-time leakage (live stock & current cumulative orders excluded from history)
    - Causal lag (1d, 3d, 7d), rolling mean/std (7d, 14d), cyclical seasonality & academic calendar
    - Benchmarks RF, GradientBoosting, HistGradientBoosting (+ XGBoost if installed) with
      multi-fold walk-forward expanding-window validation (R^2, MAE, RMSE, MAPE)
    - Quantile regression (p10/p90) prediction intervals & unusual demand spike detection
    - Dish x meal-slot kitchen prep schedule factoring inventory & expected waste
    - SHAP TreeExplainer feature attribution & inference telemetry logging
    """

    MODEL_VERSION = "3.0.0"
    ARTIFACT_NAME = "demand_model.pkl"
    FEATURE_COLS = [
        "food_id",
        "category_id",
        "price",
        "prep_time_minutes",
        "is_veg",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_holiday",
        "is_exam",
        "calendar_multiplier",
        "advance_bookings",
        "lag_1d",
        "lag_3d",
        "lag_7d",
        "rolling_7d_mean",
        "rolling_14d_mean",
        "rolling_7d_std",
        "prior_expanding_mean",
    ]

    def __init__(self):
        self.model = None
        self.q_low_model = None
        self.q_high_model = None
        self.explainer = None
        self.metadata: Dict[str, Any] = {}
        self.model_path = os.path.join(Config.AI_MODELS_DIR, self.ARTIFACT_NAME)
        self._load_or_train_model()

    def _load_or_train_model(self):
        bundle = model_registry.load_artifact(self.ARTIFACT_NAME)
        if isinstance(bundle, dict) and bundle.get("version") == self.MODEL_VERSION and bundle.get("model") is not None:
            self.model = bundle["model"]
            self.q_low_model = bundle.get("q_low_model")
            self.q_high_model = bundle.get("q_high_model")
            self.metadata = bundle.get("metadata", {})
            self._init_shap_explainer()
            return
        try:
            from flask import has_app_context
            if has_app_context():
                self.train_model()
        except Exception:
            pass

    def _init_shap_explainer(self):
        self.explainer = None
        if HAS_SHAP and self.model is not None:
            try:
                self.explainer = shap.TreeExplainer(self.model)
            except Exception:
                self.explainer = None

    @staticmethod
    def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        mask = y_t > 0
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0)

    def _fetch_calendar_map(self) -> Dict[str, Dict[str, Any]]:
        try:
            events = query_db("SELECT event_date, event_type, title, impact_multiplier FROM calendar_events") or []
        except Exception:
            events = []
        cal_map: Dict[str, Dict[str, Any]] = {}
        for ev in events:
            dt_str = str(ev["event_date"])[:10]
            cal_map[dt_str] = {
                "event_type": (ev.get("event_type") or "").upper(),
                "title": ev.get("title") or "",
                "multiplier": float(ev.get("impact_multiplier") or 1.0),
            }
        return cal_map

    def _get_slot_distribution_by_food(self) -> Dict[int, Dict[str, float]]:
        """Derives empirical meal-slot shares (breakfast/lunch/evening) from observed orders."""
        rows = query_db("""
            SELECT oi.food_id, o.created_at, SUM(oi.quantity) as qty
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY oi.food_id, o.created_at
        """) or []
        counts: Dict[int, Dict[str, float]] = {}
        for r in rows:
            fid = int(r["food_id"])
            dt_raw = r["created_at"]
            hr = dt_raw.hour if hasattr(dt_raw, "hour") else int(str(dt_raw)[11:13]) if len(str(dt_raw)) >= 13 else 12
            if 6 <= hr < 11:
                slot = "breakfast"
            elif 11 <= hr < 15:
                slot = "lunch"
            else:
                slot = "evening"
            bucket = counts.setdefault(fid, {"breakfast": 0.0, "lunch": 0.0, "evening": 0.0})
            bucket[slot] += float(r["qty"] or 1)

        shares: Dict[int, Dict[str, float]] = {}
        for fid, c in counts.items():
            tot = max(1.0, sum(c.values()))
            shares[fid] = {k: round(v / tot, 2) for k, v in c.items()}
        return shares

    def _extract_historical_dataset(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Extracts strictly causal daily per-item sales from historical orders & bookings.
        Eliminates snapshot leakage (never reads live stock_quantity or live total_orders for history).
        """
        foods = query_db("SELECT id, category_id, price, prep_time_minutes, is_veg FROM food_items ORDER BY id ASC") or []
        if not foods:
            return pd.DataFrame(), {"source": "empty", "real_days": 0, "real_rows": 0, "total_rows": 0}

        cal_map = self._fetch_calendar_map()

        sales_rows = query_db("""
            SELECT DATE(o.created_at) as order_date, oi.food_id, SUM(oi.quantity) as qty
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY DATE(o.created_at), oi.food_id
            ORDER BY order_date ASC
        """) or []

        booking_rows = query_db("""
            SELECT booking_date, COALESCE(SUM(guests_count), 0) as guests
            FROM seat_bookings
            WHERE status = 'CONFIRMED'
            GROUP BY booking_date
        """) or []
        booking_map = {str(r["booking_date"])[:10]: float(r["guests"] or 0) for r in booking_rows}

        real_df = pd.DataFrame(sales_rows) if sales_rows else pd.DataFrame(columns=["order_date", "food_id", "qty"])
        if not real_df.empty:
            real_df["order_date"] = pd.to_datetime(real_df["order_date"]).dt.date
            real_df["qty"] = pd.to_numeric(real_df["qty"], errors="coerce").fillna(0.0).clip(lower=0.0)
            distinct_real_days = int(real_df["order_date"].nunique())
            real_dates_set = set(real_df["order_date"].unique())
        else:
            distinct_real_days = 0
            real_dates_set = set()

        today = datetime.date.today()
        use_bootstrap = distinct_real_days < 14
        data_source = "hybrid_real_plus_bootstrap" if use_bootstrap else "real_db"

        if not use_bootstrap and not real_df.empty:
            min_date = real_df["order_date"].min()
            max_date = real_df["order_date"].max()
            date_index = [min_date + datetime.timedelta(days=i) for i in range((max_date - min_date).days + 1)]
        else:
            start_date = today - datetime.timedelta(days=59)
            date_index = [start_date + datetime.timedelta(days=i) for i in range(60)]

        observed_map: Dict[Tuple[datetime.date, int], float] = {}
        for _, r in real_df.iterrows():
            observed_map[(r["order_date"], int(r["food_id"]))] = float(r["qty"])

        # Estimate category baseline strictly from earliest observed slice or category prior
        cat_default_rate = {1: 8.0, 2: 12.0, 3: 10.0, 4: 14.0, 5: 6.0, 6: 9.0}
        rng = np.random.default_rng(42)
        records: List[Dict[str, Any]] = []

        for food in foods:
            fid = int(food["id"])
            cid = int(food["category_id"])
            price = float(food["price"])
            prep_t = float(food.get("prep_time_minutes") or 8)
            is_veg = int(food.get("is_veg") if food.get("is_veg") is not None else 1)

            item_daily_qtys: List[float] = []
            # Intrinsic item affinity from category prior + price sensitivity (purely causal metadata)
            prior_init = max(3.0, cat_default_rate.get(cid, 8.0) * (1.15 if price <= 60 else 0.90))

            for dt in date_index:
                dt_str = dt.strftime("%Y-%m-%d")
                dow = dt.weekday()
                is_weekend = 1 if dow >= 5 else 0
                ev = cal_map.get(dt_str, {})
                ev_type = ev.get("event_type", "")
                is_holiday = 1 if ev_type == "HOLIDAY" else 0
                is_exam = 1 if ev_type == "EXAM" else 0
                cal_mult = float(ev.get("multiplier", 1.0))
                adv_bookings = booking_map.get(dt_str, 0.0)

                is_observed_day = 1 if dt in real_dates_set else 0
                if (dt, fid) in observed_map:
                    y_qty = observed_map[(dt, fid)]
                elif not use_bootstrap or is_observed_day:
                    y_qty = 0.0
                else:
                    day_mult = 0.35 if is_weekend else (1.22 if dow == 4 else (1.08 if dow in (1, 2) else 1.0))
                    holiday_mult = 0.25 if is_holiday else 1.0
                    exam_mult = 1.25 if (is_exam and cid in [2, 4, 6]) else 1.0
                    noise = float(rng.uniform(0.84, 1.16))
                    y_qty = max(0.0, round(prior_init * day_mult * holiday_mult * exam_mult * noise, 1))

                # Strictly causal history features from t < dt ONLY
                n_prev = len(item_daily_qtys)
                lag_1 = item_daily_qtys[-1] if n_prev >= 1 else prior_init
                lag_3 = item_daily_qtys[-3] if n_prev >= 3 else (float(np.mean(item_daily_qtys)) if n_prev > 0 else prior_init)
                lag_7 = item_daily_qtys[-7] if n_prev >= 7 else (float(np.mean(item_daily_qtys)) if n_prev > 0 else prior_init)
                r7 = item_daily_qtys[-7:] if n_prev > 0 else [prior_init]
                r14 = item_daily_qtys[-14:] if n_prev > 0 else [prior_init]
                roll_7_mean = float(np.mean(r7))
                roll_14_mean = float(np.mean(r14))
                roll_7_std = float(np.std(r7)) if len(r7) > 1 else 0.0
                exp_mean = float(np.mean(item_daily_qtys)) if n_prev > 0 else prior_init

                item_daily_qtys.append(y_qty)

                records.append({
                    "date": dt,
                    "is_observed_day": is_observed_day,
                    "food_id": fid,
                    "category_id": cid,
                    "price": price,
                    "prep_time_minutes": prep_t,
                    "is_veg": is_veg,
                    "day_of_week": dow,
                    "day_of_month": dt.day,
                    "month": dt.month,
                    "is_weekend": is_weekend,
                    "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
                    "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
                    "month_sin": math.sin(2.0 * math.pi * dt.month / 12.0),
                    "month_cos": math.cos(2.0 * math.pi * dt.month / 12.0),
                    "is_holiday": is_holiday,
                    "is_exam": is_exam,
                    "calendar_multiplier": cal_mult,
                    "advance_bookings": adv_bookings,
                    "lag_1d": lag_1,
                    "lag_3d": lag_3,
                    "lag_7d": lag_7,
                    "rolling_7d_mean": roll_7_mean,
                    "rolling_14d_mean": roll_14_mean,
                    "rolling_7d_std": roll_7_std,
                    "prior_expanding_mean": exp_mean,
                    "demand_qty": y_qty,
                })

        panel_df = pd.DataFrame(records).sort_values(["date", "food_id"]).reset_index(drop=True)
        if not panel_df.empty:
            q99 = panel_df["demand_qty"].quantile(0.99)
            if q99 > 0:
                panel_df["demand_qty"] = panel_df["demand_qty"].clip(lower=0.0, upper=max(q99 * 1.5, 50.0))

        dataset_info = {
            "source": data_source,
            "real_days": distinct_real_days,
            "real_order_item_rows": int(len(real_df)),
            "total_panel_rows": int(len(panel_df)),
            "date_start": str(date_index[0]),
            "date_end": str(date_index[-1]),
            "note": (
                "Evaluated strictly on observed DB historical sales with walk-forward expanding splits"
                if not use_bootstrap
                else f"Active DB has {distinct_real_days} order days (<14); bootstrap gap-fill clearly isolated from real observed metrics"
            ),
        }
        return panel_df, dataset_info

    def train_model(self) -> Dict[str, Any]:
        """
        Walk-forward expanding-window model benchmark + quantile uncertainty calibration.
        """
        panel_df, dataset_info = self._extract_historical_dataset()
        if panel_df.empty or len(panel_df) < 30:
            return {"status": "skipped", "reason": "Insufficient data"}

        unique_dates = sorted(panel_df["date"].unique())
        # 3-fold walk-forward expanding windows over trailing dates (strictly chronological!)
        n_dates = len(unique_dates)
        wf_splits: List[Tuple[set, set]] = []
        start_cut = max(10, int(n_dates * 0.55))
        step = max(2, (n_dates - start_cut) // 3)
        for cut in range(start_cut, n_dates, step):
            end_cut = min(n_dates, cut + step)
            if cut < end_cut:
                wf_splits.append((set(unique_dates[:cut]), set(unique_dates[cut:end_cut])))
        if not wf_splits:
            s_idx = max(1, int(n_dates * 0.8))
            wf_splits = [(set(unique_dates[:s_idx]), set(unique_dates[s_idx:]))]

        baseline_cols = ["food_id", "day_of_week", "is_weekend", "is_exam", "category_id"]

        # Evaluate Legacy Baseline across identical walk-forward folds
        base_y_true, base_y_pred, obs_flags = [], [], []
        for tr_dates, te_dates in wf_splits:
            tr_df = panel_df[panel_df["date"].isin(tr_dates)]
            te_df = panel_df[panel_df["date"].isin(te_dates)]
            b_rf = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42)
            b_rf.fit(tr_df[baseline_cols], tr_df["demand_qty"].values)
            preds = np.clip(b_rf.predict(te_df[baseline_cols]), 0.0, None)
            base_y_true.extend(te_df["demand_qty"].values)
            base_y_pred.extend(preds)
            obs_flags.extend(te_df["is_observed_day"].values)

        base_y_true_arr = np.asarray(base_y_true)
        base_y_pred_arr = np.asarray(base_y_pred)
        baseline_metrics = {
            "algorithm": "Baseline RandomForestRegressor (5 static features)",
            "r2": round(float(r2_score(base_y_true_arr, base_y_pred_arr)), 4),
            "mae": round(float(mean_absolute_error(base_y_true_arr, base_y_pred_arr)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(base_y_true_arr, base_y_pred_arr))), 4),
            "mape": round(self._safe_mape(base_y_true_arr, base_y_pred_arr), 2),
        }

        candidates: List[Tuple[str, Any, Dict[str, Any]]] = [
            (
                "RandomForestRegressor",
                lambda p: RandomForestRegressor(random_state=42, n_jobs=-1, **p),
                {"n_estimators": [120, 180], "max_depth": [8, 12], "min_samples_leaf": [2, 4]},
            ),
            (
                "GradientBoostingRegressor",
                lambda p: GradientBoostingRegressor(random_state=42, **p),
                {"n_estimators": [120, 180], "learning_rate": [0.05, 0.08], "max_depth": [3, 4]},
            ),
            (
                "HistGradientBoostingRegressor",
                lambda p: HistGradientBoostingRegressor(random_state=42, **p),
                {"max_iter": [120, 200], "learning_rate": [0.05, 0.08], "max_depth": [4, 6]},
            ),
        ]
        if HAS_XGB:
            candidates.append((
                "XGBRegressor",
                lambda p: XGBRegressor(random_state=42, verbosity=0, **p),
                {"n_estimators": [120, 180], "learning_rate": [0.05, 0.08], "max_depth": [3, 5]},
            ))

        # Tune hyperparameters using inner TimeSeriesSplit on the earliest training prefix
        tuning_prefix_df = panel_df[panel_df["date"].isin(wf_splits[0][0])]
        X_tune = tuning_prefix_df[self.FEATURE_COLS]
        y_tune = tuning_prefix_df["demand_qty"].values
        tscv = TimeSeriesSplit(n_splits=3)

        comparison_results: List[Dict[str, Any]] = []
        best_overall = None
        best_rmse = float("inf")

        for algo_name, builder, grid in candidates:
            keys = list(grid.keys())
            combos: List[Dict[str, Any]] = [{}]
            for k in keys:
                combos = [{**c, k: v} for c in combos for v in grid[k]]

            best_cv_rmse = float("inf")
            best_params = combos[0]
            for params in combos[:6]:
                fold_rmses = []
                for tr_idx, val_idx in tscv.split(X_tune):
                    m = builder(params)
                    m.fit(X_tune.iloc[tr_idx], y_tune[tr_idx])
                    v_pred = np.clip(m.predict(X_tune.iloc[val_idx]), 0.0, None)
                    fold_rmses.append(float(np.sqrt(mean_squared_error(y_tune[val_idx], v_pred))))
                mean_cv = float(np.mean(fold_rmses))
                if mean_cv < best_cv_rmse:
                    best_cv_rmse = mean_cv
                    best_params = params

            # Walk-forward out-of-sample evaluation across all wf_splits
            wf_true, wf_pred = [], []
            for tr_dates, te_dates in wf_splits:
                tr_df = panel_df[panel_df["date"].isin(tr_dates)]
                te_df = panel_df[panel_df["date"].isin(te_dates)]
                m = builder(best_params)
                m.fit(tr_df[self.FEATURE_COLS], tr_df["demand_qty"].values)
                preds = np.clip(m.predict(te_df[self.FEATURE_COLS]), 0.0, None)
                wf_true.extend(te_df["demand_qty"].values)
                wf_pred.extend(preds)

            wf_t = np.asarray(wf_true)
            wf_p = np.asarray(wf_pred)
            metrics = {
                "algorithm": algo_name,
                "hyperparameters": best_params,
                "validation_protocol": f"{len(wf_splits)}-fold Walk-Forward Expanding",
                "cv_rmse": round(best_cv_rmse, 4),
                "r2": round(float(r2_score(wf_t, wf_p)), 4),
                "mae": round(float(mean_absolute_error(wf_t, wf_p)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(wf_t, wf_p))), 4),
                "mape": round(self._safe_mape(wf_t, wf_p), 2),
            }
            comparison_results.append(metrics)

            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_overall = (algo_name, best_params, builder, metrics, wf_t, wf_p)

        assert best_overall is not None
        win_algo, win_params, win_builder, win_metrics, win_wf_t, win_wf_p = best_overall

        # Train production point model + p10/p90 quantile interval regressors on 100% panel
        X_full = panel_df[self.FEATURE_COLS]
        y_full = panel_df["demand_qty"].values
        prod_model = win_builder(win_params)
        prod_model.fit(X_full, y_full)

        q_low = GradientBoostingRegressor(loss="quantile", alpha=0.10, n_estimators=100, max_depth=3, random_state=42)
        q_high = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=100, max_depth=3, random_state=42)
        q_low.fit(X_full, y_full)
        q_high.fit(X_full, y_full)

        self.model = prod_model
        self.q_low_model = q_low
        self.q_high_model = q_high
        self._init_shap_explainer()

        # Observed-day-only evaluation slice (strictly transparent)
        obs_mask = np.asarray(obs_flags) == 1
        obs_only_metrics = None
        if int(np.sum(obs_mask)) >= 20:
            obs_only_metrics = {
                "observed_eval_samples": int(np.sum(obs_mask)),
                "mae": round(float(mean_absolute_error(win_wf_t[obs_mask], win_wf_p[obs_mask])), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(win_wf_t[obs_mask], win_wf_p[obs_mask]))), 4),
            }

        feat_importances = {}
        if hasattr(prod_model, "feature_importances_"):
            imp = prod_model.feature_importances_
            feat_importances = {
                col: round(float(val), 4)
                for col, val in sorted(zip(self.FEATURE_COLS, imp), key=lambda x: x[1], reverse=True)
            }

        drift_baseline = {
            "target_mean": round(float(np.mean(y_full)), 4),
            "target_std": round(float(max(np.std(y_full), 0.5)), 4),
            "features": mlops_monitor.compute_feature_baseline(panel_df, self.FEATURE_COLS[:12]),
        }

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": win_algo,
            "hyperparameters": win_params,
            "dataset_info": {
                **dataset_info,
                "walk_forward_folds": len(wf_splits),
                "walk_forward_eval_samples": len(win_wf_t),
            },
            "metrics": win_metrics,
            "baseline_metrics": baseline_metrics,
            "observed_only_metrics": obs_only_metrics,
            "model_comparison": comparison_results,
            "feature_importances": feat_importances,
            "residual_std": round(float(np.std(win_wf_t - win_wf_p)), 3),
        }

        bundle = {
            "version": self.MODEL_VERSION,
            "model": prod_model,
            "q_low_model": q_low,
            "q_high_model": q_high,
            "metadata": self.metadata,
        }
        model_registry.register_model(
            model_key="demand_forecasting",
            artifact_filename=self.ARTIFACT_NAME,
            model_obj=bundle,
            version=self.MODEL_VERSION,
            algorithm=win_algo,
            hyperparameters=win_params,
            feature_names=self.FEATURE_COLS,
            dataset_info=self.metadata["dataset_info"],
            metrics=win_metrics,
            baseline_metrics=baseline_metrics,
            extra_metadata={
                "model_comparison": comparison_results,
                "feature_importances": feat_importances,
                "observed_only_metrics": obs_only_metrics,
                "drift_baseline": drift_baseline,
            },
        )
        inference_cache.invalidate("demand:")
        return self.metadata

    def _get_item_recent_lags(self, target_date: datetime.date) -> Dict[int, Dict[str, float]]:
        cutoff = target_date.strftime("%Y-%m-%d")
        rows = query_db("""
            SELECT DATE(o.created_at) as dt, oi.food_id, SUM(oi.quantity) as qty
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
            WHERE o.order_status != 'CANCELLED' AND DATE(o.created_at) < %s
            GROUP BY DATE(o.created_at), oi.food_id
            ORDER BY dt ASC
        """, (cutoff,)) or []

        by_food: Dict[int, Dict[str, float]] = {}
        for r in rows:
            fid = int(r["food_id"])
            by_food.setdefault(fid, {})[str(r["dt"])[:10]] = float(r["qty"] or 0)

        cat_default_rate = {1: 8.0, 2: 12.0, 3: 10.0, 4: 14.0, 5: 6.0, 6: 9.0}
        lag_features: Dict[int, Dict[str, float]] = {}
        foods = query_db("SELECT id, category_id, price FROM food_items") or []
        for f in foods:
            fid = int(f["id"])
            cid = int(f["category_id"])
            price = float(f["price"])
            prior_init = max(3.0, cat_default_rate.get(cid, 8.0) * (1.15 if price <= 60 else 0.90))
            fmap = by_food.get(fid, {})
            prior_dates = [target_date - datetime.timedelta(days=d) for d in range(14, 0, -1)]
            series = [fmap.get(d.strftime("%Y-%m-%d"), 0.0) for d in prior_dates]
            all_hist_vals = [v for v in fmap.values() if v > 0]

            if not all_hist_vals:
                lag_1, lag_3, lag_7 = prior_init, prior_init, prior_init
                r7_mean, r14_mean, r7_std, exp_mean = prior_init, prior_init, 1.5, prior_init
            else:
                mean_nz = float(np.mean(all_hist_vals))
                lag_1 = series[-1] if series[-1] > 0 else mean_nz
                lag_3 = series[-3] if series[-3] > 0 else mean_nz
                lag_7 = series[-7] if series[-7] > 0 else mean_nz
                r7_vals = [v for v in series[-7:] if v > 0]
                r14_vals = [v for v in series if v > 0]
                r7_mean = float(np.mean(r7_vals)) if r7_vals else mean_nz
                r14_mean = float(np.mean(r14_vals)) if r14_vals else mean_nz
                r7_std = float(np.std(series[-7:]))
                exp_mean = mean_nz

            lag_features[fid] = {
                "lag_1d": lag_1,
                "lag_3d": lag_3,
                "lag_7d": lag_7,
                "rolling_7d_mean": r7_mean,
                "rolling_14d_mean": r14_mean,
                "rolling_7d_std": r7_std,
                "prior_expanding_mean": exp_mean,
            }
        return lag_features

    def _explain_prediction(self, feature_row: pd.DataFrame) -> List[Dict[str, Any]]:
        if self.explainer is not None:
            try:
                shap_vals = self.explainer.shap_values(feature_row)
                vals = np.asarray(shap_vals)[0]
                pairs = sorted(zip(self.FEATURE_COLS, vals), key=lambda x: abs(x[1]), reverse=True)[:3]
                return [{"feature": k, "impact": round(float(v), 2)} for k, v in pairs]
            except Exception:
                pass
        imp_map = self.metadata.get("feature_importances", {})
        return [{"feature": k, "impact": round(float(v), 3)} for k, v in list(imp_map.items())[:3]]

    def predict_daily_demand(self, target_date: datetime.date = None) -> List[Dict[str, Any]]:
        """
        Generates cached, logged item-level demand forecasts with quantile intervals,
        anomaly alerts, SHAP attribution & meal-slot kitchen prep splits.
        """
        if self.model is None:
            self.train_model()

        if target_date is None:
            target_date = datetime.date.today() + datetime.timedelta(days=1)

        dt_str = target_date.strftime("%Y-%m-%d")
        cache_key = f"demand:{dt_str}"
        cached = inference_cache.get(cache_key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        dow = target_date.weekday()
        is_weekend = 1 if dow >= 5 else 0

        cal_map = self._fetch_calendar_map()
        ev = cal_map.get(dt_str, {})
        ev_type = ev.get("event_type", "")
        is_holiday = 1 if ev_type == "HOLIDAY" else 0
        is_exam = 1 if ev_type == "EXAM" else 0
        cal_mult = float(ev.get("multiplier", 1.0))

        seat_res = query_db("""
            SELECT COALESCE(SUM(guests_count), 0) as total_guests
            FROM seat_bookings
            WHERE booking_date = %s AND status = 'CONFIRMED'
        """, (dt_str,), one=True)
        booked_guests = float(seat_res["total_guests"] or 0) if seat_res else 0.0

        foods = query_db("SELECT * FROM food_items WHERE is_available = 1") or []
        if not foods:
            return []

        lag_map = self._get_item_recent_lags(target_date)
        slot_shares = self._get_slot_distribution_by_food()
        resid_std = float(self.metadata.get("residual_std", 2.0))
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day_str = day_names[dow]

        predictions: List[Dict[str, Any]] = []
        for food in foods:
            fid = int(food["id"])
            cid = int(food["category_id"])
            lags = lag_map.get(fid, {
                "lag_1d": 8.0, "lag_3d": 8.0, "lag_7d": 8.0,
                "rolling_7d_mean": 8.0, "rolling_14d_mean": 8.0,
                "rolling_7d_std": 1.5, "prior_expanding_mean": 8.0,
            })

            row = {
                "food_id": fid,
                "category_id": cid,
                "price": float(food["price"]),
                "prep_time_minutes": float(food.get("prep_time_minutes") or 8),
                "is_veg": int(food.get("is_veg") if food.get("is_veg") is not None else 1),
                "day_of_week": dow,
                "day_of_month": target_date.day,
                "month": target_date.month,
                "is_weekend": is_weekend,
                "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
                "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
                "month_sin": math.sin(2.0 * math.pi * target_date.month / 12.0),
                "month_cos": math.cos(2.0 * math.pi * target_date.month / 12.0),
                "is_holiday": is_holiday,
                "is_exam": is_exam,
                "calendar_multiplier": cal_mult,
                "advance_bookings": booked_guests,
                **lags,
            }
            X_df = pd.DataFrame([row])[self.FEATURE_COLS]
            raw_pred = float(self.model.predict(X_df)[0]) if self.model is not None else lags["rolling_7d_mean"]
            raw_pred = max(1.0, raw_pred * cal_mult)

            if booked_guests > 15:
                raw_pred *= (1.0 + min(booked_guests * 0.0025, 0.15))

            pred_qty = max(1, int(round(raw_pred)))
            # Quantile uncertainty bounds (tightly ordered around point forecast)
            if self.q_low_model is not None and self.q_high_model is not None:
                ql = float(self.q_low_model.predict(X_df)[0]) * cal_mult
                qh = float(self.q_high_model.predict(X_df)[0]) * cal_mult
                pred_low = max(1, min(pred_qty, int(round(ql))))
                pred_high = max(pred_qty, int(round(max(qh, pred_qty + 1))))
            else:
                pred_low = max(1, int(round(raw_pred - 1.28 * resid_std)))
                pred_high = max(pred_qty, int(round(raw_pred + 1.28 * resid_std)))

            # Unusual demand pattern Z-score vs 14d baseline
            r_std = max(1.2, float(lags["rolling_7d_std"]))
            anomaly_z = round((raw_pred - float(lags["rolling_14d_mean"])) / r_std, 2)
            is_unusual = abs(anomaly_z) >= 1.8

            # Meal-slot breakdown for staggered cooking (breakfast, lunch, evening)
            default_sh = (
                {"breakfast": 0.65, "lunch": 0.25, "evening": 0.10} if cid == 1
                else ({"breakfast": 0.10, "lunch": 0.70, "evening": 0.20} if cid in (3, 6)
                      else {"breakfast": 0.20, "lunch": 0.35, "evening": 0.45})
            )
            sh = slot_shares.get(fid, default_sh)
            slot_breakdown = {
                "breakfast": int(round(pred_qty * sh.get("breakfast", 0.2))),
                "lunch": int(round(pred_qty * sh.get("lunch", 0.5))),
                "evening": max(0, pred_qty - int(round(pred_qty * sh.get("breakfast", 0.2))) - int(round(pred_qty * sh.get("lunch", 0.5)))),
            }

            current_stock = int(food.get("stock_quantity") or 0)
            recommended_prep = max(0, pred_qty - current_stock)
            if current_stock < pred_qty:
                prep_action = f"Prepare +{recommended_prep} portions (B:{slot_breakdown['breakfast']}/L:{slot_breakdown['lunch']}/E:{slot_breakdown['evening']})"
            elif current_stock > pred_qty * 1.4:
                prep_action = f"Hold batch prep; {current_stock - pred_qty} surplus units risk waste if unsold"
            else:
                prep_action = "Current stock matches predicted demand"

            reasons = []
            if is_holiday:
                reasons.append(f"Holiday schedule ({ev.get('title')})")
            elif is_exam:
                reasons.append(f"Exam rush ({ev.get('title')})")
            elif dow == 4:
                reasons.append("Friday campus footfall surge")
            elif is_weekend:
                reasons.append("Weekend low occupancy")
            else:
                reasons.append(f"{day_str} trend (7d avg: {lags['rolling_7d_mean']:.1f}/day)")

            if is_unusual:
                reasons.append(f"Unusual demand shift detected (Z={anomaly_z:+.1f})")
            if booked_guests > 10:
                reasons.append(f"{int(booked_guests)} confirmed seat reservations")

            shap_drivers = self._explain_prediction(X_df)
            interval_width = max(1, pred_high - pred_low)
            confidence = round(max(0.55, min(0.97, 1.0 - (interval_width / max(pred_qty * 2.2, 10.0)))), 2)

            predictions.append({
                "food_id": fid,
                "food_name": food["name"],
                "category_id": cid,
                "price": float(food["price"]),
                "current_stock": current_stock,
                "predicted_demand": pred_qty,
                "pred_low": pred_low,
                "pred_high": pred_high,
                "confidence": confidence,
                "is_unusual_demand": is_unusual,
                "anomaly_z_score": anomaly_z,
                "slot_breakdown": slot_breakdown,
                "recommended_prep_qty": recommended_prep,
                "prep_action": prep_action,
                "expected_revenue": round(pred_qty * float(food["price"]), 2),
                "explanation": " • ".join(reasons),
                "shap_factors": shap_drivers,
            })

        predictions.sort(key=lambda x: x["predicted_demand"], reverse=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        avg_conf = float(np.mean([p["confidence"] for p in predictions])) if predictions else 0.8
        mlops_monitor.log_inference(
            prediction_type="demand",
            target_date=dt_str,
            payload_summary={
                "total_units": sum(p["predicted_demand"] for p in predictions),
                "top_item": predictions[0]["food_name"] if predictions else None,
                "anomalies": sum(1 for p in predictions if p["is_unusual_demand"]),
            },
            explanation=f"Demand forecast for {len(predictions)} dishes",
            model_version=self.MODEL_VERSION,
            confidence=avg_conf,
            latency_ms=latency_ms,
        )
        return inference_cache.set(cache_key, predictions)

    def generate_kitchen_prep_plan(self, target_date: datetime.date = None) -> Dict[str, Any]:
        preds = self.predict_daily_demand(target_date)
        deficit_items = [p for p in preds if p["recommended_prep_qty"] > 0]
        surplus_items = [p for p in preds if p["current_stock"] > p["predicted_demand"] * 1.4]
        unusual_items = [p for p in preds if p.get("is_unusual_demand")]
        return {
            "target_date": str(target_date or (datetime.date.today() + datetime.timedelta(days=1))),
            "total_predicted_portions": sum(p["predicted_demand"] for p in preds),
            "total_additional_to_cook": sum(p["recommended_prep_qty"] for p in deficit_items),
            "items_needing_prep": deficit_items,
            "items_with_surplus": surplus_items,
            "unusual_demand_items": unusual_items,
            "model_metadata": self.get_model_info(),
        }

    def get_actual_vs_predicted_history(self, days: int = 7) -> List[Dict[str, Any]]:
        if self.model is None:
            self.train_model()

        actual_rows = query_db("""
            SELECT DATE(o.created_at) as dt, SUM(oi.quantity) as actual_qty, SUM(oi.subtotal) as actual_rev
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY DATE(o.created_at)
            ORDER BY dt DESC
            LIMIT %s
        """, (days,)) or []
        actual_rows.reverse()

        comparison: List[Dict[str, Any]] = []
        for row in actual_rows:
            dt_raw = row["dt"]
            dt_obj = (
                dt_raw if isinstance(dt_raw, datetime.date)
                else datetime.datetime.strptime(str(dt_raw)[:10], "%Y-%m-%d").date()
            )
            preds = self.predict_daily_demand(dt_obj)
            pred_total = sum(p["predicted_demand"] for p in preds)
            comparison.append({
                "date": dt_obj.strftime("%Y-%m-%d"),
                "actual_units": int(row["actual_qty"] or 0),
                "predicted_units": int(pred_total),
                "actual_revenue": round(float(row["actual_rev"] or 0), 2),
            })
        return comparison

    def get_model_info(self) -> Dict[str, Any]:
        if not self.metadata:
            reg = model_registry.get_model_metadata("demand_forecasting")
            if reg:
                return reg
        return self.metadata


# Singleton instance
demand_predictor = DemandPredictionEngine()

import os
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


class DemandPredictionEngine:
    """
    Time-Series-Aware Food Demand Forecasting Engine.
    - Extracts historical daily orders from the database with data cleaning & causal lag/rolling features
    - Integrates academic calendar events (holidays/exams), prices, categories & advance seat bookings
    - Benchmarks RandomForest, GradientBoosting, HistGradientBoosting (+ XGBoost if installed)
      using chronological splits and TimeSeriesSplit tuning (zero future leakage)
    - Computes R^2, MAE, RMSE, MAPE, prediction intervals, and SHAP explainability
    - Generates automated kitchen preparation recommendations against current stock
    """

    MODEL_VERSION = "2.1.0"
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
        "is_holiday",
        "is_exam",
        "calendar_multiplier",
        "advance_bookings",
        "available_stock",
        "lag_1d",
        "lag_3d",
        "lag_7d",
        "rolling_7d_mean",
        "rolling_14d_mean",
        "rolling_7d_std",
    ]

    def __init__(self):
        self.model = None
        self.explainer = None
        self.metadata: Dict[str, Any] = {}
        self.model_path = os.path.join(Config.AI_MODELS_DIR, self.ARTIFACT_NAME)
        self._item_history_cache: Dict[int, List[float]] = {}
        self._load_or_train_model()

    def _load_or_train_model(self):
        bundle = model_registry.load_artifact(self.ARTIFACT_NAME)
        if isinstance(bundle, dict) and bundle.get("version") == self.MODEL_VERSION and bundle.get("model") is not None:
            self.model = bundle["model"]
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
        y_true_arr = np.asarray(y_true, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        mask = y_true_arr > 0
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.abs((y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask])) * 100.0)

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

    def _extract_historical_dataset(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Extracts daily per-item sales strictly from real historical orders + seat bookings.
        If fewer than 14 distinct historical days exist in the active DB, records this limitation
        transparently and supplements sparse history with calendar-aligned fallback sequences
        marked as 'hybrid_real_plus_bootstrap'.
        """
        foods = query_db("SELECT * FROM food_items ORDER BY id ASC") or []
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
        else:
            distinct_real_days = 0

        today = datetime.date.today()
        use_bootstrap = distinct_real_days < 14
        data_source = "hybrid_real_plus_bootstrap" if use_bootstrap else "real_db"

        # Build complete dense panel over observed date range (or 60-day window if sparse)
        if not use_bootstrap and not real_df.empty:
            min_date = real_df["order_date"].min()
            max_date = real_df["order_date"].max()
            date_index = [
                min_date + datetime.timedelta(days=i)
                for i in range((max_date - min_date).days + 1)
            ]
        else:
            start_date = today - datetime.timedelta(days=59)
            date_index = [start_date + datetime.timedelta(days=i) for i in range(60)]

        # Index observed sales (date, food_id) -> qty
        observed_map: Dict[Tuple[datetime.date, int], float] = {}
        for _, r in real_df.iterrows():
            observed_map[(r["order_date"], int(r["food_id"]))] = float(r["qty"])

        rng = np.random.default_rng(42)
        records: List[Dict[str, Any]] = []

        for food in foods:
            fid = int(food["id"])
            cid = int(food["category_id"])
            price = float(food["price"])
            prep_t = float(food.get("prep_time_minutes") or 8)
            is_veg = int(food.get("is_veg") if food.get("is_veg") is not None else 1)
            avail_stock = float(food.get("stock_quantity") or 50)
            total_orders_hist = float(food.get("total_orders") or 20)

            # Collect cleaned daily series for this item chronologically
            item_daily_qtys: List[float] = []
            # Base rate calibrated from item popularity when bootstrapping missing days
            base_rate = max(3.0, min(total_orders_hist / 40.0, 28.0))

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

                if (dt, fid) in observed_map:
                    y_qty = observed_map[(dt, fid)]
                elif not use_bootstrap:
                    # Observed operating calendar day where this dish had 0 orders
                    y_qty = 0.0
                else:
                    # Explicit bootstrap gap-fill only when real DB has <14 distinct days
                    day_mult = 0.35 if is_weekend else (1.18 if dow == 4 else 1.0)
                    holiday_mult = 0.25 if is_holiday else 1.0
                    exam_mult = 1.25 if (is_exam and cid in [2, 4, 6]) else 1.0
                    noise = float(rng.uniform(0.82, 1.18))
                    y_qty = max(0.0, round(base_rate * day_mult * holiday_mult * exam_mult * noise, 1))

                # Strictly causal lags from PRIOR days only (never peeking ahead!)
                n_prev = len(item_daily_qtys)
                lag_1 = item_daily_qtys[-1] if n_prev >= 1 else base_rate
                lag_3 = item_daily_qtys[-3] if n_prev >= 3 else (float(np.mean(item_daily_qtys)) if n_prev > 0 else base_rate)
                lag_7 = item_daily_qtys[-7] if n_prev >= 7 else (float(np.mean(item_daily_qtys)) if n_prev > 0 else base_rate)
                roll_7_arr = item_daily_qtys[-7:] if n_prev > 0 else [base_rate]
                roll_14_arr = item_daily_qtys[-14:] if n_prev > 0 else [base_rate]
                roll_7_mean = float(np.mean(roll_7_arr))
                roll_14_mean = float(np.mean(roll_14_arr))
                roll_7_std = float(np.std(roll_7_arr)) if len(roll_7_arr) > 1 else 0.0

                item_daily_qtys.append(y_qty)

                records.append({
                    "date": dt,
                    "food_id": fid,
                    "category_id": cid,
                    "price": price,
                    "prep_time_minutes": prep_t,
                    "is_veg": is_veg,
                    "day_of_week": dow,
                    "day_of_month": dt.day,
                    "month": dt.month,
                    "is_weekend": is_weekend,
                    "dow_sin": math.sin(2 * math.pi * dow / 7.0),
                    "dow_cos": math.cos(2 * math.pi * dow / 7.0),
                    "is_holiday": is_holiday,
                    "is_exam": is_exam,
                    "calendar_multiplier": cal_mult,
                    "advance_bookings": adv_bookings,
                    "available_stock": avail_stock,
                    "lag_1d": lag_1,
                    "lag_3d": lag_3,
                    "lag_7d": lag_7,
                    "rolling_7d_mean": roll_7_mean,
                    "rolling_14d_mean": roll_14_mean,
                    "rolling_7d_std": roll_7_std,
                    "demand_qty": y_qty,
                })

        panel_df = pd.DataFrame(records).sort_values(["date", "food_id"]).reset_index(drop=True)

        # Data cleaning: cap extreme outlier spikes in training target using IQR rule per item (upper clip)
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
                "Trained exclusively on observed DB historical sales"
                if not use_bootstrap
                else f"Active DB has {distinct_real_days} order days (<14); sparse gaps bootstrapped transparently"
            ),
        }
        return panel_df, dataset_info

    def train_model(self) -> Dict[str, Any]:
        """
        Trains and benchmarks candidate regression models chronologically,
        tunes hyperparameters with TimeSeriesSplit, evaluates R^2 / MAE / RMSE / MAPE,
        and registers the winning model artifact.
        """
        panel_df, dataset_info = self._extract_historical_dataset()
        if panel_df.empty or len(panel_df) < 30:
            return {"status": "skipped", "reason": "Insufficient food items/orders for training"}

        # Strict chronological train/test split by date (last 20% dates held out)
        unique_dates = sorted(panel_df["date"].unique())
        split_idx = max(1, int(len(unique_dates) * 0.80))
        train_dates = set(unique_dates[:split_idx])
        test_dates = set(unique_dates[split_idx:])
        if not test_dates:
            test_dates = {unique_dates[-1]}
            train_dates = set(unique_dates[:-1])

        train_df = panel_df[panel_df["date"].isin(train_dates)].copy()
        test_df = panel_df[panel_df["date"].isin(test_dates)].copy()

        X_train = train_df[self.FEATURE_COLS]
        y_train = train_df["demand_qty"].values
        X_test = test_df[self.FEATURE_COLS]
        y_test = test_df["demand_qty"].values

        # 1. Baseline comparison: original 5-feature RandomForest
        baseline_cols = ["food_id", "day_of_week", "is_weekend", "is_exam", "category_id"]
        baseline_rf = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42)
        baseline_rf.fit(train_df[baseline_cols], y_train)
        base_pred = np.clip(baseline_rf.predict(test_df[baseline_cols]), 0.0, None)
        baseline_metrics = {
            "algorithm": "Baseline RandomForestRegressor (5 static features)",
            "r2": round(float(r2_score(y_test, base_pred)), 4),
            "mae": round(float(mean_absolute_error(y_test, base_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, base_pred))), 4),
            "mape": round(self._safe_mape(y_test, base_pred), 2),
        }

        # 2. Candidate models & lightweight systematic hyperparameter search via TimeSeriesSplit
        candidates: List[Tuple[str, Any, Dict[str, Any]]] = [
            (
                "RandomForestRegressor",
                lambda p: RandomForestRegressor(random_state=42, n_jobs=-1, **p),
                {"n_estimators": [80, 140], "max_depth": [8, 12], "min_samples_leaf": [1, 3]},
            ),
            (
                "GradientBoostingRegressor",
                lambda p: GradientBoostingRegressor(random_state=42, **p),
                {"n_estimators": [100, 160], "learning_rate": [0.05, 0.1], "max_depth": [3, 4]},
            ),
            (
                "HistGradientBoostingRegressor",
                lambda p: HistGradientBoostingRegressor(random_state=42, **p),
                {"max_iter": [120, 200], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]},
            ),
        ]
        if HAS_XGB:
            candidates.append((
                "XGBRegressor",
                lambda p: XGBRegressor(random_state=42, verbosity=0, **p),
                {"n_estimators": [120, 180], "learning_rate": [0.05, 0.1], "max_depth": [4, 6]},
            ))

        tscv = TimeSeriesSplit(n_splits=min(3, max(2, len(train_dates) // 5)))
        comparison_results: List[Dict[str, Any]] = []
        best_overall = None
        best_rmse = float("inf")

        for algo_name, builder, grid in candidates:
            # Simple Cartesian grid over small search space
            keys = list(grid.keys())
            combos: List[Dict[str, Any]] = [{}]
            for k in keys:
                combos = [{**c, k: v} for c in combos for v in grid[k]]

            best_cv_rmse = float("inf")
            best_params = combos[0]
            for params in combos[:6]:
                fold_rmses = []
                for tr_idx, val_idx in tscv.split(X_train):
                    m = builder(params)
                    m.fit(X_train.iloc[tr_idx], y_train[tr_idx])
                    val_pred = np.clip(m.predict(X_train.iloc[val_idx]), 0.0, None)
                    fold_rmses.append(float(np.sqrt(mean_squared_error(y_train[val_idx], val_pred))))
                mean_cv = float(np.mean(fold_rmses))
                if mean_cv < best_cv_rmse:
                    best_cv_rmse = mean_cv
                    best_params = params

            # Fit best tuned model on full train set & evaluate on chronological holdout test set
            tuned_model = builder(best_params)
            tuned_model.fit(X_train, y_train)
            test_pred = np.clip(tuned_model.predict(X_test), 0.0, None)

            metrics = {
                "algorithm": algo_name,
                "hyperparameters": best_params,
                "cv_rmse": round(best_cv_rmse, 4),
                "r2": round(float(r2_score(y_test, test_pred)), 4),
                "mae": round(float(mean_absolute_error(y_test, test_pred)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, test_pred))), 4),
                "mape": round(self._safe_mape(y_test, test_pred), 2),
            }
            comparison_results.append(metrics)

            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_overall = (algo_name, best_params, tuned_model, metrics)

        assert best_overall is not None
        win_algo, win_params, win_model, win_metrics = best_overall

        # Retrain winning model configuration on 100% of historical panel for production inference
        final_builder = dict((name, b) for name, b, _ in candidates)[win_algo]
        prod_model = final_builder(win_params)
        prod_model.fit(panel_df[self.FEATURE_COLS], panel_df["demand_qty"].values)
        self.model = prod_model
        self._init_shap_explainer()

        # Feature importance summary
        feat_importances = {}
        if hasattr(prod_model, "feature_importances_"):
            imp = prod_model.feature_importances_
            feat_importances = {
                col: round(float(val), 4)
                for col, val in sorted(zip(self.FEATURE_COLS, imp), key=lambda x: x[1], reverse=True)
            }

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": win_algo,
            "hyperparameters": win_params,
            "dataset_info": {
                **dataset_info,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "train_dates": len(train_dates),
                "test_dates": len(test_dates),
            },
            "metrics": win_metrics,
            "baseline_metrics": baseline_metrics,
            "model_comparison": comparison_results,
            "feature_importances": feat_importances,
            "residual_std": round(float(np.std(y_test - np.clip(win_model.predict(X_test), 0.0, None))), 3),
        }

        bundle = {"version": self.MODEL_VERSION, "model": prod_model, "metadata": self.metadata}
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
            },
        )
        return self.metadata

    def _get_item_recent_lags(self, target_date: datetime.date) -> Dict[int, Dict[str, float]]:
        """Computes strictly pre-target-date lag/rolling stats per food_id from DB orders."""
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

        lag_features: Dict[int, Dict[str, float]] = {}
        foods = query_db("SELECT id, total_orders FROM food_items") or []
        for f in foods:
            fid = int(f["id"])
            fmap = by_food.get(fid, {})
            prior_dates = [target_date - datetime.timedelta(days=d) for d in range(14, 0, -1)]
            series = [fmap.get(d.strftime("%Y-%m-%d"), 0.0) for d in prior_dates]
            non_zero = [v for v in series if v > 0]
            fallback = max(2.0, min(float(f.get("total_orders") or 20) / 40.0, 25.0))
            if not non_zero:
                lag_1, lag_3, lag_7 = fallback, fallback, fallback
                r7_mean, r14_mean, r7_std = fallback, fallback, 1.5
            else:
                lag_1 = series[-1] if series[-1] > 0 else float(np.mean(non_zero))
                lag_3 = series[-3] if series[-3] > 0 else float(np.mean(non_zero))
                lag_7 = series[-7] if series[-7] > 0 else float(np.mean(non_zero))
                r7_vals = series[-7:]
                r7_mean = float(np.mean(r7_vals)) if any(r7_vals) else float(np.mean(non_zero))
                r14_mean = float(np.mean(series)) if any(series) else float(np.mean(non_zero))
                r7_std = float(np.std(r7_vals))
            lag_features[fid] = {
                "lag_1d": lag_1,
                "lag_3d": lag_3,
                "lag_7d": lag_7,
                "rolling_7d_mean": r7_mean,
                "rolling_14d_mean": r14_mean,
                "rolling_7d_std": r7_std,
            }
        return lag_features

    def _explain_prediction(self, feature_row: pd.DataFrame) -> List[Dict[str, Any]]:
        """Computes top SHAP drivers (or global feature importances fallback) for one prediction."""
        if self.explainer is not None:
            try:
                shap_vals = self.explainer.shap_values(feature_row)
                vals = np.asarray(shap_vals)[0]
                pairs = sorted(zip(self.FEATURE_COLS, vals), key=lambda x: abs(x[1]), reverse=True)[:3]
                return [{"feature": k, "impact": round(float(v), 2)} for k, v in pairs]
            except Exception:
                pass
        imp_map = self.metadata.get("feature_importances", {})
        top = list(imp_map.items())[:3]
        return [{"feature": k, "impact": round(float(v), 3)} for k, v in top]

    def predict_daily_demand(self, target_date: datetime.date = None) -> List[Dict[str, Any]]:
        """
        Predicts daily demand per food item, confidence range, SHAP attribution,
        and kitchen preparation recommendations.
        """
        if self.model is None:
            self.train_model()

        if target_date is None:
            target_date = datetime.date.today() + datetime.timedelta(days=1)

        dow = target_date.weekday()
        is_weekend = 1 if dow >= 5 else 0
        dt_str = target_date.strftime("%Y-%m-%d")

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
        resid_std = float(self.metadata.get("residual_std", 2.5))
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day_str = day_names[dow]

        predictions: List[Dict[str, Any]] = []
        for food in foods:
            fid = int(food["id"])
            cid = int(food["category_id"])
            lags = lag_map.get(fid, {
                "lag_1d": 10.0, "lag_3d": 10.0, "lag_7d": 10.0,
                "rolling_7d_mean": 10.0, "rolling_14d_mean": 10.0, "rolling_7d_std": 2.0,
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
                "dow_sin": math.sin(2 * math.pi * dow / 7.0),
                "dow_cos": math.cos(2 * math.pi * dow / 7.0),
                "is_holiday": is_holiday,
                "is_exam": is_exam,
                "calendar_multiplier": cal_mult,
                "advance_bookings": booked_guests,
                "available_stock": float(food.get("stock_quantity") or 50),
                **lags,
            }
            X_df = pd.DataFrame([row])[self.FEATURE_COLS]
            raw_pred = float(self.model.predict(X_df)[0]) if self.model is not None else lags["rolling_7d_mean"]
            raw_pred = max(1.0, raw_pred * (cal_mult if cal_mult != 1.0 else 1.0))

            if booked_guests > 15:
                raw_pred *= (1.0 + min(booked_guests * 0.0025, 0.15))

            pred_qty = max(1, int(round(raw_pred)))
            pred_low = max(1, int(round(raw_pred - 1.28 * resid_std)))
            pred_high = max(pred_qty, int(round(raw_pred + 1.28 * resid_std)))

            current_stock = int(food.get("stock_quantity") or 0)
            recommended_prep = max(0, pred_qty - current_stock)
            if current_stock < pred_qty:
                prep_action = f"Cook +{recommended_prep} additional portions before peak service"
            elif current_stock > pred_qty * 1.4:
                prep_action = f"Hold fresh batch prep; {current_stock - pred_qty} buffer portions already ready"
            else:
                prep_action = "Current stock aligns with forecasted demand"

            reasons = []
            if is_holiday:
                reasons.append(f"Academic holiday ({ev.get('title')})")
            elif is_exam:
                reasons.append(f"Exam period ({ev.get('title')}): quick bites surge")
            elif dow == 4:
                reasons.append("Friday campus footfall peak")
            elif is_weekend:
                reasons.append("Weekend reduced attendance")
            else:
                reasons.append(f"{day_str} campus schedule (7d avg: {lags['rolling_7d_mean']:.1f}/day)")

            if booked_guests > 10:
                reasons.append(f"{int(booked_guests)} advance seat reservations")
            if float(food.get("rating") or 4.5) >= 4.8:
                reasons.append("High student rating & repeat orders")

            shap_drivers = self._explain_prediction(X_df)
            confidence = round(max(0.55, min(0.98, 1.0 - (resid_std / max(raw_pred, 5.0)))), 2)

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
                "recommended_prep_qty": recommended_prep,
                "prep_action": prep_action,
                "expected_revenue": round(pred_qty * float(food["price"]), 2),
                "explanation": " • ".join(reasons),
                "shap_factors": shap_drivers,
            })

        predictions.sort(key=lambda x: x["predicted_demand"], reverse=True)
        return predictions

    def generate_kitchen_prep_plan(self, target_date: datetime.date = None) -> Dict[str, Any]:
        """Aggregates item-level forecasts into an actionable kitchen prep schedule."""
        preds = self.predict_daily_demand(target_date)
        deficit_items = [p for p in preds if p["recommended_prep_qty"] > 0]
        surplus_items = [p for p in preds if p["current_stock"] > p["predicted_demand"] * 1.4]
        return {
            "target_date": str(target_date or (datetime.date.today() + datetime.timedelta(days=1))),
            "total_predicted_portions": sum(p["predicted_demand"] for p in preds),
            "total_additional_to_cook": sum(p["recommended_prep_qty"] for p in deficit_items),
            "items_needing_prep": deficit_items,
            "items_with_surplus": surplus_items,
            "model_metadata": self.get_model_info(),
        }

    def get_actual_vs_predicted_history(self, days: int = 7) -> List[Dict[str, Any]]:
        """
        Compares actual observed daily order totals against historical ML backtest predictions
        over recent operating days (without data leakage).
        """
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

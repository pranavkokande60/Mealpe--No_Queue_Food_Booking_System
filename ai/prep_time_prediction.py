import os
import datetime
from typing import Dict, List, Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import Config
from database.db import query_db
from ai.model_registry import model_registry


class PrepTimePredictionEngine:
    """
    MealPe 2.0 Kitchen Preparation Time & Queue Intelligence Engine:
    - Estimates prep duration + pickup uncertainty intervals [eta_low, eta_high]
    - Evaluates MAE, RMSE & pickup ETA error on held-out test slice
    - Detects early kitchen delay risks on active in-progress orders (preserving FIFO fairness)
    """

    MODEL_VERSION = "3.0.0"
    ARTIFACT_NAME = "prep_time_model.pkl"
    FEATURE_COLS = [
        "max_item_prep",
        "sum_item_prep",
        "total_portions",
        "distinct_items",
        "active_orders_count",
        "active_kitchen_portions",
        "hour_float",
        "is_peak_hour",
    ]

    def __init__(self):
        self.model = None
        self.metadata: Dict[str, Any] = {}
        self._load_or_train_model()

    def _load_or_train_model(self):
        bundle = model_registry.load_artifact(self.ARTIFACT_NAME)
        if isinstance(bundle, dict) and bundle.get("version") == self.MODEL_VERSION and bundle.get("model") is not None:
            self.model = bundle["model"]
            self.metadata = bundle.get("metadata", {})
            return
        try:
            from flask import has_app_context
            if has_app_context():
                self.train_model()
        except Exception:
            pass

    @staticmethod
    def _queueing_formula(
        max_prep: float,
        sum_prep: float,
        total_portions: int,
        distinct_items: int,
        active_orders: int,
        active_portions: int,
        is_peak: int,
    ) -> float:
        stations = max(1, getattr(Config, "KITCHEN_STATIONS", 3))
        parallel_batch = 0.65 * max_prep + 0.35 * (sum_prep / max(1, stations))
        portion_overhead = max(0, total_portions - 1) * 1.1 + max(0, distinct_items - 1) * 0.8
        queue_wait = ((active_orders * 2.2) + (active_portions * 0.65)) / stations
        peak_buffer = 1.5 if is_peak else 0.0
        est = parallel_batch + portion_overhead + queue_wait + Config.BASE_PREP_BUFFER + peak_buffer
        return float(max(4.0, min(est, 45.0)))

    def train_model(self) -> Dict[str, Any]:
        observed = query_db("""
            SELECT o.id, o.estimated_prep_time, o.actual_prep_minutes, o.created_at,
                   MAX(f.prep_time_minutes) as max_prep,
                   SUM(f.prep_time_minutes * oi.quantity) as sum_prep,
                   SUM(oi.quantity) as total_portions,
                   COUNT(DISTINCT oi.food_id) as distinct_items
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            JOIN food_items f ON oi.food_id = f.id
            WHERE o.actual_prep_minutes IS NOT NULL AND o.actual_prep_minutes BETWEEN 2 AND 60
            GROUP BY o.id, o.estimated_prep_time, o.actual_prep_minutes, o.created_at
            ORDER BY o.created_at ASC
        """) or []

        rows: List[Dict[str, Any]] = []
        for r in observed:
            dt_raw = r["created_at"]
            dt_obj = dt_raw if hasattr(dt_raw, "hour") else datetime.datetime.strptime(str(dt_raw).split(".")[0], "%Y-%m-%d %H:%M:%S")
            hr = dt_obj.hour + (0.5 if dt_obj.minute >= 30 else 0.0)
            is_peak = 1 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0
            rows.append({
                "max_item_prep": float(r["max_prep"] or 8),
                "sum_item_prep": float(r["sum_prep"] or 8),
                "total_portions": int(r["total_portions"] or 1),
                "distinct_items": int(r["distinct_items"] or 1),
                "active_orders_count": 3 if is_peak else 1,
                "active_kitchen_portions": 6 if is_peak else 2,
                "hour_float": hr,
                "is_peak_hour": is_peak,
                "target_minutes": float(r["actual_prep_minutes"]),
                "is_observed": 1,
            })

        obs_count = len(rows)
        needs_calibration = obs_count < 40
        rng = np.random.default_rng(42)

        if needs_calibration:
            for _ in range(240):
                max_p = float(rng.integers(3, 15))
                portions = int(rng.integers(1, 6))
                distinct = int(min(portions, rng.integers(1, 4)))
                sum_p = max_p * (1.0 + 0.45 * (distinct - 1))
                act_ord = int(rng.integers(0, 14))
                act_port = int(act_ord * rng.uniform(1.2, 2.4))
                hr = float(rng.choice([8.5, 9.5, 11.0, 12.5, 13.0, 13.5, 15.0, 17.0, 18.5]))
                is_peak = 1 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0
                base_val = self._queueing_formula(max_p, sum_p, portions, distinct, act_ord, act_port, is_peak)
                noisy_val = float(max(4.0, min(45.0, base_val + rng.normal(0, 1.1))))
                rows.append({
                    "max_item_prep": max_p,
                    "sum_item_prep": round(sum_p, 2),
                    "total_portions": portions,
                    "distinct_items": distinct,
                    "active_orders_count": act_ord,
                    "active_kitchen_portions": act_port,
                    "hour_float": hr,
                    "is_peak_hour": is_peak,
                    "target_minutes": round(noisy_val, 2),
                    "is_observed": 0,
                })

        df = pd.DataFrame(rows)
        X = df[self.FEATURE_COLS].values
        y = df["target_minutes"].values
        split = int(len(df) * 0.80)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        base_preds = np.clip(X_te[:, 0] + ((X_te[:, 4] / 3.0) * 3.5).astype(int) + 3.0, 5.0, 45.0)
        baseline_mae = round(float(mean_absolute_error(y_te, base_preds)), 3)
        baseline_rmse = round(float(np.sqrt(mean_squared_error(y_te, base_preds))), 3)

        gb = GradientBoostingRegressor(n_estimators=120, learning_rate=0.07, max_depth=3, random_state=42)
        gb.fit(X_tr, y_tr)
        gb_pred = gb.predict(X_te)
        gb_mae = round(float(mean_absolute_error(y_te, gb_pred)), 3)
        gb_rmse = round(float(np.sqrt(mean_squared_error(y_te, gb_pred))), 3)
        gb_r2 = round(float(r2_score(y_te, gb_pred)), 4)

        rf = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)
        rf.fit(X_tr, y_tr)
        rf_pred = rf.predict(X_te)
        rf_mae = round(float(mean_absolute_error(y_te, rf_pred)), 3)
        rf_rmse = round(float(np.sqrt(mean_squared_error(y_te, rf_pred))), 3)
        rf_r2 = round(float(r2_score(y_te, rf_pred)), 4)

        if gb_mae <= rf_mae:
            win_name = "GradientBoostingRegressor"
            win_metrics = {"algorithm": win_name, "mae": gb_mae, "rmse": gb_rmse, "r2": gb_r2}
            win_resid_std = round(float(np.std(y_te - gb_pred)), 2)
            prod_model = GradientBoostingRegressor(n_estimators=120, learning_rate=0.07, max_depth=3, random_state=42)
        else:
            win_name = "RandomForestRegressor"
            win_metrics = {"algorithm": win_name, "mae": rf_mae, "rmse": rf_rmse, "r2": rf_r2}
            win_resid_std = round(float(np.std(y_te - rf_pred)), 2)
            prod_model = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)

        prod_model.fit(X, y)
        self.model = prod_model
        dataset_info = {
            "source": "observed_prep_durations" if not needs_calibration else "hybrid_observed_plus_queue_calibration",
            "observed_completed_orders": obs_count,
            "total_training_rows": len(df),
        }
        baseline_metrics = {"algorithm": "Legacy Queue Heuristic", "mae": baseline_mae, "rmse": baseline_rmse}

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": win_name,
            "dataset_info": dataset_info,
            "metrics": win_metrics,
            "baseline_metrics": baseline_metrics,
            "residual_std": win_resid_std,
        }
        model_registry.register_model(
            model_key="prep_time_prediction",
            artifact_filename=self.ARTIFACT_NAME,
            model_obj={"version": self.MODEL_VERSION, "model": prod_model, "metadata": self.metadata},
            version=self.MODEL_VERSION,
            algorithm=win_name,
            hyperparameters={},
            feature_names=self.FEATURE_COLS,
            dataset_info=dataset_info,
            metrics=win_metrics,
            baseline_metrics=baseline_metrics,
        )
        return self.metadata

    def estimate_prep_and_queue(self, item_specs: List[Dict[str, Any]]) -> Dict[str, Any]:
        now = datetime.datetime.now()
        if not item_specs:
            dt = now + datetime.timedelta(minutes=10)
            return {
                "prep_minutes": 10,
                "eta_low_mins": 8,
                "eta_high_mins": 13,
                "base_prep": 7,
                "queue_delay": 0,
                "active_queue_count": 0,
                "active_portions_count": 0,
                "congestion_level": "LOW",
                "pickup_time": dt,
                "pickup_time_str": dt.strftime("%I:%M %p"),
                "pickup_window_str": f"{(now + datetime.timedelta(minutes=8)):%I:%M %p} – {(now + datetime.timedelta(minutes=13)):%I:%M %p}",
            }

        norm_specs = [(it if isinstance(it, dict) else {"id": int(it), "quantity": 1}) for it in item_specs]
        item_ids = list({int(it["id"]) for it in norm_specs})
        qty_by_id: Dict[int, int] = {}
        for it in norm_specs:
            qty_by_id[int(it["id"])] = qty_by_id.get(int(it["id"]), 0) + int(it.get("quantity", 1))

        placeholders = ", ".join(["%s"] * len(item_ids))
        foods = query_db(f"SELECT id, prep_time_minutes FROM food_items WHERE id IN ({placeholders})", tuple(item_ids)) or []
        prep_map = {int(f["id"]): float(f.get("prep_time_minutes") or 8) for f in foods}

        max_prep = max((prep_map.get(fid, 8.0) for fid in item_ids), default=8.0)
        sum_prep = sum(prep_map.get(fid, 8.0) * qty for fid, qty in qty_by_id.items())
        total_portions = sum(qty_by_id.values())
        distinct_items = len(qty_by_id)

        active_row = query_db("""
            SELECT COUNT(DISTINCT o.id) as active_orders,
                   COALESCE(SUM(oi.quantity), 0) as active_portions
            FROM orders o
            LEFT JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
        """, one=True) or {"active_orders": 0, "active_portions": 0}
        active_orders = int(active_row["active_orders"] or 0)
        active_portions = int(active_row["active_portions"] or 0)

        hr = now.hour + (0.5 if now.minute >= 30 else 0.0)
        is_peak = 1 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0

        if self.model is not None:
            vec = np.array([[max_prep, sum_prep, total_portions, distinct_items, active_orders, active_portions, hr, is_peak]])
            raw_est = float(self.model.predict(vec)[0])
        else:
            raw_est = self._queueing_formula(max_prep, sum_prep, total_portions, distinct_items, active_orders, active_portions, is_peak)

        total_prep_minutes = max(5, min(int(round(raw_est)), 45))
        resid_std = max(1.5, float(self.metadata.get("residual_std", 2.0)))
        spread = max(2, int(round(1.28 * resid_std + (0.15 * active_orders))))
        eta_low = max(4, total_prep_minutes - max(1, spread // 2))
        eta_high = min(55, total_prep_minutes + spread)

        stations = max(1, getattr(Config, "KITCHEN_STATIONS", 3))
        queue_delay = int(round(((active_orders * 2.2) + (active_portions * 0.65)) / stations))

        if active_orders >= 10 or queue_delay >= 10:
            congestion = "CONGESTED"
        elif active_orders >= 5 or queue_delay >= 5:
            congestion = "MODERATE"
        else:
            congestion = "LOW"

        pickup_dt = now + datetime.timedelta(minutes=total_prep_minutes)
        dt_low = now + datetime.timedelta(minutes=eta_low)
        dt_high = now + datetime.timedelta(minutes=eta_high)

        return {
            "prep_minutes": total_prep_minutes,
            "eta_low_mins": eta_low,
            "eta_high_mins": eta_high,
            "base_prep": int(round(max_prep)),
            "queue_delay": queue_delay,
            "active_queue_count": active_orders,
            "active_portions_count": active_portions,
            "congestion_level": congestion,
            "pickup_time": pickup_dt,
            "pickup_time_str": pickup_dt.strftime("%I:%M %p"),
            "pickup_window_str": f"{dt_low:%I:%M %p} – {dt_high:%I:%M %p}",
        }

    def get_at_risk_orders(self) -> List[Dict[str, Any]]:
        """Identifies active FIFO kitchen orders exceeding 85% of their estimated preparation budget."""
        active_orders = query_db("""
            SELECT o.id, o.order_number, o.order_status, o.estimated_prep_time, o.created_at
            FROM orders o
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
            ORDER BY o.created_at ASC
        """) or []
        now = datetime.datetime.now()
        at_risk = []
        for o in active_orders:
            try:
                created_dt = o["created_at"] if hasattr(o["created_at"], "hour") else datetime.datetime.strptime(str(o["created_at"]).split(".")[0], "%Y-%m-%d %H:%M:%S")
                elapsed = max(0.0, (now - created_dt).total_seconds() / 60.0)
                est = max(5.0, float(o.get("estimated_prep_time") or 12))
                if elapsed >= est * 0.85:
                    at_risk.append({
                        "order_id": int(o["id"]),
                        "order_number": o["order_number"],
                        "status": o["order_status"],
                        "elapsed_mins": round(elapsed, 1),
                        "estimated_mins": int(est),
                        "overrun_risk": "DELAYED" if elapsed > est else "AT_RISK",
                    })
            except Exception:
                pass
        return at_risk[:10]

    def get_queue_status_and_recommendations(self) -> Dict[str, Any]:
        active_orders = query_db("""
            SELECT o.id, o.order_number, o.order_status, o.estimated_prep_time, o.created_at,
                   COALESCE(SUM(oi.quantity), 1) as portions
            FROM orders o
            LEFT JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'READY')
            GROUP BY o.id, o.order_number, o.order_status, o.estimated_prep_time, o.created_at
            ORDER BY o.created_at ASC
        """) or []

        cat_load = query_db("""
            SELECT fc.name as category, COALESCE(SUM(oi.quantity), 0) as qty
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            JOIN food_items fi ON oi.food_id = fi.id
            JOIN food_categories fc ON fi.category_id = fc.id
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
            GROUP BY fc.name
            ORDER BY qty DESC
        """) or []

        calib_rows = query_db("""
            SELECT estimated_prep_time, actual_prep_minutes
            FROM orders
            WHERE actual_prep_minutes IS NOT NULL AND actual_prep_minutes > 0
            ORDER BY created_at DESC LIMIT 50
        """) or []
        avg_abs_err = None
        rmse_err = None
        if calib_rows:
            diffs = [float(r["estimated_prep_time"]) - float(r["actual_prep_minutes"]) for r in calib_rows]
            avg_abs_err = round(float(np.mean(np.abs(diffs))), 2)
            rmse_err = round(float(np.sqrt(np.mean(np.square(diffs)))), 2)

        in_prep = [o for o in active_orders if o["order_status"] in ("PLACED", "ACCEPTED", "PREPARING")]
        total_portions = sum(int(o["portions"] or 1) for o in in_prep)
        stations = max(1, getattr(Config, "KITCHEN_STATIONS", 3))
        est_clear_mins = int(round((len(in_prep) * 2.5 + total_portions * 0.7) / stations))
        at_risk = self.get_at_risk_orders()

        if len(in_prep) >= 10:
            congestion = "HIGH"
            badge = "danger"
            advice = "Queue congestion detected: keep strict FIFO order priority, assign helper to Assembly counter & pre-batch top bottleneck category."
        elif len(in_prep) >= 5:
            congestion = "MODERATE"
            badge = "warning"
            advice = "Moderate kitchen queue: balance multi-item orders across grill and fryer stations."
        else:
            congestion = "NORMAL"
            badge = "success"
            advice = "Smooth counter throughput with < 5 min queue wait."

        if at_risk:
            advice += f" Early Delay Warning: {len(at_risk)} order(s) approaching ETA limit."
        if cat_load:
            top_cat = cat_load[0]
            advice += f" Busiest station: {top_cat['category']} ({top_cat['qty']} portions queued)."

        return {
            "active_orders_count": len(in_prep),
            "ready_pickup_count": sum(1 for o in active_orders if o["order_status"] == "READY"),
            "active_portions": total_portions,
            "est_queue_wait_mins": est_clear_mins,
            "congestion_level": congestion,
            "badge_class": badge,
            "workload_by_category": cat_load,
            "at_risk_orders": at_risk,
            "recommendation": advice,
            "actual_vs_predicted_mae": avg_abs_err,
            "actual_vs_predicted_rmse": rmse_err,
            "calibrated_samples": len(calib_rows),
        }


prep_time_predictor = PrepTimePredictionEngine()

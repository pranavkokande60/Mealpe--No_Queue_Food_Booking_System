import os
import datetime
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from config import Config
from database.db import query_db
from ai.model_registry import model_registry


class PrepTimePredictionEngine:
    """
    MealPe 2.0 Kitchen Preparation Time & Queue Waiting-Time Intelligence Engine:
    - Separates observed order durations (actual_prep_minutes) from queueing-formula calibration
    - Compares Legacy Heuristic, Ridge, RandomForest, GradientBoosting, HistGradientBoosting (+ XGBoost)
    - Estimates waiting time in minutes + uncertainty bounds [eta_low_mins, eta_high_mins]
    - Surfaces overloaded queue status, actual vs predicted wait comparisons & advisory staffing notes
    """

    MODEL_VERSION = "3.1.0"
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
        "day_of_week",
        "is_weekend",
        "is_college_event",
        "advance_bookings",
        "observed_queue_length",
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

    def _fetch_context_signals(self, dt_val: datetime.date, hour_float: float) -> Tuple[int, float, float]:
        """Fetches calendar event flag, confirmed bookings & latest observed queue length safely."""
        dt_str = dt_val.strftime("%Y-%m-%d")
        is_evt = 0
        try:
            ev = query_db("SELECT event_type FROM calendar_events WHERE event_date = %s", (dt_str,), one=True)
            if ev and str(ev.get("event_type") or "").upper() in ("EXAM", "FEST", "EVENT", "WORKSHOP"):
                is_evt = 1
        except Exception:
            pass

        adv_bk = 0.0
        try:
            bk = query_db(
                "SELECT COALESCE(SUM(guests_count), 0) as g FROM seat_bookings WHERE booking_date = %s AND status = 'CONFIRMED'",
                (dt_str,),
                one=True,
            )
            adv_bk = float(bk["g"] or 0) if bk else 0.0
        except Exception:
            pass

        obs_q = -1.0
        try:
            ob = query_db("SELECT observed_at, observed_queue_length FROM crowd_observations ORDER BY observed_at DESC LIMIT 1", one=True)
            if ob:
                ob_dt = ob["observed_at"].strftime("%Y-%m-%d") if hasattr(ob["observed_at"], "strftime") else str(ob["observed_at"])[:10]
                if ob_dt == dt_str:
                    obs_q = float(ob.get("observed_queue_length") or 0)
        except Exception:
            pass
        return is_evt, adv_bk, obs_q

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
            dow = dt_obj.weekday()
            is_wknd = 1 if dow >= 5 else 0
            is_evt, adv_bk, obs_q = self._fetch_context_signals(dt_obj.date(), hr)
            act_ord = 3 if is_peak else 1
            rows.append({
                "max_item_prep": float(r["max_prep"] or 8),
                "sum_item_prep": float(r["sum_prep"] or 8),
                "total_portions": int(r["total_portions"] or 1),
                "distinct_items": int(r["distinct_items"] or 1),
                "active_orders_count": act_ord,
                "active_kitchen_portions": 6 if is_peak else 2,
                "hour_float": hr,
                "is_peak_hour": is_peak,
                "day_of_week": dow,
                "is_weekend": is_wknd,
                "is_college_event": is_evt,
                "advance_bookings": adv_bk,
                "observed_queue_length": obs_q if obs_q >= 0 else float(act_ord * 1.1),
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
                dow = int(rng.integers(0, 7))
                is_wknd = 1 if dow >= 5 else 0
                is_evt = int(rng.random() < 0.15)
                adv_bk = float(rng.integers(0, 35)) if not is_wknd else float(rng.integers(0, 10))
                obs_q = round(act_ord * float(rng.uniform(0.8, 1.3)), 1)
                base_val = self._queueing_formula(max_p, sum_p, portions, distinct, act_ord, act_port, is_peak)
                ctx_adj = (0.8 if is_evt else 0.0) + (adv_bk * 0.03)
                noisy_val = float(max(4.0, min(45.0, base_val + ctx_adj + rng.normal(0, 1.0))))
                rows.append({
                    "max_item_prep": max_p,
                    "sum_item_prep": round(sum_p, 2),
                    "total_portions": portions,
                    "distinct_items": distinct,
                    "active_orders_count": act_ord,
                    "active_kitchen_portions": act_port,
                    "hour_float": hr,
                    "is_peak_hour": is_peak,
                    "day_of_week": dow,
                    "is_weekend": is_wknd,
                    "is_college_event": is_evt,
                    "advance_bookings": adv_bk,
                    "observed_queue_length": obs_q,
                    "target_minutes": round(noisy_val, 2),
                    "is_observed": 0,
                })

        df = pd.DataFrame(rows)
        X = df[self.FEATURE_COLS].values
        y = df["target_minutes"].values
        split = int(len(df) * 0.80)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        # Baseline: Legacy simple heuristic
        base_preds = np.clip(X_te[:, 0] + ((X_te[:, 4] / 3.0) * 3.5).astype(int) + 3.0, 5.0, 45.0)
        baseline_mae = round(float(mean_absolute_error(y_te, base_preds)), 3)
        baseline_rmse = round(float(np.sqrt(mean_squared_error(y_te, base_preds))), 3)
        baseline_r2 = round(float(r2_score(y_te, base_preds)), 4) if len(y_te) >= 2 else 0.0
        baseline_metrics = {"algorithm": "Legacy Queue Heuristic", "mae": baseline_mae, "rmse": baseline_rmse, "r2": baseline_r2}

        candidates = [
            ("RidgeRegressor", lambda: Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])),
            ("RandomForestRegressor", lambda: RandomForestRegressor(n_estimators=140, max_depth=8, min_samples_leaf=2, random_state=42)),
            ("GradientBoostingRegressor", lambda: GradientBoostingRegressor(n_estimators=120, learning_rate=0.07, max_depth=3, random_state=42)),
            ("HistGradientBoostingRegressor", lambda: HistGradientBoostingRegressor(max_iter=120, learning_rate=0.07, max_depth=4, l2_regularization=2.0, random_state=42)),
        ]
        skipped_models = []
        if HAS_XGB:
            candidates.append(("XGBRegressor", lambda: XGBRegressor(n_estimators=120, learning_rate=0.07, max_depth=3, verbosity=0, random_state=42)))
        else:
            skipped_models.append({"algorithm": "XGBRegressor", "reason": "xgboost package not installed"})

        comparison = []
        best_name, best_builder, best_metrics, best_pred = None, None, None, None
        best_mae = float("inf")
        for name, bld in candidates:
            m = bld()
            m.fit(X_tr, y_tr)
            p = np.clip(m.predict(X_te), 3.0, 55.0)
            m_mae = round(float(mean_absolute_error(y_te, p)), 3)
            m_rmse = round(float(np.sqrt(mean_squared_error(y_te, p))), 3)
            m_r2 = round(float(r2_score(y_te, p)), 4) if len(y_te) >= 2 else 0.0
            entry = {"algorithm": name, "mae": m_mae, "rmse": m_rmse, "r2": m_r2}
            comparison.append(entry)
            if m_mae < best_mae:
                best_mae = m_mae
                best_name, best_builder, best_metrics, best_pred = name, bld, entry, p

        assert best_builder is not None
        win_resid_std = round(float(np.std(y_te - best_pred)), 2)
        prod_model = best_builder()
        prod_model.fit(X, y)
        self.model = prod_model

        test_sample_rows = [
            {
                "index": i + 1,
                "actual_mins": round(float(y_te[i]), 1),
                "predicted_mins": round(float(best_pred[i]), 1),
                "error": round(float(y_te[i] - best_pred[i]), 1),
                "is_observed": int(df["is_observed"].values[split + i]),
            }
            for i in range(min(10, len(y_te)))
        ]

        dataset_info = {
            "source": "observed_prep_durations" if not needs_calibration else "hybrid_observed_plus_queue_calibration",
            "observed_completed_orders": obs_count,
            "has_sufficient_observed_prep_data": obs_count >= 40,
            "total_training_rows": len(df),
            "train_rows": split,
            "test_rows": len(df) - split,
        }

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": best_name,
            "dataset_info": dataset_info,
            "metrics": best_metrics,
            "baseline_metrics": baseline_metrics,
            "model_comparison": comparison,
            "skipped_models": skipped_models,
            "test_sample_rows": test_sample_rows,
            "residual_std": win_resid_std,
        }
        model_registry.register_model(
            model_key="prep_time_prediction",
            artifact_filename=self.ARTIFACT_NAME,
            model_obj={"version": self.MODEL_VERSION, "model": prod_model, "metadata": self.metadata},
            version=self.MODEL_VERSION,
            algorithm=best_name,
            hyperparameters={},
            feature_names=self.FEATURE_COLS,
            dataset_info=dataset_info,
            metrics=best_metrics,
            baseline_metrics=baseline_metrics,
            extra_metadata={
                "model_comparison": comparison,
                "skipped_models": skipped_models,
                "test_sample_rows": test_sample_rows,
            },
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
        dow = now.weekday()
        is_wknd = 1 if dow >= 5 else 0
        is_evt, adv_bk, obs_q = self._fetch_context_signals(now.date(), hr)
        q_len = obs_q if obs_q >= 0 else float(active_orders * 1.1)

        if self.model is not None:
            vec = np.array([[
                max_prep, sum_prep, total_portions, distinct_items,
                active_orders, active_portions, hr, is_peak,
                dow, is_wknd, is_evt, adv_bk, q_len,
            ]])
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
            SELECT order_number, estimated_prep_time, actual_prep_minutes, created_at
            FROM orders
            WHERE actual_prep_minutes IS NOT NULL AND actual_prep_minutes > 0
            ORDER BY created_at DESC LIMIT 50
        """) or []
        avg_abs_err = None
        rmse_err = None
        wait_comparison_rows: List[Dict[str, Any]] = []
        if calib_rows:
            diffs = [float(r["estimated_prep_time"]) - float(r["actual_prep_minutes"]) for r in calib_rows]
            avg_abs_err = round(float(np.mean(np.abs(diffs))), 2)
            rmse_err = round(float(np.sqrt(np.mean(np.square(diffs)))), 2)
            for r in calib_rows[:10]:
                est_v = float(r["estimated_prep_time"])
                act_v = float(r["actual_prep_minutes"])
                wait_comparison_rows.append({
                    "order_number": r["order_number"],
                    "predicted_mins": round(est_v, 1),
                    "actual_mins": round(act_v, 1),
                    "error": round(act_v - est_v, 1),
                    "source": "Observed Order Log",
                })
        elif self.metadata.get("test_sample_rows"):
            for r in self.metadata["test_sample_rows"][:8]:
                wait_comparison_rows.append({
                    "order_number": f"Holdout-#{r['index']}",
                    "predicted_mins": r["predicted_mins"],
                    "actual_mins": r["actual_mins"],
                    "error": r["error"],
                    "source": "Observed Holdout" if r["is_observed"] else "Calibration Holdout",
                })

        in_prep = [o for o in active_orders if o["order_status"] in ("PLACED", "ACCEPTED", "PREPARING")]
        total_portions = sum(int(o["portions"] or 1) for o in in_prep)
        stations = max(1, getattr(Config, "KITCHEN_STATIONS", 3))
        est_clear_mins = int(round((len(in_prep) * 2.5 + total_portions * 0.7) / stations))
        at_risk = self.get_at_risk_orders()
        is_overloaded = bool(len(in_prep) >= 8 or est_clear_mins >= 12 or len(at_risk) >= 2)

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
            "is_overloaded": is_overloaded,
            "badge_class": badge,
            "workload_by_category": cat_load,
            "at_risk_orders": at_risk,
            "recommendation": advice,
            "actual_vs_predicted_mae": avg_abs_err,
            "actual_vs_predicted_rmse": rmse_err,
            "calibrated_samples": len(calib_rows),
            "wait_comparison_rows": wait_comparison_rows,
            "model_metadata": self.get_model_info(),
        }

    def get_model_info(self) -> Dict[str, Any]:
        if not self.metadata:
            reg = model_registry.get_model_metadata("prep_time_prediction")
            if reg:
                return reg
        return self.metadata


prep_time_predictor = PrepTimePredictionEngine()

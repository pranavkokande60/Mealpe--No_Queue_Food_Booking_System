import json
import math
import time
import threading
import datetime
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from config import Config
from database.db import query_db, execute_db
from ai.model_registry import model_registry


class TTLCache:
    """Thread-safe in-memory inference cache preventing blocking recomputation on busy endpoints."""

    def __init__(self, default_ttl: int = 90):
        self.default_ttl = default_ttl
        self._store: Dict[str, tuple] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None
            exp, val = entry
            if now > exp:
                self._store.pop(key, None)
                return None
            return val

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> Any:
        exp = time.monotonic() + (ttl if ttl is not None else self.default_ttl)
        with self._lock:
            self._store[key] = (exp, value)
        return value

    def invalidate(self, prefix: str = "") -> int:
        with self._lock:
            if not prefix:
                cnt = len(self._store)
                self._store.clear()
                return cnt
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                self._store.pop(k, None)
            return len(keys)

    def size(self) -> int:
        with self._lock:
            now = time.monotonic()
            expired = [k for k, (exp, _) in self._store.items() if exp <= now]
            for k in expired:
                self._store.pop(k, None)
            return len(self._store)


inference_cache = TTLCache(default_ttl=getattr(Config, "INFERENCE_CACHE_TTL_SECONDS", 90))


class MLOpsMonitor:
    """
    Lightweight MLOps Telemetry, Data/Prediction Drift & Async Retraining Controller.
    - Persists throttled inference telemetry into `ai_predictions`
    - Computes feature distribution shift (standardized Z-shift & prediction drift)
    - Exposes real-time DB data-quality completeness metrics
    - Manages non-blocking background model retraining jobs
    """

    def __init__(self):
        self._last_logged: Dict[str, float] = {}
        self._retrain_lock = threading.Lock()
        self._retrain_status: Dict[str, Any] = {
            "state": "IDLE",
            "started_at": None,
            "finished_at": None,
            "error": None,
            "summary": None,
        }

    def log_inference(
        self,
        prediction_type: str,
        target_date: str,
        payload_summary: Dict[str, Any],
        explanation: str,
        model_version: str = "2.2",
        confidence: float = 0.85,
        latency_ms: float = 0.0,
        min_interval_sec: int = 300,
    ) -> None:
        """Persists throttled inference events to `ai_predictions` without blocking requests."""
        key = f"{prediction_type}:{target_date}"
        now_m = time.monotonic()
        if now_m - self._last_logged.get(key, 0.0) < min_interval_sec:
            return
        self._last_logged[key] = now_m
        try:
            execute_db("""
                INSERT INTO ai_predictions
                (prediction_type, target_date, payload_json, explanation, model_version, confidence, latency_ms, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
            """, (
                prediction_type,
                target_date,
                json.dumps(payload_summary, default=str)[:4000],
                explanation[:1000],
                model_version,
                round(float(confidence), 4),
                round(float(latency_ms), 2),
            ))
        except Exception:
            pass

    @staticmethod
    def compute_feature_baseline(df, feature_cols: List[str]) -> Dict[str, Dict[str, float]]:
        baseline: Dict[str, Dict[str, float]] = {}
        for col in feature_cols:
            if col not in df.columns:
                continue
            vals = df[col].astype(float).dropna()
            if len(vals) == 0:
                continue
            baseline[col] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(max(vals.std(), 1e-4)), 4),
            }
        return baseline

    def detect_data_and_prediction_drift(self) -> Dict[str, Any]:
        """
        Compares recent live orders & predictions against registered training baselines
        to surface data drift and prediction drift signals.
        """
        models = model_registry.list_all_models()
        drift_reports: List[Dict[str, Any]] = []

        # 1. Demand Prediction & Target Drift: recent 7d actual daily order qty vs historical train mean
        dem_meta = models.get("demand_forecasting") or {}
        dem_base = ((dem_meta.get("extra") or {}).get("drift_baseline")) or {}
        recent_sales = query_db("""
            SELECT DATE(o.created_at) as dt, oi.food_id, SUM(oi.quantity) as qty
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY DATE(o.created_at), oi.food_id
            ORDER BY dt DESC
            LIMIT 100
        """) or []

        if recent_sales and dem_base.get("target_mean"):
            live_mean = float(np.mean([float(r["qty"] or 0) for r in recent_sales]))
            tr_mean = float(dem_base["target_mean"])
            tr_std = max(0.5, float(dem_base.get("target_std", 2.0)))
            z_shift = round(abs(live_mean - tr_mean) / tr_std, 2)
            status = "DRIFT_DETECTED" if z_shift >= 2.0 else ("WARNING" if z_shift >= 1.2 else "HEALTHY")
            drift_reports.append({
                "model": "demand_forecasting",
                "metric": "Observed Demand vs Training Target Mean",
                "baseline_value": round(tr_mean, 2),
                "live_value": round(live_mean, 2),
                "z_shift": z_shift,
                "status": status,
            })

        # 2. Crowd Prediction Drift: check logged crowd inferences vs training distribution
        crowd_meta = models.get("crowd_prediction") or {}
        if crowd_meta:
            logged_crowd = query_db("""
                SELECT confidence, payload_json
                FROM ai_predictions
                WHERE prediction_type = 'crowd'
                ORDER BY created_at DESC LIMIT 20
            """) or []
            avg_conf = round(float(np.mean([float(r.get("confidence") or 0.8) for r in logged_crowd])), 3) if logged_crowd else None
            drift_reports.append({
                "model": "crowd_prediction",
                "metric": "Mean Prediction Confidence",
                "baseline_value": crowd_meta.get("metrics", {}).get("accuracy", 0.9),
                "live_value": avg_conf if avg_conf is not None else "Collecting",
                "z_shift": 0.0,
                "status": "HEALTHY" if (avg_conf is None or avg_conf >= 0.70) else "WARNING",
            })

        # 3. Prep-Time Prediction Drift: actual_prep_minutes vs estimated_prep_time
        prep_rows = query_db("""
            SELECT estimated_prep_time, actual_prep_minutes
            FROM orders
            WHERE actual_prep_minutes IS NOT NULL AND actual_prep_minutes > 0
            ORDER BY created_at DESC LIMIT 40
        """) or []
        if prep_rows:
            mae = float(np.mean([abs(float(r["estimated_prep_time"]) - float(r["actual_prep_minutes"])) for r in prep_rows]))
            drift_reports.append({
                "model": "prep_time_prediction",
                "metric": "Live Prep MAE (mins)",
                "baseline_value": (models.get("prep_time_prediction") or {}).get("metrics", {}).get("mae", 1.5),
                "live_value": round(mae, 2),
                "z_shift": round(max(0.0, (mae - 2.0) / 1.5), 2),
                "status": "DRIFT_DETECTED" if mae > 5.0 else ("WARNING" if mae > 3.5 else "HEALTHY"),
            })

        overall = "HEALTHY"
        if any(d["status"] == "DRIFT_DETECTED" for d in drift_reports):
            overall = "DRIFT_DETECTED"
        elif any(d["status"] == "WARNING" for d in drift_reports):
            overall = "WARNING"

        return {"overall_status": overall, "checks": drift_reports}

    def get_data_quality_indicators(self) -> Dict[str, Any]:
        """Measures real-world data coverage & completeness across all operational tables."""
        ord_stats = query_db("""
            SELECT COUNT(id) as total_orders,
                   COUNT(DISTINCT DATE(created_at)) as distinct_days,
                   COUNT(actual_prep_minutes) as prep_duration_rows
            FROM orders
        """, one=True) or {"total_orders": 0, "distinct_days": 0, "prep_duration_rows": 0}

        try:
            crowd_obs = query_db("SELECT COUNT(id) as cnt FROM crowd_observations", one=True)["cnt"]
        except Exception:
            crowd_obs = 0
        try:
            rec_int = query_db("SELECT COUNT(id) as cnt FROM recommendation_interactions", one=True)["cnt"]
        except Exception:
            rec_int = 0
        try:
            inf_logs = query_db("SELECT COUNT(id) as cnt FROM ai_predictions", one=True)["cnt"]
        except Exception:
            inf_logs = 0

        fb_cnt = (query_db("SELECT COUNT(id) as cnt FROM feedback", one=True) or {}).get("cnt", 0)
        rescue_cnt = (query_db("SELECT COUNT(id) as cnt FROM food_rescue_offers", one=True) or {}).get("cnt", 0)

        distinct_days = int(ord_stats.get("distinct_days") or 0)
        prep_rows = int(ord_stats.get("prep_duration_rows") or 0)

        return {
            "total_orders": int(ord_stats.get("total_orders") or 0),
            "distinct_order_days": distinct_days,
            "demand_real_data_ready": distinct_days >= 14,
            "observed_prep_duration_rows": prep_rows,
            "independent_crowd_observations": int(crowd_obs),
            "recommendation_interactions": int(rec_int),
            "feedback_reviews": int(fb_cnt),
            "food_rescue_offers": int(rescue_cnt),
            "logged_inferences": int(inf_logs),
            "completeness_score_pct": round(
                min(100.0, (min(distinct_days / 14.0, 1.0) * 35.0)
                    + (min(prep_rows / 25.0, 1.0) * 20.0)
                    + (min(crowd_obs / 15.0, 1.0) * 15.0)
                    + (min(rec_int / 50.0, 1.0) * 15.0)
                    + (min(fb_cnt / 25.0, 1.0) * 15.0)),
                1,
            ),
        }

    def trigger_async_retrain(self, flask_app, callback: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
        """Launches non-blocking background model retraining thread cleanly."""
        with self._retrain_lock:
            if self._retrain_status["state"] == "RUNNING":
                return dict(self._retrain_status)
            self._retrain_status = {
                "state": "RUNNING",
                "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "finished_at": None,
                "error": None,
                "summary": None,
            }

        def _worker():
            try:
                with flask_app.app_context():
                    from ai.demand_prediction import demand_predictor
                    from ai.crowd_prediction import crowd_predictor
                    from ai.feedback_analysis import feedback_analyzer
                    from ai.prep_time_prediction import prep_time_predictor

                    d_res = demand_predictor.train_model()
                    c_res = crowd_predictor.train_model()
                    f_res = feedback_analyzer.train_and_evaluate()
                    p_res = prep_time_predictor.train_model()
                    inference_cache.invalidate()
                    summary = {
                        "demand_algo": d_res.get("algorithm"),
                        "crowd_algo": c_res.get("algorithm"),
                        "sentiment_f1": (f_res.get("metrics") or {}).get("f1_score"),
                        "prep_mae": (p_res.get("metrics") or {}).get("mae"),
                    }
                with self._retrain_lock:
                    self._retrain_status["state"] = "COMPLETED"
                    self._retrain_status["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
                    self._retrain_status["summary"] = summary
                if callback:
                    callback()
            except Exception as exc:
                with self._retrain_lock:
                    self._retrain_status["state"] = "FAILED"
                    self._retrain_status["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
                    self._retrain_status["error"] = str(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return dict(self._retrain_status)

    def get_retrain_status(self) -> Dict[str, Any]:
        with self._retrain_lock:
            return dict(self._retrain_status)


mlops_monitor = MLOpsMonitor()

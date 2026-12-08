import math
import logging
import datetime
import threading
from typing import Dict, List, Any, Tuple, Optional

logger = logging.getLogger(__name__)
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
    MealPe 2.0 Kitchen Preparation Time, Station Workload & KDS Intelligence Engine:
    - Trains on real observed preparation durations (actual_prep_minutes / ready_at - start_at)
      first, separating real chronological holdout evaluation from cold-start queue calibration
    - Evaluates food complexity, BOM ingredient count, portions, active kitchen orders,
      station workload, causal historical dish duration, order priority, time of day,
      and live crowd/demand forecasts
    - Compares Legacy Heuristic, RidgeRegressor, RandomForest, GradientBoosting, HistGradientBoosting (+ XGBoost)
    - Estimates expected preparation time, expected completion time, pickup readiness time,
      and calibrated delay probability (when >= 20 real prep records support it)
    - Powers KDS station overload alerts, bottleneck detection, delayed order alerts & prioritization
    """

    MODEL_VERSION = "3.2.0"
    ARTIFACT_NAME = "prep_time_model.pkl"
    STATION_MAP = {
        "Main Course": "Hot Kitchen & Mains",
        "Value Combos": "Hot Kitchen & Mains",
        "Snacks & Quick Bites": "Grill, Fryer & Tawa",
        "Breakfast": "Grill, Fryer & Tawa",
        "Beverages & Shakes": "Beverage & Dessert Bar",
        "Desserts & Bakery": "Beverage & Dessert Bar",
    }
    STATION_CAPACITY_PORTIONS = {
        "Hot Kitchen & Mains": 8,
        "Grill, Fryer & Tawa": 10,
        "Beverage & Dessert Bar": 10,
    }
    PRIORITY_WEIGHT = {"EXPRESS": 2.5, "HIGH": 2.0, "NORMAL": 1.0}
    FEATURE_COLS = [
        "max_item_prep",
        "sum_item_prep",
        "food_complexity_score",
        "total_portions",
        "distinct_items",
        "distinct_categories",
        "hist_item_avg_prep",
        "active_orders_count",
        "active_kitchen_portions",
        "station_active_portions",
        "order_priority_num",
        "hour_float",
        "is_peak_hour",
        "day_of_week",
        "is_weekend",
        "is_college_event",
        "advance_bookings",
        "observed_queue_length",
        "crowd_pressure_score",
        "forecast_demand_load",
    ]

    def __init__(self):
        self._model_lock = threading.RLock()
        self._loaded = False
        self.model = None
        self.metadata: Dict[str, Any] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded and self.model is not None:
            return
        with self._model_lock:
            if not self._loaded or self.model is None:
                self._load_or_train_model()

    def _load_or_train_model(self):
        with self._model_lock:
            bundle = model_registry.load_artifact(self.ARTIFACT_NAME)
            if isinstance(bundle, dict) and bundle.get("version") == self.MODEL_VERSION and bundle.get("model") is not None:
                self.model = bundle["model"]
                self.metadata = bundle.get("metadata", {})
                self._loaded = True
                return
            try:
                self.train_model()
                self._loaded = True
            except Exception as exc:
                logger.warning("Prep time model load/train fallback activated: %s", exc)
                self._loaded = True

    @classmethod
    def map_category_to_station(cls, category_name: Optional[str]) -> str:
        cat = str(category_name or "").strip()
        if cat in cls.STATION_MAP:
            return cls.STATION_MAP[cat]
        low = cat.lower()
        if any(k in low for k in ("beverage", "drink", "juice", "shake", "tea", "coffee", "dessert", "bakery")):
            return "Beverage & Dessert Bar"
        if any(k in low for k in ("snack", "quick", "breakfast", "sandwich", "roll", "chat")):
            return "Grill, Fryer & Tawa"
        return "Hot Kitchen & Mains"

    @staticmethod
    def _parse_dt(val: Any) -> Optional[datetime.datetime]:
        if val is None:
            return None
        if isinstance(val, datetime.datetime):
            return val
        if isinstance(val, datetime.date):
            return datetime.datetime.combine(val, datetime.time.min)
        try:
            return datetime.datetime.strptime(str(val).split(".")[0], "%Y-%m-%d %H:%M:%S")
        except Exception:
            try:
                return datetime.datetime.fromisoformat(str(val).split(".")[0])
            except Exception:
                return None

    @staticmethod
    def _queueing_formula(
        max_prep: float,
        sum_prep: float,
        total_portions: int,
        distinct_items: int,
        active_orders: int,
        active_portions: int,
        is_peak: int,
        station_active_portions: int = 0,
        food_complexity_score: float = 2.0,
        order_priority_num: float = 1.0,
    ) -> float:
        stations = max(1, getattr(Config, "KITCHEN_STATIONS", 3))
        parallel_batch = 0.65 * max_prep + 0.30 * (sum_prep / stations)
        portion_overhead = max(0, total_portions - 1) * 1.0 + max(0, distinct_items - 1) * 0.75 + max(0.0, food_complexity_score - 2.0) * 0.45
        queue_wait = ((active_orders * 2.0) + (active_portions * 0.55) + (station_active_portions * 0.45)) / stations
        peak_buffer = 1.5 if is_peak else 0.0
        prio_relief = -1.5 if order_priority_num >= 2.0 else 0.0
        est = parallel_batch + portion_overhead + queue_wait + Config.BASE_PREP_BUFFER + peak_buffer + prio_relief
        return float(max(4.0, min(est, 45.0)))

    def _fetch_context_signals(
        self,
        dt_val: datetime.date,
        hour_float: float,
        include_ml_integrations: bool = True,
    ) -> Tuple[int, float, float, float, float]:
        """Fetches calendar event, confirmed bookings, queue observation, crowd score & demand load safely."""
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

        crowd_score = 40.0 if (12.0 <= hour_float < 14.0 or 16.5 <= hour_float <= 18.0) else 18.0
        forecast_load = 12.0 if (12.0 <= hour_float < 14.0 or 16.5 <= hour_float <= 18.0) else 5.0
        if include_ml_integrations:
            try:
                from ai.crowd_prediction import crowd_predictor
                slots = crowd_predictor.predict_hourly_crowd(dt_val) or []
                for sl in slots:
                    # Match closest 30-min/1-hr window if available
                    sh = float(sl.get("start_hour", -1))
                    if sh >= 0 and abs(sh - hour_float) <= 0.6:
                        crowd_score = float(sl.get("crowd_density_score", sl.get("predicted_score", crowd_score)))
                        break
            except Exception:
                pass
            try:
                from ai.demand_prediction import demand_predictor
                preds = demand_predictor.predict_daily_demand(dt_val) or []
                if preds:
                    total_day = sum(float(p.get("predicted_demand", 0)) for p in preds)
                    slot_share = 0.14 if (12.0 <= hour_float < 14.0 or 16.5 <= hour_float <= 18.0) else 0.06
                    forecast_load = round(total_day * slot_share, 2)
            except Exception:
                pass

        return is_evt, adv_bk, obs_q, round(crowd_score, 2), round(forecast_load, 2)

    def _get_food_complexity_lookup(self) -> Dict[int, Dict[str, Any]]:
        rows = query_db("""
            SELECT f.id, f.name, f.prep_time_minutes, f.category_id, c.name AS category_name,
                   COUNT(m.id) AS bom_ingredients
            FROM food_items f
            LEFT JOIN food_categories c ON f.category_id = c.id
            LEFT JOIN food_ingredient_map m ON f.id = m.food_id
            GROUP BY f.id, f.name, f.prep_time_minutes, f.category_id, c.name
        """) or []
        out: Dict[int, Dict[str, Any]] = {}
        for r in rows:
            fid = int(r["id"])
            cat_name = str(r.get("category_name") or "Main Course")
            out[fid] = {
                "name": r["name"],
                "prep_time_minutes": float(r.get("prep_time_minutes") or 8.0),
                "category_id": int(r.get("category_id") or 1),
                "category_name": cat_name,
                "station": self.map_category_to_station(cat_name),
                "bom_ingredients": int(r.get("bom_ingredients") or 1),
            }
        return out

    def _get_item_historical_prep_map(self) -> Dict[int, float]:
        """Causal historical mean preparation duration per food item from genuine completed orders."""
        rows = query_db("""
            SELECT oi.food_id,
                   AVG(o.actual_prep_minutes) AS avg_actual,
                   COUNT(*) AS n
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            WHERE o.actual_prep_minutes IS NOT NULL AND o.actual_prep_minutes BETWEEN 1.5 AND 60
            GROUP BY oi.food_id
        """) or []
        return {int(r["food_id"]): round(float(r["avg_actual"]), 2) for r in rows if r.get("avg_actual") is not None}

    def _extract_observed_records(self) -> List[Dict[str, Any]]:
        """
        Extracts ONLY genuine observed preparation records from the database
        (actual_prep_minutes or ready_at - preparing/created timestamp), ordered chronologically.
        Computes historical item averages and overlapping active queue counts strictly causally.
        """
        order_rows = query_db("""
            SELECT o.id, o.order_number, o.estimated_prep_time, o.actual_prep_minutes,
                   o.order_priority, o.created_at, o.accepted_at, o.preparing_at, o.ready_at
            FROM orders o
            WHERE o.order_status IN ('READY', 'COMPLETED')
              AND (
                    (o.actual_prep_minutes IS NOT NULL AND o.actual_prep_minutes BETWEEN 1.5 AND 60)
                 OR (o.ready_at IS NOT NULL AND COALESCE(o.preparing_at, o.accepted_at, o.created_at) IS NOT NULL)
              )
            ORDER BY o.created_at ASC
        """) or []

        if not order_rows:
            return []

        food_meta = self._get_food_complexity_lookup()
        order_ids = [int(r["id"]) for r in order_rows]
        placeholders = ", ".join(["%s"] * len(order_ids))
        item_rows = query_db(
            f"SELECT order_id, food_id, quantity FROM order_items WHERE order_id IN ({placeholders})",
            tuple(order_ids),
        ) or []
        items_by_order: Dict[int, List[Dict[str, Any]]] = {}
        for ir in item_rows:
            items_by_order.setdefault(int(ir["order_id"]), []).append(ir)

        # Causal state accumulators (only prior orders visible at order i)
        item_running_sum: Dict[int, float] = {}
        item_running_cnt: Dict[int, int] = {}
        recent_active_windows: List[Tuple[datetime.datetime, datetime.datetime, int, Dict[str, int]]] = []
        date_context_cache: Dict[Tuple[str, float], Tuple[int, float, float, float, float]] = {}

        records: List[Dict[str, Any]] = []
        for r in order_rows:
            oid = int(r["id"])
            created_dt = self._parse_dt(r.get("created_at"))
            if created_dt is None:
                continue

            # Determine observed prep duration cleanly
            target_mins = r.get("actual_prep_minutes")
            if target_mins is None and r.get("ready_at") is not None:
                start_dt = self._parse_dt(r.get("preparing_at") or r.get("accepted_at") or r.get("created_at"))
                ready_dt = self._parse_dt(r.get("ready_at"))
                if start_dt and ready_dt and ready_dt >= start_dt:
                    target_mins = (ready_dt - start_dt).total_seconds() / 60.0
            if target_mins is None:
                continue
            target_f = float(target_mins)
            if not (1.5 <= target_f <= 60.0):
                continue

            end_dt = self._parse_dt(r.get("ready_at")) or (created_dt + datetime.timedelta(minutes=target_f))
            o_items = items_by_order.get(oid, [])
            if not o_items:
                continue

            max_p = 0.0
            sum_p = 0.0
            total_portions = 0
            distinct_items = len({int(it["food_id"]) for it in o_items})
            cats = set()
            stations = set()
            total_bom_ing = 0
            hist_vals = []

            for it in o_items:
                fid = int(it["food_id"])
                qty = int(it.get("quantity") or 1)
                meta = food_meta.get(fid, {"prep_time_minutes": 8.0, "category_id": 1, "station": "Hot Kitchen & Mains", "bom_ingredients": 2})
                base_p = float(meta["prep_time_minutes"])
                max_p = max(max_p, base_p)
                sum_p += base_p * qty
                total_portions += qty
                cats.add(meta["category_id"])
                stations.add(meta["station"])
                total_bom_ing += int(meta["bom_ingredients"])
                if item_running_cnt.get(fid, 0) > 0:
                    hist_vals.append(item_running_sum[fid] / item_running_cnt[fid])
                else:
                    hist_vals.append(base_p)

            distinct_categories = max(1, len(cats))
            complexity_score = round(
                (distinct_items * 0.8) + (total_bom_ing / max(1, distinct_items) * 0.35) + (max_p / 6.0) + (distinct_categories * 0.4),
                2,
            )
            hist_avg_prep = round(float(np.mean(hist_vals)) if hist_vals else max_p, 2)

            # Causal active orders count & station portions from earlier still-active orders
            recent_active_windows = [w for w in recent_active_windows if w[1] > created_dt]
            act_orders = len(recent_active_windows)
            act_portions = sum(w[2] for w in recent_active_windows)
            st_portions = sum(sum(w[3].get(st, 0) for st in stations) for w in recent_active_windows)

            hr = created_dt.hour + (0.5 if created_dt.minute >= 30 else 0.0)
            is_peak = 1 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0
            dow = created_dt.weekday()
            is_wknd = 1 if dow >= 5 else 0
            cache_key = (created_dt.strftime("%Y-%m-%d"), hr)
            if cache_key not in date_context_cache:
                date_context_cache[cache_key] = self._fetch_context_signals(created_dt.date(), hr, include_ml_integrations=False)
            is_evt, adv_bk, obs_q, crowd_sc, dem_load = date_context_cache[cache_key]
            prio_str = str(r.get("order_priority") or "NORMAL").strip().upper()
            prio_num = self.PRIORITY_WEIGHT.get(prio_str, 1.0)

            records.append({
                "order_id": oid,
                "order_number": r.get("order_number"),
                "created_at": created_dt,
                "max_item_prep": max_p,
                "sum_item_prep": round(sum_p, 2),
                "food_complexity_score": complexity_score,
                "total_portions": total_portions,
                "distinct_items": distinct_items,
                "distinct_categories": distinct_categories,
                "hist_item_avg_prep": hist_avg_prep,
                "active_orders_count": act_orders,
                "active_kitchen_portions": act_portions,
                "station_active_portions": st_portions,
                "order_priority_num": prio_num,
                "hour_float": hr,
                "is_peak_hour": is_peak,
                "day_of_week": dow,
                "is_weekend": is_wknd,
                "is_college_event": is_evt,
                "advance_bookings": adv_bk,
                "observed_queue_length": obs_q if obs_q >= 0 else float(act_orders * 1.1),
                "crowd_pressure_score": crowd_sc,
                "forecast_demand_load": dem_load,
                "target_minutes": round(target_f, 2),
                "is_observed": 1,
            })

            # Causal updates strictly AFTER extracting features for order i
            st_portion_map: Dict[str, int] = {}
            for it in o_items:
                fid = int(it["food_id"])
                qty = int(it.get("quantity") or 1)
                st = food_meta.get(fid, {}).get("station", "Hot Kitchen & Mains")
                st_portion_map[st] = st_portion_map.get(st, 0) + qty
                item_running_sum[fid] = item_running_sum.get(fid, 0.0) + target_f
                item_running_cnt[fid] = item_running_cnt.get(fid, 0) + 1
            recent_active_windows.append((created_dt, end_dt, total_portions, st_portion_map))

        return records

    def _build_calibration_rows(self, count: int = 240) -> List[Dict[str, Any]]:
        """Deterministic queueing-formula calibration samples used ONLY when observed prep rows < 40."""
        rng = np.random.default_rng(42)
        cal_rows: List[Dict[str, Any]] = []
        for _ in range(count):
            max_p = float(rng.integers(3, 15))
            portions = int(rng.integers(1, 6))
            distinct = int(min(portions, rng.integers(1, 4)))
            distinct_cats = int(min(distinct, rng.integers(1, 4)))
            sum_p = max_p * (1.0 + 0.45 * (distinct - 1))
            complexity = round((distinct * 0.8) + (float(rng.integers(2, 6)) * 0.35) + (max_p / 6.0) + (distinct_cats * 0.4), 2)
            hist_avg = round(max(2.5, max_p * float(rng.uniform(0.9, 1.15))), 2)
            act_ord = int(rng.integers(0, 14))
            act_port = int(act_ord * rng.uniform(1.2, 2.4))
            st_port = int(min(act_port, max(0, round(act_port * rng.uniform(0.3, 0.7)))))
            prio_num = float(rng.choice([1.0, 1.0, 1.0, 2.0, 2.5]))
            hr = float(rng.choice([8.5, 9.5, 11.0, 12.5, 13.0, 13.5, 15.0, 17.0, 18.5]))
            is_peak = 1 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0
            dow = int(rng.integers(0, 7))
            is_wknd = 1 if dow >= 5 else 0
            is_evt = int(rng.random() < 0.15)
            adv_bk = float(rng.integers(0, 35)) if not is_wknd else float(rng.integers(0, 10))
            obs_q = round(act_ord * float(rng.uniform(0.8, 1.3)), 1)
            crowd_sc = float(min(98.0, max(10.0, (45.0 if is_peak else 18.0) + act_ord * 2.8)))
            dem_load = round(float(rng.uniform(8.0, 24.0)) if is_peak else float(rng.uniform(2.0, 10.0)), 2)

            base_val = self._queueing_formula(
                max_p, sum_p, portions, distinct, act_ord, act_port, is_peak,
                station_active_portions=st_port,
                food_complexity_score=complexity,
                order_priority_num=prio_num,
            )
            ctx_adj = (0.8 if is_evt else 0.0) + (adv_bk * 0.03) + (crowd_sc * 0.015)
            noisy_val = float(max(4.0, min(45.0, base_val + ctx_adj + rng.normal(0, 1.0))))
            cal_rows.append({
                "max_item_prep": max_p,
                "sum_item_prep": round(sum_p, 2),
                "food_complexity_score": complexity,
                "total_portions": portions,
                "distinct_items": distinct,
                "distinct_categories": distinct_cats,
                "hist_item_avg_prep": hist_avg,
                "active_orders_count": act_ord,
                "active_kitchen_portions": act_port,
                "station_active_portions": st_port,
                "order_priority_num": prio_num,
                "hour_float": hr,
                "is_peak_hour": is_peak,
                "day_of_week": dow,
                "is_weekend": is_wknd,
                "is_college_event": is_evt,
                "advance_bookings": adv_bk,
                "observed_queue_length": obs_q,
                "crowd_pressure_score": round(crowd_sc, 2),
                "forecast_demand_load": dem_load,
                "target_minutes": round(noisy_val, 2),
                "is_observed": 0,
            })
        return cal_rows

    def train_model(self) -> Dict[str, Any]:
        observed_rows = self._extract_observed_records()
        obs_count = len(observed_rows)
        needs_calibration = obs_count < 40

        if obs_count >= 10:
            # Strict chronological validation on REAL observed preparation records only
            obs_df = pd.DataFrame(observed_rows)
            obs_split = max(6, int(len(obs_df) * 0.80))
            if obs_split >= len(obs_df):
                obs_split = len(obs_df) - 2
            X_obs_tr = obs_df[self.FEATURE_COLS].values[:obs_split]
            y_obs_tr = obs_df["target_minutes"].values[:obs_split]
            X_obs_te = obs_df[self.FEATURE_COLS].values[obs_split:]
            y_obs_te = obs_df["target_minutes"].values[obs_split:]

            if needs_calibration:
                cal_df = pd.DataFrame(self._build_calibration_rows(180))
                X_tr = np.vstack([X_obs_tr, cal_df[self.FEATURE_COLS].values])
                y_tr = np.concatenate([y_obs_tr, cal_df["target_minutes"].values])
                sample_weights = np.concatenate([np.full(len(y_obs_tr), 4.0), np.ones(len(cal_df))])
            else:
                X_tr, y_tr = X_obs_tr, y_obs_tr
                sample_weights = None

            X_te, y_te = X_obs_te, y_obs_te
            full_df = pd.concat([obs_df, pd.DataFrame(self._build_calibration_rows(120))], ignore_index=True) if needs_calibration else obs_df
            eval_basis = "chronological_observed_holdout"
        else:
            cal_df = pd.DataFrame(self._build_calibration_rows(240))
            full_df = pd.concat([pd.DataFrame(observed_rows), cal_df], ignore_index=True) if observed_rows else cal_df
            split = int(len(full_df) * 0.80)
            X_tr = full_df[self.FEATURE_COLS].values[:split]
            y_tr = full_df["target_minutes"].values[:split]
            X_te = full_df[self.FEATURE_COLS].values[split:]
            y_te = full_df["target_minutes"].values[split:]
            sample_weights = None
            eval_basis = "queue_calibration_fallback_insufficient_observed"

        # Baseline: Legacy heuristic using max_item_prep + active_orders queue scaling
        max_idx = self.FEATURE_COLS.index("max_item_prep")
        act_idx = self.FEATURE_COLS.index("active_orders_count")
        base_preds = np.clip(X_te[:, max_idx] + ((X_te[:, act_idx] / 3.0) * 3.5).astype(int) + 3.0, 4.0, 45.0)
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
            if sample_weights is not None and name != "RidgeRegressor":
                try:
                    m.fit(X_tr, y_tr, sample_weight=sample_weights)
                except TypeError:
                    m.fit(X_tr, y_tr)
            else:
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
        win_resid_std = round(float(max(1.2, np.std(y_te - best_pred))), 2)

        X_full = full_df[self.FEATURE_COLS].values
        y_full = full_df["target_minutes"].values
        prod_model = best_builder()
        if needs_calibration and obs_count > 0 and best_name != "RidgeRegressor":
            full_w = np.where(full_df["is_observed"].values == 1, 4.0, 1.0)
            try:
                prod_model.fit(X_full, y_full, sample_weight=full_w)
            except TypeError:
                prod_model.fit(X_full, y_full)
        else:
            prod_model.fit(X_full, y_full)
        self.model = prod_model

        test_sample_rows = [
            {
                "index": i + 1,
                "actual_mins": round(float(y_te[i]), 1),
                "predicted_mins": round(float(best_pred[i]), 1),
                "error": round(float(y_te[i] - best_pred[i]), 1),
                "is_observed": 1 if obs_count >= 10 else 0,
            }
            for i in range(min(10, len(y_te)))
        ]

        observed_validation = (
            {
                "supported": True,
                "evaluation_basis": eval_basis,
                "observed_count": obs_count,
                "train_rows": int(len(X_obs_tr)),
                "test_rows": int(len(X_obs_te)),
                "mae": best_metrics["mae"],
                "rmse": best_metrics["rmse"],
                "r2": best_metrics["r2"],
                "baseline_mae": baseline_metrics["mae"],
                "baseline_rmse": baseline_metrics["rmse"],
            }
            if obs_count >= 10
            else {
                "supported": False,
                "evaluation_basis": eval_basis,
                "observed_count": obs_count,
                "note": (
                    f"Only {obs_count} genuine observed preparation records available "
                    f"(minimum 10 required for chronological test evaluation); benchmark reflects queue calibration."
                ),
            }
        )

        dataset_info = {
            "source": "observed_prep_durations" if not needs_calibration else (
                "hybrid_observed_plus_queue_calibration" if obs_count > 0 else "queue_calibration_fallback"
            ),
            "observed_completed_orders": obs_count,
            "has_sufficient_observed_prep_data": obs_count >= 40,
            "delay_probability_supported": obs_count >= 20,
            "total_training_rows": len(full_df),
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "evaluation_basis": eval_basis,
        }

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": best_name,
            "dataset_info": dataset_info,
            "metrics": best_metrics,
            "baseline_metrics": baseline_metrics,
            "observed_validation": observed_validation,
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
                "observed_validation": observed_validation,
            },
        )
        return self.metadata

    def get_station_workload(self) -> Dict[str, Any]:
        """Computes live kitchen station workload, overloaded stations & bottleneck dishes."""
        active_items = query_db("""
            SELECT o.id AS order_id, o.order_status, o.order_priority,
                   oi.food_id, oi.quantity,
                   fi.name AS food_name, fi.prep_time_minutes,
                   fc.name AS category_name
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            JOIN food_items fi ON oi.food_id = fi.id
            LEFT JOIN food_categories fc ON fi.category_id = fc.id
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
        """) or []

        station_agg: Dict[str, Dict[str, Any]] = {
            st: {
                "station": st,
                "capacity_portions": cap,
                "active_orders": set(),
                "active_portions": 0,
                "prep_work_mins": 0.0,
                "dish_counts": {},
            }
            for st, cap in self.STATION_CAPACITY_PORTIONS.items()
        }

        for row in active_items:
            st = self.map_category_to_station(row.get("category_name"))
            qty = int(row.get("quantity") or 1)
            prep_m = float(row.get("prep_time_minutes") or 8.0)
            fname = str(row.get("food_name") or "Dish")
            entry = station_agg[st]
            entry["active_orders"].add(int(row["order_id"]))
            entry["active_portions"] += qty
            entry["prep_work_mins"] += qty * prep_m
            entry["dish_counts"][fname] = entry["dish_counts"].get(fname, 0) + qty

        stations_list: List[Dict[str, Any]] = []
        overloaded_stations: List[str] = []
        bottlenecks: List[Dict[str, Any]] = []

        for st, entry in station_agg.items():
            cap = max(1, entry["capacity_portions"])
            portions = entry["active_portions"]
            util_pct = min(200, int(round((portions / cap) * 100)))
            if portions >= cap:
                status = "OVERLOADED"
                badge = "danger"
                overloaded_stations.append(st)
            elif portions >= int(round(cap * 0.65)):
                status = "BUSY"
                badge = "warning"
            else:
                status = "NORMAL"
                badge = "success"

            top_dish = max(entry["dish_counts"].items(), key=lambda kv: kv[1])[0] if entry["dish_counts"] else None
            top_dish_qty = entry["dish_counts"].get(top_dish, 0) if top_dish else 0
            st_obj = {
                "station": st,
                "active_orders_count": len(entry["active_orders"]),
                "active_portions": portions,
                "capacity_portions": cap,
                "utilization_pct": util_pct,
                "est_station_backlog_mins": round(entry["prep_work_mins"] / 2.0, 1),
                "status": status,
                "badge_class": badge,
                "top_dish": top_dish,
                "top_dish_qty": top_dish_qty,
            }
            stations_list.append(st_obj)
            if status in ("OVERLOADED", "BUSY") and top_dish:
                bottlenecks.append({
                    "station": st,
                    "status": status,
                    "bottleneck_dish": top_dish,
                    "queued_portions": portions,
                    "top_dish_qty": top_dish_qty,
                    "recommendation": (
                        f"Batch-cook {top_dish} ({top_dish_qty} queued) on {st}"
                        if status == "OVERLOADED"
                        else f"Monitor {st} ({portions}/{cap} capacity)"
                    ),
                })

        stations_list.sort(key=lambda s: s["utilization_pct"], reverse=True)
        return {
            "stations": stations_list,
            "overloaded_stations": overloaded_stations,
            "bottlenecks": bottlenecks,
            "portion_map_by_station": {s["station"]: s["active_portions"] for s in stations_list},
        }

    def estimate_prep_and_queue(self, item_specs: List[Dict[str, Any]], priority: str = "NORMAL") -> Dict[str, Any]:
        self._ensure_loaded()
        now = datetime.datetime.now()
        prio_str = str(priority or "NORMAL").strip().upper()
        if prio_str not in self.PRIORITY_WEIGHT:
            prio_str = "NORMAL"
        prio_num = self.PRIORITY_WEIGHT[prio_str]

        obs_count = int(self.metadata.get("dataset_info", {}).get("observed_completed_orders", 0))
        delay_supported = obs_count >= 20

        if not item_specs:
            comp_dt = now + datetime.timedelta(minutes=10)
            pickup_dt = comp_dt + datetime.timedelta(minutes=1)
            return {
                "prep_minutes": 10,
                "eta_low_mins": 8,
                "eta_high_mins": 13,
                "base_prep": 7,
                "queue_delay": 0,
                "active_queue_count": 0,
                "active_portions_count": 0,
                "congestion_level": "LOW",
                "expected_completion_time": comp_dt,
                "expected_completion_time_str": comp_dt.strftime("%I:%M %p"),
                "pickup_readiness_buffer_mins": 1,
                "pickup_time": pickup_dt,
                "pickup_time_str": pickup_dt.strftime("%I:%M %p"),
                "pickup_window_str": f"{(now + datetime.timedelta(minutes=9)):%I:%M %p} – {(now + datetime.timedelta(minutes=14)):%I:%M %p}",
                "delay_probability": 0.12 if delay_supported else None,
                "delay_probability_supported": delay_supported,
                "delay_probability_reason": (
                    "Calibrated on observed prep residuals"
                    if delay_supported
                    else f"Insufficient observed prep records ({obs_count}/20 required)"
                ),
                "station_names": ["Hot Kitchen & Mains"],
                "food_complexity_score": 1.5,
                "order_priority": prio_str,
            }

        norm_specs = [(it if isinstance(it, dict) else {"id": int(it), "quantity": 1}) for it in item_specs]
        item_ids = list({int(it["id"]) for it in norm_specs})
        qty_by_id: Dict[int, int] = {}
        for it in norm_specs:
            qty_by_id[int(it["id"])] = qty_by_id.get(int(it["id"]), 0) + int(it.get("quantity", 1))

        food_meta = self._get_food_complexity_lookup()
        hist_item_map = self._get_item_historical_prep_map()

        max_prep = 0.0
        sum_prep = 0.0
        total_portions = 0
        distinct_items = len(qty_by_id)
        cats = set()
        stations = set()
        total_bom_ing = 0
        hist_vals = []

        for fid, qty in qty_by_id.items():
            meta = food_meta.get(fid, {"prep_time_minutes": 8.0, "category_id": 1, "station": "Hot Kitchen & Mains", "bom_ingredients": 2})
            base_p = float(meta["prep_time_minutes"])
            max_prep = max(max_prep, base_p)
            sum_prep += base_p * qty
            total_portions += qty
            cats.add(meta["category_id"])
            stations.add(meta["station"])
            total_bom_ing += int(meta["bom_ingredients"])
            hist_vals.append(hist_item_map.get(fid, base_p))

        distinct_categories = max(1, len(cats))
        complexity_score = round(
            (distinct_items * 0.8) + (total_bom_ing / max(1, distinct_items) * 0.35) + (max_prep / 6.0) + (distinct_categories * 0.4),
            2,
        )
        hist_avg_prep = round(float(np.mean(hist_vals)) if hist_vals else max_prep, 2)

        active_row = query_db("""
            SELECT COUNT(DISTINCT o.id) as active_orders,
                   COALESCE(SUM(oi.quantity), 0) as active_portions
            FROM orders o
            LEFT JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
        """, one=True) or {"active_orders": 0, "active_portions": 0}
        active_orders = int(active_row["active_orders"] or 0)
        active_portions = int(active_row["active_portions"] or 0)

        station_info = self.get_station_workload()
        station_active_portions = sum(station_info["portion_map_by_station"].get(st, 0) for st in stations)

        hr = now.hour + (0.5 if now.minute >= 30 else 0.0)
        is_peak = 1 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0
        dow = now.weekday()
        is_wknd = 1 if dow >= 5 else 0
        is_evt, adv_bk, obs_q, crowd_score, demand_load = self._fetch_context_signals(now.date(), hr, include_ml_integrations=True)
        q_len = obs_q if obs_q >= 0 else float(active_orders * 1.1)

        if self.model is not None:
            vec = np.array([[
                max_prep, sum_prep, complexity_score, total_portions, distinct_items,
                distinct_categories, hist_avg_prep, active_orders, active_portions,
                station_active_portions, prio_num, hr, is_peak, dow, is_wknd,
                is_evt, adv_bk, q_len, crowd_score, demand_load,
            ]])
            try:
                raw_est = float(self.model.predict(vec)[0])
            except Exception as exc:
                logger.warning("Prep model prediction failed; using queueing fallback: %s", exc)
                raw_est = self._queueing_formula(
                    max_prep, sum_prep, total_portions, distinct_items,
                    active_orders, active_portions, is_peak,
                    station_active_portions=station_active_portions,
                    food_complexity_score=complexity_score,
                    order_priority_num=prio_num,
                )
        else:
            raw_est = self._queueing_formula(
                max_prep, sum_prep, total_portions, distinct_items,
                active_orders, active_portions, is_peak,
                station_active_portions=station_active_portions,
                food_complexity_score=complexity_score,
                order_priority_num=prio_num,
            )

        total_prep_minutes = max(5, min(int(round(raw_est)), 45))
        resid_std = max(1.5, float(self.metadata.get("residual_std", 2.0)))
        spread = max(2, int(round(1.28 * resid_std + (0.15 * active_orders))))
        eta_low = max(4, total_prep_minutes - max(1, spread // 2))
        eta_high = min(55, total_prep_minutes + spread)

        stations_cnt = max(1, getattr(Config, "KITCHEN_STATIONS", 3))
        queue_delay = int(round(((active_orders * 2.0) + (active_portions * 0.55) + (station_active_portions * 0.45)) / stations_cnt))

        if active_orders >= 10 or queue_delay >= 10 or len(station_info["overloaded_stations"]) >= 2:
            congestion = "CONGESTED"
        elif active_orders >= 5 or queue_delay >= 5 or len(station_info["overloaded_stations"]) >= 1:
            congestion = "MODERATE"
        else:
            congestion = "LOW"

        readiness_buffer_mins = 1
        comp_dt = now + datetime.timedelta(minutes=total_prep_minutes)
        pickup_dt = comp_dt + datetime.timedelta(minutes=readiness_buffer_mins)
        dt_low = now + datetime.timedelta(minutes=eta_low + readiness_buffer_mins)
        dt_high = now + datetime.timedelta(minutes=eta_high + readiness_buffer_mins)

        delay_prob = None
        if delay_supported:
            # Probability that real prep exceeds quoted budget + 2m grace using calibrated residual std
            sla_margin = 2.0 - max(0.0, (active_orders - 6) * 0.35)
            z_val = sla_margin / max(0.8, resid_std)
            delay_prob = round(float(max(0.02, min(0.95, 0.5 * math.erfc(z_val / math.sqrt(2.0))))), 3)

        return {
            "prep_minutes": total_prep_minutes,
            "eta_low_mins": eta_low,
            "eta_high_mins": eta_high,
            "base_prep": int(round(max_prep)),
            "queue_delay": queue_delay,
            "active_queue_count": active_orders,
            "active_portions_count": active_portions,
            "station_active_portions": station_active_portions,
            "congestion_level": congestion,
            "expected_completion_time": comp_dt,
            "expected_completion_time_str": comp_dt.strftime("%I:%M %p"),
            "pickup_readiness_buffer_mins": readiness_buffer_mins,
            "pickup_time": pickup_dt,
            "pickup_time_str": pickup_dt.strftime("%I:%M %p"),
            "pickup_window_str": f"{dt_low:%I:%M %p} – {dt_high:%I:%M %p}",
            "delay_probability": delay_prob,
            "delay_probability_supported": delay_supported,
            "delay_probability_reason": (
                "Calibrated from observed prep residual distribution"
                if delay_supported
                else f"Insufficient observed prep records ({obs_count}/20 required)"
            ),
            "station_names": sorted(stations),
            "food_complexity_score": complexity_score,
            "order_priority": prio_str,
        }

    def enrich_kds_orders(self, orders: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Enriches live KDS orders with station mapping, predicted vs actual/elapsed prep time,
        expected completion/pickup time, delay alerts, and advisory prioritization rank.
        """
        if not orders:
            return []

        now = datetime.datetime.now()
        food_meta = self._get_food_complexity_lookup()
        order_ids = [int(o["id"]) for o in orders]
        placeholders = ", ".join(["%s"] * len(order_ids))
        line_rows = query_db(
            f"SELECT order_id, food_id, quantity FROM order_items WHERE order_id IN ({placeholders})",
            tuple(order_ids),
        ) or []
        lines_by_oid: Dict[int, List[Dict[str, Any]]] = {}
        for lr in line_rows:
            lines_by_oid.setdefault(int(lr["order_id"]), []).append(lr)

        enriched: List[Dict[str, Any]] = []
        for o in orders:
            oid = int(o["id"])
            lines = lines_by_oid.get(oid, [])
            stations = set()
            portions = 0
            max_p = 0.0
            for lr in lines:
                fid = int(lr["food_id"])
                qty = int(lr.get("quantity") or 1)
                portions += qty
                meta = food_meta.get(fid, {})
                if meta:
                    stations.add(meta.get("station", "Hot Kitchen & Mains"))
                    max_p = max(max_p, float(meta.get("prep_time_minutes") or 8.0))
            if not stations:
                stations.add("Hot Kitchen & Mains")

            est_mins = max(3, int(o.get("estimated_prep_time") or 12))
            created_dt = self._parse_dt(o.get("created_at")) or now
            start_dt = self._parse_dt(o.get("preparing_at") or o.get("created_at")) or created_dt

            actual_recorded = o.get("actual_prep_minutes")
            if o.get("order_status") == "READY":
                ready_dt = self._parse_dt(o.get("ready_at")) or now
                elapsed_mins = round(float(actual_recorded), 1) if actual_recorded is not None else round(max(1.0, (ready_dt - start_dt).total_seconds() / 60.0), 1)
                remaining_mins = 0
            else:
                elapsed_mins = round(max(0.0, (now - start_dt).total_seconds() / 60.0), 1)
                remaining_mins = max(0, int(round(est_mins - elapsed_mins)))

            comp_dt = self._parse_dt(o.get("ready_at")) or (created_dt + datetime.timedelta(minutes=est_mins))
            pickup_dt = self._parse_dt(o.get("pickup_time")) or (comp_dt + datetime.timedelta(minutes=1))

            if o.get("order_status") == "READY":
                delay_status = "READY_FOR_PICKUP"
                delay_badge = "success"
                overrun = round(max(0.0, elapsed_mins - est_mins), 1)
            elif elapsed_mins > est_mins:
                delay_status = "DELAYED"
                delay_badge = "danger"
                overrun = round(elapsed_mins - est_mins, 1)
            elif elapsed_mins >= (est_mins * 0.85):
                delay_status = "AT_RISK"
                delay_badge = "warning"
                overrun = 0.0
            else:
                delay_status = "ON_TIME"
                delay_badge = "success"
                overrun = 0.0

            prio = str(o.get("order_priority") or "NORMAL").strip().upper()
            if prio not in self.PRIORITY_WEIGHT:
                prio = "NORMAL"

            # Advisory priority score for kitchen sequencing
            score = 0.0
            if int(o.get("is_rescue_order") or 0) == 1 or o.get("order_status") == "READY":
                score += 120.0
            if delay_status == "DELAYED":
                score += 90.0 + min(40.0, overrun * 2.0)
            elif delay_status == "AT_RISK":
                score += 65.0
            if prio == "EXPRESS":
                score += 55.0
            elif prio == "HIGH":
                score += 40.0
            if o.get("order_status") == "PREPARING":
                score += 20.0
            elif o.get("order_status") == "ACCEPTED":
                score += 10.0
            # Slight quick-clear bonus for fast single-item beverages/snacks during load
            if portions <= 2 and max_p <= 5:
                score += 8.0
            score += min(25.0, elapsed_mins * 0.5)

            complexity = "HIGH" if (portions >= 4 or len(stations) >= 2 or max_p >= 10) else ("MEDIUM" if portions >= 2 or max_p >= 6 else "LOW")

            o["station_names"] = sorted(stations)
            o["portions_count"] = max(1, portions)
            o["complexity_level"] = complexity
            o["predicted_prep_mins"] = est_mins
            o["actual_elapsed_mins"] = elapsed_mins
            o["actual_recorded_prep_mins"] = round(float(actual_recorded), 1) if actual_recorded is not None else None
            o["remaining_mins"] = remaining_mins
            o["expected_completion_str"] = comp_dt.strftime("%I:%M %p")
            o["estimated_pickup_str"] = pickup_dt.strftime("%I:%M %p")
            o["delay_status"] = delay_status
            o["delay_badge"] = delay_badge
            o["delay_overrun_mins"] = overrun
            o["order_priority"] = prio
            o["priority_score"] = round(score, 1)
            enriched.append(o)

        # Rank non-ready cooking queue orders cleanly for advisory prioritization
        ranked = sorted(enriched, key=lambda x: (-x["priority_score"], str(x.get("created_at"))))
        for idx, item in enumerate(ranked, start=1):
            item["recommended_rank"] = idx
            if item["delay_status"] == "DELAYED":
                item["recommended_reason"] = f"Delayed by {item['delay_overrun_mins']}m — fire immediately"
            elif item["order_priority"] in ("EXPRESS", "HIGH"):
                item["recommended_reason"] = f"{item['order_priority']} priority ticket"
            elif item["delay_status"] == "AT_RISK":
                item["recommended_reason"] = "Approaching ETA deadline"
            elif item["order_status"] == "READY":
                item["recommended_reason"] = "Ready at pickup counter"
            else:
                item["recommended_reason"] = "Standard FIFO sequence"
        return enriched

    def get_at_risk_orders(self) -> List[Dict[str, Any]]:
        """Identifies active FIFO kitchen orders exceeding 85% of their estimated preparation budget."""
        active_orders = query_db("""
            SELECT o.id, o.order_number, o.order_status, o.estimated_prep_time, o.created_at, o.preparing_at
            FROM orders o
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
            ORDER BY o.created_at ASC
        """) or []
        now = datetime.datetime.now()
        at_risk = []
        for o in active_orders:
            try:
                start_dt = self._parse_dt(o.get("preparing_at") or o["created_at"]) or now
                elapsed = max(0.0, (now - start_dt).total_seconds() / 60.0)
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
            SELECT o.id, o.order_number, o.order_status, o.estimated_prep_time, o.actual_prep_minutes,
                   o.order_priority, o.is_rescue_order, o.created_at, o.preparing_at, o.ready_at, o.pickup_time,
                   COALESCE(SUM(oi.quantity), 1) as portions
            FROM orders o
            LEFT JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'READY')
            GROUP BY o.id, o.order_number, o.order_status, o.estimated_prep_time, o.actual_prep_minutes,
                     o.order_priority, o.is_rescue_order, o.created_at, o.preparing_at, o.ready_at, o.pickup_time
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

        station_summary = self.get_station_workload()
        in_prep = [o for o in active_orders if o["order_status"] in ("PLACED", "ACCEPTED", "PREPARING")]
        total_portions = sum(int(o["portions"] or 1) for o in in_prep)
        stations_cnt = max(1, getattr(Config, "KITCHEN_STATIONS", 3))
        est_clear_mins = int(round((len(in_prep) * 2.5 + total_portions * 0.7) / stations_cnt))
        at_risk = self.get_at_risk_orders()
        delayed_only = [a for a in at_risk if a.get("overrun_risk") == "DELAYED"]

        # Priority queue preview
        enriched_prep = self.enrich_kds_orders(in_prep)
        priority_queue = sorted(enriched_prep, key=lambda x: (-x["priority_score"], str(x.get("created_at"))))[:6]

        # Integrate crowd & demand intelligence for kitchen visibility
        demand_crowd_sync: Dict[str, Any] = {"crowd_level": None, "crowd_wait_mins": None, "top_predicted_dishes": []}
        try:
            from ai.crowd_prediction import crowd_predictor
            cs = crowd_predictor.get_current_crowd_status() or {}
            demand_crowd_sync["crowd_level"] = cs.get("crowd_level")
            demand_crowd_sync["crowd_wait_mins"] = cs.get("expected_wait_mins")
        except Exception:
            pass
        try:
            from ai.demand_prediction import demand_predictor
            today_preds = demand_predictor.predict_daily_demand(datetime.date.today()) or []
            top_dishes = sorted(today_preds, key=lambda p: float(p.get("predicted_demand", 0)), reverse=True)[:3]
            demand_crowd_sync["top_predicted_dishes"] = [
                {"food_name": p["food_name"], "predicted_demand": round(float(p["predicted_demand"]), 1)}
                for p in top_dishes
            ]
        except Exception:
            pass

        is_overloaded = bool(
            len(in_prep) >= 8
            or est_clear_mins >= 12
            or len(at_risk) >= 2
            or len(station_summary["overloaded_stations"]) >= 1
        )

        if len(in_prep) >= 10 or len(station_summary["overloaded_stations"]) >= 2:
            congestion = "HIGH"
            badge = "danger"
            advice = (
                "Queue congestion detected: prioritize overdue tickets & quick-clear items, "
                "assign extra helper to Assembly counter, and batch-prep top bottleneck dishes."
            )
        elif len(in_prep) >= 5 or len(station_summary["overloaded_stations"]) == 1:
            congestion = "MODERATE"
            badge = "warning"
            advice = "Moderate kitchen queue: balance multi-item orders across grill, hot mains, and beverage stations."
        else:
            congestion = "NORMAL"
            badge = "success"
            advice = "Smooth counter throughput with < 5 min queue wait."

        if delayed_only:
            advice += f" Delayed Orders Alert: {len(delayed_only)} order(s) exceeded predicted prep time."
        elif at_risk:
            advice += f" Early Delay Warning: {len(at_risk)} order(s) approaching ETA limit."
        if station_summary["overloaded_stations"]:
            advice += f" Overloaded station(s): {', '.join(station_summary['overloaded_stations'])}."
        elif cat_load:
            top_cat = cat_load[0]
            advice += f" Busiest category: {top_cat['category']} ({top_cat['qty']} portions queued)."

        return {
            "active_orders_count": len(in_prep),
            "ready_pickup_count": sum(1 for o in active_orders if o["order_status"] == "READY"),
            "active_portions": total_portions,
            "est_queue_wait_mins": est_clear_mins,
            "congestion_level": congestion,
            "is_overloaded": is_overloaded,
            "badge_class": badge,
            "workload_by_category": cat_load,
            "station_workloads": station_summary["stations"],
            "overloaded_stations": station_summary["overloaded_stations"],
            "bottlenecks": station_summary["bottlenecks"],
            "at_risk_orders": at_risk,
            "delayed_orders_count": len(delayed_only),
            "priority_queue": [
                {
                    "order_id": p["id"],
                    "order_number": p["order_number"],
                    "recommended_rank": p["recommended_rank"],
                    "delay_status": p["delay_status"],
                    "order_priority": p["order_priority"],
                    "predicted_prep_mins": p["predicted_prep_mins"],
                    "actual_elapsed_mins": p["actual_elapsed_mins"],
                    "estimated_pickup_str": p["estimated_pickup_str"],
                    "recommended_reason": p["recommended_reason"],
                }
                for p in priority_queue
            ],
            "demand_crowd_sync": demand_crowd_sync,
            "recommendation": advice,
            "actual_vs_predicted_mae": avg_abs_err,
            "actual_vs_predicted_rmse": rmse_err,
            "calibrated_samples": len(calib_rows),
            "wait_comparison_rows": wait_comparison_rows,
            "model_metadata": self.get_model_info(),
        }

    def get_model_info(self) -> Dict[str, Any]:
        self._ensure_loaded()
        if not self.metadata:
            reg = model_registry.get_model_metadata("prep_time_prediction")
            if reg:
                return reg
        return self.metadata


prep_time_predictor = PrepTimePredictionEngine()

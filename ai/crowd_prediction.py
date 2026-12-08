import os
import time
import math
import datetime
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from config import Config
from database.db import query_db, execute_db
from ai.model_registry import model_registry
from ai.mlops_monitor import inference_cache, mlops_monitor


class CrowdPredictionEngine:
    """
    MealPe 2.0 Calibrated Crowd & Congestion Prediction Engine:
    - Computes strictly causal prior-day slot averages (zero future/fold leakage)
    - Distinguishes independent physical crowd_observations from transactional proxy footfall
    - Validates on chronological day-grouped holdouts (never splitting same-day slots across train/test)
    - Calibrates class probabilities (CalibratedClassifierCV) & evaluates Brier score + Confusion Matrix
    - Detects Z-score crowd surges and emits proactive operational staffing recommendations
    """

    MODEL_VERSION = "3.0.0"
    ARTIFACT_NAME = "crowd_model.pkl"
    CLASSES = ["LOW", "MEDIUM", "HIGH", "VERY HIGH"]

    TIME_SLOTS = [
        "08:00 - 08:30", "08:30 - 09:00", "09:00 - 09:30", "09:30 - 10:00",
        "10:00 - 10:30", "10:30 - 11:00", "11:00 - 11:30", "11:30 - 12:00",
        "12:00 - 12:30", "12:30 - 01:00", "01:00 - 01:30", "01:30 - 02:00",
        "02:00 - 02:30", "02:30 - 03:00", "03:00 - 03:30", "03:30 - 04:00",
        "04:00 - 04:30", "04:30 - 05:00", "05:00 - 05:30", "05:30 - 06:00",
        "06:00 - 06:30", "06:30 - 07:00",
    ]

    FEATURE_COLS = [
        "hour_float",
        "slot_sin",
        "slot_cos",
        "day_of_week",
        "is_lunch",
        "is_tea",
        "is_weekend",
        "active_bookings",
        "table_occupancy_pct",
        "causal_slot_avg_orders",
        "kitchen_workload",
    ]

    def __init__(self):
        self.model = None
        self.metadata: Dict[str, Any] = {}
        self.slot_baseline_stats: Dict[int, Dict[str, float]] = {}
        self.model_path = os.path.join(Config.AI_MODELS_DIR, self.ARTIFACT_NAME)
        self._load_or_train_model()

    def _load_or_train_model(self):
        bundle = model_registry.load_artifact(self.ARTIFACT_NAME)
        if isinstance(bundle, dict) and bundle.get("version") == self.MODEL_VERSION and bundle.get("model") is not None:
            self.model = bundle["model"]
            self.metadata = bundle.get("metadata", {})
            self.slot_baseline_stats = bundle.get("slot_baseline_stats", {})
            return
        try:
            from flask import has_app_context
            if has_app_context():
                self.train_model()
        except Exception:
            pass

    @staticmethod
    def _hour_to_slot_index(dt_val: Any) -> int:
        if isinstance(dt_val, str):
            try:
                dt_obj = datetime.datetime.strptime(dt_val.split(".")[0], "%Y-%m-%d %H:%M:%S")
            except Exception:
                return 8
        elif hasattr(dt_val, "hour"):
            dt_obj = dt_val
        else:
            return 8
        hour_f = dt_obj.hour + (0.5 if dt_obj.minute >= 30 else 0.0)
        idx = int(round((hour_f - 8.0) / 0.5))
        return max(0, min(idx, len(CrowdPredictionEngine.TIME_SLOTS) - 1))

    @staticmethod
    def _density_score_to_label(score: float) -> str:
        if score >= 14.0:
            return "VERY HIGH"
        if score >= 8.0:
            return "HIGH"
        if score >= 3.5:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _multiclass_brier(y_true_int: np.ndarray, probs: np.ndarray, n_classes: int = 4) -> float:
        one_hot = np.eye(n_classes)[y_true_int]
        return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    def record_crowd_observation(
        self,
        time_slot: str,
        observed_headcount: int,
        observed_queue_length: int,
        observer_id: Optional[int] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Records an independent human/sensor headcount + queue length observation."""
        tables_res = query_db("SELECT COALESCE(SUM(capacity), 60) as cap FROM seat_tables WHERE is_active = 1", one=True)
        total_seats = float(tables_res["cap"] or 60) if tables_res else 60.0
        occ_ratio = (observed_headcount / total_seats) if total_seats > 0 else 0.0
        if occ_ratio >= 0.80 or observed_queue_length >= 12:
            level = "VERY HIGH"
        elif occ_ratio >= 0.55 or observed_queue_length >= 6:
            level = "HIGH"
        elif occ_ratio >= 0.30 or observed_queue_length >= 3:
            level = "MEDIUM"
        else:
            level = "LOW"

        obs_id = execute_db("""
            INSERT INTO crowd_observations
            (observed_at, time_slot, observed_headcount, observed_queue_length, observed_level, observer_id, notes, created_at)
            VALUES (NOW(), %s, %s, %s, %s, %s, %s, NOW())
        """, (time_slot, int(observed_headcount), int(observed_queue_length), level, observer_id, notes))
        inference_cache.invalidate("crowd:")
        return {"id": obs_id, "time_slot": time_slot, "observed_level": level}

    def get_recent_crowd_observations(self, limit: int = 10) -> List[Dict[str, Any]]:
        try:
            return query_db("SELECT * FROM crowd_observations ORDER BY observed_at DESC LIMIT %s", (limit,)) or []
        except Exception:
            return []

    def _extract_observed_dataset(self) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[int, Dict[str, float]]]:
        """
        Extracts chronological slot rows with strictly causal prior-day averages (no cross-day leak).
        Prefers independent `crowd_observations` labels whenever recorded for a date+slot.
        """
        tables_res = query_db("SELECT COALESCE(SUM(capacity), 60) as cap FROM seat_tables WHERE is_active = 1", one=True)
        total_seats = float(tables_res["cap"] or 60) if tables_res else 60.0

        orders = query_db("""
            SELECT o.id, o.created_at, COALESCE(SUM(oi.quantity), 1) as total_portions
            FROM orders o
            LEFT JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY o.id, o.created_at
            ORDER BY o.created_at ASC
        """) or []

        bookings = query_db("""
            SELECT booking_date, time_slot, COALESCE(SUM(guests_count), 0) as guests
            FROM seat_bookings
            WHERE status = 'CONFIRMED'
            GROUP BY booking_date, time_slot
        """) or []
        booking_lookup = {(str(b["booking_date"])[:10], b["time_slot"]): float(b["guests"] or 0) for b in bookings}

        obs_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        try:
            obs_rows = query_db("SELECT * FROM crowd_observations ORDER BY observed_at ASC") or []
            for ob in obs_rows:
                dt_s = ob["observed_at"].strftime("%Y-%m-%d") if hasattr(ob["observed_at"], "strftime") else str(ob["observed_at"])[:10]
                if ob.get("observed_level") in self.CLASSES:
                    obs_map[(dt_s, ob["time_slot"])] = ob
        except Exception:
            obs_rows = []

        bucket_orders: Dict[Tuple[str, int], float] = {}
        bucket_portions: Dict[Tuple[str, int], float] = {}
        observed_dates = set()

        for o in orders:
            dt_raw = o["created_at"]
            dt_str = dt_raw.strftime("%Y-%m-%d") if hasattr(dt_raw, "strftime") else str(dt_raw)[:10]
            observed_dates.add(dt_str)
            slot_idx = self._hour_to_slot_index(dt_raw)
            key = (dt_str, slot_idx)
            bucket_orders[key] = bucket_orders.get(key, 0.0) + 1.0
            bucket_portions[key] = bucket_portions.get(key, 0.0) + float(o["total_portions"] or 1)

        # Build chronological rows updating slot history strictly AFTER each date
        prior_slot_history: Dict[int, List[float]] = {i: [] for i in range(len(self.TIME_SLOTS))}
        rows: List[Dict[str, Any]] = []
        independent_count = 0

        for dt_str in sorted(observed_dates):
            try:
                dt_obj = datetime.datetime.strptime(dt_str, "%Y-%m-%d").date()
            except Exception:
                continue
            dow = dt_obj.weekday()
            is_weekend = 1 if dow >= 5 else 0

            day_slot_orders: Dict[int, float] = {}
            for slot_idx, slot_name in enumerate(self.TIME_SLOTS):
                hour_float = 8.0 + slot_idx * 0.5
                is_lunch = 1 if 12.0 <= hour_float < 14.0 else 0
                is_tea = 1 if (9.5 <= hour_float <= 10.5 or 16.5 <= hour_float <= 17.5) else 0
                active_bk = booking_lookup.get((dt_str, slot_name), 0.0)
                occ_pct = min(100.0, round((active_bk / total_seats) * 100.0, 2))
                ord_cnt = bucket_orders.get((dt_str, slot_idx), 0.0)
                portions = bucket_portions.get((dt_str, slot_idx), 0.0)
                day_slot_orders[slot_idx] = ord_cnt

                hist_vals = prior_slot_history[slot_idx]
                causal_avg = float(np.mean(hist_vals)) if hist_vals else (4.5 if is_lunch else 1.5)

                ind_obs = obs_map.get((dt_str, slot_name))
                if ind_obs:
                    label = ind_obs["observed_level"]
                    label_src = "independent_observation"
                    independent_count += 1
                else:
                    footfall_score = ord_cnt * 1.4 + portions * 0.5 + active_bk * 0.35
                    label = self._density_score_to_label(footfall_score)
                    label_src = "proxy_order_density"

                rows.append({
                    "date_str": dt_str,
                    "hour_float": hour_float,
                    "slot_sin": math.sin(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                    "slot_cos": math.cos(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                    "day_of_week": dow,
                    "is_lunch": is_lunch,
                    "is_tea": is_tea,
                    "is_weekend": is_weekend,
                    "active_bookings": active_bk,
                    "table_occupancy_pct": occ_pct,
                    "causal_slot_avg_orders": round(causal_avg, 3),
                    "kitchen_workload": portions,
                    "crowd_level": label,
                    "label_source": label_src,
                    "is_observed": 1,
                })

            for slot_idx, ord_val in day_slot_orders.items():
                prior_slot_history[slot_idx].append(ord_val)

        # Final slot baseline summary stored only for production inference & surge detection
        slot_stats: Dict[int, Dict[str, float]] = {}
        for slot_idx in range(len(self.TIME_SLOTS)):
            vals = prior_slot_history[slot_idx]
            mean_v = float(np.mean(vals)) if vals else (6.0 if 8 <= slot_idx <= 11 else 2.0)
            std_v = float(np.std(vals)) if len(vals) > 1 else max(1.0, mean_v * 0.35)
            slot_stats[slot_idx] = {"mean_orders": round(mean_v, 3), "std_orders": round(std_v, 3)}

        observed_count = len(rows)
        distinct_days = len(observed_dates)
        observed_classes = {r["crowd_level"] for r in rows}
        needs_prior = observed_count < 120 or len(observed_classes) < 4
        prior_count = 0

        if needs_prior:
            for dow in range(7):
                is_weekend = 1 if dow >= 5 else 0
                for slot_idx in range(len(self.TIME_SLOTS)):
                    hour_float = 8.0 + slot_idx * 0.5
                    is_lunch = 1 if 12.0 <= hour_float < 14.0 else 0
                    is_tea = 1 if (9.5 <= hour_float <= 10.5 or 16.5 <= hour_float <= 17.5) else 0
                    base_ord = 1.5 if is_weekend else (9.0 if is_lunch else (5.5 if is_tea else 2.2))
                    for bk in [0.0, 8.0, 20.0, 38.0]:
                        wk = round(base_ord * 1.6 + bk * 0.2, 1)
                        score = base_ord * 1.4 + wk * 0.5 + bk * 0.35
                        lbl = self._density_score_to_label(score)
                        rows.append({
                            "date_str": f"prior_dow_{dow}",
                            "hour_float": hour_float,
                            "slot_sin": math.sin(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                            "slot_cos": math.cos(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                            "day_of_week": dow,
                            "is_lunch": is_lunch,
                            "is_tea": is_tea,
                            "is_weekend": is_weekend,
                            "active_bookings": bk,
                            "table_occupancy_pct": min(100.0, round((bk / total_seats) * 100.0, 2)),
                            "causal_slot_avg_orders": slot_stats[slot_idx]["mean_orders"],
                            "kitchen_workload": wk,
                            "crowd_level": lbl,
                            "label_source": "synthetic_prior",
                            "is_observed": 0,
                        })
                        prior_count += 1

        df = pd.DataFrame(rows)
        info = {
            "source": "real_db_proxy_plus_observations" if not needs_prior else "hybrid_proxy_plus_prior",
            "observed_orders_used": len(orders),
            "observed_days": distinct_days,
            "independent_observations_count": independent_count,
            "observed_slot_rows": observed_count,
            "prior_rows_added": prior_count,
            "total_rows": int(len(df)),
            "note": (
                f"Chronological day-grouped validation; {independent_count} independent headcount observations + transactional timestamps"
            ),
        }
        return df, info, slot_stats

    def train_model(self) -> Dict[str, Any]:
        df, dataset_info, slot_stats = self._extract_observed_dataset()
        self.slot_baseline_stats = slot_stats
        if df.empty:
            return {"status": "skipped", "reason": "No data"}

        class_to_idx = {c: i for i, c in enumerate(self.CLASSES)}
        y_all = np.array([class_to_idx[c] for c in df["crowd_level"].values])
        X_all = df[self.FEATURE_COLS].values
        legacy_cols = ["hour_float", "day_of_week", "is_lunch", "is_tea", "is_weekend", "active_bookings"]
        X_legacy_all = df[legacy_cols].values

        # Chronological day split on observed rows (prevents same-day slot leakage!)
        obs_df = df[df["is_observed"] == 1].copy()
        obs_dates = sorted(obs_df["date_str"].unique())
        if len(obs_dates) >= 5:
            cut = max(3, int(len(obs_dates) * 0.75))
            train_obs_dates = set(obs_dates[:cut])
            test_obs_dates = set(obs_dates[cut:])
            is_test = df["date_str"].isin(test_obs_dates).values
            is_train = ~is_test
        else:
            split = int(len(df) * 0.80)
            is_train = np.arange(len(df)) < split
            is_test = ~is_train

        X_tr, y_tr = X_all[is_train], y_all[is_train]
        X_te, y_te = X_all[is_test], y_all[is_test]
        X_leg_tr, X_leg_te = X_legacy_all[is_train], X_legacy_all[is_test]

        def _eval_holdout(clf, tr_x, tr_y, te_x, te_y, calibrate: bool = False):
            clf.fit(tr_x, tr_y)
            fitted = clf
            if calibrate:
                _, counts = np.unique(tr_y, return_counts=True)
                if len(counts) == len(self.CLASSES) and int(np.min(counts)) >= 3:
                    cal = CalibratedClassifierCV(clf, method="sigmoid", cv=min(3, int(np.min(counts))))
                    cal.fit(tr_x, tr_y)
                    fitted = cal
            preds = fitted.predict(te_x)
            if hasattr(fitted, "predict_proba"):
                raw_p = fitted.predict_proba(te_x)
                # Align probability columns if test/train lacked rare classes
                probs = np.zeros((len(te_x), len(self.CLASSES)), dtype=float)
                for col_i, cls_id in enumerate(fitted.classes_):
                    probs[:, int(cls_id)] = raw_p[:, col_i]
                brier = round(self._multiclass_brier(te_y, probs, len(self.CLASSES)), 4)
            else:
                brier = None
            acc = accuracy_score(te_y, preds)
            prec, rec, f1, _ = precision_recall_fscore_support(te_y, preds, average="weighted", zero_division=0)
            cm = confusion_matrix(te_y, preds, labels=list(range(len(self.CLASSES)))).tolist()
            return fitted, {
                "accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "brier_score": brier,
                "confusion_matrix": cm,
                "labels": self.CLASSES,
            }

        _, base_m = _eval_holdout(
            RandomForestClassifier(n_estimators=50, random_state=42),
            X_leg_tr, y_tr, X_leg_te, y_te, calibrate=False,
        )
        baseline_metrics = {"algorithm": "Baseline RandomForestClassifier (6 features)", **base_m}

        candidates = [
            ("RandomForestClassifier", lambda: RandomForestClassifier(n_estimators=140, max_depth=10, min_samples_leaf=2, random_state=42)),
            ("GradientBoostingClassifier", lambda: GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42)),
            ("LogisticRegression", lambda: Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, random_state=42))])),
        ]
        if HAS_XGB:
            candidates.append((
                "XGBClassifier",
                lambda: XGBClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, eval_metric="mlogloss", random_state=42),
            ))

        comparison = []
        best_algo, best_builder, best_metrics = None, None, None
        best_score = -1.0
        for name, bld in candidates:
            _, m_res = _eval_holdout(bld(), X_tr, y_tr, X_te, y_te, calibrate=True)
            entry = {"algorithm": name, "validation_protocol": "Chronological Day-Grouped Holdout", **m_res}
            comparison.append(entry)
            if m_res["f1_score"] > best_score:
                best_score = m_res["f1_score"]
                best_algo, best_builder, best_metrics = name, bld, entry

        # Fit calibrated final production model on full dataset
        raw_final = best_builder()
        _, full_counts = np.unique(y_all, return_counts=True)
        if len(full_counts) == len(self.CLASSES) and int(np.min(full_counts)) >= 3:
            final_model = CalibratedClassifierCV(raw_final, method="sigmoid", cv=min(3, int(np.min(full_counts))))
            final_model.fit(X_all, y_all)
        else:
            raw_final.fit(X_all, y_all)
            final_model = raw_final
        self.model = final_model

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": f"Calibrated {best_algo}",
            "dataset_info": {
                **dataset_info,
                "train_rows": int(np.sum(is_train)),
                "test_rows": int(np.sum(is_test)),
            },
            "metrics": best_metrics,
            "baseline_metrics": baseline_metrics,
            "model_comparison": comparison,
        }

        bundle = {
            "version": self.MODEL_VERSION,
            "model": final_model,
            "metadata": self.metadata,
            "slot_baseline_stats": slot_stats,
        }
        model_registry.register_model(
            model_key="crowd_prediction",
            artifact_filename=self.ARTIFACT_NAME,
            model_obj=bundle,
            version=self.MODEL_VERSION,
            algorithm=f"Calibrated {best_algo}",
            hyperparameters={"calibration": "sigmoid"},
            feature_names=self.FEATURE_COLS,
            dataset_info=self.metadata["dataset_info"],
            metrics=best_metrics,
            baseline_metrics=baseline_metrics,
            extra_metadata={"model_comparison": comparison},
        )
        inference_cache.invalidate("crowd:")
        return self.metadata

    def _operational_recommendation(self, crowd: str, is_surge: bool, slot: str) -> str:
        if is_surge:
            return f"SURGE ALERT ({slot}): Open express pickup lane & pre-batch high-velocity snacks immediately."
        if crowd == "VERY HIGH":
            return "Deploy all 3 kitchen counters, prioritize batch prep & encourage table sharing."
        if crowd == "HIGH":
            return "Pre-heat griddles/fryers 15 mins prior and assign dedicated counter staff for PIN handovers."
        if crowd == "MEDIUM":
            return "Standard 2-station kitchen pacing; verify Food Rescue freshness queue."
        return "Off-peak window: perform prep mise-en-place & restock chillers."

    def predict_hourly_crowd(self, target_date: datetime.date = None) -> List[Dict[str, Any]]:
        if self.model is None:
            self.train_model()

        if target_date is None:
            target_date = datetime.date.today()

        dt_str = target_date.strftime("%Y-%m-%d")
        is_today = (target_date == datetime.date.today())
        cache_key = f"crowd:{dt_str}" if not is_today else f"crowd:today:{datetime.datetime.now().strftime('%H%M')[:3]}"
        cached = inference_cache.get(cache_key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        dow = target_date.weekday()
        is_weekend = 1 if dow >= 5 else 0

        tables_res = query_db("SELECT COALESCE(SUM(capacity), 60) as cap FROM seat_tables WHERE is_active = 1", one=True)
        total_seats = float(tables_res["cap"] or 60) if tables_res else 60.0

        bookings = query_db("""
            SELECT time_slot, COUNT(id) as cnt, COALESCE(SUM(guests_count), 0) as guests
            FROM seat_bookings
            WHERE booking_date = %s AND status = 'CONFIRMED'
            GROUP BY time_slot
        """, (dt_str,)) or []
        booking_map = {b["time_slot"]: float(b["guests"] or 0) for b in bookings}

        live_active = 0.0
        if is_today:
            act = query_db("""
                SELECT COUNT(id) as cnt FROM orders WHERE order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
            """, one=True)
            live_active = float(act["cnt"] or 0) if act else 0.0

        slot_live_orders: Dict[int, float] = {}
        day_orders = query_db("""
            SELECT created_at FROM orders WHERE DATE(created_at) = %s AND order_status != 'CANCELLED'
        """, (dt_str,)) or []
        for o in day_orders:
            s_idx = self._hour_to_slot_index(o["created_at"])
            slot_live_orders[s_idx] = slot_live_orders.get(s_idx, 0.0) + 1.0

        now = datetime.datetime.now()
        current_hour_float = now.hour + (0.5 if now.minute >= 30 else 0.0)
        results: List[Dict[str, Any]] = []

        for idx, slot in enumerate(self.TIME_SLOTS):
            hour_float = 8.0 + idx * 0.5
            is_lunch = 1 if 12.0 <= hour_float < 14.0 else 0
            is_tea = 1 if (9.5 <= hour_float <= 10.5 or 16.5 <= hour_float <= 17.5) else 0
            active_guests = booking_map.get(slot, 0.0)
            occ_pct_raw = min(100.0, (active_guests / total_seats) * 100.0)
            hist_stats = self.slot_baseline_stats.get(idx, {"mean_orders": 3.0, "std_orders": 1.5})
            hist_avg = hist_stats["mean_orders"]
            hist_std = max(1.0, hist_stats["std_orders"])

            is_near_now = (is_today and abs(hour_float - current_hour_float) <= 0.5)
            kitchen_wk = round(max(hist_avg * 1.5, live_active * 1.5 if is_near_now else hist_avg * 1.5), 1)

            vec = np.array([[
                hour_float,
                math.sin(2.0 * math.pi * idx / len(self.TIME_SLOTS)),
                math.cos(2.0 * math.pi * idx / len(self.TIME_SLOTS)),
                dow,
                is_lunch,
                is_tea,
                is_weekend,
                active_guests,
                occ_pct_raw,
                hist_avg,
                kitchen_wk,
            ]])

            if self.model is not None and hasattr(self.model, "predict_proba"):
                raw_p = self.model.predict_proba(vec)[0]
                probs = np.zeros(len(self.CLASSES), dtype=float)
                for col_i, cls_id in enumerate(self.model.classes_):
                    probs[int(cls_id)] = raw_p[col_i]
                pred_idx = int(np.argmax(probs))
                crowd = self.CLASSES[pred_idx]
                confidence = round(float(probs[pred_idx]), 3)
                prob_dict = {self.CLASSES[i]: round(float(probs[i]), 3) for i in range(len(self.CLASSES))}
            else:
                crowd = "HIGH" if is_lunch else "MEDIUM"
                confidence = 0.70
                prob_dict = {c: (0.70 if c == crowd else 0.10) for c in self.CLASSES}

            observed_slot_orders = slot_live_orders.get(idx, 0.0)
            z_score = (observed_slot_orders - hist_avg) / hist_std if observed_slot_orders > 0 else 0.0
            is_surge = bool(z_score >= 1.8 or (active_guests >= total_seats * 0.65 and crowd != "LOW"))

            if crowd == "VERY HIGH":
                occupancy_pct = min(98, int(82 + active_guests * 1.5 + live_active * 1.2))
                badge_class = "danger"
                waiting_time = "14 - 20 mins"
                reason = "Peak lunch/rush period with high probability of counter congestion"
            elif crowd == "HIGH":
                occupancy_pct = min(84, int(62 + active_guests * 1.4))
                badge_class = "warning"
                waiting_time = "8 - 14 mins"
                reason = "Lecture transition & group meal booking surge"
            elif crowd == "MEDIUM":
                occupancy_pct = min(60, int(38 + active_guests * 1.2))
                badge_class = "primary"
                waiting_time = "4 - 8 mins"
                reason = "Steady campus dining flow with manageable queue"
            else:
                occupancy_pct = min(35, int(15 + active_guests * 1.2))
                badge_class = "success"
                waiting_time = "2 - 5 mins"
                reason = "Off-peak dining window with instant seating"

            results.append({
                "time_slot": slot,
                "hour_float": hour_float,
                "crowd_level": crowd,
                "occupancy_pct": occupancy_pct,
                "badge_class": badge_class,
                "estimated_wait": waiting_time,
                "active_reservations": int(active_guests),
                "confidence": confidence,
                "class_probabilities": prob_dict,
                "is_surge": is_surge,
                "surge_z_score": round(float(z_score), 2),
                "operational_action": self._operational_recommendation(crowd, is_surge, slot),
                "reason": reason,
            })

        latency_ms = (time.perf_counter() - t0) * 1000.0
        avg_conf = float(np.mean([r["confidence"] for r in results])) if results else 0.8
        mlops_monitor.log_inference(
            prediction_type="crowd",
            target_date=dt_str,
            payload_summary={
                "high_slots": sum(1 for r in results if r["crowd_level"] in ("HIGH", "VERY HIGH")),
                "surges": sum(1 for r in results if r["is_surge"]),
            },
            explanation=f"Calibrated crowd prediction for {dt_str}",
            model_version=self.MODEL_VERSION,
            confidence=avg_conf,
            latency_ms=latency_ms,
        )
        return inference_cache.set(cache_key, results, ttl=60 if is_today else 120)

    def get_current_crowd_status(self) -> Dict[str, Any]:
        now = datetime.datetime.now()
        current_hour_float = now.hour + (0.5 if now.minute >= 30 else 0.0)
        slots = self.predict_hourly_crowd(datetime.date.today())
        return min(slots, key=lambda s: abs(s["hour_float"] - current_hour_float))

    def get_peak_warnings(self, target_date: datetime.date = None) -> Dict[str, Any]:
        slots = self.predict_hourly_crowd(target_date)
        peak_slots = [s for s in slots if s["crowd_level"] in ("HIGH", "VERY HIGH")]
        surge_slots = [s for s in slots if s["is_surge"]]
        warnings = []
        if surge_slots:
            warnings.append(f"Unusual demand surge detected at {', '.join(s['time_slot'] for s in surge_slots[:2])}.")
        if any(s["crowd_level"] == "VERY HIGH" for s in peak_slots):
            vh_names = [s["time_slot"] for s in peak_slots if s["crowd_level"] == "VERY HIGH"]
            warnings.append(f"Severe overcrowding risk during {', '.join(vh_names[:3])}; pre-batch bestsellers.")
        return {
            "peak_slots": peak_slots,
            "surge_slots": surge_slots,
            "warnings": warnings,
            "model_metadata": self.get_model_info(),
        }

    def get_model_info(self) -> Dict[str, Any]:
        if not self.metadata:
            reg = model_registry.get_model_metadata("crowd_prediction")
            if reg:
                return reg
        return self.metadata


crowd_predictor = CrowdPredictionEngine()

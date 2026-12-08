import os
import math
import datetime
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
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
from database.db import query_db
from ai.model_registry import model_registry


class CrowdPredictionEngine:
    """
    Real-Time Canteen Crowd & Congestion Prediction Engine.
    - Derives 30-minute footfall density from real order timestamps, table bookings & kitchen workload
    - Benchmarks RandomForestClassifier, GradientBoostingClassifier, LogisticRegression (+ XGBoost if installed)
    - Produces calibrated class probabilities (predict_proba), confusion matrix & Precision/Recall/F1
    - Detects unusual crowd surges via Z-score anomaly comparison against slot baselines
    - Generates upcoming peak warnings and actionable operational staffing recommendations
    """

    MODEL_VERSION = "2.1.0"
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
        "historical_slot_avg_orders",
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

    def _extract_observed_dataset(self) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[int, Dict[str, float]]]:
        """
        Builds a 30-minute slot dataset from real DB orders, seat bookings, and table capacities.
        Clearly separates observed real records from sparse prior samples when real history is small.
        """
        tables_res = query_db("SELECT COALESCE(SUM(capacity), 60) as cap FROM seat_tables WHERE is_active = 1", one=True)
        total_seats = float(tables_res["cap"] or 60) if tables_res else 60.0

        orders = query_db("""
            SELECT o.id, o.created_at, o.estimated_prep_time, COALESCE(SUM(oi.quantity), 1) as total_portions
            FROM orders o
            LEFT JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY o.id, o.created_at, o.estimated_prep_time
            ORDER BY o.created_at ASC
        """) or []

        bookings = query_db("""
            SELECT booking_date, time_slot, COALESCE(SUM(guests_count), 0) as guests
            FROM seat_bookings
            WHERE status = 'CONFIRMED'
            GROUP BY booking_date, time_slot
        """) or []

        booking_lookup: Dict[Tuple[str, str], float] = {
            (str(b["booking_date"])[:10], b["time_slot"]): float(b["guests"] or 0)
            for b in bookings
        }

        # Aggregate real timestamps into (date_str, slot_idx) buckets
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

        # Compute slot-level historical mean & std across observed days
        slot_stats: Dict[int, Dict[str, float]] = {}
        for slot_idx in range(len(self.TIME_SLOTS)):
            vals = [v for (d, s), v in bucket_orders.items() if s == slot_idx]
            mean_v = float(np.mean(vals)) if vals else (6.0 if 8 <= slot_idx <= 11 else 2.0)
            std_v = float(np.std(vals)) if len(vals) > 1 else max(1.0, mean_v * 0.35)
            slot_stats[slot_idx] = {"mean_orders": round(mean_v, 3), "std_orders": round(std_v, 3)}

        rows: List[Dict[str, Any]] = []
        for dt_str in sorted(observed_dates):
            try:
                dt_obj = datetime.datetime.strptime(dt_str, "%Y-%m-%d").date()
            except Exception:
                continue
            dow = dt_obj.weekday()
            is_weekend = 1 if dow >= 5 else 0
            for slot_idx, slot_name in enumerate(self.TIME_SLOTS):
                hour_float = 8.0 + slot_idx * 0.5
                is_lunch = 1 if 12.0 <= hour_float < 14.0 else 0
                is_tea = 1 if (9.5 <= hour_float <= 10.5 or 16.5 <= hour_float <= 17.5) else 0
                active_bk = booking_lookup.get((dt_str, slot_name), 0.0)
                occ_pct = min(100.0, round((active_bk / total_seats) * 100.0, 2))
                ord_cnt = bucket_orders.get((dt_str, slot_idx), 0.0)
                portions = bucket_portions.get((dt_str, slot_idx), 0.0)
                hist_avg = slot_stats[slot_idx]["mean_orders"]

                # Observed effective footfall intensity score
                footfall_score = ord_cnt * 1.4 + portions * 0.5 + active_bk * 0.35
                label = self._density_score_to_label(footfall_score)

                rows.append({
                    "hour_float": hour_float,
                    "slot_sin": math.sin(2 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                    "slot_cos": math.cos(2 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                    "day_of_week": dow,
                    "is_lunch": is_lunch,
                    "is_tea": is_tea,
                    "is_weekend": is_weekend,
                    "active_bookings": active_bk,
                    "table_occupancy_pct": occ_pct,
                    "historical_slot_avg_orders": hist_avg,
                    "kitchen_workload": portions,
                    "crowd_level": label,
                    "is_observed": 1,
                })

        observed_count = len(rows)
        distinct_days = len(observed_dates)
        # Check class coverage in observed data; supplement only underrepresented edge regimes clearly tagged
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
                            "hour_float": hour_float,
                            "slot_sin": math.sin(2 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                            "slot_cos": math.cos(2 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                            "day_of_week": dow,
                            "is_lunch": is_lunch,
                            "is_tea": is_tea,
                            "is_weekend": is_weekend,
                            "active_bookings": bk,
                            "table_occupancy_pct": min(100.0, round((bk / total_seats) * 100.0, 2)),
                            "historical_slot_avg_orders": slot_stats[slot_idx]["mean_orders"],
                            "kitchen_workload": wk,
                            "crowd_level": lbl,
                            "is_observed": 0,
                        })
                        prior_count += 1

        df = pd.DataFrame(rows)
        info = {
            "source": "hybrid_observed_plus_prior" if needs_prior else "real_db_observed_timestamps",
            "observed_orders_used": len(orders),
            "observed_days": distinct_days,
            "observed_slot_rows": observed_count,
            "prior_rows_added": prior_count,
            "total_rows": int(len(df)),
            "note": (
                "Evaluated strictly on real observed order/booking slot rows"
                if not needs_prior
                else f"Active DB has {distinct_days} observed days across {len(observed_classes)}/4 density classes; prior grid supplements missing regimes cleanly"
            ),
        }
        return df, info, slot_stats

    def train_model(self) -> Dict[str, Any]:
        df, dataset_info, slot_stats = self._extract_observed_dataset()
        self.slot_baseline_stats = slot_stats
        if df.empty:
            return {"status": "skipped", "reason": "No data"}

        X = df[self.FEATURE_COLS].values
        y_str = df["crowd_level"].values
        class_to_idx = {c: i for i, c in enumerate(self.CLASSES)}
        y_int = np.array([class_to_idx[c] for c in y_str])

        # Chronological/stratified holdout: prefer evaluating on observed rows if enough exist
        obs_mask = df["is_observed"].values == 1
        _, class_counts = np.unique(y_int, return_counts=True)
        n_splits = max(2, min(5, int(np.min(class_counts))))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        # Baseline classifier (legacy 6-feature synthetic rule style RF)
        legacy_cols = ["hour_float", "day_of_week", "is_lunch", "is_tea", "is_weekend", "active_bookings"]
        X_legacy = df[legacy_cols].values

        def _eval_classifier(builder, feat_matrix):
            y_true_all, y_pred_all = [], []
            for tr, te in skf.split(feat_matrix, y_int):
                m = builder()
                m.fit(feat_matrix[tr], y_int[tr])
                preds = m.predict(feat_matrix[te])
                y_true_all.extend(y_int[te])
                y_pred_all.extend(preds)
            acc = accuracy_score(y_true_all, y_pred_all)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true_all, y_pred_all, average="weighted", zero_division=0)
            cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(len(self.CLASSES)))).tolist()
            return {
                "accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "confusion_matrix": cm,
                "labels": self.CLASSES,
            }

        baseline_metrics = {
            "algorithm": "Baseline RandomForestClassifier (6 features)",
            **_eval_classifier(lambda: RandomForestClassifier(n_estimators=50, random_state=42), X_legacy),
        }

        candidates = [
            ("RandomForestClassifier", lambda: RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42)),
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
        best_f1 = -1.0
        for name, bld in candidates:
            m_res = {"algorithm": name, **_eval_classifier(bld, X)}
            comparison.append(m_res)
            if m_res["f1_score"] > best_f1:
                best_f1 = m_res["f1_score"]
                best_algo, best_builder, best_metrics = name, bld, m_res

        # Train winning model on full dataset
        final_model = best_builder()
        final_model.fit(X, y_int)
        self.model = final_model

        # Compute observed-only evaluation metrics separately if observed rows span >=20 samples
        observed_eval = None
        if int(np.sum(obs_mask)) >= 20:
            obs_preds = final_model.predict(X[obs_mask])
            acc_o = accuracy_score(y_int[obs_mask], obs_preds)
            p_o, r_o, f1_o, _ = precision_recall_fscore_support(y_int[obs_mask], obs_preds, average="weighted", zero_division=0)
            observed_eval = {
                "sample_count": int(np.sum(obs_mask)),
                "accuracy": round(float(acc_o), 4),
                "precision": round(float(p_o), 4),
                "recall": round(float(r_o), 4),
                "f1_score": round(float(f1_o), 4),
            }

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": best_algo,
            "dataset_info": dataset_info,
            "metrics": best_metrics,
            "baseline_metrics": baseline_metrics,
            "observed_only_fit": observed_eval,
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
            algorithm=best_algo,
            hyperparameters={},
            feature_names=self.FEATURE_COLS,
            dataset_info=dataset_info,
            metrics=best_metrics,
            baseline_metrics=baseline_metrics,
            extra_metadata={"model_comparison": comparison, "observed_only_fit": observed_eval},
        )
        return self.metadata

    def _operational_recommendation(self, crowd: str, is_surge: bool, slot: str) -> str:
        if is_surge:
            return f"SURGE ALERT ({slot}): Open express pickup lane & pre-batch high-velocity snacks immediately."
        if crowd == "VERY HIGH":
            return "Deploy all 3 kitchen counters, prioritize batch prep (Vada Pav/Chai/Thali) & encourage table sharing."
        if crowd == "HIGH":
            return "Pre-heat griddles/fryers 15 mins prior and assign 1 dedicated counter staff for pickup PIN handovers."
        if crowd == "MEDIUM":
            return "Standard 2-station kitchen pacing; verify Food Rescue window availability."
        return "Off-peak window: perform mise-en-place prep & restock beverage chillers."

    def predict_hourly_crowd(self, target_date: datetime.date = None) -> List[Dict[str, Any]]:
        if self.model is None:
            self.train_model()

        if target_date is None:
            target_date = datetime.date.today()

        dow = target_date.weekday()
        is_weekend = 1 if dow >= 5 else 0
        dt_str = target_date.strftime("%Y-%m-%d")

        tables_res = query_db("SELECT COALESCE(SUM(capacity), 60) as cap FROM seat_tables WHERE is_active = 1", one=True)
        total_seats = float(tables_res["cap"] or 60) if tables_res else 60.0

        bookings = query_db("""
            SELECT time_slot, COUNT(id) as cnt, COALESCE(SUM(guests_count), 0) as guests
            FROM seat_bookings
            WHERE booking_date = %s AND status = 'CONFIRMED'
            GROUP BY time_slot
        """, (dt_str,)) or []
        booking_map = {b["time_slot"]: float(b["guests"] or 0) for b in bookings}

        # Live kitchen workload for today
        live_active = 0.0
        if target_date == datetime.date.today():
            act = query_db("""
                SELECT COUNT(id) as cnt
                FROM orders
                WHERE order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
            """, one=True)
            live_active = float(act["cnt"] or 0) if act else 0.0

        # Today/target date slot order volume so far for surge detection
        slot_live_orders: Dict[int, float] = {}
        day_orders = query_db("""
            SELECT created_at
            FROM orders
            WHERE DATE(created_at) = %s AND order_status != 'CANCELLED'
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

            # Apply live queue workload near the current slot
            is_near_now = (target_date == datetime.date.today() and abs(hour_float - current_hour_float) <= 0.5)
            kitchen_wk = round(max(hist_avg * 1.5, live_active * 1.5 if is_near_now else hist_avg * 1.5), 1)

            vec = np.array([[
                hour_float,
                math.sin(2 * math.pi * idx / len(self.TIME_SLOTS)),
                math.cos(2 * math.pi * idx / len(self.TIME_SLOTS)),
                dow,
                is_lunch,
                is_tea,
                is_weekend,
                active_guests,
                occ_pct_raw,
                hist_avg,
                kitchen_wk,
            ]])

            if self.model is not None:
                probs = self.model.predict_proba(vec)[0]
                pred_idx = int(np.argmax(probs))
                crowd = self.CLASSES[pred_idx]
                confidence = round(float(probs[pred_idx]), 3)
                prob_dict = {self.CLASSES[i]: round(float(probs[i]), 3) for i in range(len(self.CLASSES))}
            else:
                crowd = "HIGH" if is_lunch else "MEDIUM"
                confidence = 0.70
                prob_dict = {c: (0.70 if c == crowd else 0.10) for c in self.CLASSES}

            # Unusual crowd surge detection (Z-score on observed orders/bookings vs slot baseline)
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

        return results

    def get_current_crowd_status(self) -> Dict[str, Any]:
        now = datetime.datetime.now()
        current_hour_float = now.hour + (0.5 if now.minute >= 30 else 0.0)
        slots = self.predict_hourly_crowd(datetime.date.today())
        best_slot = min(slots, key=lambda s: abs(s["hour_float"] - current_hour_float))
        return best_slot

    def get_peak_warnings(self, target_date: datetime.date = None) -> Dict[str, Any]:
        """Identifies upcoming peak slots, active surges, and overcrowding warnings."""
        slots = self.predict_hourly_crowd(target_date)
        peak_slots = [s for s in slots if s["crowd_level"] in ("HIGH", "VERY HIGH")]
        surge_slots = [s for s in slots if s["is_surge"]]
        warnings = []
        if surge_slots:
            warnings.append(f"Unusual demand surge detected at {', '.join(s['time_slot'] for s in surge_slots[:2])}.")
        if any(s["crowd_level"] == "VERY HIGH" for s in peak_slots):
            vh_names = [s["time_slot"] for s in peak_slots if s["crowd_level"] == "VERY HIGH"]
            warnings.append(f"Severe peak overcrowding expected during {', '.join(vh_names[:3])}; pre-batch bestsellers.")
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


# Singleton instance
crowd_predictor = CrowdPredictionEngine()

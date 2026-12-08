import os
import time
import math
import logging
import datetime
import threading
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_sample_weight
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

    MODEL_VERSION = "3.1.0"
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
        "is_college_event",
        "calendar_multiplier",
        "active_orders",
        "active_bookings",
        "table_occupancy_pct",
        "causal_slot_avg_orders",
        "historical_occupancy_pct",
        "kitchen_workload",
        "observed_queue_length",
    ]

    def __init__(self):
        self._model_lock = threading.RLock()
        self._loaded = False
        self.model = None
        self.metadata: Dict[str, Any] = {}
        self.slot_baseline_stats: Dict[int, Dict[str, float]] = {}
        self.model_path = os.path.join(Config.AI_MODELS_DIR, self.ARTIFACT_NAME)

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
                self.slot_baseline_stats = bundle.get("slot_baseline_stats", {})
                self._loaded = True
                return
            try:
                self.train_model()
                self._loaded = True
            except Exception as exc:
                logger.warning("Crowd model load/train fallback activated: %s", exc)
                self._loaded = True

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
        active_counters_open: int = 2,
        seating_occupied_count: Optional[int] = None,
        estimated_queue_wait_mins: Optional[float] = None,
        observation_source: str = "STAFF_MANUAL",
        data_origin: str = "PRODUCTION",
    ) -> Dict[str, Any]:
        """Records an independent human/sensor headcount + queue length observation."""
        from database.db import ensure_user_pseudo_id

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

        today_str = datetime.date.today().strftime("%Y-%m-%d")
        obs_pseudo = ensure_user_pseudo_id(int(observer_id)) if observer_id is not None else None
        counters = max(1, min(10, int(active_counters_open or 2)))
        est_wait = (
            round(float(estimated_queue_wait_mins), 2)
            if estimated_queue_wait_mins is not None
            else round(max(1.0, (int(observed_queue_length) * 1.4) / counters), 1)
        )
        src = str(observation_source or "STAFF_MANUAL").strip().upper()[:32]
        orig = str(data_origin or "PRODUCTION").strip().upper()[:32]

        obs_id = execute_db("""
            INSERT INTO crowd_observations
            (observed_at, observation_date, time_slot, observed_headcount, observed_queue_length,
             observed_level, active_counters_open, seating_occupied_count, estimated_queue_wait_mins,
             observation_source, observer_id, observer_pseudo_id, notes, data_origin, created_at)
            VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
        """, (
            today_str,
            time_slot,
            int(observed_headcount),
            int(observed_queue_length),
            level,
            counters,
            int(seating_occupied_count) if seating_occupied_count is not None else None,
            est_wait,
            src,
            observer_id,
            obs_pseudo,
            notes,
            orig,
        ))
        inference_cache.invalidate("crowd:")
        return {
            "id": obs_id,
            "time_slot": time_slot,
            "observed_level": level,
            "estimated_queue_wait_mins": est_wait,
        }

    def get_recent_crowd_observations(self, limit: int = 10) -> List[Dict[str, Any]]:
        try:
            return query_db("SELECT * FROM crowd_observations ORDER BY observed_at DESC LIMIT %s", (limit,)) or []
        except Exception:
            return []

    def _fetch_calendar_lookup(self) -> Dict[str, Tuple[int, float]]:
        try:
            events = query_db("SELECT event_date, event_type, impact_multiplier FROM calendar_events") or []
        except Exception:
            events = []
        cal_lookup: Dict[str, Tuple[int, float]] = {}
        for ev in events:
            dt_str = str(ev["event_date"])[:10]
            et = str(ev.get("event_type") or "").upper()
            is_evt = 1 if et in ("EXAM", "FEST", "EVENT", "WORKSHOP") else 0
            cal_lookup[dt_str] = (is_evt, float(ev.get("impact_multiplier") or 1.0))
        return cal_lookup

    def _extract_observed_dataset(self) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[int, Dict[str, float]]]:
        """
        Extracts chronological slot rows with strictly causal prior-day averages (no cross-day leak).
        Explicitly audits label provenance: distinguishes independent `crowd_observations`
        from rule-derived `proxy_order_density` and synthetic training-only balance priors.
        """
        tables_res = query_db("SELECT COALESCE(SUM(capacity), 60) as cap FROM seat_tables WHERE is_active = 1", one=True)
        total_seats = float(tables_res["cap"] or 60) if tables_res else 60.0
        cal_lookup = self._fetch_calendar_lookup()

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

        # Include dates that only have independent crowd_observations
        for dt_s, _ in obs_map.keys():
            observed_dates.add(dt_s)

        # Build chronological rows updating slot history strictly AFTER each date
        prior_slot_history: Dict[int, List[float]] = {i: [] for i in range(len(self.TIME_SLOTS))}
        prior_slot_occ: Dict[int, List[float]] = {i: [] for i in range(len(self.TIME_SLOTS))}
        rows: List[Dict[str, Any]] = []
        independent_count = 0
        proxy_rule_count = 0

        for dt_str in sorted(observed_dates):
            try:
                dt_obj = datetime.datetime.strptime(dt_str, "%Y-%m-%d").date()
            except Exception:
                continue
            dow = dt_obj.weekday()
            is_weekend = 1 if dow >= 5 else 0
            is_evt, cal_mult = cal_lookup.get(dt_str, (0, 1.0))

            day_slot_orders: Dict[int, float] = {}
            day_slot_occ: Dict[int, float] = {}
            for slot_idx, slot_name in enumerate(self.TIME_SLOTS):
                hour_float = 8.0 + slot_idx * 0.5
                is_lunch = 1 if 12.0 <= hour_float < 14.0 else 0
                is_tea = 1 if (9.5 <= hour_float <= 10.5 or 16.5 <= hour_float <= 17.5) else 0
                active_bk = booking_lookup.get((dt_str, slot_name), 0.0)
                ord_cnt = bucket_orders.get((dt_str, slot_idx), 0.0)
                portions = bucket_portions.get((dt_str, slot_idx), 0.0)
                occ_pct = min(100.0, round(((active_bk + ord_cnt * 1.5) / total_seats) * 100.0, 2))
                day_slot_orders[slot_idx] = ord_cnt
                day_slot_occ[slot_idx] = occ_pct

                hist_vals = prior_slot_history[slot_idx]
                causal_avg = float(np.mean(hist_vals)) if hist_vals else (4.5 if is_lunch else 1.5)
                hist_occ_vals = prior_slot_occ[slot_idx]
                hist_occ = float(np.mean(hist_occ_vals)) if hist_occ_vals else min(75.0, causal_avg * 6.0)

                ind_obs = obs_map.get((dt_str, slot_name))
                if ind_obs:
                    label = ind_obs["observed_level"]
                    label_src = "independent_observation"
                    obs_q_len = float(ind_obs.get("observed_queue_length") or 0)
                    independent_count += 1
                else:
                    footfall_score = ord_cnt * 1.4 + portions * 0.5 + active_bk * 0.35
                    label = self._density_score_to_label(footfall_score)
                    label_src = "proxy_order_density"
                    obs_q_len = round(causal_avg * 0.9, 2)
                    proxy_rule_count += 1

                rows.append({
                    "date_str": dt_str,
                    "hour_float": hour_float,
                    "slot_sin": math.sin(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                    "slot_cos": math.cos(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                    "day_of_week": dow,
                    "is_lunch": is_lunch,
                    "is_tea": is_tea,
                    "is_weekend": is_weekend,
                    "is_college_event": is_evt,
                    "calendar_multiplier": cal_mult,
                    "active_orders": ord_cnt,
                    "active_bookings": active_bk,
                    "table_occupancy_pct": occ_pct,
                    "causal_slot_avg_orders": round(causal_avg, 3),
                    "historical_occupancy_pct": round(hist_occ, 2),
                    "kitchen_workload": portions,
                    "observed_queue_length": obs_q_len,
                    "crowd_level": label,
                    "label_source": label_src,
                    "is_observed": 1,
                })

            for slot_idx, ord_val in day_slot_orders.items():
                prior_slot_history[slot_idx].append(ord_val)
            for slot_idx, occ_val in day_slot_occ.items():
                prior_slot_occ[slot_idx].append(occ_val)

        # Final slot baseline summary stored only for production inference & surge detection
        slot_stats: Dict[int, Dict[str, float]] = {}
        for slot_idx in range(len(self.TIME_SLOTS)):
            vals = prior_slot_history[slot_idx]
            occs = prior_slot_occ[slot_idx]
            mean_v = float(np.mean(vals)) if vals else (6.0 if 8 <= slot_idx <= 11 else 2.0)
            std_v = float(np.std(vals)) if len(vals) > 1 else max(1.0, mean_v * 0.35)
            mean_occ = float(np.mean(occs)) if occs else min(65.0, mean_v * 6.0)
            slot_stats[slot_idx] = {
                "mean_orders": round(mean_v, 3),
                "std_orders": round(std_v, 3),
                "mean_occupancy_pct": round(mean_occ, 2),
            }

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
                        occ_p = min(100.0, round(((bk + base_ord * 1.5) / total_seats) * 100.0, 2))
                        rows.append({
                            "date_str": f"prior_dow_{dow}",
                            "hour_float": hour_float,
                            "slot_sin": math.sin(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                            "slot_cos": math.cos(2.0 * math.pi * slot_idx / len(self.TIME_SLOTS)),
                            "day_of_week": dow,
                            "is_lunch": is_lunch,
                            "is_tea": is_tea,
                            "is_weekend": is_weekend,
                            "is_college_event": 0,
                            "calendar_multiplier": 1.0,
                            "active_orders": base_ord,
                            "active_bookings": bk,
                            "table_occupancy_pct": occ_p,
                            "causal_slot_avg_orders": slot_stats[slot_idx]["mean_orders"],
                            "historical_occupancy_pct": slot_stats[slot_idx]["mean_occupancy_pct"],
                            "kitchen_workload": wk,
                            "observed_queue_length": round(base_ord * 0.9, 1),
                            "crowd_level": lbl,
                            "label_source": "synthetic_prior",
                            "is_observed": 0,
                        })
                        prior_count += 1

        df = pd.DataFrame(rows)
        ind_pct = round((independent_count / max(1, observed_count)) * 100.0, 2)
        label_audit = {
            "independent_observations_count": independent_count,
            "proxy_rule_rows": proxy_rule_count,
            "synthetic_prior_rows": prior_count,
            "independent_coverage_pct": ind_pct,
            "are_labels_rule_generated": independent_count == 0,
            "proxy_rule_circularity_warning": (
                "Active DB has 0 independent crowd_observations; labels derive from _density_score_to_label over orders/portions/bookings, so held-out proxy accuracy approximates that rule rather than physical headcount."
                if independent_count == 0 else "Mixed independent observations + proxy labels."
            ),
            "audit_summary": (
                f"{independent_count} independent physical crowd observations ({ind_pct}% of observed slots); "
                f"{proxy_rule_count} slots labeled via deterministic transactional proxy rule (_density_score_to_label)"
                + (f"; {prior_count} synthetic priors isolated to training only." if prior_count else ".")
            ),
        }

        info = {
            "source": "independent_plus_proxy_db" if independent_count > 0 else ("real_db_proxy_only" if not needs_prior else "hybrid_proxy_plus_prior"),
            "observed_orders_used": len(orders),
            "observed_days": distinct_days,
            "independent_observations_count": independent_count,
            "proxy_rule_rows": proxy_rule_count,
            "observed_slot_rows": observed_count,
            "prior_rows_added": prior_count,
            "total_rows": int(len(df)),
            "label_audit": label_audit,
            "note": label_audit["audit_summary"],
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

        def _eval_holdout(clf, tr_x, tr_y, te_x, te_y, calibrate: bool = False, use_balanced_weights: bool = True):
            sw = np.sqrt(compute_sample_weight("balanced", tr_y)) if use_balanced_weights else None
            if sw is not None and isinstance(clf, Pipeline):
                step_name = clf.steps[-1][0]
                clf.fit(tr_x, tr_y, **{f"{step_name}__sample_weight": sw})
            elif sw is not None:
                clf.fit(tr_x, tr_y, sample_weight=sw)
            else:
                clf.fit(tr_x, tr_y)
            fitted = clf
            if calibrate:
                _, counts = np.unique(tr_y, return_counts=True)
                if len(counts) == len(self.CLASSES) and int(np.min(counts)) >= 3:
                    cal = CalibratedClassifierCV(clf, method="sigmoid", cv=min(3, int(np.min(counts))))
                    cal.fit(tr_x, tr_y, sample_weight=sw)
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
            _, _, macro_f1, _ = precision_recall_fscore_support(te_y, preds, average="macro", zero_division=0)
            _, per_cls_rec, _, per_cls_sup = precision_recall_fscore_support(
                te_y, preds, labels=list(range(len(self.CLASSES))), average=None, zero_division=0
            )
            cm = confusion_matrix(te_y, preds, labels=list(range(len(self.CLASSES)))).tolist()
            return fitted, {
                "accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "macro_f1": round(float(macro_f1), 4),
                "per_class_recall": {
                    self.CLASSES[i]: round(float(per_cls_rec[i]), 4)
                    for i in range(len(self.CLASSES)) if int(per_cls_sup[i]) > 0
                },
                "brier_score": brier,
                "confusion_matrix": cm,
                "labels": self.CLASSES,
            }

        _, base_m = _eval_holdout(
            RandomForestClassifier(n_estimators=50, random_state=42),
            X_leg_tr, y_tr, X_leg_te, y_te, calibrate=False, use_balanced_weights=False,
        )
        baseline_metrics = {"algorithm": "Baseline RandomForestClassifier (6 features)", **base_m}

        candidates = [
            ("RandomForestClassifier", lambda: RandomForestClassifier(n_estimators=160, max_depth=10, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42), False, False),
            ("GradientBoostingClassifier", lambda: GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42), True, False),
            ("HistGradientBoostingClassifier", lambda: HistGradientBoostingClassifier(max_iter=140, learning_rate=0.06, max_depth=4, l2_regularization=2.0, class_weight="balanced", random_state=42), False, False),
            ("LogisticRegression", lambda: Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))]), False, False),
        ]
        skipped_models = []
        if HAS_XGB:
            candidates.append((
                "XGBClassifier",
                lambda: XGBClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, eval_metric="mlogloss", random_state=42),
                True,
                False,
            ))
        else:
            skipped_models.append({"algorithm": "XGBClassifier", "reason": "xgboost package not installed"})

        comparison = []
        best_algo, best_builder, best_metrics, best_cal, best_bal = None, None, None, False, False
        best_score = -1.0
        for name, bld, use_cal, use_bal in candidates:
            fitted_m, m_res = _eval_holdout(bld(), X_tr, y_tr, X_te, y_te, calibrate=use_cal, use_balanced_weights=use_bal)
            entry = {"algorithm": name, "validation_protocol": "Chronological Day-Grouped Holdout", **m_res}
            comparison.append(entry)
            # Composite score balances minority-class macro_f1 and overall weighted f1_score
            composite = 0.45 * m_res["f1_score"] + 0.55 * m_res["macro_f1"]
            if composite > best_score:
                best_score = composite
                best_algo, best_builder, best_metrics, best_cal, best_bal = name, bld, entry, use_cal, use_bal

        # Advance forecast ablation check (excluding same-slot realized orders & kitchen_workload to reflect pre-service accuracy)
        advance_cols = [
            "hour_float", "slot_sin", "slot_cos", "day_of_week",
            "is_lunch", "is_tea", "is_weekend", "is_college_event", "calendar_multiplier",
            "active_bookings", "causal_slot_avg_orders", "historical_occupancy_pct",
        ]
        adv_idx = [self.FEATURE_COLS.index(c) for c in advance_cols]
        _, advance_forecast_metrics = _eval_holdout(
            GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42),
            X_tr[:, adv_idx], y_tr, X_te[:, adv_idx], y_te, calibrate=True, use_balanced_weights=False,
        )

        # Standalone check on independent physical observations inside test set (if any >= 3)
        te_sources = df["label_source"].values[is_test]
        ind_mask = te_sources == "independent_observation"
        independent_eval_metrics = None
        if int(np.sum(ind_mask)) >= 3 and best_builder is not None:
            _, ind_m = _eval_holdout(best_builder(), X_tr, y_tr, X_te[ind_mask], y_te[ind_mask], calibrate=best_cal, use_balanced_weights=best_bal)
            independent_eval_metrics = {"samples": int(np.sum(ind_mask)), **ind_m}

        # Fit final production model on full dataset matching winning calibration/weighting strategy
        raw_final = best_builder()
        sw_full = np.sqrt(compute_sample_weight("balanced", y_all)) if best_bal else None
        _, full_counts = np.unique(y_all, return_counts=True)
        if best_cal and len(full_counts) == len(self.CLASSES) and int(np.min(full_counts)) >= 3:
            final_model = CalibratedClassifierCV(raw_final, method="sigmoid", cv=min(3, int(np.min(full_counts))))
            final_model.fit(X_all, y_all, sample_weight=sw_full)
        else:
            if sw_full is not None and isinstance(raw_final, Pipeline):
                step_name = raw_final.steps[-1][0]
                raw_final.fit(X_all, y_all, **{f"{step_name}__sample_weight": sw_full})
            elif sw_full is not None:
                raw_final.fit(X_all, y_all, sample_weight=sw_full)
            else:
                raw_final.fit(X_all, y_all)
            final_model = raw_final
        self.model = final_model
        algo_label = f"Calibrated {best_algo}" if best_cal else best_algo

        self.metadata = {
            "version": self.MODEL_VERSION,
            "algorithm": algo_label,
            "dataset_info": {
                **dataset_info,
                "train_rows": int(np.sum(is_train)),
                "test_rows": int(np.sum(is_test)),
            },
            "metrics": best_metrics,
            "baseline_metrics": baseline_metrics,
            "advance_forecast_metrics": advance_forecast_metrics,
            "independent_eval_metrics": independent_eval_metrics,
            "model_comparison": comparison,
            "skipped_models": skipped_models,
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
            algorithm=algo_label,
            hyperparameters={"calibration": "sigmoid" if best_cal else "none"},
            feature_names=self.FEATURE_COLS,
            dataset_info=self.metadata["dataset_info"],
            metrics=best_metrics,
            baseline_metrics=baseline_metrics,
            extra_metadata={
                "model_comparison": comparison,
                "skipped_models": skipped_models,
                "advance_forecast_metrics": advance_forecast_metrics,
                "independent_eval_metrics": independent_eval_metrics,
            },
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
        self._ensure_loaded()

        if target_date is None:
            target_date = datetime.date.today()

        dt_str = target_date.strftime("%Y-%m-%d")
        is_today = (target_date == datetime.date.today())
        db_tag = Config.SQLITE_PATH if Config.DB_TYPE == "sqlite" else f"{Config.PG_HOST}:{Config.PG_DATABASE}"
        cache_key = f"crowd:{db_tag}:{dt_str}" if not is_today else f"crowd:{db_tag}:today:{datetime.datetime.now().strftime('%H%M')[:3]}"
        cached = inference_cache.get(cache_key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        dow = target_date.weekday()
        is_weekend = 1 if dow >= 5 else 0
        cal_lookup = self._fetch_calendar_lookup()
        is_evt, cal_mult = cal_lookup.get(dt_str, (0, 1.0))

        tables_res = query_db("SELECT COALESCE(SUM(capacity), 60) as cap FROM seat_tables WHERE is_active = 1", one=True)
        total_seats = float(tables_res["cap"] or 60) if tables_res else 60.0
        stations = max(1, getattr(Config, "KITCHEN_STATIONS", 3))

        bookings = query_db("""
            SELECT time_slot, COUNT(id) as cnt, COALESCE(SUM(guests_count), 0) as guests
            FROM seat_bookings
            WHERE booking_date = %s AND status = 'CONFIRMED'
            GROUP BY time_slot
        """, (dt_str,)) or []
        booking_map = {b["time_slot"]: float(b["guests"] or 0) for b in bookings}

        obs_queue_map: Dict[str, float] = {}
        try:
            obs_today = query_db("SELECT observed_at, time_slot, observed_queue_length FROM crowd_observations ORDER BY observed_at DESC LIMIT 30") or []
            for ob in obs_today:
                ob_dt = ob["observed_at"].strftime("%Y-%m-%d") if hasattr(ob["observed_at"], "strftime") else str(ob["observed_at"])[:10]
                if ob_dt == dt_str and ob["time_slot"] not in obs_queue_map:
                    obs_queue_map[ob["time_slot"]] = float(ob.get("observed_queue_length") or 0)
        except Exception:
            pass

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
        slot_rows: List[Dict[str, Any]] = []
        feature_vecs: List[List[float]] = []

        for idx, slot in enumerate(self.TIME_SLOTS):
            hour_float = 8.0 + idx * 0.5
            is_lunch = 1 if 12.0 <= hour_float < 14.0 else 0
            is_tea = 1 if (9.5 <= hour_float <= 10.5 or 16.5 <= hour_float <= 17.5) else 0
            active_guests = booking_map.get(slot, 0.0)
            hist_stats = self.slot_baseline_stats.get(idx, {"mean_orders": 3.0, "std_orders": 1.5, "mean_occupancy_pct": 18.0})
            hist_avg = float(hist_stats.get("mean_orders", 3.0))
            hist_std = max(1.0, float(hist_stats.get("std_orders", 1.5)))
            hist_occ = float(hist_stats.get("mean_occupancy_pct", min(65.0, hist_avg * 6.0)))

            is_near_now = (is_today and abs(hour_float - current_hour_float) <= 0.5)
            slot_orders = max(slot_live_orders.get(idx, 0.0), live_active if is_near_now else hist_avg)
            occ_pct_raw = min(100.0, ((active_guests + slot_orders * 1.5) / total_seats) * 100.0)
            kitchen_wk = round(max(hist_avg * 1.5, slot_orders * 1.5), 1)
            obs_q_len = obs_queue_map.get(slot, round(slot_orders * 0.9, 1))

            feature_vecs.append([
                hour_float,
                math.sin(2.0 * math.pi * idx / len(self.TIME_SLOTS)),
                math.cos(2.0 * math.pi * idx / len(self.TIME_SLOTS)),
                dow,
                is_lunch,
                is_tea,
                is_weekend,
                is_evt,
                cal_mult,
                slot_orders,
                active_guests,
                occ_pct_raw,
                hist_avg,
                hist_occ,
                kitchen_wk,
                obs_q_len,
            ])
            slot_rows.append({
                "idx": idx,
                "slot": slot,
                "hour_float": hour_float,
                "is_lunch": is_lunch,
                "active_guests": active_guests,
                "hist_avg": hist_avg,
                "hist_std": hist_std,
                "slot_orders": slot_orders,
                "occ_pct_raw": occ_pct_raw,
                "kitchen_wk": kitchen_wk,
                "obs_q_len": obs_q_len,
            })

        batch_probs = None
        if self.model is not None and hasattr(self.model, "predict_proba") and feature_vecs:
            try:
                batch_probs = self.model.predict_proba(np.asarray(feature_vecs, dtype=float))
            except Exception as exc:
                logger.warning("Batch crowd prediction failed; using heuristic fallback: %s", exc)
                batch_probs = None

        for row_i, meta_s in enumerate(slot_rows):
            idx = meta_s["idx"]
            slot = meta_s["slot"]
            hour_float = meta_s["hour_float"]
            is_lunch = meta_s["is_lunch"]
            active_guests = meta_s["active_guests"]
            hist_avg = meta_s["hist_avg"]
            hist_std = meta_s["hist_std"]
            slot_orders = meta_s["slot_orders"]
            occ_pct_raw = meta_s["occ_pct_raw"]
            kitchen_wk = meta_s["kitchen_wk"]
            obs_q_len = meta_s["obs_q_len"]

            if batch_probs is not None:
                raw_p = batch_probs[row_i]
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
                probs = np.array([0.70 if c == crowd else 0.10 for c in self.CLASSES])
                prob_dict = {c: float(probs[i]) for i, c in enumerate(self.CLASSES)}

            observed_slot_orders = slot_live_orders.get(idx, 0.0)
            z_score = (observed_slot_orders - hist_avg) / hist_std if observed_slot_orders > 0 else 0.0
            is_surge = bool(z_score >= 1.8 or (active_guests >= total_seats * 0.65 and crowd != "LOW"))

            # Expected continuous counter wait time (minutes) combining class probs + workload + queue length
            prob_wait_base = float(np.dot(probs, np.array([3.0, 6.0, 11.0, 17.0])))
            queue_pressure = ((obs_q_len * 1.4) + (kitchen_wk * 0.45)) / max(1, stations)
            expected_wait_mins = round(max(2.0, min(30.0, 0.55 * prob_wait_base + 0.45 * (3.0 + queue_pressure))), 1)
            wait_low_mins = max(1, int(round(expected_wait_mins - max(1.5, expected_wait_mins * 0.22))))
            wait_high_mins = min(35, int(round(expected_wait_mins + max(2.0, expected_wait_mins * 0.25))))
            waiting_time = f"{wait_low_mins} - {wait_high_mins} mins"

            if crowd == "VERY HIGH":
                occupancy_pct = min(98, int(82 + active_guests * 1.4 + live_active * 1.1))
                badge_class = "danger"
                reason = "Peak rush / heavy order concurrency with overcrowding risk"
            elif crowd == "HIGH":
                occupancy_pct = min(84, int(62 + active_guests * 1.2 + slot_orders * 0.8))
                badge_class = "warning"
                reason = "High booking & lecture-break dining rush"
            elif crowd == "MEDIUM":
                occupancy_pct = min(60, int(max(32, occ_pct_raw) + active_guests * 0.8))
                badge_class = "primary"
                reason = "Steady campus dining flow with manageable queue"
            else:
                occupancy_pct = min(35, int(max(12, occ_pct_raw)))
                badge_class = "success"
                reason = "Off-peak window with rapid counter service"

            is_overloaded = bool(crowd == "VERY HIGH" or occupancy_pct >= 80 or expected_wait_mins >= 14.0 or is_surge)

            results.append({
                "time_slot": slot,
                "hour_float": hour_float,
                "crowd_level": crowd,
                "occupancy_pct": occupancy_pct,
                "badge_class": badge_class,
                "estimated_wait": waiting_time,
                "expected_wait_mins": expected_wait_mins,
                "wait_low_mins": wait_low_mins,
                "wait_high_mins": wait_high_mins,
                "active_orders_est": int(round(slot_orders)),
                "active_reservations": int(active_guests),
                "kitchen_workload": kitchen_wk,
                "observed_queue_length": round(obs_q_len, 1),
                "confidence": confidence,
                "class_probabilities": prob_dict,
                "is_surge": is_surge,
                "is_overloaded": is_overloaded,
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
                "overloaded_slots": sum(1 for r in results if r["is_overloaded"]),
                "surges": sum(1 for r in results if r["is_surge"]),
            },
            explanation=f"Calibrated crowd & wait prediction for {dt_str}",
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
        overloaded_slots = [s for s in slots if s.get("is_overloaded")]
        surge_slots = [s for s in slots if s["is_surge"]]
        warnings = []
        if surge_slots:
            warnings.append(f"Unusual demand surge detected at {', '.join(s['time_slot'] for s in surge_slots[:2])}.")
        if overloaded_slots:
            ov_names = [s["time_slot"] for s in overloaded_slots[:3]]
            warnings.append(f"Overload / high wait risk (>={overloaded_slots[0]['expected_wait_mins']}m) during {', '.join(ov_names)}.")
        return {
            "peak_slots": peak_slots,
            "overloaded_slots": overloaded_slots,
            "surge_slots": surge_slots,
            "warnings": warnings,
            "model_metadata": self.get_model_info(),
        }

    def get_staffing_recommendations(self, target_date: datetime.date = None) -> Dict[str, Any]:
        """
        Generates advisory-only staffing & kitchen counter allocation suggestions
        from predicted crowd, peak/overloaded intervals, and booking load (never auto-modifies schedules).
        """
        slots = self.predict_hourly_crowd(target_date)
        overloaded = [s for s in slots if s.get("is_overloaded")]
        high_slots = [s for s in slots if s["crowd_level"] in ("HIGH", "VERY HIGH")]
        advice: List[Dict[str, Any]] = []

        if overloaded:
            top = overloaded[:3]
            advice.append({
                "priority": "HIGH",
                "badge": "danger",
                "window": ", ".join(s["time_slot"] for s in top),
                "recommended_counters": "3 Kitchen Counters + 1 Express PIN Desk",
                "action": "Pre-batch high-velocity bestsellers 20 mins ahead and open dedicated Rescue/PIN pickup lane.",
                "reason": f"Est. peak wait {max(s['expected_wait_mins'] for s in top)} mins / up to {max(s['occupancy_pct'] for s in top)}% occupancy.",
            })
        elif high_slots:
            top = high_slots[:3]
            advice.append({
                "priority": "MEDIUM",
                "badge": "warning",
                "window": ", ".join(s["time_slot"] for s in top),
                "recommended_counters": "2 Kitchen Counters + 1 Runner",
                "action": "Stage fast-moving snack combos & monitor grill/fryer concurrency before lecture break.",
                "reason": f"{len(high_slots)} HIGH-density intervals expected.",
            })

        # Off-peak prep & hygiene advice
        off_peak = [s for s in slots if s["crowd_level"] == "LOW"]
        if off_peak:
            advice.append({
                "priority": "NORMAL",
                "badge": "success",
                "window": f"{off_peak[0]['time_slot']} & off-peak gaps",
                "recommended_counters": "1–2 Counters",
                "action": "Perform ingredient mise-en-place, inventory restock & Food Rescue freshness audits.",
                "reason": f"{len(off_peak)} LOW-density service windows available.",
            })

        return {
            "target_date": str(target_date or datetime.date.today()),
            "advisory_only": True,
            "peak_slot_count": len(high_slots),
            "overloaded_slot_count": len(overloaded),
            "recommendations": advice,
        }

    def get_model_info(self) -> Dict[str, Any]:
        self._ensure_loaded()
        if not self.metadata:
            reg = model_registry.get_model_metadata("crowd_prediction")
            if reg:
                return reg
        return self.metadata


crowd_predictor = CrowdPredictionEngine()

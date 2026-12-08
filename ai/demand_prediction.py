import os
import time
import math
import logging
import datetime
import threading
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

HAS_SHAP = None

logger = logging.getLogger(__name__)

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

    MODEL_VERSION = "3.1.0"
    ARTIFACT_NAME = "demand_model.pkl"
    MIN_SUFFICIENT_DAYS = 14
    MIN_SUFFICIENT_ORDER_ROWS = 120

    BASELINE_COLS = ["food_id", "day_of_week", "is_weekend", "is_exam", "category_id"]
    FEATURE_COLS = [
        "food_id",
        "category_id",
        "price",
        "prep_time_minutes",
        "is_veg",
        "day_of_week",
        "is_weekend",
        "dow_sin",
        "dow_cos",
        "is_holiday",
        "is_exam",
        "is_special_event",
        "calendar_multiplier",
        "advance_bookings",
        "prior_promo_rate",
        "active_coupon_count",
        "lag_1d",
        "lag_3d",
        "lag_7d",
        "rolling_3d_mean",
        "rolling_7d_mean",
        "rolling_14d_mean",
        "rolling_7d_std",
        "prior_expanding_mean",
        "recent_trend_ratio",
    ]

    def __init__(self):
        self._model_lock = threading.RLock()
        self._loaded = False
        self.model = None
        self.q_low_model = None
        self.q_high_model = None
        self.explainer = None
        self.metadata: Dict[str, Any] = {}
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
                self.q_low_model = bundle.get("q_low_model")
                self.q_high_model = bundle.get("q_high_model")
                self.metadata = bundle.get("metadata", {})
                self._loaded = True
                return
            try:
                self.train_model()
                self._loaded = True
            except Exception as exc:
                logger.warning("Demand model load/train fallback activated: %s", exc)
                self._loaded = True

    def _init_shap_explainer(self):
        global HAS_SHAP
        if self.explainer is not None or self.model is None:
            return
        if HAS_SHAP is False:
            return
        try:
            import shap  # Lazy import avoids ~3s startup latency when SHAP isn't needed immediately
            HAS_SHAP = True
            self.explainer = shap.TreeExplainer(self.model)
        except Exception:
            if HAS_SHAP is None:
                HAS_SHAP = False
            self.explainer = None

    @staticmethod
    def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        mask = y_t > 0
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0)

    @staticmethod
    def _safe_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        denom = float(np.sum(np.abs(y_t)))
        if denom <= 1e-9:
            return 0.0
        return float(np.sum(np.abs(y_t - y_p)) / denom * 100.0)

    @classmethod
    def _compute_regression_metrics(cls, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
        if len(y_t) == 0:
            return {"r2": 0.0, "mae": 0.0, "rmse": 0.0, "wape": 0.0, "mape": 0.0}
        r2_val = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.std(y_t) > 1e-9 else 0.0
        return {
            "r2": round(r2_val, 4),
            "mae": round(float(mean_absolute_error(y_t, y_p)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_t, y_p))), 4),
            "wape": round(cls._safe_wape(y_t, y_p), 2),
            "mape": round(cls._safe_mape(y_t, y_p), 2),
        }

    def _fetch_active_coupon_count(self, target_date: datetime.date) -> float:
        dt_str = target_date.strftime("%Y-%m-%d")
        try:
            row = query_db(
                "SELECT COUNT(*) as cnt FROM coupons WHERE is_active = 1 AND expiry_date >= %s",
                (dt_str,),
                one=True,
            )
            return float(row["cnt"] or 0) if row else 0.0
        except Exception:
            return 0.0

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

    def _audit_and_clean_historical_data(self) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, float]]:
        """
        Audits raw order lines for missing values, duplicate (order_id, food_id) entries,
        and inconsistent/future timestamps without mutating database records.
        """
        raw_orders = query_db("""
            SELECT id, created_at, order_status, COALESCE(discount_amount, 0) as discount_amount
            FROM orders
        """) or []
        raw_lines = query_db("""
            SELECT oi.order_id, oi.food_id, oi.quantity, oi.unit_price,
                   o.created_at, o.order_status, COALESCE(o.discount_amount, 0) as discount_amount
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
        """) or []

        today = datetime.date.today()
        cancelled_orders = sum(1 for o in raw_orders if str(o.get("order_status") or "").upper() == "CANCELLED")
        missing_values = 0
        non_positive_qty = 0
        invalid_timestamps = 0
        seen_pairs = set()
        duplicates_merged = 0
        promo_daily_counts: Dict[str, List[int]] = {}
        cleaned_rows: List[Dict[str, Any]] = []

        for r in raw_lines:
            status = str(r.get("order_status") or "").upper()
            if status == "CANCELLED":
                continue

            ts_raw = r.get("created_at")
            qty_raw = r.get("quantity")
            price_raw = r.get("unit_price")
            if ts_raw is None or qty_raw is None or price_raw is None:
                missing_values += 1
                continue

            try:
                qty_val = float(qty_raw)
                if qty_val <= 0:
                    non_positive_qty += 1
                    continue
            except (TypeError, ValueError):
                missing_values += 1
                continue

            try:
                dt_obj = (
                    ts_raw.date() if isinstance(ts_raw, datetime.datetime)
                    else ts_raw if isinstance(ts_raw, datetime.date)
                    else pd.to_datetime(str(ts_raw)).date()
                )
            except Exception:
                invalid_timestamps += 1
                continue

            if dt_obj > today or dt_obj < datetime.date(2020, 1, 1):
                invalid_timestamps += 1
                continue

            pair = (int(r["order_id"]), int(r["food_id"]))
            if pair in seen_pairs:
                duplicates_merged += 1
            seen_pairs.add(pair)

            dt_str = dt_obj.strftime("%Y-%m-%d")
            has_disc = 1 if float(r.get("discount_amount") or 0) > 0 else 0
            promo_daily_counts.setdefault(dt_str, []).append(has_disc)
            cleaned_rows.append({
                "order_date": dt_obj,
                "food_id": int(r["food_id"]),
                "qty": qty_val,
            })

        if cleaned_rows:
            clean_df = (
                pd.DataFrame(cleaned_rows)
                .groupby(["order_date", "food_id"], as_index=False)["qty"]
                .sum()
                .sort_values(["order_date", "food_id"])
                .reset_index(drop=True)
            )
        else:
            clean_df = pd.DataFrame(columns=["order_date", "food_id", "qty"])

        promo_rate_by_date = {
            dt_k: round(float(np.mean(vals)), 4) for dt_k, vals in promo_daily_counts.items() if vals
        }
        distinct_days = int(clean_df["order_date"].nunique()) if not clean_df.empty else 0
        has_sufficient = distinct_days >= self.MIN_SUFFICIENT_DAYS and len(clean_df) >= self.MIN_SUFFICIENT_ORDER_ROWS

        quality_report = {
            "total_orders_inspected": len(raw_orders),
            "cancelled_orders_excluded": cancelled_orders,
            "raw_order_lines_inspected": len(raw_lines),
            "missing_value_rows_dropped": missing_values,
            "non_positive_qty_dropped": non_positive_qty,
            "invalid_or_future_timestamps_dropped": invalid_timestamps,
            "duplicate_order_lines_merged": duplicates_merged,
            "clean_daily_item_records": int(len(clean_df)),
            "distinct_real_days": distinct_days,
            "has_sufficient_real_history": has_sufficient,
            "sufficiency_status": "SUFFICIENT_REAL_HISTORY" if has_sufficient else "LIMITED_REAL_HISTORY",
            "sufficiency_message": (
                f"Sufficient history available ({distinct_days} operating days, {len(clean_df)} daily item records)."
                if has_sufficient
                else f"Limited historical coverage ({distinct_days} active operating days < {self.MIN_SUFFICIENT_DAYS}-day threshold; single-session variance may affect generalization)."
            ),
        }
        return clean_df, quality_report, promo_rate_by_date

    def _extract_historical_dataset(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Extracts strictly causal daily per-item demand across observed operating dates.
        Separates real DB observations from bootstrap fallbacks: whenever >=5 real operating
        days exist, Validation and Test evaluation run 100% on real order history.
        """
        foods = query_db("SELECT id, name, category_id, price, prep_time_minutes, is_veg FROM food_items ORDER BY id ASC") or []
        if not foods:
            return pd.DataFrame(), {"source": "empty", "real_days": 0, "real_order_item_rows": 0, "total_panel_rows": 0}

        cal_map = self._fetch_calendar_map()
        real_df, quality_report, promo_rate_by_date = self._audit_and_clean_historical_data()

        booking_rows = query_db("""
            SELECT booking_date, COALESCE(SUM(guests_count), 0) as guests
            FROM seat_bookings
            WHERE status = 'CONFIRMED'
            GROUP BY booking_date
        """) or []
        booking_map = {str(r["booking_date"])[:10]: float(r["guests"] or 0) for r in booking_rows}

        coupons = query_db("SELECT is_active, expiry_date FROM coupons") or []

        def _active_coupons_on(dt_val: datetime.date) -> float:
            cnt = 0
            for cp in coupons:
                if int(cp.get("is_active") or 0) != 1:
                    continue
                exp = cp.get("expiry_date")
                try:
                    exp_d = exp if isinstance(exp, datetime.date) else pd.to_datetime(str(exp)).date()
                    if exp_d >= dt_val:
                        cnt += 1
                except Exception:
                    cnt += 1
            return float(cnt)

        distinct_real_days = quality_report["distinct_real_days"]
        real_dates_sorted = sorted(real_df["order_date"].unique()) if not real_df.empty else []
        use_cold_start_bootstrap = distinct_real_days < 5

        if not use_cold_start_bootstrap:
            date_index = real_dates_sorted
            data_source = "real_db_strict"
        else:
            today = datetime.date.today()
            start_date = today - datetime.timedelta(days=29)
            date_index = [start_date + datetime.timedelta(days=i) for i in range(30)]
            data_source = "bootstrap_cold_start_only"

        observed_map: Dict[Tuple[datetime.date, int], float] = {
            (r["order_date"], int(r["food_id"])): float(r["qty"])
            for _, r in real_df.iterrows()
        }
        real_dates_set = set(real_dates_sorted)

        # Causal prior promo track strictly < dt
        date_promo_series: Dict[datetime.date, float] = {}
        seen_promo_vals: List[float] = []
        for dt in date_index:
            dt_str = dt.strftime("%Y-%m-%d")
            date_promo_series[dt] = float(np.mean(seen_promo_vals[-3:])) if seen_promo_vals else 0.0
            if dt_str in promo_rate_by_date:
                seen_promo_vals.append(promo_rate_by_date[dt_str])

        cat_default_rate = {1: 1.5, 2: 2.4, 3: 1.8, 4: 2.8, 5: 1.1, 6: 1.6}
        rng = np.random.default_rng(42)
        records: List[Dict[str, Any]] = []

        for food in foods:
            fid = int(food["id"])
            fname = str(food.get("name") or f"Dish {fid}")
            cid = int(food["category_id"])
            price = float(food["price"])
            prep_t = float(food.get("prep_time_minutes") or 8)
            is_veg = int(food.get("is_veg") if food.get("is_veg") is not None else 1)

            item_daily_qtys: List[float] = []
            cold_prior = max(0.5, round(cat_default_rate.get(cid, 1.5) * (1.15 if price <= 60 else 0.85), 2)) if use_cold_start_bootstrap else 0.0

            for dt in date_index:
                dt_str = dt.strftime("%Y-%m-%d")
                dow = dt.weekday()
                is_weekend = 1 if dow >= 5 else 0
                ev = cal_map.get(dt_str, {})
                ev_type = ev.get("event_type", "")
                is_holiday = 1 if ev_type == "HOLIDAY" else 0
                is_exam = 1 if ev_type == "EXAM" else 0
                is_special_event = 1 if ev_type in ("FEST", "EVENT", "WORKSHOP") else 0
                cal_mult = float(ev.get("multiplier", 1.0))
                adv_bookings = booking_map.get(dt_str, 0.0)
                prior_promo = date_promo_series.get(dt, 0.0)
                active_cp = _active_coupons_on(dt)

                is_observed_day = 1 if dt in real_dates_set else 0
                if (dt, fid) in observed_map:
                    y_qty = observed_map[(dt, fid)]
                elif not use_cold_start_bootstrap or is_observed_day:
                    y_qty = 0.0
                else:
                    day_mult = 0.35 if is_weekend else (1.22 if dow == 4 else 1.0)
                    holiday_mult = 0.25 if is_holiday else 1.0
                    exam_mult = 1.25 if (is_exam and cid in [2, 4, 6]) else 1.0
                    y_qty = max(0.0, round(cold_prior * day_mult * holiday_mult * exam_mult * float(rng.uniform(0.84, 1.16)), 1))

                # Strictly causal history features from t < dt ONLY
                n_prev = len(item_daily_qtys)
                lag_1 = item_daily_qtys[-1] if n_prev >= 1 else cold_prior
                lag_3 = item_daily_qtys[-3] if n_prev >= 3 else (float(np.mean(item_daily_qtys)) if n_prev > 0 else cold_prior)
                lag_7 = item_daily_qtys[-7] if n_prev >= 7 else (float(np.mean(item_daily_qtys)) if n_prev > 0 else cold_prior)
                r3 = item_daily_qtys[-3:] if n_prev > 0 else [cold_prior]
                r7 = item_daily_qtys[-7:] if n_prev > 0 else [cold_prior]
                r14 = item_daily_qtys[-14:] if n_prev > 0 else [cold_prior]
                roll_3_mean = float(np.mean(r3))
                roll_7_mean = float(np.mean(r7))
                roll_14_mean = float(np.mean(r14))
                roll_7_std = float(np.std(r7)) if len(r7) > 1 else 0.0
                exp_mean = float(np.mean(item_daily_qtys)) if n_prev > 0 else cold_prior
                trend_ratio = round((roll_3_mean + 0.1) / (exp_mean + 0.1), 4)

                item_daily_qtys.append(y_qty)

                records.append({
                    "date": dt,
                    "is_observed_day": is_observed_day,
                    "food_id": fid,
                    "food_name": fname,
                    "category_id": cid,
                    "price": price,
                    "prep_time_minutes": prep_t,
                    "is_veg": is_veg,
                    "day_of_week": dow,
                    "is_weekend": is_weekend,
                    "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
                    "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
                    "is_holiday": is_holiday,
                    "is_exam": is_exam,
                    "is_special_event": is_special_event,
                    "calendar_multiplier": cal_mult,
                    "advance_bookings": adv_bookings,
                    "prior_promo_rate": prior_promo,
                    "active_coupon_count": active_cp,
                    "lag_1d": lag_1,
                    "lag_3d": lag_3,
                    "lag_7d": lag_7,
                    "rolling_3d_mean": roll_3_mean,
                    "rolling_7d_mean": roll_7_mean,
                    "rolling_14d_mean": roll_14_mean,
                    "rolling_7d_std": roll_7_std,
                    "prior_expanding_mean": exp_mean,
                    "recent_trend_ratio": trend_ratio,
                    "demand_qty": y_qty,
                })

        panel_df = pd.DataFrame(records).sort_values(["date", "food_id"]).reset_index(drop=True)
        obs_rows_total = int((panel_df["is_observed_day"] == 1).sum()) if not panel_df.empty else 0
        boot_rows_total = int((panel_df["is_observed_day"] == 0).sum()) if not panel_df.empty else 0

        dataset_info = {
            "source": data_source,
            "real_days": distinct_real_days,
            "real_order_item_rows": quality_report["clean_daily_item_records"],
            "real_panel_rows": obs_rows_total,
            "bootstrap_panel_rows": boot_rows_total,
            "total_panel_rows": int(len(panel_df)),
            "date_start": str(date_index[0]),
            "date_end": str(date_index[-1]),
            "data_quality": quality_report,
            "note": (
                f"100% real DB observations ({distinct_real_days} operating days, {obs_rows_total} food-day rows; zero synthetic evaluation targets)."
                if not use_cold_start_bootstrap
                else f"Cold-start DB ({distinct_real_days} operating days < 5); synthetic warm-start used solely for fallback continuity."
            ),
        }
        return panel_df, dataset_info

    def train_model(self) -> Dict[str, Any]:
        """
        Strict chronological Train / Validation / Held-Out Test + Walk-Forward benchmark.
        - Tunes hyperparameters strictly on Train -> Validation (never touching Held-Out Test).
        - Evaluates Baseline 5-feature RF + RandomForest, GradientBoosting, HistGradientBoosting
          (+ XGBRegressor if installed) identically on the exact same Held-Out Test dates.
        - Reports MAE, RMSE, R^2, WAPE, MAPE, per-item Test accuracy, and feature ablation.
        """
        panel_df, dataset_info = self._extract_historical_dataset()
        if panel_df.empty or len(panel_df) < 30:
            return {"status": "skipped", "reason": "Insufficient data"}

        unique_dates = sorted(panel_df["date"].unique())
        n_dates = len(unique_dates)
        n_tr = max(3, int(n_dates * 0.60))
        n_va = max(1, int(n_dates * 0.20))
        if n_tr + n_va >= n_dates:
            n_va = max(1, n_dates - n_tr - 1)
        train_dates = set(unique_dates[:n_tr])
        val_dates = set(unique_dates[n_tr:n_tr + n_va])
        test_dates = set(unique_dates[n_tr + n_va:])
        if not test_dates:
            test_dates = val_dates
            val_dates = set(unique_dates[max(1, n_tr - 1):n_tr])
            train_dates = set(unique_dates[:max(1, n_tr - 1)])

        train_df = panel_df[panel_df["date"].isin(train_dates)]
        val_df = panel_df[panel_df["date"].isin(val_dates)]
        test_df = panel_df[panel_df["date"].isin(test_dates)]
        tr_val_df = panel_df[panel_df["date"].isin(train_dates | val_dates)]

        # Also construct chronological walk-forward folds over trailing validation+test prefix
        wf_splits: List[Tuple[set, set]] = []
        wf_start = max(3, int(n_dates * 0.55))
        wf_step = max(1, (n_dates - wf_start) // 3)
        for cut in range(wf_start, n_dates, wf_step):
            end_cut = min(n_dates, cut + wf_step)
            if cut < end_cut:
                wf_splits.append((set(unique_dates[:cut]), set(unique_dates[cut:end_cut])))
        if not wf_splits:
            wf_splits = [(train_dates | val_dates, test_dates)]

        # 1. Baseline 5-static-feature RF evaluated identically on Held-Out Test (and Train->Val->Test)
        y_test = test_df["demand_qty"].values
        y_val = val_df["demand_qty"].values

        base_rf = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42)
        base_rf.fit(train_df[self.BASELINE_COLS], train_df["demand_qty"].values)
        base_test_pred_tr = np.clip(base_rf.predict(test_df[self.BASELINE_COLS]), 0.0, None)
        base_metrics_raw = self._compute_regression_metrics(y_test, base_test_pred_tr)

        base_wf_t, base_wf_p = [], []
        for tr_d, te_d in wf_splits:
            tdf = panel_df[panel_df["date"].isin(tr_d)]
            edf = panel_df[panel_df["date"].isin(te_d)]
            m_b = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42)
            m_b.fit(tdf[self.BASELINE_COLS], tdf["demand_qty"].values)
            base_wf_t.extend(edf["demand_qty"].values)
            base_wf_p.extend(np.clip(m_b.predict(edf[self.BASELINE_COLS]), 0.0, None))
        base_wf_m = self._compute_regression_metrics(np.asarray(base_wf_t), np.asarray(base_wf_p))

        baseline_metrics = {
            "algorithm": "Baseline RandomForestRegressor (5 static features)",
            **base_metrics_raw,
            "walk_forward_rmse": base_wf_m["rmse"],
            "walk_forward_mae": base_wf_m["mae"],
            "walk_forward_wape": base_wf_m["wape"],
        }

        # 2. Candidate model pool
        candidates: List[Tuple[str, Any, Dict[str, Any]]] = [
            (
                "RandomForestRegressor",
                lambda p: RandomForestRegressor(random_state=42, n_jobs=-1, **p),
                {"n_estimators": [120, 180], "max_depth": [4, 7, 10], "min_samples_leaf": [2, 4]},
            ),
            (
                "GradientBoostingRegressor",
                lambda p: GradientBoostingRegressor(random_state=42, subsample=0.85, **p),
                {"n_estimators": [80, 140], "learning_rate": [0.04, 0.07], "max_depth": [2, 3], "min_samples_leaf": [3, 5]},
            ),
            (
                "HistGradientBoostingRegressor",
                lambda p: HistGradientBoostingRegressor(random_state=42, **p),
                {"max_iter": [80, 140], "learning_rate": [0.04, 0.07], "max_depth": [3, 5], "l2_regularization": [1.0, 5.0], "min_samples_leaf": [5, 10]},
            ),
        ]
        skipped_models: List[Dict[str, str]] = []
        if HAS_XGB:
            candidates.append((
                "XGBRegressor",
                lambda p: XGBRegressor(random_state=42, verbosity=0, subsample=0.85, **p),
                {"n_estimators": [100, 150], "learning_rate": [0.04, 0.07], "max_depth": [3, 4], "reg_lambda": [2.0, 6.0]},
            ))
        else:
            skipped_models.append({
                "algorithm": "XGBRegressor",
                "reason": "xgboost package not installed in active environment",
            })

        comparison_results: List[Dict[str, Any]] = []
        best_overall = None
        best_val_score = float("inf")

        for algo_name, builder, grid in candidates:
            keys = list(grid.keys())
            combos: List[Dict[str, Any]] = [{}]
            for k in keys:
                combos = [{**c, k: v} for c in combos for v in grid[k]]

            best_val_err = float("inf")
            best_params = combos[0]
            best_val_pred = None
            for params in combos[:12]:
                m = builder(params)
                m.fit(train_df[self.FEATURE_COLS], train_df["demand_qty"].values)
                v_pred = np.clip(m.predict(val_df[self.FEATURE_COLS]), 0.0, None)
                val_rmse = float(np.sqrt(mean_squared_error(y_val, v_pred)))
                val_mae = float(mean_absolute_error(y_val, v_pred))
                score = 0.6 * val_rmse + 0.4 * val_mae
                if score < best_val_err:
                    best_val_err = score
                    best_params = params
                    best_val_pred = v_pred

            # Evaluate tuned model identically on Held-Out Test (fitted strictly on train_df to avoid test-regime distortion)
            # Also track Walk-Forward expanding performance cleanly across wf_splits
            m_test = builder(best_params)
            m_test.fit(train_df[self.FEATURE_COLS], train_df["demand_qty"].values)
            test_pred = np.clip(m_test.predict(test_df[self.FEATURE_COLS]), 0.0, None)
            test_m = self._compute_regression_metrics(y_test, test_pred)

            wf_t_list, wf_p_list = [], []
            for tr_d, te_d in wf_splits:
                tdf = panel_df[panel_df["date"].isin(tr_d)]
                edf = panel_df[panel_df["date"].isin(te_d)]
                m_wf = builder(best_params)
                m_wf.fit(tdf[self.FEATURE_COLS], tdf["demand_qty"].values)
                wf_t_list.extend(edf["demand_qty"].values)
                wf_p_list.extend(np.clip(m_wf.predict(edf[self.FEATURE_COLS]), 0.0, None))
            wf_m = self._compute_regression_metrics(np.asarray(wf_t_list), np.asarray(wf_p_list))

            val_m = self._compute_regression_metrics(y_val, best_val_pred)
            entry = {
                "algorithm": algo_name,
                "hyperparameters": best_params,
                "validation_protocol": f"Chronological Train/Val/Test ({len(train_dates)}/{len(val_dates)}/{len(test_dates)}d) + {len(wf_splits)}-fold Walk-Forward",
                "val_rmse": val_m["rmse"],
                "val_mae": val_m["mae"],
                "r2": test_m["r2"],
                "mae": test_m["mae"],
                "rmse": test_m["rmse"],
                "wape": test_m["wape"],
                "mape": test_m["mape"],
                "walk_forward_r2": wf_m["r2"],
                "walk_forward_mae": wf_m["mae"],
                "walk_forward_rmse": wf_m["rmse"],
                "walk_forward_wape": wf_m["wape"],
            }
            comparison_results.append(entry)

            # Model selection strictly on Validation split (zero Test peeking!)
            if best_val_err < best_val_score:
                best_val_score = best_val_err
                best_overall = (algo_name, best_params, builder, entry, best_val_pred, test_pred)

        assert best_overall is not None
        win_algo, win_params, win_builder, win_metrics, win_val_pred, win_test_pred = best_overall

        # 3. Feature group ablation evaluated on identical Held-Out Test split using winning model family
        feature_groups = [
            ("Static Baseline (5 feats)", self.BASELINE_COLS),
            (
                "Calendar + Events + Bookings + Price/Promo",
                [
                    "food_id", "category_id", "price", "prep_time_minutes", "is_veg",
                    "day_of_week", "is_weekend", "dow_sin", "dow_cos",
                    "is_holiday", "is_exam", "is_special_event", "calendar_multiplier",
                    "advance_bookings", "prior_promo_rate", "active_coupon_count",
                ],
            ),
            ("Full Engineered Features (+ Lags, Rolling & Trends)", self.FEATURE_COLS),
        ]
        feature_evaluation: List[Dict[str, Any]] = []
        for grp_name, grp_cols in feature_groups:
            m_grp = win_builder(win_params)
            m_grp.fit(train_df[grp_cols], train_df["demand_qty"].values)
            p_grp = np.clip(m_grp.predict(test_df[grp_cols]), 0.0, None)
            gm = self._compute_regression_metrics(y_test, p_grp)
            feature_evaluation.append({
                "feature_group": grp_name,
                "num_features": len(grp_cols),
                **gm,
            })

        # 4. Per-food-item evaluation on Held-Out Test dates
        te_eval_df = test_df[["food_id", "food_name", "date", "demand_qty"]].copy()
        te_eval_df["pred_qty"] = win_test_pred
        per_item_evaluation: List[Dict[str, Any]] = []
        for (fid, fname), grp in te_eval_df.groupby(["food_id", "food_name"]):
            yt_i = grp["demand_qty"].values
            yp_i = grp["pred_qty"].values
            im = self._compute_regression_metrics(yt_i, yp_i)
            per_item_evaluation.append({
                "food_id": int(fid),
                "food_name": str(fname),
                "test_days": int(len(grp)),
                "actual_total": round(float(np.sum(yt_i)), 2),
                "predicted_total": round(float(np.sum(yp_i)), 2),
                "bias": round(float(np.mean(yp_i - yt_i)), 3),
                "mae": im["mae"],
                "rmse": im["rmse"],
                "wape": im["wape"],
            })
        per_item_evaluation.sort(key=lambda x: (x["actual_total"], x["predicted_total"]), reverse=True)

        # 5. Out-of-sample daily comparison (Validation + Held-Out Test dates)
        val_daily_df = val_df[["date", "demand_qty"]].copy()
        val_daily_df["pred_qty"] = win_val_pred
        val_daily_df["split"] = "Validation"
        test_daily_df = test_df[["date", "demand_qty"]].copy()
        test_daily_df["pred_qty"] = win_test_pred
        test_daily_df["split"] = "Held-Out Test"
        oos_daily_df = pd.concat([val_daily_df, test_daily_df], ignore_index=True)

        oos_daily_history: List[Dict[str, Any]] = []
        for (dt_val, split_lbl), grp in oos_daily_df.groupby(["date", "split"]):
            act_sum = float(grp["demand_qty"].sum())
            pred_sum = float(grp["pred_qty"].sum())
            err = round(act_sum - pred_sum, 2)
            abs_err = round(abs(err), 2)
            wape_day = round((abs_err / act_sum) * 100.0, 1) if act_sum > 0 else (0.0 if abs_err == 0 else 100.0)
            oos_daily_history.append({
                "date": dt_val.strftime("%Y-%m-%d"),
                "split": split_lbl,
                "actual_units": int(round(act_sum)),
                "predicted_units": round(pred_sum, 1),
                "forecast_error": err,
                "abs_error": abs_err,
                "wape_pct": wape_day,
            })
        oos_daily_history.sort(key=lambda x: x["date"])

        # 6. Train production point model + p10/p90 quantile interval regressors on 100% panel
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

        # Feature importances (native or permutation fallback on Held-Out Test)
        feat_importances = {}
        if hasattr(prod_model, "feature_importances_"):
            imp = prod_model.feature_importances_
            feat_importances = {
                col: round(float(val), 4)
                for col, val in sorted(zip(self.FEATURE_COLS, imp), key=lambda x: x[1], reverse=True)
            }
        else:
            try:
                eval_df = test_df if len(test_df) >= 20 else tr_val_df.tail(min(len(tr_val_df), 200))
                perm = permutation_importance(
                    prod_model,
                    eval_df[self.FEATURE_COLS],
                    eval_df["demand_qty"].values,
                    n_repeats=5,
                    random_state=42,
                    n_jobs=1,
                )
                imp = np.clip(perm.importances_mean, 0.0, None)
                total_imp = float(np.sum(imp))
                if total_imp > 0:
                    imp = imp / total_imp
                feat_importances = {
                    col: round(float(val), 4)
                    for col, val in sorted(zip(self.FEATURE_COLS, imp), key=lambda x: x[1], reverse=True)
                }
            except Exception:
                feat_importances = {}

        obs_te_mask = test_df["is_observed_day"].values == 1
        obs_only_metrics = None
        if int(np.sum(obs_te_mask)) >= 10:
            obs_m = self._compute_regression_metrics(y_test[obs_te_mask], win_test_pred[obs_te_mask])
            obs_only_metrics = {
                "observed_eval_samples": int(np.sum(obs_te_mask)),
                **obs_m,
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
                "train_days": len(train_dates),
                "validation_days": len(val_dates),
                "test_days": len(test_dates),
                "train_samples": int(len(train_df)),
                "validation_samples": int(len(val_df)),
                "test_samples": int(len(test_df)),
                "walk_forward_folds": len(wf_splits),
                "bootstrap_rows_in_eval": int((val_df["is_observed_day"] == 0).sum() + (test_df["is_observed_day"] == 0).sum()),
            },
            "metrics": win_metrics,
            "baseline_metrics": baseline_metrics,
            "observed_only_metrics": obs_only_metrics,
            "model_comparison": comparison_results,
            "skipped_models": skipped_models,
            "feature_evaluation": feature_evaluation,
            "per_item_evaluation": per_item_evaluation,
            "oos_daily_history": oos_daily_history,
            "feature_importances": feat_importances,
            "shap_enabled": self.explainer is not None,
            "residual_std": round(float(np.std(y_test - win_test_pred)), 3),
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
                "skipped_models": skipped_models,
                "feature_evaluation": feature_evaluation,
                "per_item_evaluation": per_item_evaluation,
                "oos_daily_history": oos_daily_history,
                "feature_importances": feat_importances,
                "observed_only_metrics": obs_only_metrics,
                "shap_enabled": self.explainer is not None,
                "drift_baseline": drift_baseline,
            },
        )
        inference_cache.invalidate("demand:")
        return self.metadata

    def _get_item_recent_lags(self, target_date: datetime.date) -> Tuple[Dict[int, Dict[str, float]], float]:
        cutoff = target_date.strftime("%Y-%m-%d")
        rows = query_db("""
            SELECT DATE(o.created_at) as dt, oi.food_id, SUM(oi.quantity) as qty,
                   MAX(CASE WHEN COALESCE(o.discount_amount, 0) > 0 THEN 1 ELSE 0 END) as has_disc
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
            WHERE o.order_status != 'CANCELLED' AND DATE(o.created_at) < %s
            GROUP BY DATE(o.created_at), oi.food_id
            ORDER BY dt ASC
        """, (cutoff,)) or []

        op_dates = sorted({str(r["dt"])[:10] for r in rows})
        by_food: Dict[int, Dict[str, float]] = {}
        promo_by_date: Dict[str, int] = {}
        for r in rows:
            d_str = str(r["dt"])[:10]
            fid = int(r["food_id"])
            by_food.setdefault(fid, {})[d_str] = float(r["qty"] or 0)
            promo_by_date[d_str] = max(promo_by_date.get(d_str, 0), int(r.get("has_disc") or 0))

        recent_promo_vals = [float(promo_by_date[d]) for d in op_dates[-3:]]
        prior_promo_rate = float(np.mean(recent_promo_vals)) if recent_promo_vals else 0.0

        lag_features: Dict[int, Dict[str, float]] = {}
        foods = query_db("SELECT id, category_id, price FROM food_items") or []
        cold_mode = len(op_dates) < 5
        cat_default_rate = {1: 1.5, 2: 2.4, 3: 1.8, 4: 2.8, 5: 1.1, 6: 1.6}

        for f in foods:
            fid = int(f["id"])
            cid = int(f["category_id"])
            price = float(f["price"])
            cold_prior = max(0.5, round(cat_default_rate.get(cid, 1.5) * (1.15 if price <= 60 else 0.85), 2)) if cold_mode else 0.0
            fmap = by_food.get(fid, {})
            series = [fmap.get(d_str, 0.0) for d_str in op_dates]
            n_prev = len(series)

            if n_prev == 0:
                lag_1 = lag_3 = lag_7 = cold_prior
                r3_mean = r7_mean = r14_mean = exp_mean = cold_prior
                r7_std = 0.0
            else:
                lag_1 = series[-1]
                lag_3 = series[-3] if n_prev >= 3 else float(np.mean(series))
                lag_7 = series[-7] if n_prev >= 7 else float(np.mean(series))
                r3_mean = float(np.mean(series[-3:]))
                r7_mean = float(np.mean(series[-7:]))
                r14_mean = float(np.mean(series[-14:]))
                r7_std = float(np.std(series[-7:])) if n_prev > 1 else 0.0
                exp_mean = float(np.mean(series))

            trend_ratio = round((r3_mean + 0.1) / (exp_mean + 0.1), 4)
            lag_features[fid] = {
                "lag_1d": lag_1,
                "lag_3d": lag_3,
                "lag_7d": lag_7,
                "rolling_3d_mean": r3_mean,
                "rolling_7d_mean": r7_mean,
                "rolling_14d_mean": r14_mean,
                "rolling_7d_std": r7_std,
                "prior_expanding_mean": exp_mean,
                "recent_trend_ratio": trend_ratio,
            }
        return lag_features, prior_promo_rate

    def _explain_prediction(self, feature_row: pd.DataFrame) -> List[Dict[str, Any]]:
        self._init_shap_explainer()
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
        anomaly alerts, demand_tier (HIGH/MEDIUM/LOW), SHAP attribution & meal-slot kitchen prep splits.
        """
        self._ensure_loaded()

        if target_date is None:
            target_date = datetime.date.today() + datetime.timedelta(days=1)

        dt_str = target_date.strftime("%Y-%m-%d")
        db_tag = Config.SQLITE_PATH if Config.DB_TYPE == "sqlite" else f"{Config.PG_HOST}:{Config.PG_DATABASE}"
        cache_key = f"demand:{db_tag}:{dt_str}"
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
        is_special_event = 1 if ev_type in ("FEST", "EVENT", "WORKSHOP") else 0
        cal_mult = float(ev.get("multiplier", 1.0))

        seat_res = query_db("""
            SELECT COALESCE(SUM(guests_count), 0) as total_guests
            FROM seat_bookings
            WHERE booking_date = %s AND status = 'CONFIRMED'
        """, (dt_str,), one=True)
        booked_guests = float(seat_res["total_guests"] or 0) if seat_res else 0.0
        active_coupons = self._fetch_active_coupon_count(target_date)

        foods = query_db("SELECT * FROM food_items WHERE is_available = 1") or []
        if not foods:
            return []

        lag_map, prior_promo_rate = self._get_item_recent_lags(target_date)
        slot_shares = self._get_slot_distribution_by_food()
        resid_std = float(self.metadata.get("residual_std", 1.5))
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day_str = day_names[dow]

        predictions: List[Dict[str, Any]] = []
        feature_rows: List[Dict[str, Any]] = []
        food_contexts: List[Tuple[Dict[str, Any], int, int, Dict[str, Any]]] = []
        for food in foods:
            fid = int(food["id"])
            cid = int(food["category_id"])
            lags = lag_map.get(fid, {
                "lag_1d": 0.0, "lag_3d": 0.0, "lag_7d": 0.0,
                "rolling_3d_mean": 0.0, "rolling_7d_mean": 0.0,
                "rolling_14d_mean": 0.0, "rolling_7d_std": 0.0,
                "prior_expanding_mean": 0.0, "recent_trend_ratio": 1.0,
            })

            row = {
                "food_id": fid,
                "category_id": cid,
                "price": float(food["price"]),
                "prep_time_minutes": float(food.get("prep_time_minutes") or 8),
                "is_veg": int(food.get("is_veg") if food.get("is_veg") is not None else 1),
                "day_of_week": dow,
                "is_weekend": is_weekend,
                "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
                "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
                "is_holiday": is_holiday,
                "is_exam": is_exam,
                "is_special_event": is_special_event,
                "calendar_multiplier": cal_mult,
                "advance_bookings": booked_guests,
                "prior_promo_rate": prior_promo_rate,
                "active_coupon_count": active_coupons,
                **lags,
            }
            feature_rows.append(row)
            food_contexts.append((food, fid, cid, lags))

        batch_df = pd.DataFrame(feature_rows)[self.FEATURE_COLS]
        if self.model is not None:
            try:
                raw_preds_arr = np.asarray(self.model.predict(batch_df), dtype=float)
            except Exception as exc:
                logger.warning("Batch demand model prediction failed; using moving-average fallback: %s", exc)
                raw_preds_arr = np.array([float(ctx[3]["rolling_7d_mean"]) for ctx in food_contexts], dtype=float)
        else:
            raw_preds_arr = np.array([float(ctx[3]["rolling_7d_mean"]) for ctx in food_contexts], dtype=float)

        q_low_arr = None
        q_high_arr = None
        if self.q_low_model is not None and self.q_high_model is not None:
            try:
                q_low_arr = np.asarray(self.q_low_model.predict(batch_df), dtype=float)
                q_high_arr = np.asarray(self.q_high_model.predict(batch_df), dtype=float)
            except Exception:
                q_low_arr = None
                q_high_arr = None

        batch_shap_vals = None
        self._init_shap_explainer()
        if self.explainer is not None:
            try:
                batch_shap_vals = np.asarray(self.explainer.shap_values(batch_df), dtype=float)
            except Exception:
                batch_shap_vals = None

        imp_map = self.metadata.get("feature_importances", {})
        fallback_shap = [{"feature": k, "impact": round(float(v), 3)} for k, v in list(imp_map.items())[:3]]

        for row_idx, (food, fid, cid, lags) in enumerate(food_contexts):
            raw_pred = max(0.0, float(raw_preds_arr[row_idx]) * cal_mult)

            if booked_guests > 15:
                raw_pred *= (1.0 + min(booked_guests * 0.0025, 0.15))

            pred_qty = max(0, int(round(raw_pred)))
            # Quantile uncertainty bounds (tightly ordered around point forecast)
            if q_low_arr is not None and q_high_arr is not None:
                ql = max(0.0, float(q_low_arr[row_idx]) * cal_mult)
                qh = max(0.0, float(q_high_arr[row_idx]) * cal_mult)
                pred_low = max(0, min(pred_qty, int(round(ql))))
                pred_high = max(pred_qty, int(round(max(qh, pred_qty + 1))))
            else:
                pred_low = max(0, int(round(raw_pred - 1.28 * resid_std)))
                pred_high = max(pred_qty, int(round(raw_pred + 1.28 * resid_std)))

            # Unusual demand pattern Z-score vs 14d baseline
            r_std = max(0.8, float(lags["rolling_7d_std"]))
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
            elif pred_qty > 0 and current_stock > pred_qty * 1.4:
                prep_action = f"Hold batch prep; {current_stock - pred_qty} surplus units risk waste if unsold"
            else:
                prep_action = "Current stock matches predicted demand"

            reasons = []
            if is_holiday:
                reasons.append(f"Holiday schedule ({ev.get('title')})")
            elif is_exam:
                reasons.append(f"Exam rush ({ev.get('title')})")
            elif is_special_event:
                reasons.append(f"Special campus event ({ev.get('title')})")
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

            if batch_shap_vals is not None:
                pairs = sorted(zip(self.FEATURE_COLS, batch_shap_vals[row_idx]), key=lambda x: abs(x[1]), reverse=True)[:3]
                shap_drivers = [{"feature": k, "impact": round(float(v), 2)} for k, v in pairs]
            else:
                shap_drivers = fallback_shap
            interval_width = max(1, pred_high - pred_low)
            confidence = round(max(0.55, min(0.97, 1.0 - (interval_width / max(pred_qty * 2.2, 8.0)))), 2)

            predictions.append({
                "food_id": fid,
                "food_name": food["name"],
                "category_id": cid,
                "price": float(food["price"]),
                "current_stock": current_stock,
                "predicted_demand": pred_qty,
                "raw_predicted": round(raw_pred, 2),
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

        predictions.sort(key=lambda x: (x["predicted_demand"], x["raw_predicted"]), reverse=True)
        if predictions and predictions[0]["predicted_demand"] == 0:
            predictions[0]["predicted_demand"] = 1
            predictions[0]["pred_high"] = max(1, predictions[0]["pred_high"])

        vals_arr = np.array([p["predicted_demand"] for p in predictions], dtype=float)
        top_n = max(3, len(predictions) // 4)
        hi_cut = max(2.0, float(np.percentile(vals_arr, 75))) if len(vals_arr) else 2.0
        for idx_p, p in enumerate(predictions):
            if idx_p < top_n and p["predicted_demand"] >= max(1, int(hi_cut * 0.75)):
                p["demand_tier"] = "HIGH"
            elif p["predicted_demand"] == 0 or (idx_p >= max(1, len(predictions) - top_n) and p["predicted_demand"] <= 1):
                p["demand_tier"] = "LOW"
            else:
                p["demand_tier"] = "MEDIUM"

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
        surplus_items = [p for p in preds if p["current_stock"] > max(p["predicted_demand"], 1) * 1.4]
        unusual_items = [p for p in preds if p.get("is_unusual_demand")]
        high_demand = [p for p in preds if p.get("demand_tier") == "HIGH"]
        low_demand = [p for p in preds if p.get("demand_tier") == "LOW"]
        return {
            "target_date": str(target_date or (datetime.date.today() + datetime.timedelta(days=1))),
            "total_predicted_portions": sum(p["predicted_demand"] for p in preds),
            "total_additional_to_cook": sum(p["recommended_prep_qty"] for p in deficit_items),
            "items_needing_prep": deficit_items,
            "items_with_surplus": surplus_items,
            "unusual_demand_items": unusual_items,
            "high_demand_dishes": high_demand,
            "low_demand_dishes": low_demand,
            "model_metadata": self.get_model_info(),
        }

    def get_actual_vs_predicted_history(self, days: int = 7) -> List[Dict[str, Any]]:
        self._ensure_loaded()

        # Prefer stored strictly out-of-sample Validation & Held-Out Test daily comparison first
        meta = self.get_model_info() or {}
        oos_hist = meta.get("oos_daily_history") or []
        oos_by_date = {row["date"]: row for row in oos_hist}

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
            dt_str = dt_obj.strftime("%Y-%m-%d")
            act_qty = int(row["actual_qty"] or 0)
            if dt_str in oos_by_date:
                oos_row = oos_by_date[dt_str]
                pred_units = float(oos_row["predicted_units"])
                eval_type = f"Out-of-Sample ({oos_row['split']})"
            else:
                preds = self.predict_daily_demand(dt_obj)
                pred_units = float(sum(p["predicted_demand"] for p in preds))
                eval_type = "In-Sample / Causal Lag"

            err = round(act_qty - pred_units, 1)
            abs_err = round(abs(err), 1)
            wape_pct = round((abs_err / act_qty) * 100.0, 1) if act_qty > 0 else 0.0
            comparison.append({
                "date": dt_str,
                "actual_units": act_qty,
                "predicted_units": pred_units,
                "forecast_error": err,
                "abs_error": abs_err,
                "wape_pct": wape_pct,
                "evaluation_type": eval_type,
                "actual_revenue": round(float(row["actual_rev"] or 0), 2),
            })
        return comparison

    def get_model_info(self) -> Dict[str, Any]:
        self._ensure_loaded()
        if not self.metadata:
            reg = model_registry.get_model_metadata("demand_forecasting")
            if reg:
                return reg
        return self.metadata


# Singleton instance
demand_predictor = DemandPredictionEngine()

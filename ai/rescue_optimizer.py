import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from database.db import query_db
from ai.crowd_prediction import crowd_predictor
from ai.demand_prediction import demand_predictor


class RescueOptimizationEngine:
    """
    MealPe 2.0 Predictive Food Rescue Optimization Engine:
    - Evaluates whether finalized offer history supports a trained supervised ML claim-probability
      model (>=50 finalized offers AND >=8 examples in both CLAIMED & EXPIRED classes with chronological
      validation), otherwise cleanly retains and labels the transparent Rule-Based Beta-Binomial approach
    - Detects surplus using predicted demand, today's actual sales, remaining stock, historical sales
      velocity, food availability, active rescue listings & time remaining before canteen close
    - Supports controlled strategy experiments ('adaptive_bayesian', 'urgent_short_window', 'standard_45m')
    """

    CANTEEN_CLOSE_HOUR = 19
    SERVICE_START_HOUR = 8
    MIN_SAMPLES_FOR_ML = 50
    MIN_MINORITY_CLASS_FOR_ML = 8
    STRATEGY_VARIANTS = ["adaptive_bayesian", "urgent_short_window", "standard_45m"]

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

    def _historical_stats(self) -> Dict[str, Any]:
        rows = query_db("""
            SELECT ro.id, ro.food_id, ro.original_price, ro.rescue_price,
                   ro.recommended_window_minutes, ro.offer_status,
                   ro.quantity_claimed, ro.quantity_available, ro.strategy_variant,
                   ro.created_at, f.category_id, f.rating
            FROM food_rescue_offers ro
            LEFT JOIN food_items f ON ro.food_id = f.id
            WHERE ro.offer_status IN ('CLAIMED', 'EXPIRED')
            ORDER BY ro.created_at ASC, ro.id ASC
        """) or []

        by_food: Dict[int, Dict[str, float]] = {}
        claimed_offers = 0
        expired_offers = 0
        for r in rows:
            fid = int(r["food_id"])
            b = by_food.setdefault(fid, {"claimed": 0.0, "total": 0.0})
            is_claimed = (r["offer_status"] == "CLAIMED") or int(r.get("quantity_claimed") or 0) > 0
            if is_claimed:
                claimed_offers += 1
            else:
                expired_offers += 1
            claimed = float(r.get("quantity_claimed") or (1 if is_claimed else 0))
            avail = float(r.get("quantity_available") or 0)
            b["claimed"] += claimed
            b["total"] += max(1.0, claimed + avail)

        per_food = {
            fid: {"claim_rate": round((v["claimed"] + 2.0) / (v["total"] + 3.0), 3), "samples": int(v["total"])}
            for fid, v in by_food.items()
        }
        minority_cnt = min(claimed_offers, expired_offers)
        ml_justified = bool(
            len(rows) >= self.MIN_SAMPLES_FOR_ML and minority_cnt >= self.MIN_MINORITY_CLASS_FOR_ML
        )
        return {
            "finalized_rows": rows,
            "per_food": per_food,
            "claimed_offers": claimed_offers,
            "expired_offers": expired_offers,
            "ml_justified": ml_justified,
        }

    def _fit_or_check_claim_ml_model(
        self,
        hist_bundle: Dict[str, Any],
    ) -> Tuple[Optional[LogisticRegression], Dict[str, Any]]:
        rows = hist_bundle["finalized_rows"]
        n_tot = len(rows)
        if not hist_bundle["ml_justified"]:
            return None, {
                "is_ml_trained": False,
                "model_mode": "rule_based_beta_binomial",
                "model_label": "Rule-Based Empirical Posterior + Context Boosts",
                "finalized_samples": n_tot,
                "claimed_samples": hist_bundle["claimed_offers"],
                "expired_samples": hist_bundle["expired_offers"],
                "ml_threshold": self.MIN_SAMPLES_FOR_ML,
                "reason": (
                    f"Insufficient labelled rescue offers for ML ({n_tot}/{self.MIN_SAMPLES_FOR_ML} required, "
                    f"minority={min(hist_bundle['claimed_offers'], hist_bundle['expired_offers'])}/"
                    f"{self.MIN_MINORITY_CLASS_FOR_ML}); retaining transparent rule-based estimator."
                ),
            }

        feats = []
        targets = []
        per_food = hist_bundle["per_food"]
        for r in rows:
            dt = self._parse_dt(r.get("created_at"))
            hr = float(dt.hour + dt.minute / 60.0) if dt else 13.0
            is_peak = 1.0 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0.0
            win_m = float(r.get("recommended_window_minutes") or 45.0)
            orig_p = float(r.get("original_price") or 50.0)
            disc_p = float(r.get("rescue_price") or orig_p * 0.9)
            fid = int(r["food_id"])
            f_prior = float(per_food.get(fid, {}).get("claim_rate", 0.68))
            rating = float(r.get("rating") or 4.3)
            feats.append([orig_p, disc_p, win_m, hr, is_peak, f_prior, rating])
            targets.append(1 if (r["offer_status"] == "CLAIMED" or int(r.get("quantity_claimed") or 0) > 0) else 0)

        X = np.array(feats, dtype=float)
        y = np.array(targets, dtype=int)
        split = max(35, int(len(X) * 0.80))
        if split >= len(X):
            split = len(X) - 5
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
            return None, {
                "is_ml_trained": False,
                "model_mode": "rule_based_beta_binomial",
                "model_label": "Rule-Based Empirical Posterior + Context Boosts",
                "finalized_samples": n_tot,
                "ml_threshold": self.MIN_SAMPLES_FOR_ML,
                "reason": "Chronological split lacks class diversity; retaining rule-based fallback.",
            }

        lr = LogisticRegression(C=1.5, max_iter=600, class_weight="balanced", random_state=42)
        lr.fit(X_tr, y_tr)
        te_probs = lr.predict_proba(X_te)[:, 1]
        te_preds = (te_probs >= 0.5).astype(int)
        acc = round(float(accuracy_score(y_te, te_preds)), 3)
        try:
            auc = round(float(roc_auc_score(y_te, te_probs)), 3)
        except Exception:
            auc = None

        prod_lr = LogisticRegression(C=1.5, max_iter=600, class_weight="balanced", random_state=42)
        prod_lr.fit(X, y)
        return prod_lr, {
            "is_ml_trained": True,
            "model_mode": "supervised_logistic_regression",
            "model_label": "Chronologically Validated LogisticRegression Classifier",
            "finalized_samples": n_tot,
            "claimed_samples": hist_bundle["claimed_offers"],
            "expired_samples": hist_bundle["expired_offers"],
            "ml_threshold": self.MIN_SAMPLES_FOR_ML,
            "holdout_test_samples": int(len(y_te)),
            "holdout_accuracy": acc,
            "holdout_roc_auc": auc,
            "reason": f"Supervised classifier trained on {n_tot} finalized rescue offers (chronological test Acc={acc}, AUC={auc}).",
        }

    def get_claim_model_status(self) -> Dict[str, Any]:
        """Exposes explicit ML vs. rule-based claim model status for dashboards & audits."""
        hist_bundle = self._historical_stats()
        _, status = self._fit_or_check_claim_ml_model(hist_bundle)
        return status

    def _assign_strategy_variant(self, food_id: int) -> str:
        """Deterministically rotates controlled offer strategies across incoming rescue meals."""
        cnt_row = query_db("SELECT COUNT(id) as c FROM food_rescue_offers", one=True)
        idx = (int((cnt_row or {}).get("c") or 0) + int(food_id)) % len(self.STRATEGY_VARIANTS)
        return self.STRATEGY_VARIANTS[idx]

    def evaluate_rescue_offer_timing(
        self,
        food_id: int,
        now: Optional[datetime.datetime] = None,
        strategy_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        now_dt = now or datetime.datetime.now()
        food = query_db("SELECT * FROM food_items WHERE id = %s", (food_id,), one=True) or {}
        hist_bundle = self._historical_stats()
        per_food = hist_bundle["per_food"]
        hist = per_food.get(int(food_id), {"claim_rate": 0.68, "samples": 0})

        crowd = crowd_predictor.get_current_crowd_status()
        crowd_lvl = crowd.get("crowd_level", "MEDIUM")
        crowd_boost = {"VERY HIGH": 0.16, "HIGH": 0.10, "MEDIUM": 0.0, "LOW": -0.14}.get(crowd_lvl, 0.0)

        close_dt = now_dt.replace(hour=self.CANTEEN_CLOSE_HOUR, minute=0, second=0, microsecond=0)
        mins_to_close = max(15, int((close_dt - now_dt).total_seconds() // 60)) if now_dt.hour < self.CANTEEN_CLOSE_HOUR else 30

        rating = float(food.get("rating") or 4.5)
        rating_boost = 0.06 if rating >= 4.7 else 0.0
        time_penalty = -0.15 if mins_to_close < 45 else (-0.06 if mins_to_close < 90 else 0.0)
        prep_mins = float(food.get("prep_time_minutes") or 8)

        variant = strategy_override or self._assign_strategy_variant(food_id)
        cid = int(food.get("category_id") or 2)

        # Offer timing window adapts cleanly to perishability (category), crowd density & remaining hours
        if variant == "standard_45m":
            rec_window = min(45, mins_to_close)
        elif variant == "urgent_short_window":
            rec_window = min(30, mins_to_close)
        else:
            base_w = 30 if cid in [1, 2, 4] else 45
            if crowd_lvl in ("LOW",):
                base_w += 15
            rec_window = min(base_w, mins_to_close)
        rec_window = max(20, int(rec_window))

        ml_clf, model_status = self._fit_or_check_claim_ml_model(hist_bundle)
        rule_prob = hist["claim_rate"] + crowd_boost + rating_boost + time_penalty

        if ml_clf is not None:
            orig_p = float(food.get("price") or 50.0)
            disc_p = round(orig_p * 0.90, 2)
            hr = float(now_dt.hour + now_dt.minute / 60.0)
            is_pk = 1.0 if (12.0 <= hr < 14.0 or 16.5 <= hr <= 18.0) else 0.0
            vec = np.array([[orig_p, disc_p, float(rec_window), hr, is_pk, float(hist["claim_rate"]), rating]])
            claim_prob = float(ml_clf.predict_proba(vec)[0, 1])
        else:
            claim_prob = rule_prob

        claim_prob = max(0.15, min(0.96, claim_prob))

        if crowd_lvl in ("VERY HIGH", "HIGH"):
            timing_advice = f"[{variant}] Release immediately upon staff safety check: peak rush boosts claim rate."
        elif mins_to_close < 60:
            timing_advice = f"[{variant}] End-of-day window ({mins_to_close}m before close): verify safety & notify students urgently."
        else:
            timing_advice = f"[{variant}] Standard counter flow: {rec_window}m freshness window recommended post safety check."

        return {
            "food_id": int(food_id),
            "predicted_claim_prob": round(claim_prob, 3),
            "recommended_window_minutes": rec_window,
            "strategy_variant": variant,
            "is_ml_trained": model_status["is_ml_trained"],
            "model_mode": model_status["model_mode"],
            "model_label": model_status["model_label"],
            "model_reason": model_status["reason"],
            "ml_sample_threshold": self.MIN_SAMPLES_FOR_ML,
            "finalized_samples_available": len(hist_bundle["finalized_rows"]),
            "rule_components": {
                "historical_food_prior": hist["claim_rate"],
                "crowd_adjustment": crowd_boost,
                "rating_adjustment": rating_boost,
                "closing_window_adjustment": time_penalty,
            },
            "crowd_context": crowd_lvl,
            "mins_to_close": mins_to_close,
            "prep_time_saved_mins": int(prep_mins),
            "historical_claim_rate": hist["claim_rate"],
            "timing_advice": timing_advice,
        }

    def get_strategy_experiment_results(self) -> List[Dict[str, Any]]:
        """Summarizes A/B strategy experiment conversion, expiry, unclaimed & rescued portions."""
        rows = query_db("""
            SELECT COALESCE(ro.strategy_variant, 'adaptive_bayesian') as strategy,
                   COUNT(ro.id) as offers_created,
                   COUNT(CASE WHEN ro.safety_verified = 1 AND ro.offer_status IN ('AVAILABLE','CLAIMED','EXPIRED') THEN 1 END) as published_count,
                   COUNT(CASE WHEN ro.offer_status = 'CLAIMED' OR ro.quantity_claimed > 0 THEN 1 END) as claimed_count,
                   COUNT(CASE WHEN ro.offer_status = 'EXPIRED' THEN 1 END) as expired_count,
                   COALESCE(SUM(ro.quantity_claimed), 0) as portions_rescued,
                   COALESCE(SUM(CASE WHEN ro.offer_status IN ('EXPIRED','AVAILABLE') THEN ro.quantity_available ELSE 0 END), 0) as unclaimed_portions
            FROM food_rescue_offers ro
            GROUP BY COALESCE(ro.strategy_variant, 'adaptive_bayesian')
            ORDER BY offers_created DESC
        """) or []
        out = []
        for r in rows:
            tot = int(r["offers_created"] or 0)
            pub = int(r["published_count"] or 0)
            clm = int(r["claimed_count"] or 0)
            exp = int(r["expired_count"] or 0)
            portions = int(r["portions_rescued"] or 0)
            unclm = int(r["unclaimed_portions"] or 0)
            denom = max(pub, tot)
            out.append({
                "strategy": r["strategy"],
                "offers_created": tot,
                "published_count": pub,
                "claimed_count": clm,
                "expired_count": exp,
                "conversion_rate_pct": round((clm / denom) * 100.0, 1) if denom > 0 else 0.0,
                "expiry_rate_pct": round((exp / denom) * 100.0, 1) if denom > 0 else 0.0,
                "portions_rescued": portions,
                "unclaimed_portions": unclm,
                "kg_saved": round(portions * 0.35, 2),
            })
        return out

    def _get_today_sales_and_hist_velocity(self, today: datetime.date) -> Tuple[Dict[int, int], Dict[int, float]]:
        """Fetches actual sales today and historical daily consumption per food item safely across DB engines."""
        rows = query_db("""
            SELECT oi.food_id, oi.quantity, o.created_at
            FROM orders o
            JOIN order_items oi ON o.id = oi.order_id
            WHERE o.order_status != 'CANCELLED'
        """) or []

        today_sales: Dict[int, int] = {}
        hist_totals: Dict[int, int] = {}
        hist_dates = set()
        today_str = today.strftime("%Y-%m-%d")

        for r in rows:
            fid = int(r["food_id"])
            qty = int(r.get("quantity") or 0)
            dt = self._parse_dt(r.get("created_at"))
            dt_str = dt.strftime("%Y-%m-%d") if dt else today_str
            if dt_str == today_str:
                today_sales[fid] = today_sales.get(fid, 0) + qty
            else:
                hist_totals[fid] = hist_totals.get(fid, 0) + qty
                hist_dates.add(dt_str)

        hist_days = max(1, len(hist_dates))
        hist_velocity = {fid: round(tot / hist_days, 2) for fid, tot in hist_totals.items()}
        return today_sales, hist_velocity

    def get_proactive_surplus_recommendations(self, now: Optional[datetime.datetime] = None) -> List[Dict[str, Any]]:
        """
        Surplus detection combining:
        - Predicted daily demand (demand_predictor)
        - Actual sales recorded so far today
        - Remaining portions in kitchen stock & food availability (is_available=1)
        - Historical consumption velocity per operating day
        - Time remaining before canteen close / end-of-day expiry
        Excludes foods already listed in active rescue offers to avoid double-triggering.
        """
        now_dt = now or datetime.datetime.now()
        today = now_dt.date()
        try:
            today_preds = demand_predictor.predict_daily_demand(today) or []
        except Exception:
            food_rows = query_db("SELECT id, name, stock_quantity FROM food_items WHERE is_available = 1") or []
            today_preds = [
                {"food_id": f["id"], "food_name": f["name"], "current_stock": f["stock_quantity"], "predicted_demand": 10}
                for f in food_rows
            ]
        today_sales, hist_velocity = self._get_today_sales_and_hist_velocity(today)

        active_rescue_rows = query_db("""
            SELECT DISTINCT food_id
            FROM food_rescue_offers
            WHERE offer_status IN ('AVAILABLE', 'PENDING_SAFETY_CHECK')
        """) or []
        already_active_fids = {int(r["food_id"]) for r in active_rescue_rows}

        food_avail_rows = query_db("SELECT id, is_available FROM food_items") or []
        avail_map = {int(r["id"]): int(r.get("is_available") or 0) for r in food_avail_rows}

        close_dt = now_dt.replace(hour=self.CANTEEN_CLOSE_HOUR, minute=0, second=0, microsecond=0)
        total_day_mins = float((self.CANTEEN_CLOSE_HOUR - self.SERVICE_START_HOUR) * 60)
        if now_dt.hour >= self.CANTEEN_CLOSE_HOUR:
            mins_to_close = 20
        elif now_dt.hour < self.SERVICE_START_HOUR:
            mins_to_close = int(total_day_mins)
        else:
            mins_to_close = max(15, int((close_dt - now_dt).total_seconds() // 60))
        day_remaining_frac = max(0.20, min(1.0, mins_to_close / total_day_mins))

        recs: List[Dict[str, Any]] = []
        for p in today_preds:
            fid = int(p["food_id"])
            if avail_map.get(fid, 0) != 1 or fid in already_active_fids:
                continue

            stock = int(p.get("current_stock") or 0)
            if stock <= 8:
                continue

            pred_daily = float(p.get("predicted_demand") or 10.0)
            hist_avg = float(hist_velocity.get(fid, pred_daily))
            sold_today = int(today_sales.get(fid, 0))

            # Expected remaining demand for the rest of today combining forecast, historical rate & actual sales
            expected_total = 0.70 * pred_daily + 0.30 * hist_avg
            remaining_from_total = max(0.0, expected_total - sold_today)
            remaining_by_clock = expected_total * day_remaining_frac
            expected_remaining_demand = round(max(1.0, min(remaining_from_total, remaining_by_clock)), 1)

            surplus_est = int(round(stock - expected_remaining_demand))
            buffer_thresh = max(8, int(round(expected_remaining_demand * 1.30)))
            if stock > buffer_thresh and surplus_est >= 2:
                timing = self.evaluate_rescue_offer_timing(fid, now=now_dt)
                urgency = "HIGH" if mins_to_close <= 90 else "MODERATE"
                surplus_risk_score = round((surplus_est * timing["predicted_claim_prob"]) + (2.0 if urgency == "HIGH" else 0.0), 2)
                recs.append({
                    "food_id": fid,
                    "food_name": p["food_name"],
                    "current_stock": stock,
                    "actual_sales_today": sold_today,
                    "hist_daily_avg": round(hist_avg, 1),
                    "predicted_daily_demand": round(pred_daily, 1),
                    "predicted_remaining_demand": int(round(expected_remaining_demand)),
                    "suggested_surplus_units": min(surplus_est, 10),
                    "mins_to_close": mins_to_close,
                    "urgency": urgency,
                    "surplus_risk_score": surplus_risk_score,
                    "predicted_claim_prob": timing["predicted_claim_prob"],
                    "recommended_window_minutes": timing["recommended_window_minutes"],
                    "strategy_variant": timing["strategy_variant"],
                    "model_mode": timing["model_mode"],
                    "recommendation": (
                        f"{timing['timing_advice']} (Stock {stock}, Sold today {sold_today}, "
                        f"Est. rem. demand ~{int(round(expected_remaining_demand))}, {mins_to_close}m to close)"
                    ),
                })

        recs.sort(key=lambda r: r["surplus_risk_score"], reverse=True)
        return recs[:6]


rescue_optimizer = RescueOptimizationEngine()

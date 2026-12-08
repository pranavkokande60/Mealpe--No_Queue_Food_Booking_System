import datetime
from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression

from database.db import query_db
from ai.crowd_prediction import crowd_predictor
from ai.demand_prediction import demand_predictor


class RescueOptimizationEngine:
    """
    MealPe 2.0 Predictive Food Rescue Optimization Engine:
    - Evaluates whether historical sample count justifies supervised ML vs Beta-Binomial Bayesian posterior
      (trains LogisticRegression only when >=50 finalized rescue offers exist)
    - Supports controlled strategy experiments ('adaptive_bayesian', 'urgent_short_window', 'standard_45m')
    - Preserves 80% cancel refund / 20% fee / 10% resale discount and strict staff safety gate
    """

    CANTEEN_CLOSE_HOUR = 19
    MIN_SAMPLES_FOR_ML = 50
    STRATEGY_VARIANTS = ["adaptive_bayesian", "urgent_short_window", "standard_45m"]

    def _historical_stats(self) -> Dict[str, Any]:
        rows = query_db("""
            SELECT id, food_id, original_price, rescue_price, recommended_window_minutes,
                   offer_status, quantity_claimed, quantity_available, strategy_variant, created_at
            FROM food_rescue_offers
            WHERE offer_status IN ('CLAIMED', 'EXPIRED')
        """) or []

        by_food: Dict[int, Dict[str, float]] = {}
        for r in rows:
            fid = int(r["food_id"])
            b = by_food.setdefault(fid, {"claimed": 0.0, "total": 0.0})
            claimed = float(r.get("quantity_claimed") or (1 if r["offer_status"] == "CLAIMED" else 0))
            avail = float(r.get("quantity_available") or 0)
            b["claimed"] += claimed
            b["total"] += max(1.0, claimed + avail)

        per_food = {
            fid: {"claim_rate": round((v["claimed"] + 2.0) / (v["total"] + 3.0), 3), "samples": int(v["total"])}
            for fid, v in by_food.items()
        }
        return {"finalized_rows": rows, "per_food": per_food, "ml_justified": len(rows) >= self.MIN_SAMPLES_FOR_ML}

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
        time_penalty = -0.15 if mins_to_close < 45 else 0.0
        prep_mins = float(food.get("prep_time_minutes") or 8)

        variant = strategy_override or self._assign_strategy_variant(food_id)
        cid = int(food.get("category_id") or 2)

        # Controlled experiment window calculation
        if variant == "standard_45m":
            rec_window = min(45, mins_to_close)
        elif variant == "urgent_short_window":
            rec_window = min(30, mins_to_close)
        else:
            base_w = 35 if cid in [1, 2, 4] else 45
            rec_window = min(base_w if crowd_lvl in ("HIGH", "VERY HIGH") else base_w + 15, mins_to_close)
        rec_window = max(20, int(rec_window))

        # Only fit a trained LogisticRegression classifier if finalized sample size >= 50
        model_mode = "beta_binomial_bayesian_empirical"
        if hist_bundle["ml_justified"]:
            try:
                f_rows = hist_bundle["finalized_rows"]
                X_r = np.array([[float(r["original_price"]), float(r.get("recommended_window_minutes") or 45)] for r in f_rows])
                y_r = np.array([1 if r["offer_status"] == "CLAIMED" else 0 for r in f_rows])
                if len(set(y_r)) == 2:
                    lr = LogisticRegression(random_state=42)
                    lr.fit(X_r, y_r)
                    claim_prob = float(lr.predict_proba([[float(food.get("price") or 50), float(rec_window)]])[0, 1])
                    model_mode = "supervised_logistic_regression"
                else:
                    claim_prob = hist["claim_rate"] + crowd_boost + rating_boost + time_penalty
            except Exception:
                claim_prob = hist["claim_rate"] + crowd_boost + rating_boost + time_penalty
        else:
            claim_prob = hist["claim_rate"] + crowd_boost + rating_boost + time_penalty

        claim_prob = max(0.15, min(0.96, claim_prob))

        if crowd_lvl in ("VERY HIGH", "HIGH"):
            timing_advice = f"[{variant}] Release immediately upon staff safety check: peak rush maximizes rescue claim rate."
        elif mins_to_close < 60:
            timing_advice = f"[{variant}] End-of-day window ({mins_to_close}m remaining): verify safety & broadcast promptly."
        else:
            timing_advice = f"[{variant}] Off-peak crowd: {rec_window}m freshness window recommended after safety verification."

        return {
            "food_id": int(food_id),
            "predicted_claim_prob": round(claim_prob, 3),
            "recommended_window_minutes": rec_window,
            "strategy_variant": variant,
            "model_mode": model_mode,
            "ml_sample_threshold": self.MIN_SAMPLES_FOR_ML,
            "finalized_samples_available": len(hist_bundle["finalized_rows"]),
            "crowd_context": crowd_lvl,
            "mins_to_close": mins_to_close,
            "prep_time_saved_mins": int(prep_mins),
            "historical_claim_rate": hist["claim_rate"],
            "timing_advice": timing_advice,
        }

    def get_strategy_experiment_results(self) -> List[Dict[str, Any]]:
        """Summarizes A/B strategy experiment conversion, expiry, and portions rescued."""
        rows = query_db("""
            SELECT COALESCE(strategy_variant, 'adaptive_bayesian') as strategy,
                   COUNT(id) as offers_created,
                   COUNT(CASE WHEN offer_status = 'CLAIMED' THEN 1 END) as claimed_count,
                   COUNT(CASE WHEN offer_status = 'EXPIRED' THEN 1 END) as expired_count,
                   COALESCE(SUM(quantity_claimed), 0) as portions_rescued
            FROM food_rescue_offers
            GROUP BY COALESCE(strategy_variant, 'adaptive_bayesian')
            ORDER BY offers_created DESC
        """) or []
        out = []
        for r in rows:
            tot = int(r["offers_created"] or 0)
            clm = int(r["claimed_count"] or 0)
            exp = int(r["expired_count"] or 0)
            portions = int(r["portions_rescued"] or 0)
            out.append({
                "strategy": r["strategy"],
                "offers_created": tot,
                "claimed_count": clm,
                "expired_count": exp,
                "conversion_rate_pct": round((clm / tot) * 100.0, 1) if tot > 0 else 0.0,
                "expiry_rate_pct": round((exp / tot) * 100.0, 1) if tot > 0 else 0.0,
                "portions_rescued": portions,
                "kg_saved": round(portions * 0.35, 2),
            })
        return out

    def get_proactive_surplus_recommendations(self) -> List[Dict[str, Any]]:
        today_preds = demand_predictor.predict_daily_demand(datetime.date.today())
        recs: List[Dict[str, Any]] = []
        now = datetime.datetime.now()

        for p in today_preds:
            stock = int(p.get("current_stock") or 0)
            pred = int(p.get("predicted_demand") or 10)
            if stock > max(12, int(pred * 1.35)):
                timing = self.evaluate_rescue_offer_timing(p["food_id"], now=now)
                surplus = stock - pred
                recs.append({
                    "food_id": p["food_id"],
                    "food_name": p["food_name"],
                    "current_stock": stock,
                    "predicted_remaining_demand": pred,
                    "suggested_surplus_units": min(surplus, 10),
                    "predicted_claim_prob": timing["predicted_claim_prob"],
                    "recommended_window_minutes": timing["recommended_window_minutes"],
                    "strategy_variant": timing["strategy_variant"],
                    "recommendation": timing["timing_advice"],
                })
        return recs[:6]


rescue_optimizer = RescueOptimizationEngine()

import datetime
from typing import Dict, List, Any, Optional
from database.db import query_db
from ai.crowd_prediction import crowd_predictor
from ai.demand_prediction import demand_predictor


class RescueOptimizationEngine:
    """
    Predictive Food Rescue Optimization Engine:
    - Recommends optimal offer timing and expiry duration based on remaining canteen hours,
      current crowd density, dish demand popularity, and historical rescue conversion rates.
    - Predicts probability of peer rescue claim before expiry.
    - Surfaces proactive surplus meal candidates for authorized kitchen staff review.
    NOTE: Never auto-determines food safety via ML; staff confirmation is always required.
    """

    CANTEEN_CLOSE_HOUR = 19  # 7:00 PM

    def _historical_conversion_by_food(self) -> Dict[int, Dict[str, float]]:
        rows = query_db("""
            SELECT food_id,
                   COUNT(id) as total_offers,
                   COALESCE(SUM(quantity_claimed), 0) as total_claimed,
                   COALESCE(SUM(quantity_available + quantity_claimed), 0) as total_qty
            FROM food_rescue_offers
            WHERE offer_status IN ('CLAIMED', 'EXPIRED', 'AVAILABLE')
            GROUP BY food_id
        """) or []
        stats: Dict[int, Dict[str, float]] = {}
        for r in rows:
            total_q = float(r["total_qty"] or 0)
            claimed_q = float(r["total_claimed"] or 0)
            # Laplace-smoothed historical claim probability
            prob = (claimed_q + 2.0) / (total_q + 3.0)
            stats[int(r["food_id"])] = {
                "total_offers": int(r["total_offers"] or 0),
                "claim_rate": round(prob, 3),
            }
        return stats

    def evaluate_rescue_offer_timing(
        self,
        food_id: int,
        now: Optional[datetime.datetime] = None,
    ) -> Dict[str, Any]:
        """
        Computes predicted peer claim probability, optimal offer duration (minutes),
        and operational release advice for a surplus meal.
        """
        now_dt = now or datetime.datetime.now()
        food = query_db("SELECT * FROM food_items WHERE id = %s", (food_id,), one=True) or {}
        hist_map = self._historical_conversion_by_food()
        hist = hist_map.get(int(food_id), {"total_offers": 0, "claim_rate": 0.68})

        crowd = crowd_predictor.get_current_crowd_status()
        crowd_lvl = crowd.get("crowd_level", "MEDIUM")
        crowd_boost = {"VERY HIGH": 0.16, "HIGH": 0.10, "MEDIUM": 0.0, "LOW": -0.14}.get(crowd_lvl, 0.0)

        # Remaining minutes until canteen closes
        close_dt = now_dt.replace(hour=self.CANTEEN_CLOSE_HOUR, minute=0, second=0, microsecond=0)
        mins_to_close = max(15, int((close_dt - now_dt).total_seconds() // 60)) if now_dt.hour < self.CANTEEN_CLOSE_HOUR else 30

        rating = float(food.get("rating") or 4.5)
        rating_boost = 0.06 if rating >= 4.7 else 0.0
        time_penalty = -0.15 if mins_to_close < 45 else 0.0

        claim_prob = max(0.15, min(0.96, hist["claim_rate"] + crowd_boost + rating_boost + time_penalty))

        # Perishable snacks & hot beverages sell best with tighter freshness windows
        cid = int(food.get("category_id") or 2)
        base_window = 35 if cid in [1, 2, 4] else 45
        if crowd_lvl in ("VERY HIGH", "HIGH"):
            rec_window = min(base_window, mins_to_close)
            timing_advice = "Release immediately once staff confirms safety: high footfall supports rapid rescue claim."
        elif mins_to_close < 60:
            rec_window = min(30, mins_to_close)
            timing_advice = f"Urgent end-of-day window ({mins_to_close}m to close): verify safety & broadcast immediately."
        else:
            rec_window = min(60, base_window + 15, mins_to_close)
            timing_advice = "Off-peak crowd: allow extended 50-60 min freshness window (if cold/dry hold safe) for optimal pickup."

        rec_window = max(20, int(rec_window))
        return {
            "food_id": int(food_id),
            "predicted_claim_prob": round(claim_prob, 3),
            "recommended_window_minutes": rec_window,
            "crowd_context": crowd_lvl,
            "mins_to_close": mins_to_close,
            "historical_claim_rate": hist["claim_rate"],
            "timing_advice": timing_advice,
        }

    def get_proactive_surplus_recommendations(self) -> List[Dict[str, Any]]:
        """
        Identifies prepared items whose current stock significantly exceeds remaining daily demand,
        recommending proactive kitchen-staff safety checks before food spoils.
        """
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
                    "recommendation": timing["timing_advice"],
                })
        return recs[:6]


rescue_optimizer = RescueOptimizationEngine()

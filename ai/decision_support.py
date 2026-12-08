import datetime
from typing import Dict, List, Any, Optional
from database.db import query_db, execute_db
from ai.demand_prediction import demand_predictor
from ai.crowd_prediction import crowd_predictor
from ai.prep_time_prediction import prep_time_predictor
from ai.rescue_optimizer import rescue_optimizer
from ai.feedback_analysis import feedback_analyzer
from services.inventory_service import inventory_service


class AIDecisionSupportEngine:
    """
    MealPe 2.0 Unified AI Decision Support Layer:
    Synthesizes signals from Demand, Crowd, Inventory, Kitchen Queue, Food Rescue & ABSA Sentiment
    into human-reviewable operational recommendations stored in `ai_decisions`.
    Never executes irreversible actions automatically; authorized staff/admin Approve or Reject.
    """

    def generate_and_sync_recommendations(self, target_date: Optional[datetime.date] = None) -> List[Dict[str, Any]]:
        tgt = target_date or (datetime.date.today() + datetime.timedelta(days=1))
        dt_str = tgt.strftime("%Y-%m-%d")
        today_str = datetime.date.today().strftime("%Y-%m-%d")

        candidates: List[Dict[str, Any]] = []

        # 1. Demand Forecasting Signal -> Additional Food Preparation
        prep_plan = demand_predictor.generate_kitchen_prep_plan(tgt)
        for p in prep_plan.get("items_needing_prep", [])[:3]:
            candidates.append({
                "decision_key": f"PREP:{dt_str}:{p['food_id']}",
                "category": "DEMAND_PREP",
                "title": f"Prep +{p['recommended_prep_qty']} {p['food_name']} ({dt_str})",
                "recommendation_text": p["prep_action"],
                "explanation": p["explanation"],
                "confidence": float(p.get("confidence") or 0.8),
                "source_models": "DemandPredictionEngine",
            })

        # 2. Inventory Forecast Signal -> Reorder Warning
        inv = inventory_service.get_all_inventory_with_ai_insights()
        for rec in inv.get("ai_recommendations", [])[:3]:
            candidates.append({
                "decision_key": f"INV:{today_str}:{rec['item_name'][:40]}",
                "category": "INVENTORY_REORDER",
                "title": f"{rec['priority']} Inventory Action: {rec['item_name']}",
                "recommendation_text": rec["text"],
                "explanation": f"Lead-time & statistical safety stock triggered (reorder by {rec.get('reorder_by')})",
                "confidence": 0.90 if rec["priority"] == "HIGH" else 0.82,
                "source_models": "DemandPredictionEngine + InventoryService",
            })

        # 3. Crowd Forecast & Surge Signal -> Admin Overcrowding Warning
        crowd_warn = crowd_predictor.get_peak_warnings(datetime.date.today())
        for w in crowd_warn.get("warnings", [])[:2]:
            candidates.append({
                "decision_key": f"CROWD:{today_str}:{w[:40]}",
                "category": "CROWD_SURGE",
                "title": "Upcoming Crowd Surge / Peak Alert",
                "recommendation_text": w,
                "explanation": "Calibrated 30-min occupancy + live order & seat booking velocity",
                "confidence": 0.86,
                "source_models": "CrowdPredictionEngine",
            })

        # 4. Kitchen Prep & Delay Signal -> Queue Load / ETA Warning
        q_status = prep_time_predictor.get_queue_status_and_recommendations()
        if q_status.get("at_risk_orders") or q_status.get("congestion_level") in ("MODERATE", "HIGH"):
            candidates.append({
                "decision_key": f"QUEUE:{today_str}:{q_status['congestion_level']}",
                "category": "KITCHEN_QUEUE",
                "title": f"Kitchen Workload {q_status['congestion_level']} ({q_status['active_orders_count']} queued)",
                "recommendation_text": q_status["recommendation"],
                "explanation": f"Queue ETA ~{q_status['est_queue_wait_mins']} mins across parallel kitchen stations",
                "confidence": 0.88,
                "source_models": "PrepTimePredictionEngine",
            })

        # 5. Food Rescue Opportunity -> Staff Safety Review Prompt
        surplus = rescue_optimizer.get_proactive_surplus_recommendations()
        for s in surplus[:2]:
            candidates.append({
                "decision_key": f"RESCUE:{today_str}:{s['food_id']}",
                "category": "FOOD_RESCUE",
                "title": f"Surplus Rescue Opportunity: {s['food_name']}",
                "recommendation_text": (
                    f"Stock ({s['current_stock']}) exceeds remaining demand ({s['predicted_remaining_demand']}). "
                    f"Run staff safety check to offer {s['suggested_surplus_units']} portions at 10% Rescue off "
                    f"(claim prob {int(s['predicted_claim_prob'] * 100)}%)."
                ),
                "explanation": s["recommendation"],
                "confidence": float(s["predicted_claim_prob"]),
                "source_models": "DemandPredictionEngine + RescueOptimizationEngine",
            })

        # 6. Negative Customer Feedback -> Dish / Operational Quality Audit
        fb = feedback_analyzer.get_feedback_analytics()
        for dd in fb.get("declining_dishes", [])[:2]:
            candidates.append({
                "decision_key": f"FEEDBACK:{today_str}:{dd['food_id']}",
                "category": "QUALITY_AUDIT",
                "title": f"Quality Review Needed: {dd['food_name']}",
                "recommendation_text": (
                    f"{dd['food_name']} received avg rating {dd['avg_rating']}/5 across {dd['reviews']} reviews "
                    f"({dd['negative_reviews']} negative). Review kitchen batch consistency."
                ),
                "explanation": "Aspect-Based Sentiment NLP linked review -> order_items",
                "confidence": 0.85,
                "source_models": "FeedbackAnalysisEngine",
            })

        # Persist newly surfaced recommendations without duplicating existing decision_key rows
        for c in candidates:
            existing = query_db("SELECT id FROM ai_decisions WHERE decision_key = %s", (c["decision_key"],), one=True)
            if not existing:
                execute_db("""
                    INSERT INTO ai_decisions
                    (decision_key, category, title, recommendation_text, explanation, confidence, source_models, status, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'PENDING', NOW())
                """, (
                    c["decision_key"], c["category"], c["title"], c["recommendation_text"],
                    c["explanation"], c["confidence"], c["source_models"],
                ))

        return query_db("SELECT * FROM ai_decisions ORDER BY CASE WHEN status = 'PENDING' THEN 0 ELSE 1 END, created_at DESC LIMIT 25") or []

    def review_decision(
        self,
        decision_id: int,
        reviewer_user_id: int,
        action: str,
        review_notes: Optional[str] = None,
        outcome_notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Authorized staff/admin approval or rejection of an AI recommendation."""
        user = query_db("SELECT id, role, name FROM users WHERE id = %s", (reviewer_user_id,), one=True)
        if not user or user.get("role") not in ("admin", "staff"):
            raise PermissionError("Only authorized admin or kitchen staff can approve/reject AI decisions.")

        new_status = "APPROVED" if action.lower() == "approve" else "REJECTED"
        dec = query_db("SELECT * FROM ai_decisions WHERE id = %s", (decision_id,), one=True)
        if not dec:
            raise ValueError("Decision recommendation not found.")

        execute_db("""
            UPDATE ai_decisions
            SET status = %s,
                reviewed_by = %s,
                reviewed_at = NOW(),
                review_notes = COALESCE(%s, review_notes),
                outcome_notes = COALESCE(%s, outcome_notes)
            WHERE id = %s
        """, (new_status, reviewer_user_id, review_notes, outcome_notes, decision_id))

        return {"success": True, "decision_id": decision_id, "status": new_status, "reviewed_by": user["name"]}

    def get_decision_stats(self) -> Dict[str, Any]:
        rows = query_db("""
            SELECT status, COUNT(id) as cnt FROM ai_decisions GROUP BY status
        """) or []
        counts = {r["status"]: int(r["cnt"]) for r in rows}
        return {
            "pending": counts.get("PENDING", 0),
            "approved": counts.get("APPROVED", 0),
            "rejected": counts.get("REJECTED", 0),
            "total": sum(counts.values()),
        }


decision_support = AIDecisionSupportEngine()

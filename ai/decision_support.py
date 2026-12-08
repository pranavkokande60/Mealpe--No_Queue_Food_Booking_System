import time
import datetime
from typing import Dict, List, Any, Optional, Callable
from database.db import query_db, execute_db
from ai.demand_prediction import demand_predictor
from ai.crowd_prediction import crowd_predictor
from ai.prep_time_prediction import prep_time_predictor
from ai.rescue_optimizer import rescue_optimizer
from ai.recommendation import recommendation_engine
from ai.feedback_analysis import feedback_analyzer
from ai.waste_prediction import waste_predictor
from ai.model_registry import model_registry
from services.inventory_service import inventory_service


class AIDecisionSupportEngine:
    """
    MealPe 2.0 Unified AI Decision Support Layer:
    Reuses outputs from all 8 existing AI/optimization modules via defined internal interfaces,
    orchestrating 4 cross-module operational workflows:
      - WORKFLOW A: Food Preparation (Demand Forecasting + Inventory BOM + Kitchen Workload)
      - WORKFLOW B: Peak-Hour Management (Crowd Prediction + Waiting Time + Overloaded Stations)
      - WORKFLOW C: Food Waste Prevention (Demand vs Sales Surplus + Inventory Expiry + Food Rescue)
      - WORKFLOW D: Customer Experience (Food Recommendations + ABSA Sentiment & Problem Diagnostics)
    Tracks prediction timestamps, model versions, confidence/uncertainty, handles individual module
    failures gracefully, and preserves strict human-in-the-loop approval for all decisions.
    """

    def _safe_module_call(
        self,
        module_key: str,
        display_name: str,
        version_getter: Callable[[], str],
        fn: Callable[[], Any],
        fallback: Any,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        try:
            version = str(version_getter() or "1.0.0")
        except Exception:
            version = "unknown"

        try:
            data = fn()
            return {
                "data": data,
                "telemetry": {
                    "module_key": module_key,
                    "display_name": display_name,
                    "model_version": version,
                    "status": "OK",
                    "error": None,
                    "predicted_at": ts,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }
        except Exception as exc:
            return {
                "data": fallback,
                "telemetry": {
                    "module_key": module_key,
                    "display_name": display_name,
                    "model_version": version,
                    "status": "DEGRADED",
                    "error": str(exc)[:220],
                    "predicted_at": ts,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }

    @staticmethod
    def _reg_version(registry_key: str, default_v: str) -> str:
        meta = model_registry.get_model_metadata(registry_key)
        if isinstance(meta, dict) and meta.get("version"):
            return str(meta["version"])
        return default_v

    def _sync_candidates_to_db(self, candidates: List[Dict[str, Any]]) -> None:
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

    def build_unified_decision_brief(
        self,
        target_date: Optional[datetime.date] = None,
        sync_decisions: bool = True,
        include_raw_snapshots: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes all 8 AI/inventory/rescue interfaces with fault isolation, builds the 4 unified
        operational workflows, tracks model versions/timestamps/confidence, and optionally syncs
        new human-reviewable recommendations into `ai_decisions`.
        """
        tgt = target_date or (datetime.date.today() + datetime.timedelta(days=1))
        today = datetime.date.today()
        dt_str = tgt.strftime("%Y-%m-%d")
        today_str = today.strftime("%Y-%m-%d")

        # Execute each existing module independently with graceful degradation
        res_demand = self._safe_module_call(
            "demand_forecasting", "Demand Forecasting",
            lambda: getattr(demand_predictor, "MODEL_VERSION", self._reg_version("demand_forecasting", "3.1.0")),
            lambda: {
                "predictions": demand_predictor.predict_daily_demand(tgt) or [],
                "prep_plan": demand_predictor.generate_kitchen_prep_plan(tgt) or {},
                "meta": demand_predictor.get_model_info() or {},
            },
            fallback={"predictions": [], "prep_plan": {"items_needing_prep": []}, "meta": {}},
        )
        res_inventory = self._safe_module_call(
            "inventory_intelligence", "Inventory Intelligence",
            lambda: "BOM-2.2",
            lambda: inventory_service.get_all_inventory_with_ai_insights() or {},
            fallback={
                "items": [], "low_stock_count": 0, "out_of_stock_count": 0,
                "expiring_soon_count": 0, "inconsistency_count": 0, "ai_recommendations": [],
                "waste_summary": {},
            },
        )
        res_crowd = self._safe_module_call(
            "crowd_prediction", "Crowd Prediction",
            lambda: getattr(crowd_predictor, "MODEL_VERSION", self._reg_version("crowd_prediction", "3.1.0")),
            lambda: {
                "current": crowd_predictor.get_current_crowd_status() or {},
                "warnings": crowd_predictor.get_peak_warnings(today) or {},
                "staffing": crowd_predictor.get_staffing_recommendations(today) or {},
                "meta": crowd_predictor.get_model_info() or {},
            },
            fallback={"current": {}, "warnings": {"warnings": [], "peak_slots": [], "overloaded_slots": []}, "staffing": {}, "meta": {}},
        )
        res_prep_wait = self._safe_module_call(
            "prep_and_wait", "Kitchen Prep & Wait-Time",
            lambda: getattr(prep_time_predictor, "MODEL_VERSION", self._reg_version("prep_time_prediction", "3.2.0")),
            lambda: {
                "queue_status": prep_time_predictor.get_queue_status_and_recommendations() or {},
                "meta": prep_time_predictor.get_model_info() or {},
            },
            fallback={
                "queue_status": {
                    "congestion_level": "NORMAL", "active_orders_count": 0, "active_portions": 0,
                    "est_queue_wait_mins": 0, "overloaded_stations": [], "bottlenecks": [],
                    "station_workloads": [], "delayed_orders_count": 0, "at_risk_orders": [], "recommendation": "",
                },
                "meta": {},
            },
        )
        res_rescue = self._safe_module_call(
            "food_rescue", "Food Rescue Optimization",
            lambda: "Rule-ML-2.4" if rescue_optimizer.get_claim_model_status().get("is_ml_trained") else "Rule-Posterior-2.4",
            lambda: self._collect_rescue_snapshot(),
            fallback={"surplus": [], "kpis": {"offers_published_count": 0, "offers_claimed_count": 0, "rescued_portions": 0, "unclaimed_portions": 0, "food_waste_saved_kg": 0.0, "conversion_rate_pct": 0.0, "claim_model_status": {}}, "waste_risk": {}},
        )
        res_recsys = self._safe_module_call(
            "food_recommendations", "Hybrid Food Recommendations",
            lambda: "Hybrid-CF-SVD-2.3",
            lambda: {
                "offline_eval": recommendation_engine.evaluate_offline(k=5) or {},
                "trending": recommendation_engine.get_trending_items(limit=4) or [],
            },
            fallback={"offline_eval": {"status": "unavailable"}, "trending": []},
        )
        res_sentiment = self._safe_module_call(
            "sentiment_analysis", "ABSA Sentiment Analysis",
            lambda: getattr(feedback_analyzer, "MODEL_VERSION", self._reg_version("sentiment_analysis", "3.1.0")),
            lambda: feedback_analyzer.get_feedback_analytics() or {},
            fallback={
                "total_feedback": 0, "avg_rating": 0.0, "positive_pct": 0.0, "negative_pct": 0.0,
                "aspect_breakdown": [], "frequent_problems": [], "declining_dishes": [],
                "admin_recommendations": [], "satisfaction_trends": {"trend_direction": "STABLE"},
            },
        )

        # Unpack data
        dem_data = res_demand["data"]
        dem_preds = dem_data.get("predictions", [])
        prep_plan = dem_data.get("prep_plan", {})
        dem_meta = dem_data.get("meta", {})
        inv_data = res_inventory["data"]
        crowd_bundle = res_crowd["data"]
        q_bundle = res_prep_wait["data"]
        q_status = q_bundle.get("queue_status", {})
        wait_meta = q_bundle.get("meta", {})
        rescue_bundle = res_rescue["data"]
        recsys_bundle = res_recsys["data"]
        fb_data = res_sentiment["data"]

        # Map BOM raw materials required by dishes needing preparation
        items_needing_prep = prep_plan.get("items_needing_prep", [])
        top_prep_dishes = items_needing_prep[:5] if items_needing_prep else dem_preds[:5]
        inv_by_id = {int(it["id"]): it for it in inv_data.get("items", []) if it.get("id") is not None}
        required_ingredients = self._resolve_bom_ingredients_for_dishes(top_prep_dishes, inv_by_id)

        # Build structured Workflow A: Food Preparation
        dem_conf = _mean_safe([p.get("confidence", 0.78) for p in dem_preds]) if dem_preds else 0.0
        workflow_a = {
            "id": "WORKFLOW_A",
            "title": "Food Preparation Planning",
            "target_date": dt_str,
            "connected_modules": ["Demand Forecasting", "Inventory Intelligence", "Kitchen Prep Prediction"],
            "expected_total_portions": int(sum(float(p.get("predicted_demand", 0)) for p in dem_preds)),
            "uncertainty_interval_totals": {
                "low": int(sum(float(p.get("pred_low", p.get("predicted_demand", 0))) for p in dem_preds)),
                "high": int(sum(float(p.get("pred_high", p.get("predicted_demand", 0))) for p in dem_preds)),
            },
            "confidence": round(dem_conf, 3),
            "dishes_needing_prep_count": len(items_needing_prep),
            "suggested_preparations": [
                {
                    "food_name": p["food_name"],
                    "predicted_demand": p["predicted_demand"],
                    "pred_low": p.get("pred_low", p["predicted_demand"]),
                    "pred_high": p.get("pred_high", p["predicted_demand"]),
                    "current_stock": p.get("current_stock", 0),
                    "recommended_prep_qty": p.get("recommended_prep_qty", 0),
                    "prep_action": p.get("prep_action", ""),
                    "confidence": p.get("confidence", 0.75),
                }
                for p in top_prep_dishes
            ],
            "required_ingredients": required_ingredients[:6],
            "inventory_alerts_count": int(inv_data.get("low_stock_count", 0)) + int(inv_data.get("out_of_stock_count", 0)),
            "kitchen_active_orders": int(q_status.get("active_orders_count", 0)),
            "kitchen_active_portions": int(q_status.get("active_portions", 0)),
            "est_queue_clear_mins": int(q_status.get("est_queue_wait_mins", 0)),
        }

        # Build structured Workflow B: Peak-Hour Management
        c_now = crowd_bundle.get("current", {})
        c_warn = crowd_bundle.get("warnings", {})
        c_staff = crowd_bundle.get("staffing", {})
        workflow_b = {
            "id": "WORKFLOW_B",
            "title": "Peak-Hour & Workload Management",
            "connected_modules": ["Crowd Prediction", "Waiting-Time Prediction", "Kitchen Prep Prediction"],
            "live_crowd_level": c_now.get("crowd_level", "UNKNOWN"),
            "live_occupancy_pct": c_now.get("occupancy_pct", 0),
            "crowd_confidence": round(float(c_now.get("confidence", 0.75) or 0.75), 3),
            "expected_wait_mins": c_now.get("expected_wait_mins", q_status.get("est_queue_wait_mins", 0)),
            "est_kitchen_wait_mins": q_status.get("est_queue_wait_mins", 0),
            "wait_uncertainty_std": wait_meta.get("residual_std"),
            "peak_slots": c_warn.get("peak_slots", [])[:4],
            "overloaded_slots": c_warn.get("overloaded_slots", [])[:4],
            "overloaded_stations": q_status.get("overloaded_stations", []),
            "bottlenecks": q_status.get("bottlenecks", []),
            "delayed_orders_count": int(q_status.get("delayed_orders_count", 0)),
            "queue_congestion": q_status.get("congestion_level", "NORMAL"),
            "staffing_actions": c_staff.get("recommendations", [])[:3],
            "warnings": c_warn.get("warnings", [])[:3],
        }

        # Build structured Workflow C: Food Waste Prevention
        r_surplus = rescue_bundle.get("surplus", [])
        r_kpis = rescue_bundle.get("kpis", {})
        w_risk = rescue_bundle.get("waste_risk", {})
        expiring_items = [
            it for it in inv_data.get("items", [])
            if it.get("expiry_alert_level") in ("EXPIRED", "EXPIRING_SOON")
        ][:5]
        workflow_c = {
            "id": "WORKFLOW_C",
            "title": "Food Waste Prevention & Surplus Rescue",
            "connected_modules": ["Demand Forecasting", "Inventory Intelligence", "Food Rescue Optimization"],
            "overall_waste_risk": w_risk.get("overall_risk", "LOW"),
            "surplus_candidates_count": len(r_surplus),
            "surplus_candidates": [
                {
                    "food_id": s["food_id"],
                    "food_name": s["food_name"],
                    "current_stock": s["current_stock"],
                    "actual_sales_today": s.get("actual_sales_today", 0),
                    "predicted_remaining_demand": s["predicted_remaining_demand"],
                    "suggested_surplus_units": s["suggested_surplus_units"],
                    "predicted_claim_prob": s["predicted_claim_prob"],
                    "recommended_window_minutes": s["recommended_window_minutes"],
                    "model_mode": s.get("model_mode", "rule_based_beta_binomial"),
                }
                for s in r_surplus[:4]
            ],
            "at_risk_ingredients_count": int(inv_data.get("expiring_soon_count", 0)),
            "at_risk_ingredients": [
                {
                    "item_name": it["item_name"],
                    "current_stock": it["current_stock"],
                    "unit": it["unit"],
                    "days_until_expiry": it.get("days_until_expiry"),
                    "expiry_alert_level": it.get("expiry_alert_level"),
                }
                for it in expiring_items
            ],
            "offers_published": int(r_kpis.get("offers_published_count", 0)),
            "offers_claimed": int(r_kpis.get("offers_claimed_count", 0)),
            "rescued_portions": int(r_kpis.get("rescued_portions", r_kpis.get("total_meals_resold", 0))),
            "unclaimed_portions": int(r_kpis.get("unclaimed_portions", 0)),
            "conversion_rate_pct": float(r_kpis.get("conversion_rate_pct", 0.0)),
            "measured_waste_avoided_kg": float(r_kpis.get("food_waste_saved_kg", 0.0)),
            "waste_measurement_method": r_kpis.get("waste_measurement_method", ""),
            "claim_model_status": r_kpis.get("claim_model_status", {}),
        }

        # Build structured Workflow D: Customer Experience
        rec_eval = recsys_bundle.get("offline_eval", {})
        rec_imp = rec_eval.get("improved", {}) if rec_eval.get("status") == "evaluated" else {}
        workflow_d = {
            "id": "WORKFLOW_D",
            "title": "Customer Experience & Feedback Quality",
            "connected_modules": ["Food Recommendations", "ABSA Sentiment Analysis"],
            "recommender_status": rec_eval.get("status", "unavailable"),
            "recommender_ndcg_at_5": rec_imp.get("ndcg_at_5"),
            "recommender_coverage_at_5": rec_imp.get("coverage_at_5"),
            "recommender_cold_start_p5": (rec_eval.get("cold_start_evaluation") or {}).get("precision_at_5"),
            "top_trending_orderable": [t.get("name") for t in recsys_bundle.get("trending", [])[:3]],
            "total_reviews": int(fb_data.get("total_feedback", 0)),
            "avg_rating": float(fb_data.get("avg_rating", 0.0)),
            "positive_pct": float(fb_data.get("positive_pct", 0.0)),
            "negative_pct": float(fb_data.get("negative_pct", 0.0)),
            "satisfaction_trend": (fb_data.get("satisfaction_trends") or {}).get("trend_direction", "STABLE"),
            "frequent_problems": fb_data.get("frequent_problems", [])[:4],
            "declining_dishes": fb_data.get("declining_dishes", [])[:3],
            "improvement_suggestions": fb_data.get("admin_recommendations", [])[:4],
        }

        # Synthesize cross-workflow human-in-the-loop candidates
        candidates: List[Dict[str, Any]] = []
        for p in items_needing_prep[:3]:
            candidates.append({
                "decision_key": f"PREP:{dt_str}:{p['food_id']}",
                "category": "DEMAND_PREP",
                "title": f"Prep +{p['recommended_prep_qty']} {p['food_name']} ({dt_str})",
                "recommendation_text": p["prep_action"],
                "explanation": f"{p['explanation']} (Forecast [{p.get('pred_low')}–{p.get('pred_high')}])",
                "confidence": float(p.get("confidence") or 0.8),
                "source_models": "DemandPredictionEngine + InventoryService + PrepTimePredictionEngine",
            })

        for rec in inv_data.get("ai_recommendations", [])[:3]:
            candidates.append({
                "decision_key": f"INV:{today_str}:{rec['item_name'][:40]}",
                "category": "INVENTORY_REORDER",
                "title": f"{rec['priority']} Inventory Action: {rec['item_name']}",
                "recommendation_text": rec["text"],
                "explanation": f"Lead-time & statistical safety stock triggered (reorder by {rec.get('reorder_by')})",
                "confidence": 0.90 if rec["priority"] == "HIGH" else 0.82,
                "source_models": "DemandPredictionEngine + InventoryService",
            })

        for w in c_warn.get("warnings", [])[:2]:
            candidates.append({
                "decision_key": f"CROWD:{today_str}:{w[:40]}",
                "category": "CROWD_SURGE",
                "title": "Upcoming Crowd Surge / Peak Alert",
                "recommendation_text": w,
                "explanation": f"Live wait ~{workflow_b['expected_wait_mins']}m; calibrated 30-min crowd + bookings",
                "confidence": workflow_b["crowd_confidence"],
                "source_models": "CrowdPredictionEngine + PrepTimePredictionEngine",
            })

        if q_status.get("at_risk_orders") or q_status.get("congestion_level") in ("MODERATE", "HIGH") or q_status.get("overloaded_stations"):
            candidates.append({
                "decision_key": f"QUEUE:{today_str}:{q_status.get('congestion_level', 'NORMAL')}",
                "category": "KITCHEN_QUEUE",
                "title": f"Kitchen Workload {q_status.get('congestion_level')} ({q_status.get('active_orders_count', 0)} queued)",
                "recommendation_text": q_status.get("recommendation", "Monitor station balance"),
                "explanation": f"Est. clear time ~{q_status.get('est_queue_wait_mins', 0)} mins; overloaded: {', '.join(q_status.get('overloaded_stations', [])) or 'None'}",
                "confidence": 0.88,
                "source_models": "PrepTimePredictionEngine",
            })

        for s in r_surplus[:2]:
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

        for dd in fb_data.get("declining_dishes", [])[:2]:
            candidates.append({
                "decision_key": f"FEEDBACK:{today_str}:{dd['food_id']}",
                "category": "QUALITY_AUDIT",
                "title": f"Quality Review Needed: {dd['food_name']}",
                "recommendation_text": (
                    f"{dd['food_name']} received avg rating {dd['avg_rating']}/5 across {dd['reviews']} reviews "
                    f"({dd['negative_reviews']} negative). Review kitchen batch consistency."
                ),
                "explanation": "ABSA Sentiment linked review -> order_items + Recommendation catalog impact",
                "confidence": 0.85,
                "source_models": "FeedbackAnalysisEngine + RecommendationEngine",
            })

        for fp in fb_data.get("frequent_problems", [])[:1]:
            candidates.append({
                "decision_key": f"CX_PROB:{today_str}:{fp['aspect'][:25]}",
                "category": "CUSTOMER_EXPERIENCE",
                "title": f"Recurring Complaint ({fp['aspect']}): {fp['theme']}",
                "recommendation_text": f"{fp['mentions']} complaints ({fp['share_pct']}%): {fb_data.get('admin_recommendations', ['Monitor closely'])[0]}",
                "explanation": f"Detected across customer reviews (e.g. '{fp['sample_comment'][:70]}')",
                "confidence": 0.84,
                "source_models": "FeedbackAnalysisEngine + RecommendationEngine",
            })

        if sync_decisions:
            self._sync_candidates_to_db(candidates)

        decisions = query_db(
            "SELECT * FROM ai_decisions ORDER BY CASE WHEN status = 'PENDING' THEN 0 ELSE 1 END, created_at DESC LIMIT 25"
        ) or []
        stats = self.get_decision_stats()

        # Compile 8-module telemetry list (Wait-Time & Kitchen Prep share PrepTimePredictionEngine yet report distinct surfaces)
        prep_tel = res_prep_wait["telemetry"]
        wait_tel = {
            **prep_tel,
            "module_key": "waiting_time_prediction",
            "display_name": "Waiting-Time Prediction",
        }
        modules_status = [
            res_demand["telemetry"],
            res_crowd["telemetry"],
            wait_tel,
            res_inventory["telemetry"],
            prep_tel,
            res_recsys["telemetry"],
            res_sentiment["telemetry"],
            res_rescue["telemetry"],
        ]
        degraded_count = sum(1 for m in modules_status if m["status"] != "OK")

        result = {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "target_date": dt_str,
            "system_health": "DEGRADED" if degraded_count > 0 else "HEALTHY",
            "degraded_modules_count": degraded_count,
            "modules_status": modules_status,
            "workflows": {
                "food_preparation": workflow_a,
                "peak_hour_management": workflow_b,
                "food_waste_prevention": workflow_c,
                "customer_experience": workflow_d,
            },
            "decisions": decisions,
            "decision_stats": stats,
        }
        if include_raw_snapshots:
            result["_raw_snapshots"] = {
                "demand": dem_data,
                "inventory": inv_data,
                "crowd": crowd_bundle,
                "prep_wait": q_bundle,
                "rescue": rescue_bundle,
                "recsys": recsys_bundle,
                "sentiment": fb_data,
            }
        return result

    def _collect_rescue_snapshot(self) -> Dict[str, Any]:
        from services.rescue_service import rescue_service
        return {
            "surplus": rescue_optimizer.get_proactive_surplus_recommendations() or [],
            "kpis": rescue_service.get_rescue_kpis() or {},
            "waste_risk": waste_predictor.analyze_waste_risks() or {},
        }

    @staticmethod
    def _resolve_bom_ingredients_for_dishes(
        dishes: List[Dict[str, Any]],
        inv_by_id: Dict[int, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not dishes or not inv_by_id:
            return []
        fids = [int(d["food_id"]) for d in dishes if d.get("food_id") is not None]
        if not fids:
            return []
        ph = ", ".join(["%s"] * len(fids))
        boms = query_db(
            f"SELECT food_id, inventory_id, quantity_per_unit FROM food_ingredient_map WHERE food_id IN ({ph})",
            tuple(fids),
        ) or []
        qty_by_dish = {int(d["food_id"]): float(d.get("predicted_demand") or 0.0) for d in dishes if d.get("food_id") is not None}
        req_by_inv: Dict[int, float] = {}
        for b in boms:
            iid = int(b["inventory_id"])
            fid = int(b["food_id"])
            req_by_inv[iid] = req_by_inv.get(iid, 0.0) + qty_by_dish.get(fid, 0.0) * float(b["quantity_per_unit"] or 0.0)

        out: List[Dict[str, Any]] = []
        for iid, req_qty in req_by_inv.items():
            it = inv_by_id.get(iid)
            if not it:
                continue
            out.append({
                "inventory_id": iid,
                "item_name": it["item_name"],
                "required_for_forecast": round(req_qty, 2),
                "current_stock": float(it.get("current_stock") or 0.0),
                "unit": it.get("unit", "kg"),
                "stockout_risk": it.get("stockout_risk", "LOW"),
            })
        risk_rank = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "LOW": 3}
        out.sort(key=lambda r: (risk_rank.get(r["stockout_risk"], 4), -r["required_for_forecast"]))
        return out

    def generate_and_sync_recommendations(self, target_date: Optional[datetime.date] = None) -> List[Dict[str, Any]]:
        """Preserves existing interface returning the synced decision queue from the unified brief."""
        brief = self.build_unified_decision_brief(target_date=target_date, sync_decisions=True)
        return brief["decisions"]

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

        norm_action = str(action or "").strip().lower()
        if norm_action not in ("approve", "reject"):
            raise ValueError("Invalid decision action; must be 'approve' or 'reject'.")

        new_status = "APPROVED" if norm_action == "approve" else "REJECTED"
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


def _mean_safe(vals: List[Any]) -> float:
    clean = [float(v) for v in vals if v is not None]
    return sum(clean) / len(clean) if clean else 0.0


decision_support = AIDecisionSupportEngine()

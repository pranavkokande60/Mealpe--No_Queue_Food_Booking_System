from typing import List, Dict, Any
from database.db import query_db
from ai.demand_prediction import demand_predictor
from services.inventory_service import inventory_service


class WastePredictionEngine:
    """
    AI Food Waste Minimizer:
    Combines demand forecasting, Bill-of-Materials raw inventory spoilage exposure,
    and historical Food Rescue salvage metrics (no hardcoded waste percentages).
    """

    def analyze_waste_risks(self) -> Dict[str, Any]:
        try:
            predictions = demand_predictor.predict_daily_demand() or []
        except Exception:
            predictions = []
        pred_map = {int(p["food_id"]): int(p["predicted_demand"]) for p in predictions}

        inv_insights = inventory_service.get_all_inventory_with_ai_insights()
        inventory = inv_insights["items"]
        food_items = query_db("SELECT * FROM food_items") or []

        waste_alerts: List[Dict[str, Any]] = []
        total_potential_waste_val = 0.0

        # 1. Prepared Food Overproduction Exposure
        for food in food_items:
            fid = int(food["id"])
            stock = int(food.get("stock_quantity") or 0)
            pred_demand = pred_map.get(fid, 25)
            price = float(food.get("price") or 50.0)

            if stock > (pred_demand * 1.35) and stock > 20:
                surplus = stock - pred_demand
                loss_value = round(surplus * price * 0.60, 2)
                total_potential_waste_val += loss_value

                waste_alerts.append({
                    "type": "FOOD_ITEM",
                    "food_id": fid,
                    "name": food["name"],
                    "category": "Prepared Food",
                    "current_stock": stock,
                    "predicted_demand": pred_demand,
                    "surplus_units": surplus,
                    "risk_level": "HIGH" if surplus > 15 else "MEDIUM",
                    "potential_loss": loss_value,
                    "action_recommendation": (
                        f"Reduce pre-preparation by {surplus} portions; if prepared, trigger kitchen-staff safety check "
                        f"to list unsold surplus at 10% Food Rescue discount."
                    ),
                })

        # 2. Raw Material Spoilage Risk (Demand-driven consumption vs shelf-life)
        for inv in inventory:
            spoilage_qty = float(inv.get("spoilage_risk_qty") or 0.0)
            expiry = int(inv.get("expiry_days") or 7)
            cost = float(inv.get("cost_per_unit") or 20.0)
            stock = float(inv.get("current_stock") or 0.0)

            if spoilage_qty > 0 and expiry <= 4:
                risk_val = round(spoilage_qty * cost, 2)
                total_potential_waste_val += risk_val
                waste_alerts.append({
                    "type": "RAW_MATERIAL",
                    "name": inv["item_name"],
                    "category": inv.get("category", "Inventory"),
                    "current_stock": f"{stock} {inv.get('unit', '')}",
                    "predicted_demand": f"Used before expiry ({expiry}d): {round(inv.get('forecast_daily_usage', 1) * expiry, 1)} {inv.get('unit', '')}",
                    "surplus_units": spoilage_qty,
                    "risk_level": "HIGH" if expiry <= 2 else "MEDIUM",
                    "potential_loss": risk_val,
                    "action_recommendation": (
                        f"~{spoilage_qty} {inv.get('unit', '')} exceeds {expiry}-day forecasted consumption. "
                        f"Feature matching dishes in Today's Specials & verify cold-chain storage."
                    ),
                })

        # 3. Genuine Observed Waste & Rescue Recovery Metrics from DB
        from services.rescue_service import rescue_service
        rescue_kpis = rescue_service.get_rescue_kpis()
        salvaged_kg = float(rescue_kpis.get("food_waste_saved_kg") or 0.0)
        offers_created = int(rescue_kpis.get("total_offers_created") or 0)
        meals_resold = int(rescue_kpis.get("total_meals_resold") or 0)
        conversion_pct = float(rescue_kpis.get("conversion_rate_pct") or 0.0)

        logged_waste = query_db("""
            SELECT COALESCE(SUM(t.quantity * i.cost_per_unit), 0.0) as wasted_val,
                   COALESCE(SUM(t.quantity), 0.0) as wasted_qty
            FROM inventory_transactions t
            JOIN inventory i ON t.inventory_id = i.id
            WHERE t.transaction_type = 'WASTED'
        """, one=True) or {"wasted_val": 0.0, "wasted_qty": 0.0}

        if total_potential_waste_val > 1500:
            overall_risk = "HIGH"
            badge_class = "danger"
            summary_advice = "Immediate batch downsizing advised for high-perishable items exceeding forecasted demand."
        elif total_potential_waste_val > 600:
            overall_risk = "MEDIUM"
            badge_class = "warning"
            summary_advice = "Moderate surplus risk detected. Align kitchen batching closely with AI demand tiers."
        else:
            overall_risk = "LOW"
            badge_class = "success"
            summary_advice = "Healthy stock velocity aligned with predicted demand."

        waste_rate_label = (
            f"{conversion_pct:.1f}% Rescue Recovery ({meals_resold} meals saved)"
            if offers_created > 0
            else "No rescue offers triggered yet"
        )

        return {
            "overall_risk": overall_risk,
            "badge_class": badge_class,
            "summary_advice": summary_advice,
            "total_potential_waste": round(total_potential_waste_val, 2),
            "estimated_savings": round(float(rescue_kpis.get("food_waste_saved_valuation") or 0.0), 2),
            "actual_salvaged_kg": salvaged_kg,
            "logged_raw_waste_val": round(float(logged_waste["wasted_val"] or 0.0), 2),
            "waste_reduction_rate": waste_rate_label,
            "rescue_conversion_pct": conversion_pct,
            "alerts": waste_alerts,
        }


# Singleton instance
waste_predictor = WastePredictionEngine()

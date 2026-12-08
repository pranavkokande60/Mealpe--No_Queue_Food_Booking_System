import datetime
from typing import List, Dict, Any
from database.db import query_db, execute_db
from ai.demand_prediction import demand_predictor


class InventoryService:
    """
    Predictive Smart Inventory Management:
    - Links food items to raw material Bill-of-Materials (food_ingredient_map)
    - Computes demand-driven raw material daily usage forecasts & spoilage risk
    - Calculates lead-time-aware dynamic reorder points & purchase quantities
    - Logs ingredient consumption and wastage transactions
    """

    def _get_demand_driven_usage_map(self) -> Dict[int, float]:
        """Projects tomorrow's daily raw material consumption via demand forecast x BOM."""
        bom_rows = query_db("SELECT food_id, inventory_id, quantity_per_unit FROM food_ingredient_map") or []
        if not bom_rows:
            return {}
        preds = demand_predictor.predict_daily_demand(datetime.date.today() + datetime.timedelta(days=1))
        pred_map = {int(p["food_id"]): float(p["predicted_demand"]) for p in preds}

        usage_by_inv: Dict[int, float] = {}
        for row in bom_rows:
            fid = int(row["food_id"])
            iid = int(row["inventory_id"])
            qty_per = float(row["quantity_per_unit"] or 0.0)
            usage_by_inv[iid] = usage_by_inv.get(iid, 0.0) + pred_map.get(fid, 10.0) * qty_per
        return usage_by_inv

    def _get_historical_tx_summary(self) -> Dict[int, Dict[str, float]]:
        """Summarizes historical usage and waste logged per inventory SKU."""
        rows = query_db("""
            SELECT inventory_id,
                   COALESCE(SUM(CASE WHEN transaction_type = 'USAGE' THEN quantity ELSE 0 END), 0) as total_used,
                   COALESCE(SUM(CASE WHEN transaction_type = 'WASTED' THEN quantity ELSE 0 END), 0) as total_wasted,
                   COALESCE(SUM(CASE WHEN transaction_type = 'PURCHASE' THEN quantity ELSE 0 END), 0) as total_purchased
            FROM inventory_transactions
            GROUP BY inventory_id
        """) or []
        return {
            int(r["inventory_id"]): {
                "used": float(r["total_used"] or 0),
                "wasted": float(r["total_wasted"] or 0),
                "purchased": float(r["total_purchased"] or 0),
            }
            for r in rows
        }

    def get_all_inventory_with_ai_insights(self) -> Dict[str, Any]:
        """
        Retrieves all inventory SKUs enriched with demand-driven usage forecasts,
        days of supply, supplier lead-time reorder suggestions, and spoilage exposure.
        """
        items = query_db("SELECT * FROM inventory ORDER BY current_stock ASC") or []
        usage_map = self._get_demand_driven_usage_map()
        tx_summary = self._get_historical_tx_summary()

        low_stock_count = 0
        out_of_stock_count = 0
        overstock_count = 0
        spoilage_risk_count = 0
        total_inventory_value = 0.0
        ai_recommendations = []
        today = datetime.date.today()

        for it in items:
            iid = int(it["id"])
            stock = float(it["current_stock"])
            min_thresh = float(it["min_threshold"])
            max_cap = float(it["max_capacity"])
            cost = float(it["cost_per_unit"])
            expiry_days = int(it.get("expiry_days") or 7)
            lead_days = int(it.get("supplier_lead_days") or 2)
            total_inventory_value += stock * cost

            forecast_daily_use = round(usage_map.get(iid, max(min_thresh * 0.35, 1.5)), 2)
            days_of_supply = round(stock / forecast_daily_use, 1) if forecast_daily_use > 0 else 99.0
            # Reorder point covers supplier lead time + 1.5 day safety stock, capped by static min_threshold
            dynamic_reorder_point = round(max(min_thresh, forecast_daily_use * (lead_days + 1.5)), 1)
            # Target order covers 4 days of demand or up to max_capacity, bounded by shelf-life!
            safe_days_cover = min(4.0, max(1.5, expiry_days * 0.7))
            target_level = min(max_cap * 0.85, forecast_daily_use * (safe_days_cover + lead_days))
            recommended_order_qty = round(max(0.0, target_level - stock), 1)

            # Projected spoilage = stock that won't be consumed before expiry_days
            projected_consume_before_expiry = forecast_daily_use * expiry_days
            spoilage_risk_qty = round(max(0.0, stock - projected_consume_before_expiry), 2)

            if stock <= 0:
                status = "OUT_OF_STOCK"
                badge = "danger"
                out_of_stock_count += 1
                needed = max(round(min_thresh * 2, 1), recommended_order_qty)
                reorder_timing = "ORDER IMMEDIATELY (Emergency)"
                ai_recommendations.append({
                    "priority": "HIGH",
                    "badge": "danger",
                    "item_name": it["item_name"],
                    "recommended_qty": needed,
                    "unit": it["unit"],
                    "reorder_by": str(today),
                    "text": f"Urgent: {it['item_name']} is OUT OF STOCK. Order {needed} {it['unit']} today (lead time: {lead_days}d).",
                })
            elif stock <= dynamic_reorder_point:
                status = "LOW_STOCK"
                badge = "warning"
                low_stock_count += 1
                needed = max(1.0, recommended_order_qty)
                order_in_days = max(0, int(days_of_supply) - lead_days)
                reorder_by_dt = today + datetime.timedelta(days=order_in_days)
                reorder_timing = f"Order by {reorder_by_dt.strftime('%d %b')}"
                ai_recommendations.append({
                    "priority": "HIGH" if order_in_days == 0 else "MEDIUM",
                    "badge": "danger" if order_in_days == 0 else "warning",
                    "item_name": it["item_name"],
                    "recommended_qty": needed,
                    "unit": it["unit"],
                    "reorder_by": str(reorder_by_dt),
                    "text": (
                        f"Predictive Reorder: {it['item_name']} has {days_of_supply}d supply left "
                        f"({forecast_daily_use} {it['unit']}/day forecasted). Purchase {needed} {it['unit']} by {reorder_by_dt.strftime('%d %b')}."
                    ),
                })
            elif spoilage_risk_qty > 0 and expiry_days <= 4:
                status = "OVERSTOCK"
                badge = "info"
                overstock_count += 1
                spoilage_risk_count += 1
                reorder_timing = "Hold purchasing (Spoilage Risk)"
                ai_recommendations.append({
                    "priority": "MEDIUM",
                    "badge": "info",
                    "item_name": it["item_name"],
                    "recommended_qty": 0,
                    "unit": it["unit"],
                    "reorder_by": "Hold",
                    "text": (
                        f"Wastage Warning: ~{spoilage_risk_qty} {it['unit']} of {it['item_name']} may expire in {expiry_days}d "
                        f"at current usage ({forecast_daily_use}/day). Feature dishes using it as Chef Special."
                    ),
                })
            elif stock >= (max_cap * 0.9):
                status = "OVERSTOCK"
                badge = "info"
                overstock_count += 1
                reorder_timing = "Adequate"
            else:
                status = "IN_STOCK"
                badge = "success"
                days_until_reorder = max(1, int(max(0.0, stock - dynamic_reorder_point) / max(forecast_daily_use, 0.5)))
                reorder_timing = f"Est. {today + datetime.timedelta(days=days_until_reorder):%d %b}"

            hist = tx_summary.get(iid, {"used": 0.0, "wasted": 0.0, "purchased": 0.0})
            it["computed_status"] = status
            it["badge_class"] = badge
            it["forecast_daily_usage"] = forecast_daily_use
            it["days_of_supply"] = days_of_supply
            it["dynamic_reorder_point"] = dynamic_reorder_point
            it["recommended_reorder_qty"] = recommended_order_qty
            it["reorder_timing"] = reorder_timing
            it["spoilage_risk_qty"] = spoilage_risk_qty
            it["supplier_lead_days"] = lead_days
            it["historical_used"] = round(hist["used"], 2)
            it["historical_wasted"] = round(hist["wasted"], 2)

        return {
            "items": items,
            "total_items": len(items),
            "low_stock_count": low_stock_count,
            "out_of_stock_count": out_of_stock_count,
            "overstock_count": overstock_count,
            "spoilage_risk_count": spoilage_risk_count,
            "total_valuation": round(total_inventory_value, 2),
            "ai_recommendations": ai_recommendations,
        }

    def consume_for_order(self, cart_items: List[Dict[str, Any]], order_number: str = "") -> int:
        """
        Deducts proportional raw ingredients via food_ingredient_map when an order is placed.
        Runs inside caller's active db_transaction when invoked from order_service.
        """
        if not cart_items:
            return 0
        agg_deduct: Dict[int, float] = {}
        for it in cart_items:
            fid = int(it["id"])
            qty = float(it.get("quantity", 1))
            boms = query_db(
                "SELECT inventory_id, quantity_per_unit FROM food_ingredient_map WHERE food_id = %s",
                (fid,),
            ) or []
            for b in boms:
                iid = int(b["inventory_id"])
                agg_deduct[iid] = agg_deduct.get(iid, 0.0) + qty * float(b["quantity_per_unit"])

        for iid, total_use in agg_deduct.items():
            rounded = round(total_use, 3)
            if rounded <= 0:
                continue
            execute_db("""
                UPDATE inventory
                SET current_stock = GREATEST(0, current_stock - %s), updated_at = NOW()
                WHERE id = %s
            """, (rounded, iid))
            execute_db("""
                INSERT INTO inventory_transactions (inventory_id, transaction_type, quantity, notes, created_at)
                VALUES (%s, 'USAGE', %s, %s, NOW())
            """, (iid, rounded, f"Auto-deducted for Order #{order_number}"))
        return len(agg_deduct)

    def restock_item(self, item_id: int, quantity: float, cost_per_unit: float = None, notes: str = None) -> bool:
        """Adds stock and creates a transaction record"""
        item = query_db("SELECT * FROM inventory WHERE id = %s", (item_id,), one=True)
        if not item:
            return False

        new_stock = float(item["current_stock"]) + quantity
        execute_db("""
            UPDATE inventory
            SET current_stock = %s, updated_at = NOW()
            WHERE id = %s
        """, (new_stock, item_id))

        execute_db("""
            INSERT INTO inventory_transactions (inventory_id, transaction_type, quantity, notes, created_at)
            VALUES (%s, 'PURCHASE', %s, %s, NOW())
        """, (item_id, quantity, notes or f"Restocked {quantity} {item['unit']}"))
        return True

    def log_usage_or_waste(self, item_id: int, tx_type: str, quantity: float, notes: str = None) -> bool:
        """Deducts stock for usage or waste tracking"""
        item = query_db("SELECT * FROM inventory WHERE id = %s", (item_id,), one=True)
        if not item:
            return False

        new_stock = max(0.0, float(item["current_stock"]) - quantity)
        execute_db("""
            UPDATE inventory
            SET current_stock = %s, updated_at = NOW()
            WHERE id = %s
        """, (new_stock, item_id))

        execute_db("""
            INSERT INTO inventory_transactions (inventory_id, transaction_type, quantity, notes, created_at)
            VALUES (%s, %s, %s, %s, NOW())
        """, (item_id, tx_type, quantity, notes))
        return True


# Singleton instance
inventory_service = InventoryService()

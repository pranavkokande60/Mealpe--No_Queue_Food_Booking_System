import math
import datetime
import threading
from typing import List, Dict, Any, Tuple, Optional
from database.db import query_db, execute_db, db_transaction
from ai.demand_prediction import demand_predictor


class InventoryService:
    """
    MealPe 2.0 Predictive BOM & Statistical Inventory Optimization:
    - Projects ingredient daily consumption & variance via demand forecasts x food_ingredient_map
    - Tracks actual historical sales consumption & ledger/menu stock inconsistencies
    - Computes statistical safety stock: z * sigma_daily * sqrt(lead_days) (z = 1.65 for 95% service level)
    - Computes stockout risk, expiry alerts, waste-adjusted reorder quantities & wastage trends
    - Guarantees atomic, concurrency-safe & idempotent order deductions, restocks & cancellation restores
    """

    SERVICE_LEVEL_Z = 1.65  # 95% target in-stock service level
    VALID_WASTE_TYPES = ("WASTED", "EXPIRED", "UNUSED")
    VALID_LOG_TYPES = ("USAGE", "WASTED", "EXPIRED", "UNUSED")
    _tx_lock = threading.RLock()

    @staticmethod
    def _parse_date(val: Any) -> Optional[datetime.date]:
        if val is None:
            return None
        if isinstance(val, datetime.datetime):
            return val.date()
        if isinstance(val, datetime.date):
            return val
        try:
            return datetime.date.fromisoformat(str(val).strip()[:10])
        except ValueError:
            return None

    @staticmethod
    def _aggregate_bom_usage(items: List[Dict[str, Any]]) -> Dict[int, float]:
        """Aggregates total raw material quantities required across food items using food_ingredient_map."""
        agg: Dict[int, float] = {}
        for it in items or []:
            fid = it.get("food_id") if it.get("food_id") is not None else it.get("id")
            if fid is None:
                continue
            qty = float(it.get("quantity", 1) or 0)
            if qty <= 0:
                continue
            boms = query_db(
                "SELECT inventory_id, quantity_per_unit FROM food_ingredient_map WHERE food_id = %s",
                (int(fid),),
            ) or []
            for b in boms:
                iid = int(b["inventory_id"])
                agg[iid] = agg.get(iid, 0.0) + qty * float(b["quantity_per_unit"] or 0.0)
        return agg

    @staticmethod
    def _tx_exists(inventory_id: int, reference_key: Optional[str]) -> bool:
        if not reference_key:
            return False
        row = query_db(
            "SELECT 1 AS hit FROM inventory_transactions WHERE inventory_id = %s AND reference_key = %s LIMIT 1",
            (int(inventory_id), reference_key),
            one=True,
        )
        return row is not None

    @staticmethod
    def _compute_basic_status(stock: float, min_thresh: float, max_cap: float) -> str:
        if stock <= 0:
            return "OUT_OF_STOCK"
        if stock <= min_thresh:
            return "LOW_STOCK"
        if max_cap > 0 and stock >= (max_cap * 0.9):
            return "OVERSTOCK"
        return "IN_STOCK"

    def _sync_persisted_status(self, item_id: int) -> None:
        row = query_db(
            "SELECT current_stock, min_threshold, max_capacity FROM inventory WHERE id = %s",
            (int(item_id),),
            one=True,
        )
        if not row:
            return
        status = self._compute_basic_status(
            float(row["current_stock"] or 0.0),
            float(row["min_threshold"] or 0.0),
            float(row["max_capacity"] or 0.0),
        )
        execute_db("UPDATE inventory SET status = %s WHERE id = %s", (status, int(item_id)))

    def _get_demand_driven_usage_and_variance(self) -> Tuple[Dict[int, float], Dict[int, float]]:
        bom_rows = query_db("SELECT food_id, inventory_id, quantity_per_unit FROM food_ingredient_map") or []
        if not bom_rows:
            return {}, {}
        try:
            preds = demand_predictor.predict_daily_demand(datetime.date.today() + datetime.timedelta(days=1)) or []
        except Exception:
            return {}, {}
        pred_map = {int(p["food_id"]): float(p["predicted_demand"]) for p in preds}
        std_map = {
            int(p["food_id"]): max(
                1.0,
                (float(p.get("pred_high", p["predicted_demand"] + 2)) - float(p.get("pred_low", p["predicted_demand"]))) / 2.56,
            )
            for p in preds
        }

        usage_by_inv: Dict[int, float] = {}
        var_by_inv: Dict[int, float] = {}
        for row in bom_rows:
            fid = int(row["food_id"])
            iid = int(row["inventory_id"])
            qty_per = float(row["quantity_per_unit"] or 0.0)
            usage_by_inv[iid] = usage_by_inv.get(iid, 0.0) + pred_map.get(fid, 10.0) * qty_per
            var_by_inv[iid] = var_by_inv.get(iid, 0.0) + ((std_map.get(fid, 2.0) * qty_per) ** 2)

        sigma_by_inv = {iid: round(math.sqrt(v), 3) for iid, v in var_by_inv.items()}
        return usage_by_inv, sigma_by_inv

    def _get_actual_sales_usage(self) -> Tuple[Dict[int, Dict[str, float]], int]:
        """Connects actual non-cancelled food sales directly to recipe-based ingredient consumption."""
        rows = query_db("""
            SELECT m.inventory_id,
                   DATE(o.created_at) AS order_date,
                   SUM(oi.quantity * m.quantity_per_unit) AS used_qty
            FROM order_items oi
            JOIN orders o ON oi.order_id = o.id
            JOIN food_ingredient_map m ON oi.food_id = m.food_id
            WHERE o.order_status != 'CANCELLED'
            GROUP BY m.inventory_id, DATE(o.created_at)
        """) or []

        if not rows:
            return {}, 0

        today = datetime.date.today()
        cutoff_7d = today - datetime.timedelta(days=7)
        all_dates = set()
        agg: Dict[int, Dict[str, Any]] = {}

        for r in rows:
            iid = int(r["inventory_id"])
            qty = float(r["used_qty"] or 0.0)
            dt = self._parse_date(r.get("order_date"))
            if dt is not None:
                all_dates.add(dt)
            entry = agg.setdefault(iid, {"total_used": 0.0, "last_7d_used": 0.0, "dates": set()})
            entry["total_used"] += qty
            if dt is not None:
                entry["dates"].add(dt)
                if dt >= cutoff_7d:
                    entry["last_7d_used"] += qty

        active_days = max(1, len(all_dates))
        result: Dict[int, Dict[str, float]] = {}
        for iid, entry in agg.items():
            total_used = round(entry["total_used"], 2)
            result[iid] = {
                "total_used": total_used,
                "last_7d_used": round(entry["last_7d_used"], 2),
                "daily_rate": round(total_used / active_days, 2),
                "active_days": float(len(entry["dates"]) or 1),
            }
        return result, active_days

    def _get_historical_tx_summary(self) -> Dict[int, Dict[str, Any]]:
        rows = query_db("""
            SELECT inventory_id,
                   UPPER(COALESCE(transaction_type, '')) AS ttype,
                   SUM(quantity) AS total_qty,
                   MAX(created_at) AS max_dt
            FROM inventory_transactions
            GROUP BY inventory_id, UPPER(COALESCE(transaction_type, ''))
        """) or []
        summary: Dict[int, Dict[str, Any]] = {}
        for r in rows:
            iid = int(r["inventory_id"])
            ttype = str(r.get("ttype") or "").upper()
            qty = float(r.get("total_qty") or 0.0)
            dt = self._parse_date(r.get("max_dt"))
            entry = summary.setdefault(iid, {
                "used": 0.0,
                "restored": 0.0,
                "wasted": 0.0,
                "expired": 0.0,
                "unused": 0.0,
                "purchased": 0.0,
                "last_purchase_date": None,
            })
            if ttype == "USAGE":
                entry["used"] += qty
            elif ttype == "RESTORE":
                entry["restored"] += qty
            elif ttype == "WASTED":
                entry["wasted"] += qty
            elif ttype == "EXPIRED":
                entry["expired"] += qty
            elif ttype == "UNUSED":
                entry["unused"] += qty
            elif ttype == "PURCHASE":
                entry["purchased"] += qty
                if dt is not None and (entry["last_purchase_date"] is None or dt > entry["last_purchase_date"]):
                    entry["last_purchase_date"] = dt
        return summary

    def get_waste_analytics(self) -> Dict[str, Any]:
        """Aggregates expired, unused, and wasted ingredient trends plus purchasing recommendations."""
        rows = query_db("""
            SELECT t.inventory_id, t.transaction_type, t.quantity, t.notes, t.created_at,
                   i.item_name, i.unit, i.cost_per_unit
            FROM inventory_transactions t
            JOIN inventory i ON t.inventory_id = i.id
            WHERE t.transaction_type IN ('WASTED', 'EXPIRED', 'UNUSED')
            ORDER BY t.created_at DESC
        """) or []

        tx_summary = self._get_historical_tx_summary()
        by_type: Dict[str, Dict[str, float]] = {
            t: {"qty": 0.0, "cost": 0.0, "count": 0} for t in self.VALID_WASTE_TYPES
        }
        per_item: Dict[int, Dict[str, Any]] = {}
        daily_map: Dict[str, Dict[str, float]] = {}

        for r in rows:
            iid = int(r["inventory_id"])
            ttype = str(r["transaction_type"]).upper()
            qty = float(r["quantity"] or 0.0)
            unit_cost = float(r["cost_per_unit"] or 0.0)
            cost = round(qty * unit_cost, 2)
            dt = self._parse_date(r.get("created_at")) or datetime.date.today()
            day_str = str(dt)

            if ttype in by_type:
                by_type[ttype]["qty"] = round(by_type[ttype]["qty"] + qty, 2)
                by_type[ttype]["cost"] = round(by_type[ttype]["cost"] + cost, 2)
                by_type[ttype]["count"] += 1

            item_entry = per_item.setdefault(iid, {
                "inventory_id": iid,
                "item_name": r["item_name"],
                "unit": r["unit"],
                "total_qty": 0.0,
                "waste_cost": 0.0,
                "event_count": 0,
                "by_type": {"EXPIRED": 0.0, "UNUSED": 0.0, "WASTED": 0.0},
            })
            item_entry["total_qty"] = round(item_entry["total_qty"] + qty, 2)
            item_entry["waste_cost"] = round(item_entry["waste_cost"] + cost, 2)
            item_entry["event_count"] += 1
            item_entry["by_type"][ttype] = round(item_entry["by_type"].get(ttype, 0.0) + qty, 2)

            day_entry = daily_map.setdefault(day_str, {
                "date": day_str, "EXPIRED": 0.0, "UNUSED": 0.0, "WASTED": 0.0, "total_qty": 0.0, "total_cost": 0.0
            })
            day_entry[ttype] = round(day_entry.get(ttype, 0.0) + qty, 2)
            day_entry["total_qty"] = round(day_entry["total_qty"] + qty, 2)
            day_entry["total_cost"] = round(day_entry["total_cost"] + cost, 2)

        frequently_wasted = []
        for iid, entry in per_item.items():
            hist = tx_summary.get(iid, {})
            net_used = max(0.0, float(hist.get("used", 0.0)) - float(hist.get("restored", 0.0)))
            denom = net_used + entry["total_qty"]
            waste_pct = round((entry["total_qty"] / denom) * 100.0, 1) if denom > 0 else 100.0
            dominant = max(entry["by_type"].items(), key=lambda kv: kv[1])[0]
            if dominant == "EXPIRED":
                rec = "Cut batch size by 25% & replenish more frequently before shelf-life window"
            elif dominant == "UNUSED":
                rec = "Reduce pre-prep allocation by 20% and align with daily forecast lower bound"
            else:
                rec = "Audit kitchen prep yield & trim next reorder quantity by 15%"
            entry["waste_pct"] = waste_pct
            entry["dominant_reason"] = dominant
            entry["recommendation"] = rec
            frequently_wasted.append(entry)

        frequently_wasted.sort(key=lambda x: (x["waste_cost"], x["total_qty"]), reverse=True)
        sorted_days = sorted(daily_map.keys())[-14:]

        return {
            "total_waste_qty": round(sum(v["qty"] for v in by_type.values()), 2),
            "total_waste_cost": round(sum(v["cost"] for v in by_type.values()), 2),
            "event_count": len(rows),
            "by_type": by_type,
            "frequently_wasted_materials": frequently_wasted[:8],
            "trend": {
                "dates": sorted_days,
                "expired": [daily_map[d]["EXPIRED"] for d in sorted_days],
                "unused": [daily_map[d]["UNUSED"] for d in sorted_days],
                "wasted": [daily_map[d]["WASTED"] for d in sorted_days],
                "total_cost": [daily_map[d]["total_cost"] for d in sorted_days],
            },
        }

    def detect_stock_inconsistencies(self, items: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """Audits raw material bounds, stale DB status flags, and menu-vs-BOM stock consistency."""
        inv_items = items if items is not None else (query_db("SELECT * FROM inventory ORDER BY id ASC") or [])
        issues: List[Dict[str, Any]] = []
        inv_by_id: Dict[int, Dict[str, Any]] = {}

        for it in inv_items:
            iid = int(it["id"])
            inv_by_id[iid] = it
            name = it["item_name"]
            stock = float(it.get("current_stock") or 0.0)
            min_thresh = float(it.get("min_threshold") or 0.0)
            max_cap = float(it.get("max_capacity") or 0.0)
            cost = float(it.get("cost_per_unit") or 0.0)
            expiry_days = int(it.get("expiry_days") or 0)

            if stock < 0:
                issues.append({
                    "severity": "HIGH",
                    "code": "NEGATIVE_STOCK",
                    "item_name": name,
                    "detail": f"{name} has negative stock ({stock} {it.get('unit', '')}).",
                })
            if max_cap > 0 and stock > (max_cap * 1.05):
                issues.append({
                    "severity": "MEDIUM",
                    "code": "EXCEEDS_CAPACITY",
                    "item_name": name,
                    "detail": f"{name} stock ({stock}) exceeds max storage capacity ({max_cap}).",
                })
            if min_thresh < 0 or (max_cap > 0 and min_thresh > max_cap) or cost <= 0 or expiry_days <= 0:
                issues.append({
                    "severity": "MEDIUM",
                    "code": "INVALID_PARAMETERS",
                    "item_name": name,
                    "detail": f"{name} has invalid threshold, capacity, cost, or expiry_days settings.",
                })

            expected_status = self._compute_basic_status(stock, min_thresh, max_cap)
            persisted_status = str(it.get("status") or "").upper()
            if persisted_status and persisted_status != expected_status:
                issues.append({
                    "severity": "LOW",
                    "code": "STALE_STATUS_FLAG",
                    "item_name": name,
                    "detail": f"{name} status flag is '{persisted_status}' while stock ({stock}) maps to '{expected_status}'.",
                })

        bom_links = query_db("""
            SELECT m.food_id, m.inventory_id, m.quantity_per_unit,
                   f.name AS food_name, f.is_available, f.stock_quantity
            FROM food_ingredient_map m
            JOIN food_items f ON m.food_id = f.id
        """) or []
        for link in bom_links:
            iid = int(link["inventory_id"])
            inv_row = inv_by_id.get(iid)
            if not inv_row:
                continue
            inv_stock = float(inv_row.get("current_stock") or 0.0)
            if int(link.get("is_available") or 0) == 1 and int(link.get("stock_quantity") or 0) > 0 and inv_stock <= 0:
                issues.append({
                    "severity": "HIGH",
                    "code": "MENU_INGREDIENT_STOCKOUT",
                    "item_name": inv_row["item_name"],
                    "detail": (
                        f"'{link['food_name']}' is marked available ({link['stock_quantity']} portions), "
                        f"but required ingredient '{inv_row['item_name']}' is out of stock (0)."
                    ),
                })

        unmapped_dishes = query_db("""
            SELECT f.name
            FROM food_items f
            LEFT JOIN food_ingredient_map m ON f.id = m.food_id
            WHERE f.is_available = 1 AND m.id IS NULL
        """) or []
        for dish in unmapped_dishes:
            issues.append({
                "severity": "MEDIUM",
                "code": "MISSING_BOM_RECIPE",
                "item_name": dish["name"],
                "detail": f"Active menu item '{dish['name']}' has no recipe mapping in food_ingredient_map.",
            })

        return issues

    def get_all_inventory_with_ai_insights(self) -> Dict[str, Any]:
        items = query_db("SELECT * FROM inventory ORDER BY current_stock ASC") or []
        usage_map, sigma_map = self._get_demand_driven_usage_and_variance()
        actual_sales_map, active_order_days = self._get_actual_sales_usage()
        tx_summary = self._get_historical_tx_summary()
        waste_analytics = self.get_waste_analytics()
        inconsistencies = self.detect_stock_inconsistencies(items)

        low_stock_count = 0
        out_of_stock_count = 0
        overstock_count = 0
        spoilage_risk_count = 0
        expiring_soon_count = 0
        expired_alert_count = 0
        stockout_risk_count = 0
        total_inventory_value = 0.0
        ai_recommendations = []
        today = datetime.date.today()

        for it in items:
            iid = int(it["id"])
            stock = float(it["current_stock"] or 0.0)
            min_thresh = float(it["min_threshold"] or 0.0)
            max_cap = float(it["max_capacity"] or 1.0)
            cost = float(it["cost_per_unit"] or 0.0)
            expiry_days = int(it.get("expiry_days") or 7)
            lead_days = int(it.get("supplier_lead_days") or 2)
            total_inventory_value += stock * cost

            hist = tx_summary.get(iid, {
                "used": 0.0, "restored": 0.0, "wasted": 0.0, "expired": 0.0,
                "unused": 0.0, "purchased": 0.0, "last_purchase_date": None,
            })
            actual_info = actual_sales_map.get(iid, {
                "total_used": 0.0, "last_7d_used": 0.0, "daily_rate": 0.0, "active_days": 0.0,
            })

            forecast_daily_use = round(usage_map.get(iid, max(min_thresh * 0.35, 1.5)), 2)
            forecast_lead_usage = round(forecast_daily_use * max(1, lead_days), 2)
            sigma_daily = max(0.3, sigma_map.get(iid, forecast_daily_use * 0.22))
            safety_stock = round(self.SERVICE_LEVEL_Z * sigma_daily * math.sqrt(max(1, lead_days)), 2)

            days_of_supply = round(stock / forecast_daily_use, 1) if forecast_daily_use > 0 else 99.0
            dynamic_reorder_point = round(max(min_thresh, (forecast_daily_use * lead_days) + safety_stock), 1)

            total_hist_waste = float(hist["wasted"] + hist["expired"] + hist["unused"])
            net_hist_used = max(0.0, float(hist["used"] - hist["restored"]))
            waste_denom = max(net_hist_used + total_hist_waste, float(actual_info["total_used"]) + total_hist_waste, 1.0)
            waste_rate_pct = round((total_hist_waste / waste_denom) * 100.0, 1) if total_hist_waste > 0 else 0.0

            # Waste-aware procurement cap: tighten cover window if material has recurring wastage/expiry
            safe_days_cover = min(4.0, max(1.2, expiry_days * 0.72))
            waste_adjustment_note = ""
            if waste_rate_pct >= 15.0:
                safe_days_cover = max(1.0, round(safe_days_cover * 0.75, 2))
                waste_adjustment_note = f"Trimmed cover (-25% for {waste_rate_pct}% historical waste)"

            target_level = min(max_cap * 0.85, (forecast_daily_use * (safe_days_cover + lead_days)) + safety_stock)
            recommended_order_qty = round(max(0.0, target_level - stock), 1)

            projected_consume_before_expiry = forecast_daily_use * expiry_days
            spoilage_risk_qty = round(max(0.0, stock - projected_consume_before_expiry), 2)

            # Expiry tracking from latest purchase date or last stock update timestamp
            ref_dt = hist["last_purchase_date"] or self._parse_date(it.get("updated_at")) or today
            stock_age_days = max(0, (today - ref_dt).days)
            days_until_expiry = expiry_days - stock_age_days
            estimated_expiry_date = str(ref_dt + datetime.timedelta(days=expiry_days))

            if stock <= 0:
                expiry_alert_level = "N/A"
            elif days_until_expiry <= 0:
                expiry_alert_level = "EXPIRED"
                expired_alert_count += 1
                expiring_soon_count += 1
            elif days_until_expiry <= 2 or (spoilage_risk_qty > 0 and expiry_days <= 4):
                expiry_alert_level = "EXPIRING_SOON"
                expiring_soon_count += 1
            elif days_until_expiry <= max(3, int(expiry_days * 0.4)):
                expiry_alert_level = "WATCH"
            else:
                expiry_alert_level = "OK"

            if stock <= 0 or days_of_supply <= lead_days:
                stockout_risk = "CRITICAL"
                stockout_risk_count += 1
            elif stock <= dynamic_reorder_point or days_of_supply <= (lead_days + 1):
                stockout_risk = "HIGH"
                stockout_risk_count += 1
            elif days_of_supply <= (lead_days + 2.5):
                stockout_risk = "MODERATE"
            else:
                stockout_risk = "LOW"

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
                    "text": (
                        f"Urgent: {it['item_name']} is OUT OF STOCK. Order {needed} {it['unit']} today "
                        f"(lead: {lead_days}d, safety stock: {safety_stock})."
                    ),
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
                        f"Stockout Alert: {it['item_name']} has {days_of_supply}d supply "
                        f"({forecast_daily_use}/d + safety {safety_stock}). "
                        f"Order {needed} {it['unit']} by {reorder_by_dt.strftime('%d %b')}."
                        + (f" [{waste_adjustment_note}]" if waste_adjustment_note else "")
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
                        f"Waste-Aware Hold: ~{spoilage_risk_qty} {it['unit']} of {it['item_name']} exceeds "
                        f"{expiry_days}d demand. Pause restock & feature dishes in specials."
                    ),
                })
            elif max_cap > 0 and stock >= (max_cap * 0.9):
                status = "OVERSTOCK"
                badge = "info"
                overstock_count += 1
                reorder_timing = "Adequate"
            else:
                status = "IN_STOCK"
                badge = "success"
                days_until_reorder = max(
                    1, int(max(0.0, stock - dynamic_reorder_point) / max(forecast_daily_use, 0.5))
                )
                reorder_timing = f"Est. {today + datetime.timedelta(days=days_until_reorder):%d %b}"

            if expiry_alert_level in ("EXPIRED", "EXPIRING_SOON") and status not in ("OVERSTOCK", "OUT_OF_STOCK"):
                ai_recommendations.append({
                    "priority": "HIGH" if expiry_alert_level == "EXPIRED" else "MEDIUM",
                    "badge": "danger" if expiry_alert_level == "EXPIRED" else "warning",
                    "item_name": it["item_name"],
                    "recommended_qty": 0,
                    "unit": it["unit"],
                    "reorder_by": estimated_expiry_date,
                    "text": (
                        f"Expiry Alert ({expiry_alert_level}): {it['item_name']} batch is {days_until_expiry}d "
                        f"from {expiry_days}d shelf limit. Prioritize FEFO usage or log wastage."
                    ),
                })

            it["computed_status"] = status
            it["badge_class"] = badge
            it["forecast_daily_usage"] = forecast_daily_use
            it["forecast_lead_usage"] = forecast_lead_usage
            it["actual_sales_used"] = actual_info["total_used"]
            it["actual_daily_rate"] = actual_info["daily_rate"]
            it["safety_stock"] = safety_stock
            it["days_of_supply"] = days_of_supply
            it["dynamic_reorder_point"] = dynamic_reorder_point
            it["recommended_reorder_qty"] = recommended_order_qty
            it["reorder_timing"] = reorder_timing
            it["spoilage_risk_qty"] = spoilage_risk_qty
            it["supplier_lead_days"] = lead_days
            it["estimated_expiry_date"] = estimated_expiry_date
            it["days_until_expiry"] = days_until_expiry
            it["expiry_alert_level"] = expiry_alert_level
            it["stockout_risk"] = stockout_risk
            it["waste_rate_pct"] = waste_rate_pct
            it["waste_adjustment_note"] = waste_adjustment_note
            it["historical_used"] = round(net_hist_used, 2)
            it["historical_wasted"] = round(total_hist_waste, 2)

        return {
            "items": items,
            "total_items": len(items),
            "low_stock_count": low_stock_count,
            "out_of_stock_count": out_of_stock_count,
            "overstock_count": overstock_count,
            "spoilage_risk_count": spoilage_risk_count,
            "expiring_soon_count": expiring_soon_count,
            "expired_alert_count": expired_alert_count,
            "stockout_risk_count": stockout_risk_count,
            "total_valuation": round(total_inventory_value, 2),
            "ai_recommendations": ai_recommendations,
            "inconsistencies": inconsistencies,
            "inconsistency_count": len(inconsistencies),
            "waste_summary": waste_analytics,
            "active_order_days": active_order_days,
        }

    def _record_inventory_ledger(
        self,
        inventory_id: int,
        tx_type: str,
        delta_sign: int,
        qty: float,
        reference_key: Optional[str],
        notes: str,
        order_id: Optional[int] = None,
        actor_user_id: Optional[int] = None,
        expiry_batch_date: Optional[str] = None,
    ) -> None:
        """Applies atomic stock update and records before/after inventory balance ledger row."""
        row = query_db(
            "SELECT current_stock, unit, cost_per_unit FROM inventory WHERE id = %s",
            (int(inventory_id),),
            one=True,
        )
        if not row:
            return
        before = round(float(row.get("current_stock") or 0.0), 3)
        after = round(max(0.0, before + (delta_sign * qty)), 3) if delta_sign < 0 else round(before + qty, 3)
        execute_db(
            "UPDATE inventory SET current_stock = %s, updated_at = NOW() WHERE id = %s",
            (after, int(inventory_id)),
        )
        execute_db("""
            INSERT INTO inventory_transactions
            (inventory_id, order_id, actor_user_id, transaction_type, quantity, unit, unit_cost,
             stock_before, stock_after, expiry_batch_date, reference_key, notes, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
        """, (
            int(inventory_id),
            order_id,
            actor_user_id,
            tx_type,
            qty,
            row.get("unit"),
            round(float(row.get("cost_per_unit") or 0.0), 2),
            before,
            after,
            expiry_batch_date,
            reference_key,
            notes,
        ))
        self._sync_persisted_status(int(inventory_id))

    def consume_for_order(
        self,
        cart_items: List[Dict[str, Any]],
        order_number: str = "",
        order_id: Optional[int] = None,
        actor_user_id: Optional[int] = None,
    ) -> int:
        """Atomically deducts BOM raw materials for a placed order; idempotent per (inventory_id, order_number)."""
        if not cart_items:
            return 0
        agg_deduct = self._aggregate_bom_usage(cart_items)
        if not agg_deduct:
            return 0

        ref_key = f"USAGE:{order_number.strip()}" if order_number and str(order_number).strip() else None
        deducted_count = 0

        with self._tx_lock, db_transaction():
            for iid, total_use in agg_deduct.items():
                rounded = round(total_use, 3)
                if rounded <= 0:
                    continue
                if ref_key and self._tx_exists(iid, ref_key):
                    continue
                self._record_inventory_ledger(
                    inventory_id=iid,
                    tx_type="USAGE",
                    delta_sign=-1,
                    qty=rounded,
                    reference_key=ref_key,
                    notes=f"Auto-deducted for Order #{order_number}",
                    order_id=order_id,
                    actor_user_id=actor_user_id,
                )
                deducted_count += 1
        return deducted_count

    def restore_for_order(
        self,
        order_items: List[Dict[str, Any]],
        order_number: str = "",
        order_id: Optional[int] = None,
        actor_user_id: Optional[int] = None,
    ) -> int:
        """Atomically restores BOM raw materials when a pre-prep order is cancelled; idempotent per order_number."""
        if not order_items:
            return 0
        agg_restore = self._aggregate_bom_usage(order_items)
        if not agg_restore:
            return 0

        ref_key = f"RESTORE:{order_number.strip()}" if order_number and str(order_number).strip() else None
        restored_count = 0

        with self._tx_lock, db_transaction():
            for iid, total_restore in agg_restore.items():
                rounded = round(total_restore, 3)
                if rounded <= 0:
                    continue
                if ref_key and self._tx_exists(iid, ref_key):
                    continue
                self._record_inventory_ledger(
                    inventory_id=iid,
                    tx_type="RESTORE",
                    delta_sign=1,
                    qty=rounded,
                    reference_key=ref_key,
                    notes=f"Restored from cancelled Order #{order_number}",
                    order_id=order_id,
                    actor_user_id=actor_user_id,
                )
                restored_count += 1
        return restored_count

    def restock_item(
        self,
        item_id: int,
        quantity: float,
        cost_per_unit: Optional[float] = None,
        notes: Optional[str] = None,
        reference_key: Optional[str] = None,
        actor_user_id: Optional[int] = None,
    ) -> bool:
        qty = round(float(quantity), 3)
        if qty <= 0:
            raise ValueError("Restock quantity must be greater than zero.")

        with self._tx_lock, db_transaction():
            item = query_db("SELECT id, unit, expiry_days FROM inventory WHERE id = %s", (int(item_id),), one=True)
            if not item:
                return False
            if reference_key and self._tx_exists(int(item_id), reference_key):
                return True

            if cost_per_unit is not None and float(cost_per_unit) > 0:
                execute_db(
                    "UPDATE inventory SET cost_per_unit = %s, updated_at = NOW() WHERE id = %s",
                    (float(cost_per_unit), int(item_id)),
                )
            exp_days = int(item.get("expiry_days") or 7)
            exp_dt = (datetime.date.today() + datetime.timedelta(days=exp_days)).strftime("%Y-%m-%d")
            self._record_inventory_ledger(
                inventory_id=int(item_id),
                tx_type="PURCHASE",
                delta_sign=1,
                qty=qty,
                reference_key=reference_key,
                notes=notes or f"Restocked {qty} {item['unit']}",
                actor_user_id=actor_user_id,
                expiry_batch_date=exp_dt,
            )
            return True

    def log_usage_or_waste(
        self,
        item_id: int,
        tx_type: str,
        quantity: float,
        notes: Optional[str] = None,
        reference_key: Optional[str] = None,
        actor_user_id: Optional[int] = None,
    ) -> bool:
        norm_type = str(tx_type or "WASTED").strip().upper()
        if norm_type not in self.VALID_LOG_TYPES:
            raise ValueError(f"Unsupported inventory log type '{norm_type}'.")
        qty = round(float(quantity), 3)
        if qty <= 0:
            raise ValueError("Adjustment quantity must be greater than zero.")

        with self._tx_lock, db_transaction():
            item = query_db("SELECT id FROM inventory WHERE id = %s", (int(item_id),), one=True)
            if not item:
                return False
            if reference_key and self._tx_exists(int(item_id), reference_key):
                return True

            self._record_inventory_ledger(
                inventory_id=int(item_id),
                tx_type=norm_type,
                delta_sign=-1,
                qty=qty,
                reference_key=reference_key,
                notes=notes or f"Logged {norm_type} ({qty})",
                actor_user_id=actor_user_id,
            )
            return True


inventory_service = InventoryService()

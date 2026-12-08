import csv
import datetime
import io
import json
import re
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from database.db import check_db_health, query_db
from utils.security import sanitize_csv_cell

_EMAIL_REDACT_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_REDACT_RE = re.compile(r"(?<!\d)(?:\+?\d[\s\-]?){8,13}(?!\d)")


class DatasetService:
    """
    MealPe Real-World Dataset Governance, Analytics & Privacy-Safe Research Export Service:
    - Enforces strict separation across COMPLETED, CANCELLED, REFUNDED, PENDING/ACTIVE, FAILED, DEMO_TEST, LEGACY & SYNTHETIC rows
    - Tracks progress toward the >=1,000 genuine completed orders collection milestone
    - Prepares 7 separated, model-specific datasets without data leakage or PII exposure
    - Generates downloadable ZIP/CSV research packages with manifest and data-dictionary documentation
    """

    TARGET_COMPLETED_ORDERS = 1000

    @staticmethod
    def _redact_text_pii(text: Any) -> str:
        if text is None:
            return ""
        s = str(text)
        s = _EMAIL_REDACT_RE.sub("[REDACTED_EMAIL]", s)
        s = _PHONE_REDACT_RE.sub("[REDACTED_PHONE]", s)
        return s

    @staticmethod
    def _missing_pct(missing: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return round((missing / float(total)) * 100.0, 1)

    @staticmethod
    def _completeness_pct(present: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return round((present / float(total)) * 100.0, 1)

    def get_analytics_summary(self) -> Dict[str, Any]:
        """Computes read-only empirical dataset telemetry, provenance split, item distribution & missingness audit."""
        db_health = check_db_health()

        ord_row = query_db("""
            SELECT
                COUNT(*) AS total_orders,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION' THEN 1 END) AS genuine_completed_orders,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND COALESCE(is_rescue_order, 0) = 0 THEN 1 END) AS genuine_regular_completed,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND COALESCE(is_rescue_order, 0) = 1 THEN 1 END) AS genuine_rescue_completed,
                COUNT(CASE WHEN order_status = 'COMPLETED' THEN 1 END) AS all_completed_orders,
                COUNT(CASE WHEN order_status = 'PLACED' THEN 1 END) AS placed_orders,
                COUNT(CASE WHEN order_status = 'ACCEPTED' THEN 1 END) AS accepted_orders,
                COUNT(CASE WHEN order_status = 'PREPARING' THEN 1 END) AS preparing_orders,
                COUNT(CASE WHEN order_status = 'READY' THEN 1 END) AS ready_orders,
                COUNT(CASE WHEN order_status = 'CANCELLED' THEN 1 END) AS cancelled_orders,
                COUNT(CASE WHEN payment_status = 'REFUNDED' THEN 1 END) AS refunded_orders,
                COUNT(CASE WHEN order_status = 'CANCELLED' AND payment_status != 'REFUNDED' THEN 1 END) AS unpaid_cancelled_orders,
                COUNT(CASE WHEN order_status = 'FAILED' OR payment_status = 'FAILED' THEN 1 END) AS failed_orders,
                COUNT(CASE WHEN COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION' THEN 1 END) AS origin_production,
                COUNT(CASE WHEN data_origin = 'LEGACY_PRE_HARDENING' THEN 1 END) AS origin_legacy,
                COUNT(CASE WHEN data_origin IN ('DEMO_TEST', 'TEST') THEN 1 END) AS origin_demo_test,
                COUNT(CASE WHEN data_origin = 'SYNTHETIC' THEN 1 END) AS origin_synthetic,
                COUNT(DISTINCT DATE(created_at)) AS all_distinct_days,
                COUNT(DISTINCT CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                                     AND COALESCE(is_genuine_order, 0) = 1
                                     AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                                THEN DATE(created_at) END) AS genuine_distinct_days,
                MIN(created_at) AS all_first_order_at,
                MAX(created_at) AS all_last_order_at,
                MIN(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                              AND COALESCE(is_genuine_order, 0) = 1
                              AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                         THEN created_at END) AS genuine_first_completed_at,
                MAX(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                              AND COALESCE(is_genuine_order, 0) = 1
                              AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                         THEN created_at END) AS genuine_last_completed_at,
                COALESCE(SUM(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                                   AND COALESCE(is_genuine_order, 0) = 1
                                   AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                              THEN final_amount ELSE 0 END), 0.0) AS genuine_completed_revenue,
                COALESCE(SUM(CASE WHEN payment_status = 'REFUNDED' THEN refund_amount ELSE 0 END), 0.0) AS total_refund_amount
            FROM orders
        """, one=True) or {}

        genuine_comp = int(ord_row.get("genuine_completed_orders") or 0)
        target = self.TARGET_COMPLETED_ORDERS
        remaining = max(0, target - genuine_comp)
        progress_pct = round(min(100.0, (genuine_comp / float(target)) * 100.0), 2)

        # Missing timestamps & field completeness audit across (All Orders) vs (Genuine Completed Orders)
        ts_row = query_db("""
            SELECT
                COUNT(*) AS all_cnt,
                COUNT(order_uuid) AS all_uuid,
                COUNT(pseudo_user_id) AS all_pseudo,
                COUNT(idempotency_key) AS all_idem,
                COUNT(accepted_at) AS all_accepted,
                COUNT(preparing_at) AS all_preparing,
                COUNT(ready_at) AS all_ready,
                COUNT(actual_pickup_at) AS all_pickup,
                COUNT(completed_at) AS all_completed_at,
                COUNT(actual_prep_minutes) AS all_prep_mins,
                COUNT(total_wait_minutes) AS all_wait_mins,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION' THEN 1 END) AS gen_cnt,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND order_uuid IS NOT NULL THEN 1 END) AS gen_uuid,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND pseudo_user_id IS NOT NULL THEN 1 END) AS gen_pseudo,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND accepted_at IS NOT NULL THEN 1 END) AS gen_accepted,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND preparing_at IS NOT NULL THEN 1 END) AS gen_preparing,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND ready_at IS NOT NULL THEN 1 END) AS gen_ready,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND actual_pickup_at IS NOT NULL THEN 1 END) AS gen_pickup,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND actual_prep_minutes IS NOT NULL THEN 1 END) AS gen_prep_mins,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'
                            AND total_wait_minutes IS NOT NULL THEN 1 END) AS gen_wait_mins,
                COUNT(CASE WHEN order_status = 'CANCELLED' THEN 1 END) AS canc_total,
                COUNT(CASE WHEN order_status = 'CANCELLED' AND cancelled_at IS NOT NULL THEN 1 END) AS canc_at_cnt,
                COUNT(CASE WHEN order_status = 'CANCELLED' AND cancellation_reason IS NOT NULL AND TRIM(cancellation_reason) != '' THEN 1 END) AS canc_reason_cnt
            FROM orders
        """, one=True) or {}

        all_n = int(ts_row.get("all_cnt") or 0)
        gen_n = int(ts_row.get("gen_cnt") or 0)
        canc_n = int(ts_row.get("canc_total") or 0)

        completeness_audit = [
            {
                "field": "Unique Order UUID (order_uuid)",
                "all_present": int(ts_row.get("all_uuid") or 0),
                "all_missing": all_n - int(ts_row.get("all_uuid") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_uuid") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_uuid") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_uuid") or 0), gen_n),
            },
            {
                "field": "Pseudonymous User ID (pseudo_user_id)",
                "all_present": int(ts_row.get("all_pseudo") or 0),
                "all_missing": all_n - int(ts_row.get("all_pseudo") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_pseudo") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_pseudo") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_pseudo") or 0), gen_n),
            },
            {
                "field": "Accepted Timestamp (accepted_at)",
                "all_present": int(ts_row.get("all_accepted") or 0),
                "all_missing": all_n - int(ts_row.get("all_accepted") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_accepted") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_accepted") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_accepted") or 0), gen_n),
            },
            {
                "field": "Preparation Start (preparing_at)",
                "all_present": int(ts_row.get("all_preparing") or 0),
                "all_missing": all_n - int(ts_row.get("all_preparing") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_preparing") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_preparing") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_preparing") or 0), gen_n),
            },
            {
                "field": "Preparation Completion (ready_at)",
                "all_present": int(ts_row.get("all_ready") or 0),
                "all_missing": all_n - int(ts_row.get("all_ready") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_ready") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_ready") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_ready") or 0), gen_n),
            },
            {
                "field": "Actual Pickup Handover (actual_pickup_at)",
                "all_present": int(ts_row.get("all_pickup") or 0),
                "all_missing": all_n - int(ts_row.get("all_pickup") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_pickup") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_pickup") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_pickup") or 0), gen_n),
            },
            {
                "field": "Observed Prep Duration (actual_prep_minutes)",
                "all_present": int(ts_row.get("all_prep_mins") or 0),
                "all_missing": all_n - int(ts_row.get("all_prep_mins") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_prep_mins") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_prep_mins") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_prep_mins") or 0), gen_n),
            },
            {
                "field": "End-to-End Customer Wait (total_wait_minutes)",
                "all_present": int(ts_row.get("all_wait_mins") or 0),
                "all_missing": all_n - int(ts_row.get("all_wait_mins") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_wait_mins") or 0), all_n),
                "genuine_present": int(ts_row.get("gen_wait_mins") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("gen_wait_mins") or 0), gen_n),
            },
            {
                "field": "Idempotency Key (idempotency_key)",
                "all_present": int(ts_row.get("all_idem") or 0),
                "all_missing": all_n - int(ts_row.get("all_idem") or 0),
                "all_missing_pct": self._missing_pct(all_n - int(ts_row.get("all_idem") or 0), all_n),
                "genuine_present": "-",
                "genuine_pct": None,
            },
            {
                "field": "Cancellation Timestamp & Reason (among Cancelled)",
                "all_present": int(ts_row.get("canc_at_cnt") or 0),
                "all_missing": canc_n - int(ts_row.get("canc_at_cnt") or 0),
                "all_missing_pct": self._missing_pct(canc_n - int(ts_row.get("canc_at_cnt") or 0), canc_n),
                "genuine_present": int(ts_row.get("canc_reason_cnt") or 0),
                "genuine_pct": self._completeness_pct(int(ts_row.get("canc_reason_cnt") or 0), canc_n),
            },
        ]

        # Food-item & category distribution (separated strictly: Genuine Completed vs Historical Completed vs Cancelled)
        item_dist = query_db("""
            SELECT
                f.id AS food_id,
                f.name AS food_name,
                c.name AS category_name,
                f.price,
                COALESCE(f.is_archived, 0) AS is_archived,
                COUNT(DISTINCT CASE WHEN o.order_status = 'COMPLETED' AND o.payment_status = 'PAID'
                                          AND COALESCE(o.is_genuine_order, 0) = 1
                                          AND COALESCE(o.data_origin, 'PRODUCTION') = 'PRODUCTION'
                                     THEN o.id END) AS genuine_completed_orders,
                COALESCE(SUM(CASE WHEN o.order_status = 'COMPLETED' AND o.payment_status = 'PAID'
                                       AND COALESCE(o.is_genuine_order, 0) = 1
                                       AND COALESCE(o.data_origin, 'PRODUCTION') = 'PRODUCTION'
                                  THEN oi.quantity ELSE 0 END), 0) AS genuine_completed_units,
                COALESCE(SUM(CASE WHEN o.order_status = 'COMPLETED' THEN oi.quantity ELSE 0 END), 0) AS all_completed_units,
                COALESCE(SUM(CASE WHEN o.order_status = 'CANCELLED' THEN oi.quantity ELSE 0 END), 0) AS cancelled_units
            FROM food_items f
            LEFT JOIN food_categories c ON f.category_id = c.id
            LEFT JOIN order_items oi ON f.id = oi.food_id
            LEFT JOIN orders o ON oi.order_id = o.id
            GROUP BY f.id, f.name, c.name, f.price, COALESCE(f.is_archived, 0)
            ORDER BY genuine_completed_units DESC, all_completed_units DESC, f.id ASC
        """) or []

        total_gen_units = sum(int(r.get("genuine_completed_units") or 0) for r in item_dist)
        category_dist_map: Dict[str, Dict[str, Any]] = {}
        for r in item_dist:
            u = int(r.get("genuine_completed_units") or 0)
            r["genuine_share_pct"] = round((u / float(total_gen_units)) * 100.0, 1) if total_gen_units > 0 else 0.0
            cat = r.get("category_name") or "Uncategorized"
            ce = category_dist_map.setdefault(cat, {"category_name": cat, "genuine_units": 0, "all_completed_units": 0, "dish_count": 0})
            ce["genuine_units"] += u
            ce["all_completed_units"] += int(r.get("all_completed_units") or 0)
            ce["dish_count"] += 1

        category_dist = sorted(category_dist_map.values(), key=lambda x: (-x["genuine_units"], -x["all_completed_units"]))

        # Daily cadence timeseries (separated genuine vs non-genuine)
        daily_rows = query_db("""
            SELECT
                DATE(created_at) AS order_date,
                COUNT(*) AS total_orders,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND payment_status = 'PAID'
                            AND COALESCE(is_genuine_order, 0) = 1
                            AND COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION' THEN 1 END) AS genuine_completed,
                COUNT(CASE WHEN order_status = 'COMPLETED' AND COALESCE(is_genuine_order, 0) = 0 THEN 1 END) AS legacy_or_synth_completed,
                COUNT(CASE WHEN order_status = 'CANCELLED' THEN 1 END) AS cancelled_orders,
                COUNT(CASE WHEN order_status = 'FAILED' OR payment_status = 'FAILED' THEN 1 END) AS failed_orders
            FROM orders
            GROUP BY DATE(created_at)
            ORDER BY order_date ASC
        """) or []

        # Secondary operational datasets summary
        bookings_stat = query_db("""
            SELECT
                COUNT(*) AS total,
                COUNT(CASE WHEN status = 'CONFIRMED' THEN 1 END) AS confirmed,
                COUNT(CASE WHEN status = 'CHECKED_IN' THEN 1 END) AS checked_in,
                COUNT(CASE WHEN status = 'COMPLETED' THEN 1 END) AS completed,
                COUNT(CASE WHEN status = 'CANCELLED' THEN 1 END) AS cancelled,
                COUNT(CASE WHEN status = 'NO_SHOW' THEN 1 END) AS no_show,
                COUNT(checked_in_at) AS with_checkin_ts
            FROM seat_bookings
        """, one=True) or {}

        crowd_stat = query_db("""
            SELECT COUNT(*) AS total,
                   COUNT(CASE WHEN COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION' THEN 1 END) AS prod_cnt,
                   MIN(observed_at) AS first_at, MAX(observed_at) AS last_at
            FROM crowd_observations
        """, one=True) or {}

        fb_stat = query_db("""
            SELECT COUNT(*) AS total,
                   COUNT(order_id) AS linked_orders,
                   COUNT(food_id) AS linked_dishes,
                   COUNT(CASE WHEN is_verified_purchase = 1 THEN 1 END) AS verified_purchases,
                   COUNT(CASE WHEN COALESCE(signal_quality, 'VALID') = 'VALID' THEN 1 END) AS valid_signal
            FROM feedback
        """, one=True) or {}

        inv_stat = query_db("""
            SELECT COUNT(*) AS total,
                   COUNT(order_id) AS order_linked,
                   COUNT(stock_before) AS with_balance_snapshots,
                   COUNT(CASE WHEN transaction_type = 'USAGE' THEN 1 END) AS usage_cnt,
                   COUNT(CASE WHEN transaction_type = 'PURCHASE' THEN 1 END) AS purchase_cnt,
                   COUNT(CASE WHEN transaction_type IN ('WASTED','EXPIRED','UNUSED') THEN 1 END) AS waste_cnt
            FROM inventory_transactions
        """, one=True) or {}

        rescue_stat = query_db("""
            SELECT COUNT(*) AS offers_total,
                   COUNT(CASE WHEN safety_verified = 1 THEN 1 END) AS safety_verified,
                   COUNT(CASE WHEN offer_status = 'CLAIMED' THEN 1 END) AS offers_claimed,
                   COUNT(CASE WHEN offer_status = 'EXPIRED' THEN 1 END) AS offers_expired
            FROM food_rescue_offers
        """, one=True) or {}

        claims_stat = query_db("""
            SELECT COUNT(*) AS total_claims,
                   COUNT(CASE WHEN claim_status = 'PICKED_UP' THEN 1 END) AS picked_up_claims,
                   COALESCE(SUM(measured_waste_avoided_kg), 0.0) AS measured_waste_kg
            FROM food_rescue_claims
        """, one=True) or {}

        rec_int_cnt = (query_db("SELECT COUNT(*) AS cnt FROM recommendation_interactions", one=True) or {}).get("cnt", 0)
        menu_stock_cnt = (query_db("SELECT COUNT(*) AS cnt FROM menu_stock_transactions", one=True) or {}).get("cnt", 0)

        return {
            "database": db_health,
            "target": {
                "target_completed_orders": target,
                "genuine_completed_orders": genuine_comp,
                "genuine_regular_completed": int(ord_row.get("genuine_regular_completed") or 0),
                "genuine_rescue_completed": int(ord_row.get("genuine_rescue_completed") or 0),
                "remaining_to_target": remaining,
                "progress_pct": progress_pct,
                "collection_started_at": str(ord_row.get("genuine_first_completed_at") or "Not yet started (awaiting post-upgrade genuine orders)"),
                "collection_latest_at": str(ord_row.get("genuine_last_completed_at") or "N/A"),
                "genuine_distinct_days": int(ord_row.get("genuine_distinct_days") or 0),
                "genuine_completed_revenue": round(float(ord_row.get("genuine_completed_revenue") or 0.0), 2),
                "all_window_start": str(ord_row.get("all_first_order_at") or "N/A"),
                "all_window_end": str(ord_row.get("all_last_order_at") or "N/A"),
                "all_distinct_days": int(ord_row.get("all_distinct_days") or 0),
            },
            "status_breakdown": {
                "total_orders": all_n,
                "all_completed": int(ord_row.get("all_completed_orders") or 0),
                "placed": int(ord_row.get("placed_orders") or 0),
                "accepted": int(ord_row.get("accepted_orders") or 0),
                "preparing": int(ord_row.get("preparing_orders") or 0),
                "ready": int(ord_row.get("ready_orders") or 0),
                "cancelled_total": int(ord_row.get("cancelled_orders") or 0),
                "refunded": int(ord_row.get("refunded_orders") or 0),
                "cancelled_unpaid": int(ord_row.get("unpaid_cancelled_orders") or 0),
                "failed": int(ord_row.get("failed_orders") or 0),
                "total_refund_amount": round(float(ord_row.get("total_refund_amount") or 0.0), 2),
            },
            "provenance_breakdown": {
                "PRODUCTION": int(ord_row.get("origin_production") or 0),
                "LEGACY_PRE_HARDENING": int(ord_row.get("origin_legacy") or 0),
                "DEMO_TEST": int(ord_row.get("origin_demo_test") or 0),
                "SYNTHETIC": int(ord_row.get("origin_synthetic") or 0),
            },
            "completeness_audit": completeness_audit,
            "item_distribution": item_dist,
            "underrepresented_items": [r for r in item_dist if int(r.get("genuine_completed_units") or 0) == 0],
            "category_distribution": category_dist,
            "daily_series": daily_rows,
            "secondary_streams": {
                "seat_bookings": bookings_stat,
                "crowd_observations": crowd_stat,
                "feedback": fb_stat,
                "inventory_transactions": inv_stat,
                "menu_stock_transactions": int(menu_stock_cnt),
                "recommendation_interactions": int(rec_int_cnt),
                "food_rescue_offers": rescue_stat,
                "food_rescue_claims": claims_stat,
            },
        }

    def build_separated_datasets(self, include_legacy: bool = False) -> Dict[str, Any]:
        """
        Prepares all 7 separated, PII-free datasets + inventory ledger for research & AI training.
        Never mixes pending/cancelled/refunded/failed rows with fulfilled sales.
        """
        origin_filter = (
            "COALESCE(o.data_origin, 'PRODUCTION') IN ('PRODUCTION', 'LEGACY_PRE_HARDENING')"
            if include_legacy
            else "COALESCE(o.is_genuine_order, 0) = 1 AND COALESCE(o.data_origin, 'PRODUCTION') = 'PRODUCTION'"
        )
        gen_origin_plain = (
            "COALESCE(data_origin, 'PRODUCTION') IN ('PRODUCTION', 'LEGACY_PRE_HARDENING')"
            if include_legacy
            else "COALESCE(data_origin, 'PRODUCTION') = 'PRODUCTION'"
        )

        # 1. Actual Fulfilled Sales (strictly COMPLETED + PAID)
        fulfilled_sales = query_db(f"""
            SELECT o.order_uuid, o.order_number, o.pseudo_user_id,
                   oi.food_id,
                   COALESCE(oi.food_name_snapshot, f.name) AS food_name,
                   COALESCE(oi.category_id_snapshot, f.category_id) AS category_id,
                   COALESCE(oi.category_name_snapshot, c.name) AS category_name,
                   oi.quantity, oi.unit_price, oi.subtotal,
                   o.discount_amount AS order_discount, o.tax_amount AS order_tax, o.final_amount AS order_final_amount,
                   o.payment_method, o.payment_status, o.order_status,
                   o.is_rescue_order, o.is_advance_order, o.advance_slot_label,
                   o.created_at, o.accepted_at, o.preparing_at, o.ready_at,
                   COALESCE(o.actual_pickup_at, o.completed_at) AS pickup_timestamp,
                   o.actual_prep_minutes, o.total_wait_minutes, o.prep_timing_quality,
                   o.data_origin, o.is_genuine_order
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            LEFT JOIN food_items f ON oi.food_id = f.id
            LEFT JOIN food_categories c ON f.category_id = c.id
            WHERE o.order_status = 'COMPLETED' AND o.payment_status = 'PAID' AND ({origin_filter})
            ORDER BY o.created_at ASC, oi.id ASC
        """) or []

        # 2. Customer Demand & Bookings (all statuses cleanly flagged, plus bookings)
        demand_orders = query_db(f"""
            SELECT o.order_uuid, o.order_number, o.pseudo_user_id,
                   o.order_status, o.payment_status, o.payment_method,
                   CASE WHEN o.order_status = 'COMPLETED' AND o.payment_status = 'PAID' THEN 1 ELSE 0 END AS is_fulfilled,
                   CASE WHEN o.order_status = 'CANCELLED' THEN 1 ELSE 0 END AS is_cancelled,
                   CASE WHEN o.payment_status = 'REFUNDED' THEN 1 ELSE 0 END AS is_refunded,
                   CASE WHEN o.order_status = 'FAILED' OR o.payment_status = 'FAILED' THEN 1 ELSE 0 END AS is_failed,
                   o.is_rescue_order, o.is_advance_order, o.advance_slot_label,
                   o.total_amount, o.discount_amount, o.tax_amount, o.final_amount,
                   o.refund_amount, o.cancellation_fee, o.cancellation_reason,
                   o.seat_booking_id, o.created_at, o.scheduled_pickup_at, o.actual_pickup_at, o.cancelled_at,
                   o.data_origin, o.is_genuine_order
            FROM orders o
            WHERE ({origin_filter})
            ORDER BY o.created_at ASC
        """) or []

        bookings = query_db(f"""
            SELECT b.booking_code, b.pseudo_user_id, t.table_number, t.section, t.capacity,
                   b.guests_count, b.booking_date, b.time_slot, b.lead_time_minutes,
                   b.status AS booking_status, b.linked_order_id,
                   b.created_at, b.checked_in_at, b.completed_at, b.cancelled_at, b.cancellation_reason,
                   b.data_origin
            FROM seat_bookings b
            JOIN seat_tables t ON b.table_id = t.id
            WHERE ({gen_origin_plain})
            ORDER BY b.booking_date ASC, b.created_at ASC
        """) or []

        # 3. Kitchen Preparation (regular cooked dishes with timing details, rescue excluded from stove duration)
        kitchen_prep = query_db(f"""
            SELECT o.order_uuid, o.order_number, o.order_priority,
                   o.estimated_prep_time, o.actual_prep_minutes, o.total_wait_minutes, o.prep_timing_quality,
                   o.created_at, o.accepted_at, o.preparing_at, o.ready_at,
                   COALESCE(o.actual_pickup_at, o.completed_at) AS actual_pickup_at,
                   COUNT(oi.id) AS line_items_count,
                   COALESCE(SUM(oi.quantity), 0) AS total_portions,
                   o.data_origin
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            WHERE o.order_status IN ('READY', 'COMPLETED')
              AND COALESCE(o.is_rescue_order, 0) = 0
              AND ({origin_filter})
            GROUP BY o.id, o.order_uuid, o.order_number, o.order_priority,
                     o.estimated_prep_time, o.actual_prep_minutes, o.total_wait_minutes, o.prep_timing_quality,
                     o.created_at, o.accepted_at, o.preparing_at, o.ready_at, o.actual_pickup_at, o.completed_at, o.data_origin
            ORDER BY o.created_at ASC
        """) or []

        # 4. Crowd Observations (physical/manual audit logs only)
        crowd_obs = query_db(f"""
            SELECT id AS observation_id, observed_at, observation_date, time_slot,
                   observed_headcount, observed_queue_length, observed_level,
                   active_counters_open, seating_occupied_count, estimated_queue_wait_mins,
                   observation_source, observer_pseudo_id, notes, data_origin
            FROM crowd_observations
            WHERE ({gen_origin_plain})
            ORDER BY observed_at ASC
        """) or []

        # 5. Food Recommendations (anonymized purchase history + UI interaction events)
        rec_purchases = query_db(f"""
            SELECT o.pseudo_user_id, oi.food_id,
                   COALESCE(oi.food_name_snapshot, f.name) AS food_name,
                   COALESCE(oi.category_name_snapshot, c.name) AS category_name,
                   oi.quantity, oi.unit_price, f.is_veg, f.spice_level, u.dietary_pref,
                   'order_completed' AS event_type,
                   COALESCE(o.actual_pickup_at, o.completed_at, o.created_at) AS event_timestamp,
                   o.data_origin
            FROM orders o
            JOIN order_items oi ON oi.order_id = o.id
            JOIN users u ON o.student_id = u.id
            LEFT JOIN food_items f ON oi.food_id = f.id
            LEFT JOIN food_categories c ON f.category_id = c.id
            WHERE o.order_status = 'COMPLETED' AND o.payment_status = 'PAID' AND ({origin_filter})
            ORDER BY event_timestamp ASC
        """) or []

        rec_ui_events = query_db("""
            SELECT u.pseudo_user_id, r.food_id, f.name AS food_name, c.name AS category_name,
                   1 AS quantity, f.price AS unit_price, f.is_veg, f.spice_level, u.dietary_pref,
                   r.event_type, r.created_at AS event_timestamp, 'PRODUCTION' AS data_origin
            FROM recommendation_interactions r
            JOIN users u ON r.student_id = u.id
            LEFT JOIN food_items f ON r.food_id = f.id
            LEFT JOIN food_categories c ON f.category_id = c.id
            ORDER BY r.created_at ASC
        """) or []
        food_recommendations = rec_purchases + rec_ui_events

        rescue_origin_sql = (
            "COALESCE(ro.data_origin, 'PRODUCTION') IN ('PRODUCTION', 'LEGACY_PRE_HARDENING')"
            if include_legacy
            else "COALESCE(ro.data_origin, 'PRODUCTION') = 'PRODUCTION'"
        )
        fb_origin_sql = (
            "COALESCE(fb.data_origin, 'PRODUCTION') IN ('PRODUCTION', 'LEGACY_PRE_HARDENING')"
            if include_legacy
            else "COALESCE(fb.data_origin, 'PRODUCTION') = 'PRODUCTION'"
        )

        # 6. Food Rescue Offers & Claims
        food_rescue = query_db(f"""
            SELECT ro.id AS rescue_offer_id, ro.source_type, ro.food_id, ro.food_name,
                   COALESCE(ro.food_category_name, c.name) AS category_name,
                   ro.portion_weight_kg, ro.quantity_available AS remaining_qty, ro.quantity_claimed AS offer_claimed_qty,
                   ro.original_price, ro.rescue_price, ro.discount_percent, ro.offer_status,
                   ro.safety_verified, ro.safety_verified_at, ro.predicted_claim_prob,
                   ro.recommended_window_minutes, ro.strategy_variant,
                   ro.created_at AS offer_created_at, ro.expires_at, ro.expired_at,
                   rc.claimer_pseudo_id, rc.claim_status, rc.quantity_claimed AS claim_qty,
                   rc.total_paid, rc.claimed_at, rc.picked_up_at, rc.measured_waste_avoided_kg,
                   ro.data_origin
            FROM food_rescue_offers ro
            LEFT JOIN food_items f ON ro.food_id = f.id
            LEFT JOIN food_categories c ON f.category_id = c.id
            LEFT JOIN food_rescue_claims rc ON rc.rescue_offer_id = ro.id
            WHERE ({rescue_origin_sql})
            ORDER BY ro.created_at ASC, ro.id ASC
        """) or []

        # 7. Customer Feedback (anonymized, PII redacted from free text)
        fb_rows = query_db(f"""
            SELECT fb.id AS feedback_id, fb.pseudo_user_id, o.order_uuid, fb.food_id,
                   COALESCE(f.name, '') AS food_name,
                   fb.rating, fb.aspect, fb.aspects_detected_json, fb.sentiment, fb.comment,
                   fb.is_verified_purchase, COALESCE(fb.signal_quality, 'VALID') AS signal_quality,
                   fb.data_origin, fb.created_at
            FROM feedback fb
            LEFT JOIN orders o ON fb.order_id = o.id
            LEFT JOIN food_items f ON fb.food_id = f.id
            WHERE ({fb_origin_sql})
            ORDER BY fb.created_at ASC
        """) or []
        for fb in fb_rows:
            fb["comment"] = self._redact_text_pii(fb.get("comment"))

        # 8. Inventory & BOM Consumption Audit Ledger
        inv_ledger = query_db("""
            SELECT t.id AS tx_id, t.inventory_id, i.item_name, i.category AS ingredient_category,
                   t.transaction_type, t.quantity, COALESCE(t.unit, i.unit) AS unit,
                   COALESCE(t.unit_cost, i.cost_per_unit) AS unit_cost,
                   t.stock_before, t.stock_after, t.expiry_batch_date,
                   o.order_uuid, t.reference_key, t.created_at
            FROM inventory_transactions t
            JOIN inventory i ON t.inventory_id = i.id
            LEFT JOIN orders o ON t.order_id = o.id
            ORDER BY t.created_at ASC
        """) or []

        datasets = {
            "actual_fulfilled_sales": fulfilled_sales,
            "customer_demand_orders": demand_orders,
            "advance_seat_bookings": bookings,
            "kitchen_preparation": kitchen_prep,
            "crowd_observations": crowd_obs,
            "food_recommendations": food_recommendations,
            "food_rescue": food_rescue,
            "customer_feedback": fb_rows,
            "inventory_ledger": inv_ledger,
        }
        summary = self.get_analytics_summary()
        manifest = {
            "project": "MealPe / Smart Canteen AI Research Dataset",
            "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "database_backend": summary["database"].get("backend"),
            "schema_version": summary["database"].get("schema_version"),
            "include_legacy_pre_hardening": bool(include_legacy),
            "target_genuine_completed_orders": self.TARGET_COMPLETED_ORDERS,
            "genuine_completed_orders_count": summary["target"]["genuine_completed_orders"],
            "collection_period": {
                "genuine_start": summary["target"]["collection_started_at"],
                "genuine_end": summary["target"]["collection_latest_at"],
                "historical_all_start": summary["target"]["all_window_start"],
                "historical_all_end": summary["target"]["all_window_end"],
            },
            "status_separation_rules": {
                "actual_fulfilled_sales": "Only orders with order_status = 'COMPLETED' and payment_status = 'PAID' (plus provenance filter).",
                "customer_demand_orders": "Includes completed, active/pending, cancelled, refunded, and failed rows with explicit indicator flags so demand and cancellation rate stay separable.",
                "kitchen_preparation": "Excludes pre-made Food Rescue orders so stove prep durations reflect cooked items only.",
            },
            "anonymization": "All raw user IDs, student roll IDs, emails, phone numbers, staff IDs, and collection PINs are removed or replaced by irreversible pseudo_user_id tokens; email/phone patterns in free text are redacted.",
            "table_row_counts": {k: len(v) for k, v in datasets.items()},
            "limitations": [
                "Records tagged LEGACY_PRE_HARDENING lack ready_at, completed_at, actual_pickup_at, and actual_prep_minutes timestamps.",
                "Pre-upgrade historical rows are excluded from genuine_completed_orders progress unless include_legacy=True.",
                "Synthetic/test records (SYNTHETIC / DEMO_TEST / TEST) are always excluded from real-world research exports.",
            ],
        }
        return {"datasets": datasets, "manifest": manifest, "summary": summary}

    @staticmethod
    def _rows_to_csv_string(rows: List[Dict[str, Any]]) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        if not rows:
            writer.writerow(["status", "message"])
            writer.writerow(["empty", "No matching records currently qualify under active filtering rules."])
            return output.getvalue()
        headers = list(rows[0].keys())
        writer.writerow(headers)
        for row in rows:
            writer.writerow([sanitize_csv_cell(row.get(h)) for h in headers])
        return output.getvalue()

    def export_single_csv(self, dataset_key: str, include_legacy: bool = False) -> Tuple[str, str]:
        bundle = self.build_separated_datasets(include_legacy=include_legacy)
        datasets = bundle["datasets"]
        if dataset_key not in datasets:
            raise ValueError(f"Unsupported dataset '{dataset_key}'.")
        return self._rows_to_csv_string(datasets[dataset_key]), f"mealpe_{dataset_key}_{datetime.date.today()}.csv"

    def export_anonymized_bundle_zip(self, include_legacy: bool = False) -> io.BytesIO:
        bundle = self.build_separated_datasets(include_legacy=include_legacy)
        datasets = bundle["datasets"]
        manifest = bundle["manifest"]

        dict_lines = [
            "# MealPe Anonymized Research Dataset Dictionary",
            "",
            f"- **Exported At:** `{manifest['exported_at']}`",
            f"- **Database Engine:** `{manifest['database_backend']}` (`{manifest['schema_version']}`)",
            f"- **Include Legacy Pre-Hardening Records:** `{manifest['include_legacy_pre_hardening']}` *(SYNTHETIC/DEMO_TEST always excluded)*",
            f"- **Genuine Completed Orders:** `{manifest['genuine_completed_orders_count']} / {self.TARGET_COMPLETED_ORDERS}`",
            "",
            "## Files Included",
        ]
        for k, rows in datasets.items():
            dict_lines.append(f"- `{k}.csv`: **{len(rows)}** rows")
        dict_lines.extend([
            "",
            "## Filtering & Separation Rules",
            "- Fulfilled consumption (`actual_fulfilled_sales.csv`) contains **only** `COMPLETED` + `PAID` orders.",
            "- Pending, active (`PLACED`/`ACCEPTED`/`PREPARING`/`READY`), `CANCELLED`, `REFUNDED`, and `FAILED` rows remain explicitly flagged inside `customer_demand_orders.csv`.",
            "- Kitchen preparation (`kitchen_preparation.csv`) excludes pre-made Food Rescue items.",
            "",
            "## Privacy Protection",
            "- Removed fields: `student_id` (raw user PK / roll number), `name`, `email`, `phone`, `collection_pin`, `observer_id`, `safety_verified_by`.",
            "- Pseudonymous linkage: opaque `pseudo_user_id` (`USR-...`) and `order_uuid`.",
            "- Free-text comments in `customer_feedback.csv` have emails/phone numbers redacted.",
            "",
            "## Known Limitations",
        ])
        for lim in manifest["limitations"]:
            dict_lines.append(f"- {lim}")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for k, rows in datasets.items():
                zf.writestr(f"{k}.csv", self._rows_to_csv_string(rows))
            zf.writestr("README_DATASET_MANIFEST.json", json.dumps(manifest, indent=2, default=str))
            zf.writestr("DATA_DICTIONARY.md", "\n".join(dict_lines) + "\n")
        buf.seek(0)
        return buf


dataset_service = DatasetService()

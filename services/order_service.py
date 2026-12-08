import datetime
import secrets
import threading
import uuid
from typing import Dict, Any, List, Optional
from flask import g
from database.db import query_db, execute_db, db_transaction, ensure_user_pseudo_id
from config import Config
from services.inventory_service import inventory_service
from utils.logger import get_logger

logger = get_logger("mealpe.orders")


def _log_menu_stock_tx(
    food_id: int,
    tx_type: str,
    qty_delta: int,
    stock_before: Optional[int],
    stock_after: Optional[int],
    order_id: Optional[int] = None,
    actor_user_id: Optional[int] = None,
    reference_key: Optional[str] = None,
    notes: Optional[str] = None,
) -> None:
    """Records an immutable prepared-item stock ledger row (idempotent when reference_key is set)."""
    if reference_key:
        hit = query_db(
            "SELECT 1 AS ok FROM menu_stock_transactions WHERE food_id = %s AND reference_key = %s LIMIT 1",
            (int(food_id), reference_key),
            one=True,
        )
        if hit:
            return
    execute_db("""
        INSERT INTO menu_stock_transactions
        (food_id, transaction_type, qty_delta, stock_before, stock_after, order_id, actor_user_id, reference_key, notes, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
    """, (
        int(food_id),
        tx_type,
        int(qty_delta),
        stock_before,
        stock_after,
        order_id,
        actor_user_id,
        reference_key,
        notes,
    ))


class OrderService:
    """
    Handles Order Lifecycle, Atomic Transactions, AI Kitchen Prep Estimation,
    Actual Prep Duration Tracking, and Circular Cancellation Refunds.
    """

    VALID_PAYMENT_METHODS = ("upi", "card", "wallet", "cash_on_pickup")
    VALID_DATA_ORIGINS = ("PRODUCTION", "DEMO_TEST", "SYNTHETIC", "TEST")
    _order_lock = threading.RLock()

    def calculate_smart_prep_time(self, item_specs: List[Any], priority: str = "NORMAL") -> Dict[str, Any]:
        """Delegates prep & queue wait estimation to AI PrepTimePredictionEngine."""
        from ai.prep_time_prediction import prep_time_predictor
        return prep_time_predictor.estimate_prep_and_queue(item_specs, priority=priority)

    @staticmethod
    def _clean_origin(data_origin: Optional[str]) -> str:
        val = str(data_origin or "PRODUCTION").strip().upper()
        return val if val in OrderService.VALID_DATA_ORIGINS else "PRODUCTION"

    def record_failed_order_attempt(
        self,
        student_id: int,
        cart_items: List[Dict[str, Any]],
        payment_method: str = "upi",
        failure_reason: str = "Payment gateway declined or timed out",
        coupon_code: Optional[str] = None,
        special_instructions: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        data_origin: str = "PRODUCTION",
    ) -> Dict[str, Any]:
        """
        Records a genuinely failed payment/checkout attempt separately from completed, cancelled,
        or pending orders without deducting stock, inventory, or student wallet balance.
        """
        if not isinstance(cart_items, list) or not cart_items:
            raise ValueError("Cart is empty.")
        payment_method_clean = str(payment_method or "upi").strip().lower()
        if payment_method_clean not in self.VALID_PAYMENT_METHODS:
            payment_method_clean = "upi"
        origin = self._clean_origin(data_origin)
        is_genuine = 1 if origin == "PRODUCTION" else 0
        clean_reason = str(failure_reason or "Payment failed").strip()[:255]
        clean_idem = str(idempotency_key).strip()[:80] if idempotency_key else None
        clean_notes = str(special_instructions).strip()[:500] if special_instructions else None

        qty_by_fid: Dict[int, int] = {}
        for it in cart_items:
            if not isinstance(it, dict) or "id" not in it:
                continue
            fid = int(it["id"])
            qty = max(1, min(50, int(it.get("quantity", 1) or 1)))
            qty_by_fid[fid] = qty_by_fid.get(fid, 0) + qty
        if not qty_by_fid:
            raise ValueError("No valid items in failed checkout.")

        with self._order_lock, db_transaction():
            if clean_idem:
                existing = query_db(
                    "SELECT id, order_number, final_amount, payment_status FROM orders WHERE idempotency_key = %s",
                    (clean_idem,),
                    one=True,
                )
                if existing:
                    return {
                        "order_id": existing["id"],
                        "order_number": existing["order_number"],
                        "final_amount": float(existing["final_amount"]),
                        "payment_status": existing["payment_status"],
                        "duplicate_prevented": True,
                    }

            pseudo_uid = ensure_user_pseudo_id(int(student_id))
            subtotal = 0.0
            resolved = []
            for fid, qty in qty_by_fid.items():
                food = query_db("""
                    SELECT f.id, f.name, f.price, f.category_id, COALESCE(c.name, 'Uncategorized') AS category_name
                    FROM food_items f
                    LEFT JOIN food_categories c ON f.category_id = c.id
                    WHERE f.id = %s
                """, (fid,), one=True)
                if not food:
                    continue
                unit_p = float(food["price"])
                subtotal += unit_p * qty
                resolved.append({
                    "id": fid,
                    "name": food["name"],
                    "category_id": food["category_id"],
                    "category_name": food["category_name"],
                    "quantity": qty,
                    "unit_price": unit_p,
                    "subtotal": round(unit_p * qty, 2),
                })
            if not resolved:
                raise ValueError("No matching catalog items found.")

            tax_amount = round(subtotal * Config.TAX_RATE, 2)
            final_amount = round(subtotal + tax_amount, 2)
            order_num = f"FAIL-{datetime.datetime.now().strftime('%m%d')}-{secrets.token_hex(2).upper()}"
            order_uuid = str(uuid.uuid4())

            order_id = execute_db("""
                INSERT INTO orders (
                    order_number, order_uuid, student_id, pseudo_user_id,
                    total_amount, discount_amount, tax_amount, tax_rate_applied, final_amount,
                    payment_method, payment_status, order_status, estimated_prep_time,
                    special_instructions, payment_failed_at, payment_failure_reason,
                    prep_timing_quality, idempotency_key, data_origin, is_genuine_order, dataset_eligible,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, 0.00, %s, %s, %s, %s, 'FAILED', 'FAILED', 0, %s, NOW(), %s, 'NONE', %s, %s, %s, 0, NOW(), NOW())
            """, (
                order_num, order_uuid, int(student_id), pseudo_uid,
                round(subtotal, 2), tax_amount, Config.TAX_RATE, final_amount,
                payment_method_clean, clean_notes, clean_reason, clean_idem, origin, is_genuine,
            ))

            for item in resolved:
                execute_db("""
                    INSERT INTO order_items
                    (order_id, food_id, food_name_snapshot, category_id_snapshot, category_name_snapshot, quantity, unit_price, subtotal)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, (order_id, item["id"], item["name"], item["category_id"], item["category_name"], item["quantity"], item["unit_price"], item["subtotal"]))

            tx_ref = f"TXN-FAIL-{uuid.uuid4().hex[:10].upper()}"
            pay_idem = f"PAY-FAIL:{clean_idem}" if clean_idem else None
            execute_db("""
                INSERT INTO payments
                (order_id, student_id, amount, payment_method, payment_status, transaction_type, transaction_ref, idempotency_key, failure_reason, processed_at, created_at)
                VALUES (%s, %s, %s, %s, 'FAILED', 'FAILED_ATTEMPT', %s, %s, %s, NOW(), NOW())
            """, (order_id, int(student_id), final_amount, payment_method_clean, tx_ref, pay_idem, clean_reason))

        logger.warning("order_payment_failed", extra={"event": "order_payment_failed", "extra_data": {"order_id": order_id, "order_number": order_num}})
        return {
            "order_id": order_id,
            "order_number": order_num,
            "final_amount": final_amount,
            "order_status": "FAILED",
            "payment_status": "FAILED",
        }

    def place_order(
        self,
        student_id: int,
        cart_items: List[Dict[str, Any]],
        payment_method: str = "cash_on_pickup",
        coupon_code: str = None,
        special_instructions: str = None,
        order_priority: str = "NORMAL",
        idempotency_key: Optional[str] = None,
        is_advance_order: bool = False,
        advance_slot_label: Optional[str] = None,
        seat_booking_id: Optional[int] = None,
        data_origin: str = "PRODUCTION",
    ) -> Dict[str, Any]:
        """
        Places an order inside an atomic database transaction:
        verifies aggregated stock, validates active non-expired coupons, charges wallet atomically,
        prevents duplicate submissions via optional idempotency_key, decrements prepared stock
        and proportional raw ingredients, and notifies student.
        """
        if not isinstance(cart_items, list) or not cart_items:
            raise ValueError("Cart is empty.")

        payment_method_clean = str(payment_method or "cash_on_pickup").strip().lower()
        if payment_method_clean not in self.VALID_PAYMENT_METHODS:
            raise ValueError("Unsupported payment method selected.")

        clean_idem = str(idempotency_key).strip()[:80] if idempotency_key else None
        clean_notes = str(special_instructions).strip()[:500] if special_instructions else None
        clean_coupon = str(coupon_code).strip().upper()[:30] if coupon_code else None

        # Aggregate quantities per food_id before stock verification to prevent duplicate-row stock bypass
        qty_by_fid: Dict[int, int] = {}
        for it in cart_items:
            if not isinstance(it, dict) or "id" not in it:
                raise ValueError("Invalid item in cart.")
            try:
                fid = int(it["id"])
                qty = int(it.get("quantity", 1))
            except (TypeError, ValueError):
                raise ValueError("Invalid cart item ID or quantity.")
            if fid <= 0 or qty <= 0 or qty > 50:
                raise ValueError("Item quantity must be between 1 and 50.")
            qty_by_fid[fid] = qty_by_fid.get(fid, 0) + qty

        aggregated_items = [{"id": fid, "quantity": qty} for fid, qty in qty_by_fid.items()]

        with self._order_lock, db_transaction():
            backend = getattr(g, "db_backend", "sqlite")
            for_update = " FOR UPDATE" if backend in ("postgres", "mysql") else ""

            if clean_idem:
                existing = query_db(
                    "SELECT id, order_number, final_amount, payment_status, estimated_prep_time, pickup_time FROM orders WHERE idempotency_key = %s",
                    (clean_idem,),
                    one=True,
                )
                if existing:
                    return {
                        "order_id": existing["id"],
                        "order_number": existing["order_number"],
                        "final_amount": float(existing["final_amount"]),
                        "prep_calc": {
                            "prep_minutes": int(existing["estimated_prep_time"]),
                            "pickup_time_str": str(existing.get("pickup_time") or ""),
                        },
                        "payment_status": existing["payment_status"],
                        "duplicate_prevented": True,
                    }

            student_row = query_db(
                f"SELECT id, wallet_balance, pseudo_user_id FROM users WHERE id = %s{for_update}",
                (int(student_id),),
                one=True,
            )
            if not student_row:
                raise ValueError("Student account not found.")
            pseudo_uid = student_row.get("pseudo_user_id") or ensure_user_pseudo_id(int(student_id))
            origin = self._clean_origin(data_origin)
            is_genuine = 1 if origin == "PRODUCTION" else 0
            clean_slot = str(advance_slot_label).strip()[:30] if advance_slot_label else None
            adv_flag = 1 if is_advance_order or clean_slot else 0

            subtotal = 0.0
            resolved_items: List[Dict[str, Any]] = []

            for fid, qty in qty_by_fid.items():
                food = query_db(f"""
                    SELECT f.*, COALESCE(c.name, 'Uncategorized') AS category_name
                    FROM food_items f
                    LEFT JOIN food_categories c ON f.category_id = c.id
                    WHERE f.id = %s{for_update}
                """, (fid,), one=True)
                if not food or int(food["is_available"]) == 0 or int(food.get("is_archived") or 0) == 1:
                    raise ValueError(f"Item '{food['name'] if food else 'Unknown'}' is currently out of stock.")
                if int(food.get("stock_quantity") or 0) < qty:
                    raise ValueError(f"Only {food.get('stock_quantity', 0)} portions of '{food['name']}' available.")

                unit_price = float(food["price"])
                subtotal += unit_price * qty
                resolved_items.append({
                    "id": fid,
                    "name": food["name"],
                    "category_id": food["category_id"],
                    "category_name": food["category_name"],
                    "stock_before": int(food.get("stock_quantity") or 0),
                    "quantity": qty,
                    "unit_price": unit_price,
                    "subtotal": round(unit_price * qty, 2),
                })

            discount_amount = 0.0
            if clean_coupon:
                coupon = query_db(
                    "SELECT * FROM coupons WHERE code = %s AND is_active = 1 AND expiry_date >= CURDATE()",
                    (clean_coupon,),
                    one=True,
                )
                if coupon and subtotal >= float(coupon["min_order_amount"]):
                    if float(coupon["discount_percent"]) > 0:
                        discount_amount = (subtotal * float(coupon["discount_percent"])) / 100.0
                        discount_amount = min(discount_amount, float(coupon["max_discount"]))
                    else:
                        discount_amount = min(float(coupon["discount_amount"]), subtotal)

            tax_amount = round(max(0.0, subtotal - discount_amount) * Config.TAX_RATE, 2)
            final_amount = round(max(0.0, subtotal - discount_amount + tax_amount), 2)

            norm_priority = str(order_priority or "NORMAL").strip().upper()
            if norm_priority not in ("NORMAL", "HIGH", "EXPRESS"):
                norm_priority = "NORMAL"

            prep_calc = self.calculate_smart_prep_time(aggregated_items, priority=norm_priority)
            order_num = f"ORD-{datetime.datetime.now().strftime('%m%d')}-{secrets.token_hex(2).upper()}"
            order_uuid = str(uuid.uuid4())
            scheduled_str = prep_calc["pickup_time"].strftime("%Y-%m-%d %H:%M:%S")

            if payment_method_clean == "wallet":
                deducted = execute_db("""
                    UPDATE users
                    SET wallet_balance = wallet_balance - %s
                    WHERE id = %s AND wallet_balance >= %s
                """, (final_amount, int(student_id), final_amount))
                if not deducted:
                    raise ValueError("Insufficient dining wallet balance for this order.")

            payment_status = "PAID" if payment_method_clean in ("upi", "card", "wallet") else "PENDING"

            order_id = execute_db("""
                INSERT INTO orders (
                    order_number, order_uuid, student_id, pseudo_user_id,
                    total_amount, discount_amount, tax_amount, tax_rate_applied,
                    final_amount, payment_method, payment_status, order_status,
                    estimated_prep_time, pickup_time, scheduled_pickup_at, special_instructions, order_priority,
                    payment_confirmed_at, is_advance_order, advance_slot_label, seat_booking_id,
                    prep_timing_quality, idempotency_key, data_origin, is_genuine_order, dataset_eligible,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                          """ + ("NOW()" if payment_status == "PAID" else "NULL") + """,
                          %s, %s, %s, 'NONE', %s, %s, %s, 0, NOW(), NOW())
            """, (
                order_num, order_uuid, int(student_id), pseudo_uid,
                round(subtotal, 2), round(discount_amount, 2), tax_amount, Config.TAX_RATE,
                final_amount, payment_method_clean, payment_status, "PLACED",
                prep_calc["prep_minutes"], scheduled_str, scheduled_str, clean_notes, norm_priority,
                adv_flag, clean_slot, int(seat_booking_id) if seat_booking_id else None,
                clean_idem, origin, is_genuine,
            ))

            if seat_booking_id:
                execute_db(
                    "UPDATE seat_bookings SET linked_order_id = COALESCE(linked_order_id, %s) WHERE id = %s AND student_id = %s",
                    (order_id, int(seat_booking_id), int(student_id)),
                )

            for item in resolved_items:
                execute_db("""
                    INSERT INTO order_items
                    (order_id, food_id, food_name_snapshot, category_id_snapshot, category_name_snapshot, quantity, unit_price, subtotal)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, (order_id, item["id"], item["name"], item["category_id"], item["category_name"], item["quantity"], item["unit_price"], item["subtotal"]))

                affected = execute_db("""
                    UPDATE food_items
                    SET total_orders = total_orders + %s,
                        stock_quantity = stock_quantity - %s,
                        is_available = CASE WHEN stock_quantity - %s <= 0 THEN 0 ELSE is_available END
                    WHERE id = %s AND is_available = 1 AND stock_quantity >= %s
                """, (item["quantity"], item["quantity"], item["quantity"], item["id"], item["quantity"]))
                if not affected:
                    raise ValueError(f"Concurrent stock depletion for '{item['name']}'. Please retry.")

                _log_menu_stock_tx(
                    food_id=item["id"],
                    tx_type="ORDER_DEDUCT",
                    qty_delta=-int(item["quantity"]),
                    stock_before=item["stock_before"],
                    stock_after=max(0, item["stock_before"] - int(item["quantity"])),
                    order_id=order_id,
                    actor_user_id=int(student_id),
                    reference_key=f"ORD_DEDUCT:{order_id}:{item['id']}",
                    notes=f"Placed Order #{order_num}",
                )

            inventory_service.consume_for_order(
                resolved_items,
                order_number=order_num,
                order_id=order_id,
                actor_user_id=int(student_id),
            )

            tx_ref = f"TXN-{uuid.uuid4().hex[:12].upper()}"
            pay_idem = f"PAY:{clean_idem}" if clean_idem else None
            execute_db("""
                INSERT INTO payments
                (order_id, student_id, amount, payment_method, payment_status, transaction_type, transaction_ref, idempotency_key, processed_at, created_at)
                VALUES (%s, %s, %s, %s, %s, 'CHARGE', %s, %s, NOW(), NOW())
            """, (order_id, int(student_id), final_amount, payment_method_clean, payment_status, tx_ref, pay_idem))

            execute_db("""
                INSERT INTO notifications (user_id, title, message, type, link, created_at)
                VALUES (%s, %s, %s, 'order', %s, NOW())
            """, (
                int(student_id),
                f"Order Placed #{order_num}",
                f"Your order #{order_num} for ₹{final_amount:.2f} is placed! Estimated ready at {prep_calc['pickup_time_str']}.",
                f"/student/order-track/{order_id}",
            ))

        logger.info("order_placed", extra={"event": "order_placed", "extra_data": {"order_id": order_id, "order_number": order_num, "payment_method": payment_method_clean}})
        return {
            "order_id": order_id,
            "order_number": order_num,
            "final_amount": final_amount,
            "prep_calc": prep_calc,
            "payment_status": payment_status,
        }

    @staticmethod
    def _parse_dt(val: Any) -> datetime.datetime:
        if hasattr(val, "hour"):
            return val
        return datetime.datetime.strptime(str(val).split(".")[0], "%Y-%m-%d %H:%M:%S")

    def update_order_status(self, order_id: int, new_status: str) -> bool:
        """
        Transitions order status and records lifecycle timestamps, actual prep duration,
        total wait duration, actual pickup timestamp, and research dataset eligibility.
        """
        valid_statuses = ["PLACED", "ACCEPTED", "PREPARING", "READY", "COMPLETED", "CANCELLED"]
        if new_status not in valid_statuses:
            raise ValueError(f"Invalid order status: {new_status}")

        now = datetime.datetime.now()
        with self._order_lock, db_transaction():
            order = query_db("SELECT * FROM orders WHERE id = %s", (order_id,), one=True)
            if not order:
                return False

            curr_status = str(order.get("order_status") or "").upper()
            if curr_status in ("CANCELLED", "FAILED") and new_status != curr_status:
                raise ValueError(f"Cannot transition order out of terminal status '{curr_status}'.")
            if curr_status == "COMPLETED" and new_status != "COMPLETED":
                raise ValueError("Cannot revert an already COMPLETED order.")

            if new_status == "ACCEPTED":
                execute_db(
                    "UPDATE orders SET order_status = %s, accepted_at = COALESCE(accepted_at, NOW()), updated_at = NOW() WHERE id = %s",
                    (new_status, order_id),
                )
            elif new_status == "PREPARING":
                execute_db(
                    "UPDATE orders SET order_status = %s, accepted_at = COALESCE(accepted_at, NOW()), preparing_at = COALESCE(preparing_at, NOW()), updated_at = NOW() WHERE id = %s",
                    (new_status, order_id),
                )
            elif new_status == "READY":
                is_rescue = int(order.get("is_rescue_order") or 0) == 1
                has_prep_start = bool(order.get("preparing_at"))
                start_raw = order.get("preparing_at") or order.get("accepted_at") or order.get("created_at")
                actual_mins = None
                timing_qual = "PRE_MADE_RESCUE" if is_rescue else ("EXACT" if has_prep_start else "ESTIMATED_FALLBACK")
                if not is_rescue and start_raw:
                    try:
                        start_dt = self._parse_dt(start_raw)
                        actual_mins = round(max(1.0, (now - start_dt).total_seconds() / 60.0), 2)
                    except Exception:
                        actual_mins = None
                execute_db("""
                    UPDATE orders
                    SET order_status = %s,
                        accepted_at = COALESCE(accepted_at, created_at, NOW()),
                        preparing_at = COALESCE(preparing_at, accepted_at, created_at, NOW()),
                        ready_at = COALESCE(ready_at, NOW()),
                        actual_prep_minutes = COALESCE(actual_prep_minutes, %s),
                        prep_timing_quality = CASE WHEN prep_timing_quality IN ('EXACT', 'PRE_MADE_RESCUE') THEN prep_timing_quality ELSE %s END,
                        updated_at = NOW()
                    WHERE id = %s
                """, (new_status, actual_mins, timing_qual, order_id))
            elif new_status == "COMPLETED":
                is_rescue = int(order.get("is_rescue_order") or 0) == 1
                has_prep_start = bool(order.get("preparing_at"))
                start_raw = order.get("preparing_at") or order.get("accepted_at") or order.get("created_at")
                actual_mins = None
                if not is_rescue and not order.get("actual_prep_minutes") and start_raw:
                    try:
                        start_dt = self._parse_dt(start_raw)
                        actual_mins = round(max(1.0, (now - start_dt).total_seconds() / 60.0), 2)
                    except Exception:
                        actual_mins = None
                total_wait_mins = None
                if order.get("created_at"):
                    try:
                        crt_dt = self._parse_dt(order["created_at"])
                        total_wait_mins = round(max(1.0, (now - crt_dt).total_seconds() / 60.0), 2)
                    except Exception:
                        total_wait_mins = None

                timing_qual = "PRE_MADE_RESCUE" if is_rescue else (
                    order.get("prep_timing_quality") if order.get("prep_timing_quality") in ("EXACT", "ESTIMATED_FALLBACK")
                    else ("EXACT" if has_prep_start else "ESTIMATED_FALLBACK")
                )
                is_genuine = int(order.get("is_genuine_order") if order.get("is_genuine_order") is not None else 1)
                final_pay_paid = 1 if (order.get("payment_status") == "PAID" or order.get("payment_method") == "cash_on_pickup") else 0
                eligible_flag = 1 if (is_genuine == 1 and final_pay_paid == 1) else 0

                execute_db("""
                    UPDATE orders
                    SET order_status = %s,
                        accepted_at = COALESCE(accepted_at, created_at),
                        preparing_at = COALESCE(preparing_at, accepted_at, created_at),
                        ready_at = COALESCE(ready_at, NOW()),
                        completed_at = COALESCE(completed_at, NOW()),
                        actual_pickup_at = COALESCE(actual_pickup_at, NOW()),
                        actual_prep_minutes = COALESCE(actual_prep_minutes, %s),
                        total_wait_minutes = COALESCE(total_wait_minutes, %s),
                        prep_timing_quality = %s,
                        dataset_eligible = %s,
                        updated_at = NOW()
                    WHERE id = %s
                """, (new_status, actual_mins, total_wait_mins, timing_qual, eligible_flag, order_id))

                if order["payment_method"] == "cash_on_pickup":
                    execute_db(
                        "UPDATE orders SET payment_status = 'PAID', payment_confirmed_at = COALESCE(payment_confirmed_at, NOW()) WHERE id = %s",
                        (order_id,),
                    )
                    execute_db(
                        "UPDATE payments SET payment_status = 'PAID', processed_at = NOW() WHERE order_id = %s AND COALESCE(transaction_type, 'CHARGE') = 'CHARGE'",
                        (order_id,),
                    )

                if is_rescue:
                    execute_db("""
                        UPDATE food_rescue_claims
                        SET claim_status = 'PICKED_UP', picked_up_at = COALESCE(picked_up_at, NOW())
                        WHERE claim_order_id = %s AND claim_status != 'CANCELLED'
                    """, (order_id,))

                execute_db("UPDATE feedback SET is_verified_purchase = 1 WHERE order_id = %s", (order_id,))
            else:
                execute_db("UPDATE orders SET order_status = %s, dataset_eligible = 0, updated_at = NOW() WHERE id = %s", (new_status, order_id))

            messages = {
                "ACCEPTED": f"Chef has accepted your order #{order['order_number']}. Preparing soon!",
                "PREPARING": f"Order #{order['order_number']} is now sizzling on the stove!",
                "READY": f"ORDER READY! Please collect #{order['order_number']} at the Canteen Counter.",
                "COMPLETED": f"Enjoy your meal! Order #{order['order_number']} completed. Please leave a review.",
                "CANCELLED": f"Order #{order['order_number']} was cancelled.",
            }
            if new_status in messages:
                execute_db("""
                    INSERT INTO notifications (user_id, title, message, type, link, created_at)
                    VALUES (%s, %s, %s, 'order', %s, NOW())
                """, (
                    order["student_id"],
                    f"Order {new_status.title()} #{order['order_number']}",
                    messages[new_status],
                    f"/student/order-track/{order_id}",
                ))
        return True

    def cancel_order(
        self,
        order_id: int,
        user_id: int,
        role: str = "student",
        reason: str = None,
        require_rescue_safety: bool = True,
    ) -> dict:
        """
        Atomically cancels an order in PLACED, ACCEPTED, PREPARING, or READY status:
        - Applies 80% refund and 20% cancellation fee policy on paid orders.
        - If cancelled before preparation (PLACED/ACCEPTED), restores menu stock & availability.
        - If cancelled during PREPARING/READY, creates a Food Rescue Offer requiring
          kitchen staff food-safety confirmation before peer visibility.
        """
        from services.rescue_service import rescue_service

        clean_reason = str(reason).strip()[:300] if reason else None
        with self._order_lock, db_transaction():
            backend = getattr(g, "db_backend", "sqlite")
            for_update = " FOR UPDATE" if backend in ("postgres", "mysql") else ""
            order = query_db(f"SELECT * FROM orders WHERE id = %s{for_update}", (order_id,), one=True)
            if not order:
                raise ValueError("Order not found.")

            if role not in ["admin", "staff"] and int(order["student_id"]) != int(user_id):
                raise PermissionError("You are not authorized to cancel this order.")

            if order["order_status"] == "COMPLETED":
                raise ValueError("Cannot cancel this order because it has already been completed and collected.")
            if order["order_status"] == "CANCELLED":
                raise ValueError("This order has already been cancelled.")
            if order["order_status"] not in ["PLACED", "ACCEPTED", "PREPARING", "READY"]:
                raise ValueError(f"Order in '{order['order_status']}' status cannot be cancelled.")

            final_amount = float(order["final_amount"])
            is_paid = (order["payment_status"] == "PAID")

            if is_paid:
                cancellation_fee = round(final_amount * Config.CANCEL_FEE_RATE, 2)
                refund_amount = round(final_amount * Config.CANCEL_REFUND_RATE, 2)
            else:
                cancellation_fee = 0.00
                refund_amount = 0.00

            is_cooking_or_ready = order["order_status"] in ["PREPARING", "READY"]
            rescue_offers = []

            if not is_cooking_or_ready:
                order_items = query_db("SELECT food_id, quantity FROM order_items WHERE order_id = %s", (order_id,)) or []
                for item in order_items:
                    fid = item["food_id"]
                    qty = item["quantity"]
                    f_row = query_db("SELECT stock_quantity FROM food_items WHERE id = %s", (fid,), one=True)
                    before_qty = int((f_row or {}).get("stock_quantity") or 0)
                    execute_db("""
                        UPDATE food_items
                        SET stock_quantity = stock_quantity + %s,
                            is_available = 1,
                            total_orders = CASE WHEN total_orders >= %s THEN total_orders - %s ELSE 0 END
                        WHERE id = %s
                    """, (qty, qty, qty, fid))
                    _log_menu_stock_tx(
                        food_id=fid,
                        tx_type="ORDER_RESTORE",
                        qty_delta=int(qty),
                        stock_before=before_qty,
                        stock_after=before_qty + int(qty),
                        order_id=order_id,
                        actor_user_id=user_id,
                        reference_key=f"ORD_RESTORE:{order_id}:{fid}",
                        notes=f"Restored from cancelled Order #{order['order_number']}",
                    )
                inventory_service.restore_for_order(
                    order_items,
                    order_number=order["order_number"],
                    order_id=order_id,
                    actor_user_id=user_id,
                )

            effective_reason = clean_reason or f"Cancelled by {role} while {order['order_status']}"
            if is_paid:
                updated = execute_db("""
                    UPDATE orders
                    SET order_status = 'CANCELLED', payment_status = 'REFUNDED',
                        cancellation_fee = %s, refund_amount = %s, cancellation_reason = %s,
                        dataset_eligible = 0, cancelled_at = NOW(), updated_at = NOW()
                    WHERE id = %s AND order_status != 'CANCELLED'
                """, (cancellation_fee, refund_amount, effective_reason, order_id))
                if not updated:
                    raise ValueError("Concurrent cancellation already processed; duplicate refund prevented.")

                execute_db("""
                    UPDATE users
                    SET wallet_balance = wallet_balance + %s
                    WHERE id = %s
                """, (refund_amount, order["student_id"]))

                execute_db("""
                    UPDATE payments SET payment_status = 'REFUNDED', processed_at = NOW()
                    WHERE order_id = %s AND COALESCE(transaction_type, 'CHARGE') = 'CHARGE'
                """, (order_id,))
                ref_idem = f"REF:{order_id}"
                existing_ref = query_db("SELECT 1 AS hit FROM payments WHERE idempotency_key = %s", (ref_idem,), one=True)
                if not existing_ref:
                    execute_db("""
                        INSERT INTO payments
                        (order_id, student_id, amount, payment_method, payment_status, transaction_type, transaction_ref, idempotency_key, processed_at, created_at)
                        VALUES (%s, %s, %s, 'wallet', 'REFUNDED', 'REFUND', %s, %s, NOW(), NOW())
                    """, (order_id, order["student_id"], refund_amount, f"REF-{uuid.uuid4().hex[:10].upper()}", ref_idem))
            else:
                updated = execute_db("""
                    UPDATE orders
                    SET order_status = 'CANCELLED', payment_status = 'CANCELLED',
                        cancellation_fee = 0.00, refund_amount = 0.00, cancellation_reason = %s,
                        dataset_eligible = 0, cancelled_at = NOW(), updated_at = NOW()
                    WHERE id = %s AND order_status != 'CANCELLED'
                """, (effective_reason, order_id))
                if not updated:
                    raise ValueError("Concurrent cancellation already processed.")

                execute_db("""
                    UPDATE payments SET payment_status = 'CANCELLED', processed_at = NOW()
                    WHERE order_id = %s AND COALESCE(transaction_type, 'CHARGE') = 'CHARGE'
                """, (order_id,))

            if int(order.get("is_rescue_order") or 0) == 1:
                execute_db("""
                    UPDATE food_rescue_claims
                    SET claim_status = 'CANCELLED', cancelled_at = COALESCE(cancelled_at, NOW()), measured_waste_avoided_kg = 0.0
                    WHERE claim_order_id = %s
                """, (order_id,))

            if is_cooking_or_ready:
                rescue_offers = rescue_service.create_rescue_offers_for_order(
                    order_id,
                    order["student_id"],
                    require_safety_verification=require_rescue_safety,
                )

            updated_user = query_db("SELECT wallet_balance FROM users WHERE id = %s", (order["student_id"],), one=True)
            new_wallet_balance = float(updated_user["wallet_balance"]) if updated_user else 0.0

            reason_text = f" Reason: {clean_reason}." if clean_reason else ""
            if refund_amount > 0:
                refund_text = f" ₹{refund_amount:.2f} (80% refund) credited to your dining wallet (₹{cancellation_fee:.2f} cancellation fee applied)."
            else:
                refund_text = ""

            notif_msg = f"Your order #{order['order_number']} has been cancelled.{reason_text}{refund_text}"
            execute_db("""
                INSERT INTO notifications (user_id, title, message, type, link, created_at)
                VALUES (%s, %s, %s, 'order', %s, NOW())
            """, (
                order["student_id"],
                f"Order Cancelled #{order['order_number']}",
                notif_msg,
                f"/student/order-track/{order_id}",
            ))

        logger.info("order_cancelled", extra={"event": "order_cancelled", "extra_data": {"order_id": order_id, "refund_amount": refund_amount}})
        return {
            "success": True,
            "order_id": order_id,
            "order_number": order["order_number"],
            "refund_amount": refund_amount,
            "cancellation_fee": cancellation_fee,
            "rescue_offers_created": len(rescue_offers),
            "rescue_offers": rescue_offers,
            "new_wallet_balance": new_wallet_balance,
            "message": notif_msg,
        }


def random_str(length=4):
    return "".join(secrets.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(length))


# Singleton instance
order_service = OrderService()

import datetime
import uuid
from typing import Dict, Any, List
from database.db import query_db, execute_db, db_transaction
from config import Config
from services.inventory_service import inventory_service


class OrderService:
    """
    Handles Order Lifecycle, Atomic Transactions, AI Kitchen Prep Estimation,
    Actual Prep Duration Tracking, and Circular Cancellation Refunds.
    """

    def calculate_smart_prep_time(self, item_specs: List[Any], priority: str = "NORMAL") -> Dict[str, Any]:
        """Delegates prep & queue wait estimation to AI PrepTimePredictionEngine."""
        from ai.prep_time_prediction import prep_time_predictor
        return prep_time_predictor.estimate_prep_and_queue(item_specs, priority=priority)

    def place_order(
        self,
        student_id: int,
        cart_items: List[Dict[str, Any]],
        payment_method: str = "cash_on_pickup",
        coupon_code: str = None,
        special_instructions: str = None,
        order_priority: str = "NORMAL",
    ) -> Dict[str, Any]:
        """
        Places an order inside an atomic database transaction:
        verifies stock, validates coupons, charges wallet if selected, records order & items,
        decrements prepared stock and proportional raw ingredients, and notifies student.
        """
        if not cart_items:
            raise ValueError("Cart is empty.")

        with db_transaction():
            subtotal = 0.0
            resolved_items: List[Dict[str, Any]] = []

            for it in cart_items:
                fid = int(it["id"])
                qty = int(it["quantity"])
                if qty <= 0:
                    raise ValueError("Quantity must be greater than zero.")
                food = query_db("SELECT * FROM food_items WHERE id = %s", (fid,), one=True)
                if not food or int(food["is_available"]) == 0:
                    raise ValueError(f"Item '{food['name'] if food else 'Unknown'}' is currently out of stock.")
                if int(food.get("stock_quantity") or 0) < qty:
                    raise ValueError(f"Only {food.get('stock_quantity', 0)} portions of '{food['name']}' available.")

                unit_price = float(food["price"])
                subtotal += unit_price * qty
                resolved_items.append({
                    "id": fid,
                    "quantity": qty,
                    "unit_price": unit_price,
                    "subtotal": round(unit_price * qty, 2),
                })

            discount_amount = 0.0
            if coupon_code:
                coupon = query_db("SELECT * FROM coupons WHERE code = %s AND is_active = 1", (coupon_code,), one=True)
                if coupon and subtotal >= float(coupon["min_order_amount"]):
                    if float(coupon["discount_percent"]) > 0:
                        discount_amount = (subtotal * float(coupon["discount_percent"])) / 100.0
                        discount_amount = min(discount_amount, float(coupon["max_discount"]))
                    else:
                        discount_amount = min(float(coupon["discount_amount"]), subtotal)

            tax_amount = round((subtotal - discount_amount) * Config.TAX_RATE, 2)
            final_amount = round(subtotal - discount_amount + tax_amount, 2)

            norm_priority = str(order_priority or "NORMAL").strip().upper()
            if norm_priority not in ("NORMAL", "HIGH", "EXPRESS"):
                norm_priority = "NORMAL"

            prep_calc = self.calculate_smart_prep_time(cart_items, priority=norm_priority)
            order_num = f"ORD-{datetime.datetime.now().strftime('%m%d')}-{random_str(4).upper()}"
            payment_method_clean = payment_method.lower()

            if payment_method_clean == "wallet":
                deducted = execute_db("""
                    UPDATE users
                    SET wallet_balance = wallet_balance - %s
                    WHERE id = %s AND wallet_balance >= %s
                """, (final_amount, student_id, final_amount))
                if not deducted:
                    raise ValueError("Insufficient dining wallet balance for this order.")

            payment_status = "PAID" if payment_method_clean in ["upi", "card", "wallet", "paypal"] else "PENDING"

            order_id = execute_db("""
                INSERT INTO orders (
                    order_number, student_id, total_amount, discount_amount, tax_amount,
                    final_amount, payment_method, payment_status, order_status,
                    estimated_prep_time, pickup_time, special_instructions, order_priority, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW(), NOW())
            """, (
                order_num, student_id, round(subtotal, 2), round(discount_amount, 2), tax_amount,
                final_amount, payment_method_clean, payment_status, "PLACED",
                prep_calc["prep_minutes"], prep_calc["pickup_time"].strftime("%Y-%m-%d %H:%M:%S"),
                special_instructions, norm_priority,
            ))

            for item in resolved_items:
                execute_db("""
                    INSERT INTO order_items (order_id, food_id, quantity, unit_price, subtotal)
                    VALUES (%s, %s, %s, %s, %s)
                """, (order_id, item["id"], item["quantity"], item["unit_price"], item["subtotal"]))

                execute_db("""
                    UPDATE food_items
                    SET total_orders = total_orders + %s,
                        stock_quantity = CASE WHEN stock_quantity >= %s THEN stock_quantity - %s ELSE 0 END
                    WHERE id = %s
                """, (item["quantity"], item["quantity"], item["quantity"], item["id"]))

            # Proportional raw ingredient tracking via BOM
            inventory_service.consume_for_order(resolved_items, order_number=order_num)

            tx_ref = f"TXN-{uuid.uuid4().hex[:10].upper()}"
            execute_db("""
                INSERT INTO payments (order_id, student_id, amount, payment_method, payment_status, transaction_ref, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, NOW())
            """, (order_id, student_id, final_amount, payment_method_clean, payment_status, tx_ref))

            execute_db("""
                INSERT INTO notifications (user_id, title, message, type, link, created_at)
                VALUES (%s, %s, %s, 'order', %s, NOW())
            """, (
                student_id,
                f"Order Placed #{order_num}",
                f"Your order #{order_num} for ₹{final_amount:.2f} is placed! Estimated ready at {prep_calc['pickup_time_str']}.",
                f"/student/order-track/{order_id}",
            ))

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
        Transitions order status and records lifecycle timestamps + actual prep duration
        so PrepTimePredictionEngine improves from completed kitchen cycles.
        """
        valid_statuses = ["PLACED", "ACCEPTED", "PREPARING", "READY", "COMPLETED", "CANCELLED"]
        if new_status not in valid_statuses:
            raise ValueError(f"Invalid order status: {new_status}")

        order = query_db("SELECT * FROM orders WHERE id = %s", (order_id,), one=True)
        if not order:
            return False

        now = datetime.datetime.now()
        with db_transaction():
            if new_status == "ACCEPTED":
                execute_db("UPDATE orders SET order_status = %s, accepted_at = NOW(), updated_at = NOW() WHERE id = %s", (new_status, order_id))
            elif new_status == "PREPARING":
                execute_db("UPDATE orders SET order_status = %s, preparing_at = NOW(), updated_at = NOW() WHERE id = %s", (new_status, order_id))
            elif new_status == "READY":
                start_raw = order.get("preparing_at") or order.get("created_at")
                actual_mins = None
                try:
                    start_dt = self._parse_dt(start_raw)
                    actual_mins = round(max(1.0, (now - start_dt).total_seconds() / 60.0), 2)
                except Exception:
                    actual_mins = None
                execute_db("""
                    UPDATE orders
                    SET order_status = %s,
                        preparing_at = COALESCE(preparing_at, NOW()),
                        ready_at = NOW(),
                        actual_prep_minutes = COALESCE(%s, actual_prep_minutes),
                        updated_at = NOW()
                    WHERE id = %s
                """, (new_status, actual_mins, order_id))
            elif new_status == "COMPLETED":
                start_raw = order.get("preparing_at") or order.get("accepted_at") or order.get("created_at")
                actual_mins = None
                if not order.get("actual_prep_minutes") and start_raw:
                    try:
                        start_dt = self._parse_dt(start_raw)
                        actual_mins = round(max(1.0, (now - start_dt).total_seconds() / 60.0), 2)
                    except Exception:
                        actual_mins = None
                execute_db("""
                    UPDATE orders
                    SET order_status = %s, completed_at = NOW(),
                        actual_prep_minutes = COALESCE(actual_prep_minutes, %s),
                        updated_at = NOW()
                    WHERE id = %s
                """, (new_status, actual_mins, order_id))
                if order["payment_method"] == "cash_on_pickup":
                    execute_db("UPDATE orders SET payment_status = 'PAID' WHERE id = %s", (order_id,))
                    execute_db("UPDATE payments SET payment_status = 'SUCCESS' WHERE order_id = %s", (order_id,))
            else:
                execute_db("UPDATE orders SET order_status = %s, updated_at = NOW() WHERE id = %s", (new_status, order_id))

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
        - If cancelled before preparation (PLACED/ACCEPTED), restores menu stock.
        - If cancelled during PREPARING/READY, creates a Food Rescue Offer requiring
          kitchen staff food-safety confirmation before peer visibility.
        """
        from services.rescue_service import rescue_service

        with db_transaction():
            order = query_db("SELECT * FROM orders WHERE id = %s", (order_id,), one=True)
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
                    execute_db("""
                        UPDATE food_items
                        SET stock_quantity = stock_quantity + %s,
                            total_orders = CASE WHEN total_orders >= %s THEN total_orders - %s ELSE 0 END
                        WHERE id = %s
                    """, (qty, qty, qty, fid))
                inventory_service.restore_for_order(order_items, order_number=order["order_number"])

            if is_paid:
                # Guard against double refund using order_status != 'CANCELLED' condition
                updated = execute_db("""
                    UPDATE orders
                    SET order_status = 'CANCELLED', payment_status = 'REFUNDED',
                        cancellation_fee = %s, refund_amount = %s, cancellation_reason = %s,
                        cancelled_at = NOW(), updated_at = NOW()
                    WHERE id = %s AND order_status != 'CANCELLED'
                """, (cancellation_fee, refund_amount, reason, order_id))
                if not updated:
                    raise ValueError("Concurrent cancellation already processed; duplicate refund prevented.")

                execute_db("""
                    UPDATE users
                    SET wallet_balance = wallet_balance + %s
                    WHERE id = %s
                """, (refund_amount, order["student_id"]))

                execute_db("""
                    UPDATE payments SET payment_status = 'REFUNDED' WHERE order_id = %s
                """, (order_id,))
            else:
                execute_db("""
                    UPDATE orders
                    SET order_status = 'CANCELLED', payment_status = 'CANCELLED',
                        cancellation_fee = 0.00, refund_amount = 0.00, cancellation_reason = %s,
                        cancelled_at = NOW(), updated_at = NOW()
                    WHERE id = %s AND order_status != 'CANCELLED'
                """, (reason, order_id))

                execute_db("""
                    UPDATE payments SET payment_status = 'CANCELLED' WHERE order_id = %s
                """, (order_id,))

            if is_cooking_or_ready:
                rescue_offers = rescue_service.create_rescue_offers_for_order(
                    order_id,
                    order["student_id"],
                    require_safety_verification=require_rescue_safety,
                )

            updated_user = query_db("SELECT wallet_balance FROM users WHERE id = %s", (order["student_id"],), one=True)
            new_wallet_balance = float(updated_user["wallet_balance"]) if updated_user else 0.0

            reason_text = f" Reason: {reason}." if reason else ""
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
    import random
    import string
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=length))


# Singleton instance
order_service = OrderService()

import datetime
import random
import uuid
from typing import List, Dict, Any, Optional
from database.db import query_db, execute_db, db_transaction
from services.notification_service import notification_service
from config import Config


class RescueService:
    """
    Intelligent Food Rescue Optimization Service:
    - Preserves cancellation & pricing policy: 80% student refund, 20% fee, 10% resale discount
    - Enforces authorized kitchen-staff food safety confirmation before peer visibility
    - Uses RescueOptimizationEngine for predictive claim likelihood & adaptive expiry windows
    - Concurrency-safe atomic transactions preventing duplicate purchases or double claims
    - Tracks full environmental & operational conversion KPIs
    """

    DEFAULT_EXPIRY_MINUTES = 45
    DEFAULT_DISCOUNT_PERCENT = getattr(Config, "RESCUE_DISCOUNT_PERCENT", 10)
    AVG_MEAL_WEIGHT_KG = 0.35

    def _sync_expired_offers(self):
        """Marks any non-claimed offers whose freshness deadline has passed as EXPIRED."""
        execute_db("""
            UPDATE food_rescue_offers
            SET offer_status = 'EXPIRED'
            WHERE offer_status IN ('AVAILABLE', 'PENDING_SAFETY_CHECK')
              AND expires_at < NOW()
        """)

    def create_rescue_offers_for_order(
        self,
        order_id: int,
        original_student_id: int,
        require_safety_verification: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Creates Food Rescue Offers for items in an order cancelled during PREPARING or READY state.
        When require_safety_verification=True, offers enter 'PENDING_SAFETY_CHECK' until an
        authorized staff member confirms food safety.
        """
        from ai.rescue_optimizer import rescue_optimizer

        order = query_db("SELECT * FROM orders WHERE id = %s", (order_id,), one=True)
        if not order:
            return []

        items = query_db("""
            SELECT oi.*, f.name as food_name, f.price as catalog_price, f.image_url, f.is_veg
            FROM order_items oi
            JOIN food_items f ON oi.food_id = f.id
            WHERE oi.order_id = %s
        """, (order_id,)) or []

        created_offers: List[Dict[str, Any]] = []
        now = datetime.datetime.now()

        for item in items:
            fid = int(item["food_id"])
            timing = rescue_optimizer.evaluate_rescue_offer_timing(fid, now=now)
            rec_window = int(timing.get("recommended_window_minutes", self.DEFAULT_EXPIRY_MINUTES))
            pred_prob = float(timing.get("predicted_claim_prob", 0.70))
            strategy_variant = timing.get("strategy_variant", "adaptive_bayesian")

            expires_at_dt = now + datetime.timedelta(minutes=rec_window)
            expires_at_str = expires_at_dt.strftime("%Y-%m-%d %H:%M:%S")

            orig_price = float(item["unit_price"])
            discount_pct = self.DEFAULT_DISCOUNT_PERCENT
            rescue_price = round(orig_price * (1.0 - (discount_pct / 100.0)), 2)
            qty = int(item["quantity"])

            initial_status = "PENDING_SAFETY_CHECK" if require_safety_verification else "AVAILABLE"
            safety_flag = 0 if require_safety_verification else 1

            offer_id = execute_db("""
                INSERT INTO food_rescue_offers
                (original_order_id, original_student_id, food_id, food_name, quantity_available, quantity_claimed,
                 original_price, rescue_price, discount_percent, offer_status, collection_point, expires_at,
                 safety_verified, predicted_claim_prob, recommended_window_minutes, strategy_variant, created_at)
                VALUES (%s, %s, %s, %s, %s, 0, %s, %s, %s, %s, 'College Canteen Central Counter', %s, %s, %s, %s, %s, NOW())
            """, (
                order_id,
                original_student_id,
                fid,
                item["food_name"],
                qty,
                orig_price,
                rescue_price,
                discount_pct,
                initial_status,
                expires_at_str,
                safety_flag,
                pred_prob,
                rec_window,
                strategy_variant,
            ))

            offer_record = {
                "offer_id": offer_id,
                "food_id": fid,
                "food_name": item["food_name"],
                "quantity": qty,
                "original_price": orig_price,
                "rescue_price": rescue_price,
                "discount_percent": discount_pct,
                "offer_status": initial_status,
                "safety_verified": bool(safety_flag),
                "predicted_claim_prob": pred_prob,
                "recommended_window_minutes": rec_window,
                "expires_at": expires_at_str,
                "image_url": item["image_url"],
            }
            created_offers.append(offer_record)

        if created_offers:
            if require_safety_verification:
                staff_rows = query_db("SELECT id FROM users WHERE role IN ('staff', 'admin')") or []
                staff_ids = [r["id"] for r in staff_rows]
                dish_names = ", ".join(o["food_name"] for o in created_offers)
                notification_service.bulk_create_notifications(
                    user_ids=staff_ids,
                    title="Food Safety Check Required (Food Rescue)",
                    message=f"Cancelled order #{order['order_number']} ({dish_names}) awaits staff safety confirmation before peer rescue listing.",
                    notif_type="staff",
                    link="/staff/dashboard",
                )
            else:
                self._broadcast_offers_to_peers(created_offers, original_student_id)

        return created_offers

    def _broadcast_offers_to_peers(self, offers: List[Dict[str, Any]], exclude_student_id: int) -> None:
        other_students = query_db(
            "SELECT id FROM users WHERE role = 'student' AND id != %s",
            (exclude_student_id,),
        ) or []
        peer_ids = [s["id"] for s in other_students]
        if not peer_ids:
            return
        for o in offers:
            notification_service.bulk_create_notifications(
                user_ids=peer_ids,
                title="FOOD RESCUE ALERT!",
                message=(
                    f"Staff-verified fresh meal available: {o['food_name']} at ₹{o['rescue_price']:.2f} "
                    f"(was ₹{o['original_price']:.2f}, save {o['discount_percent']}%). Pickup at Canteen Central Counter!"
                ),
                notif_type="rescue",
                link="/student/dashboard#food-rescue",
            )

    def verify_offer_safety(
        self,
        offer_id: int,
        staff_user_id: int,
        is_safe: bool = True,
        notes: str = None,
    ) -> Dict[str, Any]:
        """
        Authorized Kitchen Staff / Admin confirmation of prepared food hygiene & temperature safety.
        ML never auto-approves safety; this explicit sign-off unlocks peer rescue purchase.
        """
        staff = query_db("SELECT id, role, name FROM users WHERE id = %s", (staff_user_id,), one=True)
        if not staff or staff.get("role") not in ("staff", "admin"):
            raise PermissionError("Only authorized kitchen staff or admins can verify Food Rescue safety.")

        offer = query_db("SELECT * FROM food_rescue_offers WHERE id = %s", (offer_id,), one=True)
        if not offer:
            raise ValueError("Rescue offer not found.")

        if offer["offer_status"] in ("CLAIMED", "EXPIRED", "DISCARDED"):
            raise ValueError(f"Cannot verify offer in '{offer['offer_status']}' status.")

        now = datetime.datetime.now()
        window_mins = int(offer.get("recommended_window_minutes") or self.DEFAULT_EXPIRY_MINUTES)
        fresh_expires = (now + datetime.timedelta(minutes=window_mins)).strftime("%Y-%m-%d %H:%M:%S")

        if is_safe:
            with db_transaction():
                execute_db("""
                    UPDATE food_rescue_offers
                    SET safety_verified = 1,
                        safety_verified_by = %s,
                        safety_verified_at = NOW(),
                        safety_notes = %s,
                        offer_status = 'AVAILABLE',
                        expires_at = %s
                    WHERE id = %s
                """, (staff_user_id, notes or f"Verified safe by {staff['name']}", fresh_expires, offer_id))

            self._broadcast_offers_to_peers(
                [{
                    "food_name": offer["food_name"],
                    "rescue_price": float(offer["rescue_price"]),
                    "original_price": float(offer["original_price"]),
                    "discount_percent": int(offer.get("discount_percent") or 10),
                }],
                int(offer["original_student_id"]),
            )
            return {"success": True, "offer_id": offer_id, "status": "AVAILABLE", "safety_verified": True}
        else:
            with db_transaction():
                execute_db("""
                    UPDATE food_rescue_offers
                    SET safety_verified = 0,
                        safety_verified_by = %s,
                        safety_verified_at = NOW(),
                        safety_notes = %s,
                        offer_status = 'DISCARDED'
                    WHERE id = %s
                """, (staff_user_id, notes or f"Marked unsafe/discarded by {staff['name']}", offer_id))
            return {"success": True, "offer_id": offer_id, "status": "DISCARDED", "safety_verified": False}

    def get_pending_safety_offers(self) -> List[Dict[str, Any]]:
        """Returns rescue offers awaiting kitchen staff hygiene confirmation."""
        self._sync_expired_offers()
        return query_db("""
            SELECT ro.*, f.image_url, f.is_veg, o.order_number
            FROM food_rescue_offers ro
            JOIN food_items f ON ro.food_id = f.id
            LEFT JOIN orders o ON ro.original_order_id = o.id
            WHERE ro.offer_status = 'PENDING_SAFETY_CHECK'
            ORDER BY ro.created_at ASC
        """) or []

    def create_proactive_surplus_offer(
        self,
        food_id: int,
        staff_user_id: int,
        quantity: int = 1,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Publishes a staff-verified proactive surplus Food Rescue deal from unsold prepared stock,
        preserving the mandatory 10% Food Rescue discount policy & stock deduction.
        """
        from ai.rescue_optimizer import rescue_optimizer

        staff = query_db("SELECT id, name, role FROM users WHERE id = %s", (staff_user_id,), one=True)
        if not staff or staff["role"] not in ("staff", "admin"):
            raise PermissionError("Only authorized kitchen staff or admins can publish proactive surplus deals.")

        if quantity < 1:
            raise ValueError("Surplus quantity must be at least 1.")

        food = query_db("SELECT * FROM food_items WHERE id = %s", (food_id,), one=True)
        if not food:
            raise ValueError("Food item not found.")

        if int(food.get("stock_quantity") or 0) < quantity:
            raise ValueError(f"Insufficient stock to publish {quantity} surplus units for {food['name']}.")

        now = datetime.datetime.now()
        timing = rescue_optimizer.evaluate_rescue_offer_timing(int(food_id), now=now)
        rec_window = int(timing.get("recommended_window_minutes", self.DEFAULT_EXPIRY_MINUTES))
        pred_prob = float(timing.get("predicted_claim_prob", 0.72))
        strategy_variant = timing.get("strategy_variant", "adaptive_bayesian")

        expires_at_str = (now + datetime.timedelta(minutes=rec_window)).strftime("%Y-%m-%d %H:%M:%S")
        orig_price = float(food["price"])
        discount_pct = self.DEFAULT_DISCOUNT_PERCENT
        rescue_price = round(orig_price * (1.0 - (discount_pct / 100.0)), 2)

        with db_transaction():
            updated = execute_db("""
                UPDATE food_items
                SET stock_quantity = GREATEST(0, stock_quantity - %s),
                    is_available = CASE WHEN stock_quantity - %s <= 0 THEN 0 ELSE is_available END
                WHERE id = %s AND stock_quantity >= %s
            """, (quantity, quantity, food_id, quantity))
            if updated == 0:
                raise ValueError("Concurrent stock update conflict; please retry.")

            offer_id = execute_db("""
                INSERT INTO food_rescue_offers
                (original_order_id, original_student_id, food_id, food_name, quantity_available, quantity_claimed,
                 original_price, rescue_price, discount_percent, offer_status, collection_point, expires_at,
                 safety_verified, safety_verified_by, safety_verified_at, safety_notes,
                 predicted_claim_prob, recommended_window_minutes, strategy_variant, created_at)
                VALUES (NULL, %s, %s, %s, %s, 0, %s, %s, %s, 'AVAILABLE', 'College Canteen Central Counter', %s,
                        1, %s, NOW(), %s, %s, %s, %s, NOW())
            """, (
                staff_user_id,
                food_id,
                food["name"],
                quantity,
                orig_price,
                rescue_price,
                discount_pct,
                expires_at_str,
                staff_user_id,
                notes or f"Proactive kitchen surplus verified by {staff['name']}",
                pred_prob,
                rec_window,
                strategy_variant,
            ))

        self._broadcast_offers_to_peers(
            [{
                "food_name": food["name"],
                "rescue_price": rescue_price,
                "original_price": orig_price,
                "discount_percent": discount_pct,
            }],
            exclude_student_id=staff_user_id,
        )
        return {
            "success": True,
            "offer_id": offer_id,
            "food_name": food["name"],
            "quantity_available": quantity,
            "rescue_price": rescue_price,
            "status": "AVAILABLE",
            "safety_verified": True,
        }

    def get_active_offers(self) -> List[Dict[str, Any]]:
        """Retrieves all active, non-expired, staff-safety-verified Food Rescue Offers."""
        self._sync_expired_offers()

        offers = query_db("""
            SELECT ro.*, f.name as food_name, f.description, f.image_url, f.is_veg,
                   f.prep_time_minutes, f.calories, f.rating, f.spice_level,
                   fc.name as category_name
            FROM food_rescue_offers ro
            JOIN food_items f ON ro.food_id = f.id
            LEFT JOIN food_categories fc ON f.category_id = fc.id
            WHERE ro.offer_status = 'AVAILABLE'
              AND ro.safety_verified = 1
              AND ro.quantity_available > 0
            ORDER BY ro.created_at DESC
        """) or []

        now = datetime.datetime.now()
        for o in offers:
            exp_str = str(o["expires_at"])
            try:
                if hasattr(o["expires_at"], "strftime"):
                    exp_dt = o["expires_at"]
                else:
                    exp_dt = datetime.datetime.strptime(exp_str.split(".")[0], "%Y-%m-%d %H:%M:%S")
                seconds_left = max(0, int((exp_dt - now).total_seconds()))
                mins_left = seconds_left // 60
                o["seconds_remaining"] = seconds_left
                o["time_remaining_str"] = f"{mins_left} mins left" if mins_left > 0 else "Expiring soon"
            except Exception:
                o["seconds_remaining"] = 1800
                o["time_remaining_str"] = "30 mins left"

            o["savings_amount"] = round(float(o["original_price"]) - float(o["rescue_price"]), 2)

        return offers

    def get_offer_by_id(self, offer_id: int) -> Optional[Dict[str, Any]]:
        self._sync_expired_offers()
        return query_db("""
            SELECT ro.*, f.name as food_name, f.description, f.image_url, f.is_veg, f.rating
            FROM food_rescue_offers ro
            JOIN food_items f ON ro.food_id = f.id
            WHERE ro.id = %s
        """, (offer_id,), one=True)

    def purchase_rescue_offer(
        self,
        offer_id: int,
        buyer_student_id: int,
        quantity: int = 1,
        payment_method: str = "wallet",
    ) -> Dict[str, Any]:
        """
        Concurrency-safe, transactional atomic purchase of a staff-verified Food Rescue offer.
        Prevents unverified purchases, self-buy loops, and duplicate claims by the same student.
        """
        if quantity < 1:
            raise ValueError("Quantity must be at least 1.")

        self._sync_expired_offers()

        with db_transaction():
            offer = query_db("""
                SELECT ro.*, f.name as food_name, f.image_url, f.is_veg
                FROM food_rescue_offers ro
                JOIN food_items f ON ro.food_id = f.id
                WHERE ro.id = %s
            """, (offer_id,), one=True)

            if not offer:
                raise ValueError("Food Rescue offer not found.")

            if int(offer.get("safety_verified") or 0) != 1:
                raise ValueError("Food safety verification by kitchen staff is required before this rescue meal can be purchased.")

            if int(offer["original_student_id"]) == int(buyer_student_id):
                raise ValueError("You cannot purchase a Food Rescue deal created from your own cancelled order.")

            dup_claim = query_db("""
                SELECT id FROM orders
                WHERE student_id = %s AND rescue_offer_id = %s AND is_rescue_order = 1 AND order_status != 'CANCELLED'
            """, (buyer_student_id, offer_id), one=True)
            if dup_claim:
                raise ValueError("You have already claimed this Food Rescue offer.")

            if offer["offer_status"] != "AVAILABLE" or int(offer["quantity_available"]) < quantity:
                raise ValueError("Sorry, this rescue meal is no longer available or has already been claimed.")

            now = datetime.datetime.now()
            exp_str = str(offer["expires_at"])
            try:
                exp_dt = offer["expires_at"] if hasattr(offer["expires_at"], "strftime") else datetime.datetime.strptime(exp_str.split(".")[0], "%Y-%m-%d %H:%M:%S")
                if now > exp_dt:
                    execute_db("UPDATE food_rescue_offers SET offer_status = 'EXPIRED' WHERE id = %s", (offer_id,))
                    raise ValueError("This food rescue offer has expired.")
            except ValueError:
                raise
            except Exception:
                pass

            buyer = query_db("SELECT * FROM users WHERE id = %s", (buyer_student_id,), one=True)
            if not buyer:
                raise ValueError("Buyer student account not found.")

            unit_price = float(offer["rescue_price"])
            total_amount = round(unit_price * quantity, 2)
            payment_method_clean = payment_method.lower()

            if payment_method_clean == "wallet":
                current_balance = float(buyer.get("wallet_balance", 0.0))
                if current_balance < total_amount:
                    raise ValueError(f"Insufficient dining wallet balance (₹{current_balance:.2f}). Please top up or choose another payment option.")

                deducted = execute_db("""
                    UPDATE users
                    SET wallet_balance = wallet_balance - %s
                    WHERE id = %s AND wallet_balance >= %s
                """, (total_amount, buyer_student_id, total_amount))
                if not deducted:
                    raise ValueError("Wallet payment failed due to concurrent balance change. Please try again.")

            claimed = execute_db("""
                UPDATE food_rescue_offers
                SET quantity_available = quantity_available - %s,
                    quantity_claimed = quantity_claimed + %s,
                    offer_status = CASE WHEN quantity_available - %s <= 0 THEN 'CLAIMED' ELSE 'AVAILABLE' END
                WHERE id = %s AND quantity_available >= %s AND offer_status = 'AVAILABLE' AND safety_verified = 1
            """, (quantity, quantity, quantity, offer_id, quantity))

            if not claimed:
                raise ValueError("This rescue meal was just claimed by another student.")

            order_num = f"RESCUE-{now.strftime('%m%d')}-{uuid.uuid4().hex[:4].upper()}"
            collection_pin = f"{random.randint(1000, 9999)}"
            tx_ref = f"TXN-RESCUE-{uuid.uuid4().hex[:8].upper()}"
            pickup_time_str = (now + datetime.timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S")

            new_order_id = execute_db("""
                INSERT INTO orders
                (order_number, student_id, total_amount, discount_amount, tax_amount, final_amount,
                 payment_method, payment_status, order_status, estimated_prep_time, pickup_time,
                 special_instructions, is_rescue_order, rescue_offer_id, collection_pin, created_at, updated_at)
                VALUES (%s, %s, %s, 0.00, 0.00, %s, %s, 'PAID', 'READY', 5, %s, %s, 1, %s, %s, NOW(), NOW())
            """, (
                order_num,
                buyer_student_id,
                total_amount,
                total_amount,
                payment_method_clean,
                pickup_time_str,
                f"Smart Food Rescue Deal (Original Order #{offer['original_order_id']})",
                offer_id,
                collection_pin,
            ))

            execute_db("""
                INSERT INTO order_items (order_id, food_id, quantity, unit_price, subtotal)
                VALUES (%s, %s, %s, %s, %s)
            """, (new_order_id, offer["food_id"], quantity, unit_price, total_amount))

            execute_db("""
                INSERT INTO payments (order_id, student_id, amount, payment_method, payment_status, transaction_ref, created_at)
                VALUES (%s, %s, %s, %s, 'PAID', %s, NOW())
            """, (new_order_id, buyer_student_id, total_amount, payment_method_clean, tx_ref))

        buyer_msg = (
            f"Rescue Meal Confirmed! Order #{order_num}. Your pickup PIN is {collection_pin}. "
            f"Show this PIN at the Central Canteen Counter for immediate meal handover."
        )
        notification_service.create_notification(
            user_id=buyer_student_id,
            title=f"Rescue Meal Ready: #{order_num}",
            message=buyer_msg,
            notif_type="order",
            link=f"/student/order-track/{new_order_id}",
        )

        staff_members = query_db("SELECT id FROM users WHERE role IN ('staff', 'admin')") or []
        notification_service.bulk_create_notifications(
            user_ids=[s["id"] for s in staff_members],
            title=f"Resold Rescue Meal #{order_num}",
            message=f"Rescue meal ({offer['food_name']}) claimed by {buyer['name']}. PIN: {collection_pin}.",
            notif_type="staff",
            link="/staff/dashboard",
        )

        updated_buyer = query_db("SELECT wallet_balance FROM users WHERE id = %s", (buyer_student_id,), one=True)
        new_wallet = float(updated_buyer["wallet_balance"]) if updated_buyer else 0.0

        return {
            "success": True,
            "order_id": new_order_id,
            "order_number": order_num,
            "food_name": offer["food_name"],
            "quantity": quantity,
            "total_amount": total_amount,
            "collection_pin": collection_pin,
            "new_wallet_balance": new_wallet,
            "message": buyer_msg,
        }

    def get_rescue_kpis(self) -> Dict[str, Any]:
        """Computes environmental impact, conversion funnel & financial rescue KPIs."""
        self._sync_expired_offers()

        cancel_stats = query_db("""
            SELECT
                COUNT(id) as total_cancelled,
                COALESCE(SUM(cancellation_fee), 0.0) as total_cancellation_fees,
                COALESCE(SUM(refund_amount), 0.0) as total_refunds_issued
            FROM orders
            WHERE order_status = 'CANCELLED'
        """, one=True) or {"total_cancelled": 0, "total_cancellation_fees": 0.0, "total_refunds_issued": 0.0}

        offer_stats = query_db("""
            SELECT
                COUNT(id) as total_offers_created,
                COALESCE(SUM(quantity_available), 0) as total_qty_available,
                COALESCE(SUM(quantity_claimed), 0) as total_meals_resold,
                COUNT(CASE WHEN offer_status = 'CLAIMED' THEN 1 END) as offers_claimed_count,
                COUNT(CASE WHEN offer_status = 'EXPIRED' THEN 1 END) as offers_expired_count,
                COUNT(CASE WHEN offer_status = 'PENDING_SAFETY_CHECK' THEN 1 END) as pending_safety_count,
                COUNT(CASE WHEN offer_status = 'DISCARDED' THEN 1 END) as discarded_count,
                COALESCE(SUM(quantity_claimed * rescue_price), 0.0) as total_rescue_revenue,
                COALESCE(SUM(quantity_claimed * original_price), 0.0) as total_food_value_saved
            FROM food_rescue_offers
        """, one=True) or {
            "total_offers_created": 0, "total_qty_available": 0, "total_meals_resold": 0,
            "offers_claimed_count": 0, "offers_expired_count": 0, "pending_safety_count": 0,
            "discarded_count": 0, "total_rescue_revenue": 0.0, "total_food_value_saved": 0.0,
        }

        total_created = int(offer_stats.get("total_offers_created") or 0)
        offers_claimed = int(offer_stats.get("offers_claimed_count") or 0)
        offers_expired = int(offer_stats.get("offers_expired_count") or 0)
        total_meals_resold = int(offer_stats.get("total_meals_resold") or 0)
        food_waste_saved_kg = round(total_meals_resold * self.AVG_MEAL_WEIGHT_KG, 2)
        conversion_rate_pct = round((offers_claimed / total_created) * 100.0, 1) if total_created > 0 else 0.0
        expiry_rate_pct = round((offers_expired / total_created) * 100.0, 1) if total_created > 0 else 0.0

        from ai.rescue_optimizer import rescue_optimizer
        strategy_breakdown = rescue_optimizer.get_strategy_experiment_results()

        return {
            "total_cancelled_orders": cancel_stats["total_cancelled"],
            "total_cancellation_fees": float(cancel_stats["total_cancellation_fees"]),
            "total_refunds_issued": float(cancel_stats["total_refunds_issued"]),
            "total_offers_created": total_created,
            "total_meals_resold": total_meals_resold,
            "offers_claimed_count": offers_claimed,
            "offers_expired_count": offers_expired,
            "pending_safety_count": int(offer_stats.get("pending_safety_count") or 0),
            "discarded_count": int(offer_stats.get("discarded_count") or 0),
            "conversion_rate_pct": conversion_rate_pct,
            "expiry_rate_pct": expiry_rate_pct,
            "strategy_experiments": strategy_breakdown,
            "total_rescue_revenue": float(offer_stats["total_rescue_revenue"]),
            "food_waste_saved_valuation": float(offer_stats["total_food_value_saved"]),
            "food_waste_saved_kg": food_waste_saved_kg,
        }


# Singleton instance
rescue_service = RescueService()

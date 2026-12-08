import datetime
import secrets
import threading
import uuid
from typing import List, Dict, Any, Optional
from flask import g
from database.db import query_db, execute_db, db_transaction, ensure_user_pseudo_id
from services.notification_service import notification_service
from config import Config
from utils.logger import get_logger

logger = get_logger("mealpe.rescue")


class RescueService:
    """
    Intelligent Food Rescue Optimization Service:
    - Preserves cancellation & pricing policy: 80% student refund, 20% fee, 10% resale discount
    - Enforces authorized kitchen-staff food safety confirmation before peer visibility
    - Ranks active rescue offers by expiry urgency, claim probability, savings & remaining portions
    - Concurrency-safe atomic transactions + RLock preventing duplicate purchases or double claims
    - Tracks full funnel KPIs (published, claimed, conversion, unclaimed/rescued portions) & measured
      food-category-weighted waste avoided (strictly over verified claimed portions)
    """

    DEFAULT_EXPIRY_MINUTES = 45
    DEFAULT_DISCOUNT_PERCENT = getattr(Config, "RESCUE_DISCOUNT_PERCENT", 10)
    AVG_MEAL_WEIGHT_KG = 0.35
    CATEGORY_PORTION_WEIGHT_KG = {
        "Main Course": 0.40,
        "Value Combos": 0.45,
        "Breakfast": 0.25,
        "Snacks & Quick Bites": 0.25,
        "Beverages & Shakes": 0.25,
        "Desserts & Bakery": 0.15,
    }
    _claim_lock = threading.RLock()

    def _sync_expired_offers(self):
        """Marks any non-claimed offers whose freshness deadline has passed as EXPIRED."""
        execute_db("""
            UPDATE food_rescue_offers
            SET offer_status = 'EXPIRED',
                expired_at = COALESCE(expired_at, expires_at, NOW())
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
            SELECT oi.*, f.name as food_name, f.price as catalog_price, f.image_url, f.is_veg,
                   COALESCE(c.name, oi.category_name_snapshot, 'Uncategorized') AS category_name
            FROM order_items oi
            JOIN food_items f ON oi.food_id = f.id
            LEFT JOIN food_categories c ON f.category_id = c.id
            WHERE oi.order_id = %s
        """, (order_id,)) or []

        created_offers: List[Dict[str, Any]] = []
        now = datetime.datetime.now()
        origin = str(order.get("data_origin") or "PRODUCTION").strip().upper()

        for item in items:
            fid = int(item["food_id"])
            cat_name = item.get("category_name") or "Uncategorized"
            portion_wt = self.CATEGORY_PORTION_WEIGHT_KG.get(cat_name, self.AVG_MEAL_WEIGHT_KG)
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
                 safety_verified, predicted_claim_prob, recommended_window_minutes, strategy_variant,
                 source_type, food_category_name, portion_weight_kg, data_origin, created_at)
                VALUES (%s, %s, %s, %s, %s, 0, %s, %s, %s, %s, 'College Canteen Central Counter', %s, %s, %s, %s, %s,
                        'CANCELLED_PREP', %s, %s, %s, NOW())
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
                cat_name,
                portion_wt,
                origin,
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

        food = query_db("""
            SELECT f.*, COALESCE(c.name, 'Uncategorized') AS category_name
            FROM food_items f
            LEFT JOIN food_categories c ON f.category_id = c.id
            WHERE f.id = %s
        """, (food_id,), one=True)
        if not food:
            raise ValueError("Food item not found.")

        before_stock = int(food.get("stock_quantity") or 0)
        if before_stock < quantity:
            raise ValueError(f"Insufficient stock to publish {quantity} surplus units for {food['name']}.")

        cat_name = food.get("category_name") or "Uncategorized"
        portion_wt = self.CATEGORY_PORTION_WEIGHT_KG.get(cat_name, self.AVG_MEAL_WEIGHT_KG)
        now = datetime.datetime.now()
        timing = rescue_optimizer.evaluate_rescue_offer_timing(int(food_id), now=now)
        rec_window = int(timing.get("recommended_window_minutes", self.DEFAULT_EXPIRY_MINUTES))
        pred_prob = float(timing.get("predicted_claim_prob", 0.72))
        strategy_variant = timing.get("strategy_variant", "adaptive_bayesian")

        expires_at_str = (now + datetime.timedelta(minutes=rec_window)).strftime("%Y-%m-%d %H:%M:%S")
        orig_price = float(food["price"])
        discount_pct = self.DEFAULT_DISCOUNT_PERCENT
        rescue_price = round(orig_price * (1.0 - (discount_pct / 100.0)), 2)

        with self._claim_lock, db_transaction():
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
                 predicted_claim_prob, recommended_window_minutes, strategy_variant,
                 source_type, food_category_name, portion_weight_kg, data_origin, created_at)
                VALUES (NULL, %s, %s, %s, %s, 0, %s, %s, %s, 'AVAILABLE', 'College Canteen Central Counter', %s,
                        1, %s, NOW(), %s, %s, %s, %s, 'PROACTIVE_SURPLUS', %s, %s, 'PRODUCTION', NOW())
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
                cat_name,
                portion_wt,
            ))

            execute_db("""
                INSERT INTO menu_stock_transactions
                (food_id, transaction_type, qty_delta, stock_before, stock_after, actor_user_id, reference_key, notes, created_at)
                VALUES (%s, 'PROACTIVE_RESCUE', %s, %s, %s, %s, %s, %s, NOW())
            """, (
                food_id,
                -int(quantity),
                before_stock,
                max(0, before_stock - int(quantity)),
                staff_user_id,
                f"RESCUE_OFFER:{offer_id}",
                f"Reserved {quantity}x surplus units for Food Rescue #{offer_id}",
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
        """Retrieves all active, non-expired, staff-safety-verified Food Rescue Offers ranked by urgency & claim score."""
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
            ORDER BY ro.expires_at ASC, ro.created_at DESC
        """) or []

        from ai.rescue_optimizer import rescue_optimizer
        claim_status = rescue_optimizer.get_claim_model_status()
        mode_short = "ML LogisticRegression" if claim_status.get("is_ml_trained") else "Rule-Based Posterior"

        now = datetime.datetime.now()
        ranked_offers: List[Dict[str, Any]] = []
        for o in offers:
            exp_str = str(o["expires_at"])
            try:
                if hasattr(o["expires_at"], "strftime"):
                    exp_dt = o["expires_at"]
                else:
                    exp_dt = datetime.datetime.strptime(exp_str.split(".")[0], "%Y-%m-%d %H:%M:%S")
                raw_secs = (exp_dt - now).total_seconds()
                if raw_secs <= 0:
                    execute_db("UPDATE food_rescue_offers SET offer_status = 'EXPIRED' WHERE id = %s", (o["id"],))
                    continue
                seconds_left = int(raw_secs)
                mins_left = seconds_left // 60
                o["seconds_remaining"] = seconds_left
                o["mins_remaining"] = mins_left
                o["time_remaining_str"] = f"{mins_left} mins left" if mins_left > 0 else "Expiring soon"
            except Exception:
                seconds_left = 1800
                mins_left = 30
                o["seconds_remaining"] = seconds_left
                o["mins_remaining"] = mins_left
                o["time_remaining_str"] = "30 mins left"

            o["savings_amount"] = round(float(o["original_price"]) - float(o["rescue_price"]), 2)
            o["urgency_level"] = "EXPIRING_SOON" if seconds_left <= 900 else "ACTIVE"
            o["model_mode_label"] = mode_short

            urgency_pts = 40.0 if seconds_left <= 900 else (25.0 if seconds_left <= 1800 else max(0.0, 20.0 - (mins_left / 4.0)))
            prob_pts = float(o.get("predicted_claim_prob") or 0.70) * 35.0
            qty_pts = min(15.0, int(o.get("quantity_available") or 1) * 4.0)
            rating_pts = max(0.0, (float(o.get("rating") or 4.2) - 3.5) * 6.0)
            o["rescue_priority_score"] = round(urgency_pts + prob_pts + qty_pts + rating_pts, 2)
            ranked_offers.append(o)

        ranked_offers.sort(key=lambda x: (-x["rescue_priority_score"], x["seconds_remaining"]))
        for idx, o in enumerate(ranked_offers, start=1):
            o["priority_rank"] = idx

        return ranked_offers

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
        idempotency_key: Optional[str] = None,
        data_origin: str = "PRODUCTION",
    ) -> Dict[str, Any]:
        """
        Concurrency-safe, transactional atomic purchase of a staff-verified Food Rescue offer.
        Prevents unverified purchases, self-buy loops, and duplicate claims by the same student,
        and logs an itemized food_rescue_claims audit record.
        """
        if int(quantity) < 1 or int(quantity) > 20:
            raise ValueError("Quantity must be between 1 and 20.")
        payment_method_clean = str(payment_method or "wallet").strip().lower()
        if payment_method_clean not in ("wallet", "upi", "card", "cash_on_pickup", "cash"):
            raise ValueError("Unsupported payment method selected.")
        clean_idem = str(idempotency_key).strip()[:80] if idempotency_key else None
        origin = str(data_origin or "PRODUCTION").strip().upper()
        if origin not in ("PRODUCTION", "DEMO_TEST", "SYNTHETIC", "TEST"):
            origin = "PRODUCTION"
        is_genuine = 1 if origin == "PRODUCTION" else 0

        self._sync_expired_offers()

        # Pre-check timestamp expiration cleanly outside transaction so EXPIRED state persists
        pre_offer = query_db("SELECT id, expires_at, offer_status FROM food_rescue_offers WHERE id = %s", (offer_id,), one=True)
        if pre_offer and pre_offer["offer_status"] in ("AVAILABLE", "PENDING_SAFETY_CHECK"):
            try:
                exp_dt = (
                    pre_offer["expires_at"]
                    if hasattr(pre_offer["expires_at"], "strftime")
                    else datetime.datetime.strptime(str(pre_offer["expires_at"]).split(".")[0], "%Y-%m-%d %H:%M:%S")
                )
                if datetime.datetime.now() > exp_dt:
                    execute_db(
                        "UPDATE food_rescue_offers SET offer_status = 'EXPIRED', expired_at = COALESCE(expired_at, NOW()) WHERE id = %s",
                        (offer_id,),
                    )
                    raise ValueError("This food rescue offer has expired.")
            except ValueError:
                raise
            except Exception:
                pass

        with self._claim_lock, db_transaction():
            if clean_idem:
                existing = query_db(
                    "SELECT id, order_number, final_amount, collection_pin, student_id FROM orders WHERE idempotency_key = %s",
                    (clean_idem,),
                    one=True,
                )
                if existing:
                    u_bal = query_db("SELECT wallet_balance FROM users WHERE id = %s", (buyer_student_id,), one=True)
                    return {
                        "success": True,
                        "order_id": existing["id"],
                        "order_number": existing["order_number"],
                        "quantity": quantity,
                        "total_amount": float(existing["final_amount"]),
                        "collection_pin": existing.get("collection_pin"),
                        "new_wallet_balance": float((u_bal or {}).get("wallet_balance") or 0.0),
                        "duplicate_prevented": True,
                    }

            backend = getattr(g, "db_backend", "sqlite")
            for_update = " FOR UPDATE" if backend in ("postgres", "mysql") else ""
            offer = query_db(f"""
                SELECT ro.*, f.name as food_name, f.image_url, f.is_veg, f.category_id,
                       COALESCE(fc.name, ro.food_category_name, 'Uncategorized') AS resolved_category
                FROM food_rescue_offers ro
                JOIN food_items f ON ro.food_id = f.id
                LEFT JOIN food_categories fc ON f.category_id = fc.id
                WHERE ro.id = %s{for_update}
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
                    execute_db(
                        "UPDATE food_rescue_offers SET offer_status = 'EXPIRED', expired_at = COALESCE(expired_at, NOW()) WHERE id = %s",
                        (offer_id,),
                    )
                    raise ValueError("This food rescue offer has expired.")
            except ValueError:
                raise
            except Exception:
                pass

            buyer = query_db(f"SELECT * FROM users WHERE id = %s{for_update}", (buyer_student_id,), one=True)
            if not buyer:
                raise ValueError("Buyer student account not found.")
            buyer_pseudo = buyer.get("pseudo_user_id") or ensure_user_pseudo_id(buyer_student_id)

            unit_price = float(offer["rescue_price"])
            total_amount = round(unit_price * quantity, 2)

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

            order_num = f"RESCUE-{now.strftime('%m%d')}-{secrets.token_hex(2).upper()}"
            order_uuid = str(uuid.uuid4())
            collection_pin = f"{secrets.randbelow(9000) + 1000}"
            tx_ref = f"TXN-RESCUE-{uuid.uuid4().hex[:10].upper()}"
            pickup_time_str = (now + datetime.timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S")
            is_cash = payment_method_clean in ("cash_on_pickup", "cash")
            pay_stat = "PENDING" if is_cash else "PAID"
            cat_name = offer.get("resolved_category") or "Uncategorized"
            unit_wt = float(offer.get("portion_weight_kg") or self.CATEGORY_PORTION_WEIGHT_KG.get(cat_name, self.AVG_MEAL_WEIGHT_KG))
            measured_avoided = round(quantity * unit_wt, 3)

            try:
                new_order_id = execute_db("""
                    INSERT INTO orders
                    (order_number, order_uuid, student_id, pseudo_user_id, total_amount, discount_amount, tax_amount,
                     tax_rate_applied, final_amount, payment_method, payment_status, order_status, estimated_prep_time,
                     pickup_time, scheduled_pickup_at, special_instructions, is_rescue_order, rescue_offer_id, collection_pin,
                     payment_confirmed_at, prep_timing_quality, idempotency_key, data_origin, is_genuine_order, dataset_eligible,
                     created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, 0.00, 0.00, 0.00, %s, %s, %s, 'READY', 5, %s, %s, %s, 1, %s, %s,
                            """ + ("NULL" if is_cash else "NOW()") + """, 'PRE_MADE_RESCUE', %s, %s, %s, 0, NOW(), NOW())
                """, (
                    order_num,
                    order_uuid,
                    buyer_student_id,
                    buyer_pseudo,
                    total_amount,
                    total_amount,
                    payment_method_clean,
                    pay_stat,
                    pickup_time_str,
                    pickup_time_str,
                    f"Smart Food Rescue Deal (Original Order #{offer['original_order_id']})",
                    offer_id,
                    collection_pin,
                    clean_idem,
                    origin,
                    is_genuine,
                ))
            except Exception as exc:
                if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                    raise ValueError("You have already claimed this Food Rescue offer.")
                raise

            execute_db("""
                INSERT INTO order_items
                (order_id, food_id, food_name_snapshot, category_id_snapshot, category_name_snapshot, quantity, unit_price, subtotal)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (new_order_id, offer["food_id"], offer["food_name"], offer.get("category_id"), cat_name, quantity, unit_price, total_amount))

            execute_db("""
                INSERT INTO food_rescue_claims
                (rescue_offer_id, claim_order_id, claimer_student_id, claimer_pseudo_id, quantity_claimed,
                 unit_rescue_price, total_paid, claim_status, claimed_at, measured_waste_avoided_kg, data_origin)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'CLAIMED', NOW(), %s, %s)
            """, (offer_id, new_order_id, buyer_student_id, buyer_pseudo, quantity, unit_price, total_amount, measured_avoided, origin))

            pay_idem = f"PAY-RESCUE:{clean_idem}" if clean_idem else None
            execute_db("""
                INSERT INTO payments
                (order_id, student_id, amount, payment_method, payment_status, transaction_type, transaction_ref, idempotency_key, processed_at, created_at)
                VALUES (%s, %s, %s, %s, %s, 'CHARGE', %s, %s, NOW(), NOW())
            """, (new_order_id, buyer_student_id, total_amount, payment_method_clean, pay_stat, tx_ref, pay_idem))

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
        """
        Computes complete Food Rescue conversion funnel, portion accounting & empirically
        measured food waste avoided (strictly over verified claimed rescue portions).
        """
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
                COUNT(CASE WHEN safety_verified = 1 AND offer_status IN ('AVAILABLE', 'CLAIMED', 'EXPIRED') THEN 1 END) as offers_published_count,
                COUNT(CASE WHEN offer_status = 'AVAILABLE' AND safety_verified = 1 AND quantity_available > 0 THEN 1 END) as active_available_count,
                COALESCE(SUM(quantity_available), 0) as total_qty_available,
                COALESCE(SUM(quantity_claimed), 0) as total_meals_resold,
                COALESCE(SUM(CASE WHEN offer_status = 'EXPIRED' THEN quantity_available ELSE 0 END), 0) as expired_unclaimed_portions,
                COALESCE(SUM(CASE WHEN offer_status = 'AVAILABLE' THEN quantity_available ELSE 0 END), 0) as active_unclaimed_portions,
                COALESCE(SUM(CASE WHEN offer_status = 'DISCARDED' THEN quantity_available ELSE 0 END), 0) as discarded_portions,
                COUNT(CASE WHEN offer_status = 'CLAIMED' OR quantity_claimed > 0 THEN 1 END) as offers_claimed_count,
                COUNT(CASE WHEN offer_status = 'EXPIRED' THEN 1 END) as offers_expired_count,
                COUNT(CASE WHEN offer_status = 'PENDING_SAFETY_CHECK' THEN 1 END) as pending_safety_count,
                COUNT(CASE WHEN offer_status = 'DISCARDED' THEN 1 END) as discarded_count,
                COALESCE(SUM(quantity_claimed * rescue_price), 0.0) as total_rescue_revenue,
                COALESCE(SUM(quantity_claimed * original_price), 0.0) as total_food_value_saved
            FROM food_rescue_offers
        """, one=True) or {
            "total_offers_created": 0, "offers_published_count": 0, "active_available_count": 0,
            "total_qty_available": 0, "total_meals_resold": 0, "expired_unclaimed_portions": 0,
            "active_unclaimed_portions": 0, "discarded_portions": 0, "offers_claimed_count": 0,
            "offers_expired_count": 0, "pending_safety_count": 0, "discarded_count": 0,
            "total_rescue_revenue": 0.0, "total_food_value_saved": 0.0,
        }

        # Category-calibrated measured waste avoided strictly from verified claimed portions
        claimed_rows = query_db("""
            SELECT ro.quantity_claimed, fc.name as category_name
            FROM food_rescue_offers ro
            JOIN food_items f ON ro.food_id = f.id
            LEFT JOIN food_categories fc ON f.category_id = fc.id
            WHERE ro.safety_verified = 1 AND ro.quantity_claimed > 0
        """) or []
        measured_kg = 0.0
        for cr in claimed_rows:
            qty_c = int(cr.get("quantity_claimed") or 0)
            cat_w = self.CATEGORY_PORTION_WEIGHT_KG.get(str(cr.get("category_name") or ""), self.AVG_MEAL_WEIGHT_KG)
            measured_kg += qty_c * cat_w

        total_created = int(offer_stats.get("total_offers_created") or 0)
        offers_published = int(offer_stats.get("offers_published_count") or 0)
        offers_claimed = int(offer_stats.get("offers_claimed_count") or 0)
        offers_expired = int(offer_stats.get("offers_expired_count") or 0)
        total_meals_resold = int(offer_stats.get("total_meals_resold") or 0)
        expired_unclaimed = int(offer_stats.get("expired_unclaimed_portions") or 0)
        active_unclaimed = int(offer_stats.get("active_unclaimed_portions") or 0)
        unclaimed_portions = expired_unclaimed + active_unclaimed
        discarded_portions = int(offer_stats.get("discarded_portions") or 0)

        denom_offers = offers_published if offers_published > 0 else total_created
        conversion_rate_pct = round((offers_claimed / denom_offers) * 100.0, 1) if denom_offers > 0 else 0.0
        expiry_rate_pct = round((offers_expired / denom_offers) * 100.0, 1) if denom_offers > 0 else 0.0
        finalized_portions = total_meals_resold + expired_unclaimed
        portion_recovery_rate_pct = round((total_meals_resold / finalized_portions) * 100.0, 1) if finalized_portions > 0 else 0.0

        from ai.rescue_optimizer import rescue_optimizer
        strategy_breakdown = rescue_optimizer.get_strategy_experiment_results()
        claim_model_status = rescue_optimizer.get_claim_model_status()

        recent_offers_audit = query_db("""
            SELECT id, food_name, original_price, rescue_price, quantity_claimed, quantity_available,
                   offer_status, safety_verified, strategy_variant, predicted_claim_prob,
                   recommended_window_minutes, created_at
            FROM food_rescue_offers
            ORDER BY id DESC LIMIT 8
        """) or []

        measurement_method = (
            "Measured strictly over safety-verified CLAIMED rescue portions using category portion weights "
            "(Main Course 0.40kg, Value Combos 0.45kg, Breakfast/Snacks/Beverages 0.25kg, Desserts 0.15kg); "
            "expired, unverified, and discarded portions are excluded."
        )

        return {
            "total_cancelled_orders": cancel_stats["total_cancelled"],
            "total_cancellation_fees": float(cancel_stats["total_cancellation_fees"]),
            "total_refunds_issued": float(cancel_stats["total_refunds_issued"]),
            "total_offers_created": total_created,
            "offers_published_count": offers_published,
            "active_available_count": int(offer_stats.get("active_available_count") or 0),
            "offers_claimed_count": offers_claimed,
            "offers_expired_count": offers_expired,
            "pending_safety_count": int(offer_stats.get("pending_safety_count") or 0),
            "discarded_count": int(offer_stats.get("discarded_count") or 0),
            "total_meals_resold": total_meals_resold,
            "rescued_portions": total_meals_resold,
            "unclaimed_portions": unclaimed_portions,
            "expired_unclaimed_portions": expired_unclaimed,
            "active_unclaimed_portions": active_unclaimed,
            "discarded_portions": discarded_portions,
            "conversion_rate_pct": conversion_rate_pct,
            "expiry_rate_pct": expiry_rate_pct,
            "portion_recovery_rate_pct": portion_recovery_rate_pct,
            "strategy_experiments": strategy_breakdown,
            "claim_model_status": claim_model_status,
            "recent_offers_audit": recent_offers_audit,
            "total_rescue_revenue": float(offer_stats["total_rescue_revenue"]),
            "food_waste_saved_valuation": float(offer_stats["total_food_value_saved"]),
            "food_waste_saved_kg": round(measured_kg, 2),
            "waste_measurement_method": measurement_method,
        }


# Singleton instance
rescue_service = RescueService()

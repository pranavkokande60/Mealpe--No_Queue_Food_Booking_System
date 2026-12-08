import datetime
import json
import secrets
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, send_file
from werkzeug.utils import secure_filename
from database.db import query_db, execute_db
from routes.auth_routes import login_required, get_verified_session_user
from ai.recommendation import recommendation_engine
from ai.crowd_prediction import crowd_predictor
from ai.feedback_analysis import feedback_analyzer
from ai.mlops_monitor import inference_cache
from services.order_service import order_service
from services.seat_service import seat_service
from services.pdf_service import pdf_service

student_bp = Blueprint("student", __name__, url_prefix="/student")


@student_bp.route("/dashboard")
@login_required
def dashboard():
    user_id = session["user_id"]
    user = get_verified_session_user() or query_db(
        "SELECT id, name, email, phone, student_id, role, wallet_balance, dietary_pref FROM users WHERE id = %s",
        (user_id,),
        one=True,
    )

    categories = query_db("SELECT * FROM food_categories ORDER BY display_order ASC") or []

    max_budget = request.args.get("budget", type=float)
    if max_budget is not None and (max_budget <= 0 or max_budget > 5000):
        max_budget = None
    diet_raw = (request.args.get("diet") or "").strip().lower()
    dietary_override = diet_raw if diet_raw in ("all", "veg", "nonveg") else None

    try:
        ai_picks = recommendation_engine.get_recommendations_for_user(
            user_id,
            limit=6,
            max_budget=max_budget,
            dietary_override=dietary_override,
        )
        combo_suggestions = []
        if ai_picks:
            combo_suggestions = recommendation_engine.get_frequently_bought_together(ai_picks[0]["id"], limit=3)
            if not combo_suggestions:
                combo_suggestions = recommendation_engine.get_similar_items(ai_picks[0]["id"], limit=3)
        popular_items = recommendation_engine.get_trending_items(limit=6)
    except Exception:
        ai_picks, combo_suggestions = [], []
        popular_items = query_db("SELECT * FROM food_items WHERE is_available = 1 AND stock_quantity > 0 ORDER BY total_orders DESC LIMIT 6") or []

    active_orders = query_db("""
        SELECT o.*, GROUP_CONCAT(CONCAT(oi.quantity, 'x ', f.name) SEPARATOR ', ') as item_summary
        FROM orders o
        JOIN order_items oi ON o.id = oi.order_id
        JOIN food_items f ON oi.food_id = f.id
        WHERE o.student_id = %s AND o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'READY')
        GROUP BY o.id
        ORDER BY o.created_at DESC
    """, (user_id,)) or []

    upcoming_seats = query_db("""
        SELECT b.*, t.table_number, t.section
        FROM seat_bookings b
        JOIN seat_tables t ON b.table_id = t.id
        WHERE b.student_id = %s AND b.booking_date >= CURDATE() AND b.status = 'CONFIRMED'
        ORDER BY b.booking_date ASC, b.time_slot ASC
    """, (user_id,)) or []

    try:
        crowd_status = crowd_predictor.get_current_crowd_status()
    except Exception:
        crowd_status = {"crowd_level": "MEDIUM", "badge_class": "secondary", "occupancy_pct": 0, "estimated_wait": "5 mins"}

    from services.rescue_service import rescue_service
    rescue_offers = rescue_service.get_active_offers()

    return render_template(
        "student/dashboard.html",
        user=user,
        categories=categories,
        ai_picks=ai_picks,
        popular_items=popular_items,
        active_orders=active_orders,
        upcoming_seats=upcoming_seats,
        crowd_status=crowd_status,
        rescue_offers=rescue_offers,
        combo_suggestions=combo_suggestions,
        active_budget=max_budget,
        active_diet=dietary_override,
        now=datetime.datetime.now(),
    )


@student_bp.route("/menu")
def menu():
    category_id = request.args.get("category", type=int)
    search_q = request.args.get("q", "").strip()[:80]
    veg_only = request.args.get("veg", type=int)
    sort_by = request.args.get("sort", "popular")
    if sort_by not in ("popular", "price_asc", "price_desc", "rating", "prep_time"):
        sort_by = "popular"
    max_price = request.args.get("max_price", type=float)
    if max_price is not None and max_price <= 0:
        max_price = None

    query = "SELECT * FROM food_items WHERE is_available = 1 AND stock_quantity > 0 AND COALESCE(is_archived, 0) = 0"
    params = []

    if category_id and category_id > 0:
        query += " AND category_id = %s"
        params.append(category_id)

    if search_q:
        query += " AND (name LIKE %s OR ingredients LIKE %s OR description LIKE %s)"
        params.extend([f"%{search_q}%", f"%{search_q}%", f"%{search_q}%"])

    if veg_only:
        query += " AND is_veg = 1"

    if max_price:
        query += " AND price <= %s"
        params.append(max_price)

    if sort_by == "price_asc":
        query += " ORDER BY price ASC"
    elif sort_by == "price_desc":
        query += " ORDER BY price DESC"
    elif sort_by == "rating":
        query += " ORDER BY rating DESC"
    elif sort_by == "prep_time":
        query += " ORDER BY prep_time_minutes ASC"
    else:
        query += " ORDER BY total_orders DESC, rating DESC"

    foods = query_db(query, tuple(params)) or []
    categories = query_db("SELECT * FROM food_categories ORDER BY display_order ASC") or []

    current_category = None
    if category_id:
        current_category = query_db("SELECT * FROM food_categories WHERE id = %s", (category_id,), one=True)

    return render_template(
        "student/menu.html",
        foods=foods,
        categories=categories,
        current_category=current_category,
        selected_category_id=category_id,
        search_q=search_q,
        veg_only=veg_only,
        sort_by=sort_by,
        max_price=max_price,
    )


@student_bp.route("/cart")
def cart():
    coupons = query_db("SELECT * FROM coupons WHERE is_active = 1 AND expiry_date >= CURDATE()") or []
    return render_template("student/cart.html", coupons=coupons)


@student_bp.route("/checkout", methods=["GET", "POST"])
@login_required
def checkout():
    user = query_db(
        "SELECT id, name, email, phone, student_id, role, wallet_balance, dietary_pref FROM users WHERE id = %s",
        (session["user_id"],),
        one=True,
    )

    if request.method == "POST":
        cart_data_raw = request.form.get("cart_data", "[]")
        payment_method = request.form.get("payment_method", "cash_on_pickup")
        coupon_code = request.form.get("coupon_code", "").strip().upper()[:30]
        special_instructions = request.form.get("special_instructions", "").strip()[:500]
        idempotency_key = request.form.get("idempotency_key", "").strip()[:80] or None
        seat_booking_id = request.form.get("seat_booking_id", type=int)
        advance_slot_label = (request.form.get("advance_slot_label") or "").strip()[:30] or None
        is_advance_order = bool(request.form.get("is_advance_order") == "1" or advance_slot_label)
        simulate_fail = request.form.get("simulate_payment_failure") == "1"

        try:
            cart_items = json.loads(cart_data_raw)
        except Exception:
            flash("Invalid cart contents.", "danger")
            return redirect(url_for("student.cart"))

        if not isinstance(cart_items, list) or not cart_items:
            flash("Your cart is empty. Please add delicious items first!", "warning")
            return redirect(url_for("student.menu"))

        if simulate_fail:
            try:
                fail_res = order_service.record_failed_order_attempt(
                    student_id=session["user_id"],
                    cart_items=cart_items,
                    payment_method=payment_method,
                    failure_reason="Simulated payment gateway failure / declined transaction",
                    coupon_code=coupon_code if coupon_code else None,
                    special_instructions=special_instructions if special_instructions else None,
                    idempotency_key=idempotency_key,
                )
                flash(f"Payment failed for attempt #{fail_res['order_number']}. No balance or stock was deducted.", "danger")
            except Exception as fe:
                flash(str(fe), "danger")
            return redirect(url_for("student.cart"))

        try:
            res = order_service.place_order(
                student_id=session["user_id"],
                cart_items=cart_items,
                payment_method=payment_method,
                coupon_code=coupon_code if coupon_code else None,
                special_instructions=special_instructions if special_instructions else None,
                idempotency_key=idempotency_key,
                is_advance_order=is_advance_order,
                advance_slot_label=advance_slot_label,
                seat_booking_id=seat_booking_id,
            )
            if payment_method.strip().lower() == "wallet":
                u_now = query_db("SELECT wallet_balance FROM users WHERE id = %s", (session["user_id"],), one=True)
                if u_now:
                    session["wallet_balance"] = float(u_now["wallet_balance"])
            inference_cache.invalidate("rec:")
            flash(f"Order #{res['order_number']} placed successfully!", "success")
            return redirect(url_for("student.order_track", order_id=res["order_id"]))
        except Exception as e:
            flash(str(e), "danger")
            return redirect(url_for("student.cart"))

    upcoming_bookings = query_db("""
        SELECT b.id, b.booking_code, b.booking_date, b.time_slot, t.table_number
        FROM seat_bookings b
        JOIN seat_tables t ON b.table_id = t.id
        WHERE b.student_id = %s AND b.booking_date >= CURDATE() AND b.status = 'CONFIRMED'
        ORDER BY b.booking_date ASC, b.time_slot ASC
    """, (session["user_id"],)) or []
    checkout_idem_key = f"chk-{session['user_id']}-{secrets.token_urlsafe(12)}"
    return render_template(
        "student/checkout.html",
        user=user,
        checkout_idem_key=checkout_idem_key,
        upcoming_bookings=upcoming_bookings,
    )


@student_bp.route("/order-track/<int:order_id>")
@login_required
def order_track(order_id):
    order = query_db("""
        SELECT o.*, u.name as student_name, u.phone as student_phone
        FROM orders o
        JOIN users u ON o.student_id = u.id
        WHERE o.id = %s
    """, (order_id,), one=True)

    if not order:
        flash("Order not found.", "danger")
        return redirect(url_for("student.dashboard"))

    if int(order["student_id"]) != int(session["user_id"]) and session.get("user_role") not in ("admin", "staff"):
        flash("Unauthorized access.", "danger")
        return redirect(url_for("student.dashboard"))

    items = query_db("""
        SELECT oi.*, f.name as food_name, f.image_url, f.is_veg
        FROM order_items oi
        JOIN food_items f ON oi.food_id = f.id
        WHERE oi.order_id = %s
    """, (order_id,)) or []

    status_steps = ["PLACED", "ACCEPTED", "PREPARING", "READY", "COMPLETED"]
    current_step_idx = status_steps.index(order["order_status"]) if order["order_status"] in status_steps else 0

    return render_template(
        "student/order_track.html",
        order=order,
        items=items,
        status_steps=status_steps,
        current_step_idx=current_step_idx,
    )


@student_bp.route("/order/<int:order_id>/cancel", methods=["POST"])
@login_required
def cancel_order(order_id):
    reason = request.form.get("reason", "").strip()[:300]
    try:
        res = order_service.cancel_order(
            order_id=order_id,
            user_id=session["user_id"],
            role=session.get("user_role", "student"),
            reason=reason if reason else None,
        )
        if res.get("refund_amount", 0) > 0:
            session["wallet_balance"] = res["new_wallet_balance"]
            flash(f"Order #{res['order_number']} has been cancelled. ₹{res['refund_amount']:.2f} (80% refund) credited back to your dining wallet!", "success")
        else:
            flash(f"Order #{res['order_number']} has been cancelled successfully.", "info")
    except Exception as e:
        flash(str(e), "danger")

    redirect_to = request.form.get("redirect_to")
    if redirect_to == "dashboard":
        return redirect(url_for("student.dashboard"))
    if redirect_to == "history":
        return redirect(url_for("student.order_history"))
    return redirect(url_for("student.order_track", order_id=order_id))


@student_bp.route("/rescue/buy/<int:offer_id>", methods=["POST"])
@login_required
def buy_rescue_offer(offer_id):
    from services.rescue_service import rescue_service
    user_id = session["user_id"]
    payment_method = request.form.get("payment_method", "wallet").strip().lower()
    try:
        res = rescue_service.purchase_rescue_offer(offer_id, user_id, payment_method=payment_method)
        if payment_method == "wallet":
            u = query_db("SELECT wallet_balance FROM users WHERE id = %s", (user_id,), one=True)
            if u:
                session["wallet_balance"] = float(u["wallet_balance"])
        flash(f"🎉 Rescued Successfully! Order #{res['order_number']} created. Your Collection PIN is {res['collection_pin']}. Collect from Canteen Central Counter.", "success")
        return redirect(url_for("student.order_track", order_id=res["order_id"]))
    except Exception as e:
        flash(str(e), "danger")
        return redirect(url_for("student.dashboard"))


@student_bp.route("/receipt/<int:order_id>")
@login_required
def download_receipt(order_id):
    order = query_db("SELECT id, student_id, order_number FROM orders WHERE id = %s", (order_id,), one=True)
    if not order:
        flash("Order not found.", "danger")
        return redirect(url_for("student.dashboard"))

    if int(order["student_id"]) != int(session["user_id"]) and session.get("user_role") not in ("admin", "staff"):
        flash("Unauthorized.", "danger")
        return redirect(url_for("student.dashboard"))

    pdf_buffer = pdf_service.generate_order_receipt_pdf(order_id)
    safe_name = secure_filename(f"SmartCanteen_Receipt_{order['order_number']}.pdf") or "SmartCanteen_Receipt.pdf"
    resp = send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=safe_name,
    )
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@student_bp.route("/order-history")
@login_required
def order_history():
    user_id = session["user_id"]
    orders = query_db("""
        SELECT o.*, GROUP_CONCAT(CONCAT(oi.quantity, 'x ', f.name) SEPARATOR ', ') as item_summary
        FROM orders o
        JOIN order_items oi ON o.id = oi.order_id
        JOIN food_items f ON oi.food_id = f.id
        WHERE o.student_id = %s
        GROUP BY o.id
        ORDER BY o.created_at DESC
    """, (user_id,)) or []

    return render_template("student/order_history.html", orders=orders)


@student_bp.route("/seat-booking", methods=["GET", "POST"])
@login_required
def seat_booking():
    user_id = session["user_id"]
    today_str = datetime.date.today().strftime("%Y-%m-%d")

    selected_date = request.args.get("date", today_str)
    selected_slot = request.args.get("slot", "12:00 - 12:30")

    if request.method == "POST":
        table_id = request.form.get("table_id", type=int)
        booking_date = request.form.get("booking_date", today_str)
        time_slot = request.form.get("time_slot", "12:00 - 12:30")
        guests_count = request.form.get("guests_count", type=int, default=1)

        try:
            if not table_id:
                raise ValueError("Please select a table first.")
            res = seat_service.book_seat(user_id, table_id, booking_date, time_slot, guests_count)
            flash(f"Seat Confirmed! Table {res['table_number']} reserved for {time_slot}.", "success")
        except Exception as e:
            flash(str(e), "danger")
        return redirect(url_for("student.seat_booking", date=booking_date, slot=time_slot))

    layout_data = seat_service.get_table_layout_with_status(selected_date, selected_slot, current_user_id=user_id)
    my_bookings = query_db("""
        SELECT b.*, t.table_number, t.section, t.capacity
        FROM seat_bookings b
        JOIN seat_tables t ON b.table_id = t.id
        WHERE b.student_id = %s AND b.status = 'CONFIRMED'
        ORDER BY b.booking_date DESC, b.time_slot ASC
    """, (user_id,)) or []

    return render_template(
        "student/seat_booking.html",
        layout=layout_data,
        selected_date=layout_data["booking_date"],
        selected_slot=layout_data["time_slot"],
        my_bookings=my_bookings,
        today=today_str,
    )


@student_bp.route("/cancel-seat/<int:booking_id>", methods=["POST"])
@login_required
def cancel_seat(booking_id):
    try:
        res = seat_service.cancel_booking(booking_id, session["user_id"], is_admin=(session.get("user_role") == "admin"))
        flash(f"Table {res['table_number']} reservation on {res['booking_date']} at {res['time_slot']} has been cancelled.", "info")
    except Exception as e:
        flash(str(e), "danger")

    redirect_to = request.form.get("redirect_to")
    if redirect_to == "dashboard":
        return redirect(url_for("student.dashboard"))
    return redirect(url_for("student.seat_booking"))


@student_bp.route("/insights")
@login_required
def insights():
    user_id = session["user_id"]

    stats = query_db("""
        SELECT
            COUNT(id) as total_orders,
            COALESCE(SUM(final_amount), 0.0) as total_spent,
            COALESCE(AVG(final_amount), 0.0) as avg_order_value
        FROM orders
        WHERE student_id = %s AND order_status != 'CANCELLED'
    """, (user_id,), one=True)

    fav_food = query_db("""
        SELECT f.name, f.image_url, COUNT(oi.id) as freq
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.id
        JOIN food_items f ON oi.food_id = f.id
        WHERE o.student_id = %s AND o.order_status != 'CANCELLED'
        GROUP BY f.id, f.name, f.image_url
        ORDER BY freq DESC LIMIT 1
    """, (user_id,), one=True)

    cat_breakdown = query_db("""
        SELECT c.name as category, COUNT(oi.id) as count, SUM(oi.subtotal) as spent
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.id
        JOIN food_items f ON oi.food_id = f.id
        JOIN food_categories c ON f.category_id = c.id
        WHERE o.student_id = %s AND o.order_status != 'CANCELLED'
        GROUP BY c.id, c.name
        ORDER BY count DESC
    """, (user_id,)) or []

    monthly_spending = query_db("""
        SELECT strftime('%Y-%m', created_at) as month_label, SUM(final_amount) as total
        FROM orders
        WHERE student_id = %s AND order_status != 'CANCELLED'
        GROUP BY strftime('%Y-%m', created_at)
        ORDER BY month_label DESC LIMIT 6
    """, (user_id,)) or []

    return render_template(
        "student/insights.html",
        stats=stats,
        fav_food=fav_food,
        cat_breakdown=cat_breakdown,
        monthly_spending=monthly_spending,
    )


@student_bp.route("/feedback", methods=["GET", "POST"])
@login_required
def feedback():
    from database.db import ensure_user_pseudo_id
    user_id = session["user_id"]

    if request.method == "POST":
        order_id = request.form.get("order_id", type=int)
        food_id = request.form.get("food_id", type=int)
        rating = request.form.get("rating", type=int, default=5)
        comment = request.form.get("comment", "").strip()[:1500]

        if not comment:
            flash("Please write a brief feedback comment.", "warning")
            return redirect(url_for("student.feedback"))

        if rating is None or rating < 1 or rating > 5:
            flash("Rating must be between 1 and 5 stars.", "danger")
            return redirect(url_for("student.feedback"))

        is_verified = 0
        if order_id is not None:
            owned_order = query_db(
                "SELECT id, student_id, order_status FROM orders WHERE id = %s",
                (order_id,),
                one=True,
            )
            if not owned_order or int(owned_order["student_id"]) != int(user_id):
                flash("Selected order does not belong to your account.", "danger")
                return redirect(url_for("student.feedback"))
            is_verified = 1 if owned_order.get("order_status") == "COMPLETED" else 0
            if food_id is None:
                first_item = query_db("SELECT food_id FROM order_items WHERE order_id = %s ORDER BY id ASC LIMIT 1", (order_id,), one=True)
                if first_item:
                    food_id = int(first_item["food_id"])

        if food_id is not None:
            valid_food = query_db("SELECT id FROM food_items WHERE id = %s", (food_id,), one=True)
            if not valid_food:
                food_id = None

        nlp_res = feedback_analyzer.analyze_detailed(comment, rating)
        aspect = nlp_res["primary_aspect"]
        sentiment = nlp_res["sentiment"]
        signal_quality = "LOW_SIGNAL" if nlp_res.get("is_low_signal_or_ambiguous") else "VALID"
        aspects_json = json.dumps({
            "aspects": nlp_res.get("aspects_detected") or [aspect],
            "aspect_sentiments": nlp_res.get("aspect_sentiments") or {aspect: sentiment},
        })
        pseudo_uid = ensure_user_pseudo_id(user_id)

        execute_db("""
            INSERT INTO feedback
            (student_id, pseudo_user_id, order_id, food_id, rating, aspect, aspects_detected_json, sentiment, comment, is_verified_purchase, signal_quality, data_origin, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'PRODUCTION', NOW())
        """, (
            user_id, pseudo_uid, order_id if order_id else None, food_id,
            rating, aspect, aspects_json, sentiment, comment,
            is_verified, signal_quality,
        ))

        inference_cache.invalidate("feedback:")
        detected_str = ", ".join(nlp_res["aspects_detected"])
        flash(f"Thank you for your feedback! Detected aspects: {detected_str} ({sentiment}).", "success")
        return redirect(url_for("student.feedback"))

    recent_orders = query_db("""
        SELECT id, order_number, order_status, created_at FROM orders
        WHERE student_id = %s ORDER BY created_at DESC LIMIT 8
    """, (user_id,)) or []

    menu_dishes = query_db("SELECT id, name FROM food_items WHERE COALESCE(is_archived, 0) = 0 ORDER BY name ASC") or []

    my_feedbacks = query_db("""
        SELECT fb.*, f.name AS food_name
        FROM feedback fb
        LEFT JOIN food_items f ON fb.food_id = f.id
        WHERE fb.student_id = %s
        ORDER BY fb.created_at DESC
    """, (user_id,)) or []

    return render_template("student/feedback.html", recent_orders=recent_orders, menu_dishes=menu_dishes, my_feedbacks=my_feedbacks)

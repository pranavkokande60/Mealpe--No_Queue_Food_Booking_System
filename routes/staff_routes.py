import datetime
import logging
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify
from database.db import query_db, execute_db
from routes.auth_routes import role_required
from services.order_service import order_service
from services.rescue_service import rescue_service
from ai.demand_prediction import demand_predictor
from ai.prep_time_prediction import prep_time_predictor
from ai.rescue_optimizer import rescue_optimizer
from ai.crowd_prediction import crowd_predictor
from utils.logger import log_event

staff_bp = Blueprint("staff", __name__, url_prefix="/staff")


@staff_bp.route("/dashboard")
@role_required(["staff", "admin"])
def dashboard():
    orders = query_db("""
        SELECT o.*, u.name as student_name, u.phone as student_phone,
               GROUP_CONCAT(CONCAT(oi.quantity, 'x ', f.name) SEPARATOR '||') as items_raw
        FROM orders o
        JOIN users u ON o.student_id = u.id
        JOIN order_items oi ON o.id = oi.order_id
        JOIN food_items f ON oi.food_id = f.id
        WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'READY')
        GROUP BY o.id, u.name, u.phone
        ORDER BY o.created_at ASC
    """) or []

    for o in orders:
        o["items_list"] = o["items_raw"].split("||") if o["items_raw"] else []

    try:
        orders = prep_time_predictor.enrich_kds_orders(orders)
    except Exception:
        pass

    placed_count = sum(1 for o in orders if o["order_status"] == "PLACED")
    prep_count = sum(1 for o in orders if o["order_status"] in ["ACCEPTED", "PREPARING"])
    ready_count = sum(1 for o in orders if o["order_status"] == "READY")
    delayed_count = sum(1 for o in orders if o.get("delay_status") == "DELAYED")

    pending_safety_offers = rescue_service.get_pending_safety_offers()
    active_rescue_offers = rescue_service.get_active_offers()
    try:
        queue_status = prep_time_predictor.get_queue_status_and_recommendations()
    except Exception:
        queue_status = {"congestion_level": "NORMAL", "active_orders_count": len(orders), "est_queue_wait_mins": 0, "overloaded_stations": [], "bottlenecks": []}
    try:
        proactive_surplus = rescue_optimizer.get_proactive_surplus_recommendations()
    except Exception:
        proactive_surplus = []
    try:
        crowd_now = crowd_predictor.get_current_crowd_status()
        peak_warnings = crowd_predictor.get_peak_warnings(datetime.date.today())
        staffing_advisory = crowd_predictor.get_staffing_recommendations(datetime.date.today())
    except Exception:
        crowd_now = {"crowd_level": "MEDIUM", "badge_class": "secondary", "occupancy_pct": 0, "estimated_wait": "5 mins"}
        peak_warnings = {"warnings": []}
        staffing_advisory = {"recommendations": [], "advisory_only": True}

    return render_template(
        "staff/dashboard.html",
        orders=orders,
        placed_count=placed_count,
        prep_count=prep_count,
        ready_count=ready_count,
        delayed_count=delayed_count,
        pending_safety_offers=pending_safety_offers,
        active_rescue_offers=active_rescue_offers,
        queue_status=queue_status,
        proactive_surplus=proactive_surplus,
        crowd_now=crowd_now,
        peak_warnings=peak_warnings,
        staffing_advisory=staffing_advisory,
        time_slots=crowd_predictor.TIME_SLOTS,
        today_bookings=query_db("""
            SELECT b.id, b.booking_code, b.time_slot, b.guests_count, b.status, t.table_number
            FROM seat_bookings b
            JOIN seat_tables t ON b.table_id = t.id
            WHERE b.booking_date = CURDATE() AND b.status IN ('CONFIRMED', 'CHECKED_IN')
            ORDER BY b.time_slot ASC
        """) or [],
        now=datetime.datetime.now(),
    )


@staff_bp.route("/rescue/verify/<int:offer_id>", methods=["POST"])
@role_required(["staff", "admin"])
def verify_rescue_safety(offer_id):
    action = request.form.get("action", "approve").strip().lower()
    if action not in ("approve", "discard"):
        flash("Invalid verification action.", "danger")
        return redirect(url_for("staff.dashboard"))
    notes = request.form.get("safety_notes", "").strip()[:300]
    is_safe = action == "approve"
    try:
        res = rescue_service.verify_offer_safety(
            offer_id=offer_id,
            staff_user_id=session["user_id"],
            is_safe=is_safe,
            notes=notes if notes else None,
        )
        log_event(logging.INFO, "rescue_safety_verified", offer_id=offer_id, staff_id=session["user_id"], is_safe=is_safe)
        if res["safety_verified"]:
            flash(f"Rescue offer #{offer_id} verified safe & published to student Food Rescue counter!", "success")
        else:
            flash(f"Rescue offer #{offer_id} marked unsafe and discarded per kitchen safety protocol.", "warning")
    except Exception as e:
        flash(str(e), "danger")
    return redirect(url_for("staff.dashboard"))


@staff_bp.route("/rescue/create-surplus", methods=["POST"])
@role_required(["staff", "admin"])
def create_proactive_surplus():
    try:
        food_id = int(request.form.get("food_id"))
        quantity = int(request.form.get("quantity", 1) or 1)
        if food_id <= 0 or quantity < 1 or quantity > 50:
            raise ValueError("Invalid dish ID or quantity (must be 1..50).")
        notes = request.form.get("safety_notes", "").strip()[:300]
        res = rescue_service.create_proactive_surplus_offer(
            food_id=food_id,
            staff_user_id=session["user_id"],
            quantity=quantity,
            notes=notes if notes else None,
        )
        flash(
            f"Published proactive surplus deal #{res['offer_id']}: {res['quantity_available']}x {res['food_name']} at ₹{res['rescue_price']:.2f} (10% OFF).",
            "success",
        )
    except (TypeError, ValueError) as ve:
        flash(str(ve), "danger")
    except Exception as e:
        flash(str(e), "danger")
    return redirect(url_for("staff.dashboard"))


@staff_bp.route("/update-status/<int:order_id>/<string:new_status>", methods=["POST"])
@role_required(["staff", "admin"])
def update_status(order_id, new_status):
    clean_status = str(new_status or "").strip().upper()
    is_ajax = request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest"
    try:
        ok = order_service.update_order_status(order_id, clean_status)
        if not ok:
            if is_ajax:
                return jsonify({"success": False, "error": "Order not found"}), 404
            flash(f"Order #{order_id} not found.", "danger")
            return redirect(url_for("staff.dashboard"))
        flash(f"Order #{order_id} updated to {clean_status}.", "success")
        if is_ajax:
            return jsonify({"success": True, "order_id": order_id, "new_status": clean_status})
    except Exception as e:
        if is_ajax:
            return jsonify({"success": False, "error": str(e)}), 400
        flash(str(e), "danger")
    return redirect(url_for("staff.dashboard"))


@staff_bp.route("/toggle-priority/<int:order_id>", methods=["POST"])
@role_required(["staff", "admin"])
def toggle_priority(order_id):
    row = query_db("SELECT id, order_number, order_priority FROM orders WHERE id = %s", (order_id,), one=True)
    if not row:
        flash(f"Order #{order_id} not found.", "danger")
    else:
        curr = str(row.get("order_priority") or "NORMAL").upper()
        next_prio = "NORMAL" if curr in ("HIGH", "EXPRESS") else "HIGH"
        execute_db("UPDATE orders SET order_priority = %s, updated_at = NOW() WHERE id = %s", (next_prio, order_id))
        flash(f"Order #{row['order_number']} priority set to {next_prio}.", "info")
    return redirect(url_for("staff.dashboard"))


@staff_bp.route("/daily-demand")
@role_required(["staff", "admin"])
def daily_demand():
    try:
        predictions = demand_predictor.predict_daily_demand(datetime.date.today())
    except Exception:
        predictions = []
    return render_template("staff/daily_demand.html", predictions=predictions, today=datetime.date.today())


@staff_bp.route("/crowd-observation", methods=["POST"])
@role_required(["staff", "admin"])
def log_crowd_observation():
    """Allows kitchen/counter staff to log real-world physical headcount & queue depth during service."""
    time_slot = (request.form.get("time_slot") or "12:30 - 01:00").strip()
    headcount = request.form.get("observed_headcount", type=int, default=15)
    queue_len = request.form.get("observed_queue_length", type=int, default=3)
    counters = request.form.get("active_counters_open", type=int, default=2)
    notes = (request.form.get("notes") or "").strip()[:300]
    try:
        if time_slot not in crowd_predictor.TIME_SLOTS:
            raise ValueError("Invalid time slot selected.")
        if headcount is None or headcount < 0 or headcount > 2000 or queue_len is None or queue_len < 0 or queue_len > 1000:
            raise ValueError("Headcount and queue length must be non-negative realistic counts.")
        res = crowd_predictor.record_crowd_observation(
            time_slot=time_slot,
            observed_headcount=headcount,
            observed_queue_length=queue_len,
            observer_id=session["user_id"],
            notes=notes,
            active_counters_open=counters or 2,
            observation_source="STAFF_KDS",
        )
        flash(f"Logged KDS crowd observation ({res['observed_level']}) for {time_slot}.", "success")
    except Exception as e:
        flash(str(e), "danger")
    return redirect(url_for("staff.dashboard"))


@staff_bp.route("/booking/<int:booking_id>/status/<string:new_status>", methods=["POST"])
@role_required(["staff", "admin"])
def update_booking_status(booking_id, new_status):
    from services.seat_service import seat_service
    try:
        res = seat_service.update_booking_status(booking_id, new_status)
        flash(f"Seat booking #{booking_id} updated to {res['status']}.", "success")
    except Exception as e:
        flash(str(e), "danger")
    return redirect(url_for("staff.dashboard"))


@staff_bp.route("/inventory-quick", methods=["GET", "POST"])
@role_required(["staff", "admin"])
def inventory_quick():
    if request.method == "POST":
        try:
            food_id = int(request.form.get("food_id"))
            stock_qty = int(request.form.get("stock_quantity", 50))
            if food_id <= 0 or stock_qty < 0 or stock_qty > 10000:
                raise ValueError("Stock quantity must be between 0 and 10,000.")
        except (TypeError, ValueError) as ve:
            flash(str(ve), "danger")
            return redirect(url_for("staff.inventory_quick"))

        prev_row = query_db("SELECT stock_quantity FROM food_items WHERE id = %s", (food_id,), one=True)
        before_qty = int((prev_row or {}).get("stock_quantity") or 0)
        is_avail = 1 if stock_qty > 0 else 0
        execute_db(
            "UPDATE food_items SET stock_quantity = %s, is_available = %s WHERE id = %s",
            (stock_qty, is_avail, food_id),
        )
        execute_db("""
            INSERT INTO menu_stock_transactions
            (food_id, transaction_type, qty_delta, stock_before, stock_after, actor_user_id, notes, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
        """, (
            food_id,
            "RESTOCK" if stock_qty > before_qty else "MANUAL_ADJUSTMENT",
            stock_qty - before_qty,
            before_qty,
            stock_qty,
            session["user_id"],
            "Staff quick stock update",
        ))
        flash("Stock updated instantly for kitchen counter.", "success")
        return redirect(url_for("staff.inventory_quick"))

    foods = query_db("""
        SELECT f.*, c.name as category_name
        FROM food_items f
        JOIN food_categories c ON f.category_id = c.id
        ORDER BY f.category_id, f.name
    """) or []

    return render_template("staff/inventory_quick.html", foods=foods)

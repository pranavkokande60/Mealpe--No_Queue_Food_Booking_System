import datetime
import csv
import io
import logging
import math
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, send_file, Response, current_app
from werkzeug.utils import secure_filename
from database.db import query_db, execute_db
from routes.auth_routes import role_required
from ai.demand_prediction import demand_predictor
from ai.crowd_prediction import crowd_predictor
from ai.waste_prediction import waste_predictor
from ai.feedback_analysis import feedback_analyzer
from ai.prep_time_prediction import prep_time_predictor
from ai.rescue_optimizer import rescue_optimizer
from ai.recommendation import recommendation_engine
from ai.model_registry import model_registry
from ai.mlops_monitor import mlops_monitor, inference_cache
from ai.decision_support import decision_support
from services.inventory_service import inventory_service
from services.dataset_service import dataset_service
from services.pdf_service import pdf_service
from utils.logger import log_event
from utils.security import sanitize_image_url, sanitize_csv_cell

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


def _safe_call(fn, default):
    try:
        return fn()
    except Exception as exc:
        log_event(logging.WARNING, "admin_panel_fallback", error=str(exc))
        return default


@admin_bp.route("/dashboard")
@role_required(["admin"])
def dashboard():
    total_students = (query_db("SELECT COUNT(id) as cnt FROM users WHERE role = 'student'", one=True) or {}).get("cnt", 0)

    today_orders = query_db("""
        SELECT COUNT(id) as cnt, COALESCE(SUM(final_amount), 0.0) as revenue
        FROM orders
        WHERE DATE(created_at) = DATE('now', 'localtime') AND order_status != 'CANCELLED'
    """, one=True)

    active_orders_cnt = (query_db("""
        SELECT COUNT(id) as cnt FROM orders
        WHERE order_status IN ('PLACED', 'ACCEPTED', 'PREPARING')
    """, one=True) or {}).get("cnt", 0)

    inv_summary = _safe_call(
        inventory_service.get_all_inventory_with_ai_insights,
        {"low_stock_count": 0, "items": []},
    )
    crowd_now = _safe_call(crowd_predictor.get_current_crowd_status, {"crowd_level": "UNKNOWN", "badge_class": "secondary", "occupancy_pct": 0, "estimated_wait": "N/A"})
    today_crowd_slots = _safe_call(lambda: crowd_predictor.predict_hourly_crowd(datetime.date.today()), [])
    crowd_meta = _safe_call(crowd_predictor.get_model_info, {})
    staffing_advisory = _safe_call(lambda: crowd_predictor.get_staffing_recommendations(datetime.date.today()), {"recommendations": [], "advisory_only": True})

    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    tomorrow_demand = _safe_call(lambda: demand_predictor.predict_daily_demand(tomorrow), [])
    expected_orders = sum(p["predicted_demand"] for p in tomorrow_demand)
    expected_revenue = sum(p["expected_revenue"] for p in tomorrow_demand)
    prep_plan = _safe_call(lambda: demand_predictor.generate_kitchen_prep_plan(tomorrow), {"items_needing_prep": []})
    actual_vs_pred = _safe_call(lambda: demand_predictor.get_actual_vs_predicted_history(days=7), [])
    demand_meta = _safe_call(demand_predictor.get_model_info, {})

    rev_chart = query_db("""
        SELECT DATE(created_at) as order_date, SUM(final_amount) as total_rev, COUNT(id) as count
        FROM orders
        WHERE order_status != 'CANCELLED'
        GROUP BY DATE(created_at)
        ORDER BY order_date DESC LIMIT 7
    """) or []
    rev_chart.reverse()

    cat_sales = query_db("""
        SELECT c.name as category, COUNT(oi.id) as total_sold, SUM(oi.subtotal) as total_amount
        FROM order_items oi
        JOIN food_items f ON oi.food_id = f.id
        JOIN food_categories c ON f.category_id = c.id
        GROUP BY c.id, c.name
        ORDER BY total_amount DESC
    """) or []

    top_foods = query_db("""
        SELECT name, total_orders, rating, price, image_url
        FROM food_items
        ORDER BY total_orders DESC LIMIT 5
    """) or []

    recent_orders = query_db("""
        SELECT o.*, u.name as student_name,
               GROUP_CONCAT(CONCAT(oi.quantity, 'x ', f.name) SEPARATOR ', ') as items_summary
        FROM orders o
        JOIN users u ON o.student_id = u.id
        JOIN order_items oi ON o.id = oi.order_id
        JOIN food_items f ON oi.food_id = f.id
        GROUP BY o.id, u.name
        ORDER BY o.created_at DESC LIMIT 8
    """) or []

    from services.rescue_service import rescue_service
    rescue_kpis = _safe_call(rescue_service.get_rescue_kpis, {"offers_published_count": 0, "offers_claimed_count": 0, "rescued_portions": 0, "unclaimed_portions": 0, "food_waste_saved_kg": 0.0, "food_waste_saved_valuation": 0.0, "conversion_rate_pct": 0.0, "portion_recovery_rate_pct": 0.0, "offers_expired_count": 0, "discarded_portions": 0, "total_rescue_revenue": 0.0, "total_cancellation_fees": 0.0, "total_cancelled_orders": 0, "total_refunds_issued": 0.0})
    queue_status = _safe_call(prep_time_predictor.get_queue_status_and_recommendations, {"congestion_level": "NORMAL", "badge_class": "secondary", "est_queue_wait_mins": 0, "active_orders_count": 0, "overloaded_stations": [], "bottlenecks": [], "at_risk_orders": [], "recommendation": ""})
    wait_meta = _safe_call(prep_time_predictor.get_model_info, {})
    peak_warnings = _safe_call(lambda: crowd_predictor.get_peak_warnings(datetime.date.today()), {"warnings": [], "peak_slots": [], "overloaded_slots": []})

    return render_template(
        "admin/dashboard.html",
        total_students=total_students,
        today_orders=today_orders["cnt"] if today_orders else 0,
        today_revenue=today_orders["revenue"] if today_orders else 0.0,
        active_orders_cnt=active_orders_cnt,
        low_stock_cnt=inv_summary.get("low_stock_count", 0),
        expected_orders=expected_orders,
        expected_revenue=expected_revenue,
        tomorrow_demand=tomorrow_demand,
        prep_plan=prep_plan,
        actual_vs_pred=actual_vs_pred,
        demand_meta=demand_meta,
        crowd_now=crowd_now,
        today_crowd_slots=today_crowd_slots,
        crowd_meta=crowd_meta,
        wait_meta=wait_meta,
        staffing_advisory=staffing_advisory,
        rev_chart=rev_chart,
        cat_sales=cat_sales,
        top_foods=top_foods,
        recent_orders=recent_orders,
        rescue_kpis=rescue_kpis,
        queue_status=queue_status,
        peak_warnings=peak_warnings,
    )


@admin_bp.route("/ai-control-center")
@role_required(["admin"])
def ai_control_center():
    target_date_str = request.args.get("date", (datetime.date.today() + datetime.timedelta(days=1)).strftime("%Y-%m-%d"))
    try:
        target_date = datetime.datetime.strptime(target_date_str, "%Y-%m-%d").date()
    except Exception:
        target_date = datetime.date.today() + datetime.timedelta(days=1)

    category_filter = request.args.get("category", type=int)

    # Execute unified decision brief first and reuse its module snapshots cleanly (eliminates duplicate heavy calls)
    unified_brief = decision_support.build_unified_decision_brief(target_date, sync_decisions=True, include_raw_snapshots=True)
    raw = unified_brief.pop("_raw_snapshots", {})

    demand_snap = raw.get("demand") or {}
    demand_predictions = list(demand_snap.get("predictions") or [])
    if category_filter:
        demand_predictions = [p for p in demand_predictions if p["category_id"] == category_filter]
    total_pred_units = sum(p["predicted_demand"] for p in demand_predictions)
    total_pred_revenue = sum(p["expected_revenue"] for p in demand_predictions)
    actual_vs_pred = _safe_call(lambda: demand_predictor.get_actual_vs_predicted_history(days=7), [])
    prep_plan = demand_snap.get("prep_plan") or {"items_needing_prep": []}
    demand_meta = demand_snap.get("meta") or {}

    crowd_schedule = _safe_call(lambda: crowd_predictor.predict_hourly_crowd(target_date), [])
    crowd_snap = raw.get("crowd") or {}
    if target_date == datetime.date.today():
        peak_warnings = crowd_snap.get("warnings") or {"warnings": [], "peak_slots": [], "overloaded_slots": []}
        staffing_advisory = crowd_snap.get("staffing") or {"recommendations": [], "advisory_only": True}
    else:
        peak_warnings = _safe_call(lambda: crowd_predictor.get_peak_warnings(target_date), {"warnings": [], "peak_slots": [], "overloaded_slots": []})
        staffing_advisory = _safe_call(lambda: crowd_predictor.get_staffing_recommendations(target_date), {"recommendations": [], "advisory_only": True})
    crowd_meta = crowd_snap.get("meta") or {}

    inv_data = raw.get("inventory") or {"items": [], "low_stock_count": 0, "out_of_stock_count": 0, "expiring_soon_count": 0, "inconsistency_count": 0, "ai_recommendations": [], "waste_summary": {}}
    rescue_snap = raw.get("rescue") or {}
    waste_analysis = rescue_snap.get("waste_risk") or _safe_call(waste_predictor.analyze_waste_risks, {"overall_risk": "LOW", "alerts": []})

    prep_snap = raw.get("prep_wait") or {}
    queue_status = prep_snap.get("queue_status") or {"congestion_level": "NORMAL", "active_orders_count": 0, "active_portions": 0, "est_queue_wait_mins": 0, "overloaded_stations": [], "bottlenecks": [], "station_workloads": [], "delayed_orders_count": 0, "at_risk_orders": [], "recommendation": ""}
    wait_meta = prep_snap.get("meta") or {}

    from services.rescue_service import rescue_service
    rescue_kpis = rescue_snap.get("kpis") or _safe_call(rescue_service.get_rescue_kpis, {})
    pending_safety = rescue_service.get_pending_safety_offers()
    proactive_rescue = rescue_snap.get("surplus") or []

    sentiment_summary = raw.get("sentiment") or _safe_call(feedback_analyzer.get_feedback_analytics, {})
    model_registry_data = model_registry.list_all_models()
    model_histories = {k: model_registry.get_model_history(k) for k in model_registry_data}
    data_quality = mlops_monitor.get_data_quality_indicators()
    drift_report = mlops_monitor.detect_data_and_prediction_drift()
    retrain_status = mlops_monitor.get_retrain_status()
    crowd_observations = crowd_predictor.get_recent_crowd_observations(limit=8)
    ai_decisions = unified_brief["decisions"]
    decision_stats = unified_brief["decision_stats"]
    rec_eval = (raw.get("recsys") or {}).get("offline_eval") or _safe_call(lambda: recommendation_engine.evaluate_offline(k=5), {"status": "unavailable"})
    categories = query_db("SELECT * FROM food_categories ORDER BY display_order ASC") or []

    top_demanded_item = demand_predictions[0] if demand_predictions else None

    return render_template(
        "admin/ai_control_center.html",
        target_date=target_date.strftime("%Y-%m-%d"),
        category_filter=category_filter,
        categories=categories,
        demand_predictions=demand_predictions,
        total_pred_units=total_pred_units,
        total_pred_revenue=total_pred_revenue,
        actual_vs_pred=actual_vs_pred,
        prep_plan=prep_plan,
        demand_meta=demand_meta,
        crowd_schedule=crowd_schedule,
        peak_warnings=peak_warnings,
        crowd_meta=crowd_meta,
        wait_meta=wait_meta,
        staffing_advisory=staffing_advisory,
        waste_analysis=waste_analysis,
        inv_data=inv_data,
        queue_status=queue_status,
        rescue_kpis=rescue_kpis,
        pending_safety=pending_safety,
        proactive_rescue=proactive_rescue,
        sentiment_summary=sentiment_summary,
        model_registry_data=model_registry_data,
        model_histories=model_histories,
        data_quality=data_quality,
        drift_report=drift_report,
        retrain_status=retrain_status,
        crowd_observations=crowd_observations,
        ai_decisions=ai_decisions,
        decision_stats=decision_stats,
        unified_brief=unified_brief,
        rec_eval=rec_eval,
        time_slots=crowd_predictor.TIME_SLOTS,
        top_demanded_item=top_demanded_item,
    )


@admin_bp.route("/retrain-models", methods=["POST"])
@role_required(["admin"])
def retrain_models():
    """Launches non-blocking background AI model retraining job."""
    try:
        status = mlops_monitor.trigger_async_retrain(current_app._get_current_object())
        log_event(logging.INFO, "admin_retrain_triggered", admin_id=session["user_id"], state=status.get("state"))
        flash(f"Background model retraining started (status: {status['state']}). Refresh momentarily for updated metrics.", "info")
    except Exception as e:
        flash(f"Model retraining encountered an error: {e}", "danger")
    return redirect(url_for("admin.ai_control_center"))


@admin_bp.route("/rollback-model/<string:model_key>", methods=["POST"])
@role_required(["admin"])
def rollback_model(model_key):
    """Rolls back a model to its previous immutable archived snapshot."""
    try:
        restored = model_registry.rollback_model(model_key)
        inference_cache.invalidate()
        log_event(logging.WARNING, "admin_model_rollback", admin_id=session["user_id"], model_key=model_key, snapshot_id=restored.get("snapshot_id"))
        flash(f"Rolled back '{model_key}' to snapshot {restored.get('snapshot_id')}.", "success")
    except Exception as e:
        flash(str(e), "warning")
    return redirect(url_for("admin.ai_control_center"))


@admin_bp.route("/decision/<int:decision_id>/review", methods=["POST"])
@role_required(["admin", "staff"])
def review_ai_decision(decision_id):
    """Authorized admin/staff Approve or Reject action on unified AI Decision Support items."""
    action = request.form.get("action", "approve")
    review_notes = request.form.get("review_notes", "").strip()[:500]
    outcome_notes = request.form.get("outcome_notes", "").strip()[:500]
    try:
        res = decision_support.review_decision(
            decision_id=decision_id,
            reviewer_user_id=session["user_id"],
            action=action,
            review_notes=review_notes if review_notes else None,
            outcome_notes=outcome_notes if outcome_notes else None,
        )
        flash(f"AI Recommendation #{decision_id} marked {res['status']} by {res['reviewed_by']}.", "success")
    except Exception as e:
        flash(str(e), "danger")
    return redirect(url_for("admin.ai_control_center"))


@admin_bp.route("/crowd-observation", methods=["POST"])
@role_required(["admin", "staff"])
def log_crowd_observation():
    """Records an independent real-world physical headcount & queue observation."""
    time_slot = request.form.get("time_slot", "12:30 - 01:00")
    headcount = request.form.get("observed_headcount", type=int, default=20)
    queue_len = request.form.get("observed_queue_length", type=int, default=4)
    notes = request.form.get("notes", "").strip()[:300]
    try:
        if time_slot not in crowd_predictor.TIME_SLOTS:
            raise ValueError("Invalid time slot selected.")
        if headcount is None or headcount < 0 or headcount > 2000 or queue_len is None or queue_len < 0 or queue_len > 1000:
            raise ValueError("Headcount and queue length must be non-negative realistic counts.")
        res = crowd_predictor.record_crowd_observation(time_slot, headcount, queue_len, observer_id=session["user_id"], notes=notes)
        flash(f"Recorded independent crowd observation ({res['observed_level']}) for {time_slot}.", "success")
    except Exception as e:
        flash(str(e), "danger")
    return redirect(url_for("admin.ai_control_center"))


@admin_bp.route("/menu", methods=["GET", "POST"])
@role_required(["admin"])
def menu_manage():
    if request.method == "POST":
        action = request.form.get("action")
        try:
            if action in ("add_food", "edit_food"):
                name = (request.form.get("name") or "").strip()[:120]
                if not name:
                    raise ValueError("Dish name is required.")
                category_id = int(request.form.get("category_id"))
                cat_row = query_db("SELECT id FROM food_categories WHERE id = %s", (category_id,), one=True)
                if not cat_row:
                    raise ValueError("Selected food category does not exist.")
                price = round(float(request.form.get("price")), 2)
                if not math.isfinite(price) or price <= 0 or price > 50000:
                    raise ValueError("Dish price must be greater than ₹0 and at most ₹50,000.")
                description = (request.form.get("description") or "").strip()[:1000]
                ingredients = (request.form.get("ingredients") or "").strip()[:500]
                image_url = sanitize_image_url(request.form.get("image_url"))
                is_veg = 1 if request.form.get("is_veg") == "1" else 0
                prep_time = int(request.form.get("prep_time_minutes", 10) or 10)
                calories = int(request.form.get("calories", 250) or 250)
                stock_qty = int(request.form.get("stock_quantity", 50) or 50)
                if prep_time < 1 or prep_time > 180 or calories < 0 or calories > 10000 or stock_qty < 0 or stock_qty > 10000:
                    raise ValueError("Prep time (1-180), calories (0-10000), or stock quantity (0-10000) out of bounds.")
                spice_level = (request.form.get("spice_level") or "Medium").strip()
                if spice_level not in ("Mild", "Medium", "Spicy"):
                    spice_level = "Medium"

                if action == "add_food":
                    execute_db("""
                        INSERT INTO food_items (name, category_id, price, description, ingredients, image_url, is_veg, prep_time_minutes, calories, spice_level, stock_quantity, is_available, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 1, NOW())
                    """, (name, category_id, price, description, ingredients, image_url, is_veg, prep_time, calories, spice_level, stock_qty))
                    flash(f"Food item '{name}' added successfully!", "success")
                else:
                    food_id = int(request.form.get("food_id"))
                    execute_db("""
                        UPDATE food_items
                        SET name = %s, category_id = %s, price = %s, description = %s, ingredients = %s,
                            image_url = %s, is_veg = %s, prep_time_minutes = %s, calories = %s,
                            spice_level = %s, stock_quantity = %s
                        WHERE id = %s
                    """, (name, category_id, price, description, ingredients, image_url, is_veg, prep_time, calories, spice_level, stock_qty, food_id))
                    flash(f"Food item '{name}' updated.", "success")
                inference_cache.invalidate("rec:")
            elif action == "toggle_availability":
                food_id = int(request.form.get("food_id"))
                execute_db("UPDATE food_items SET is_available = CASE WHEN is_available = 1 THEN 0 ELSE 1 END WHERE id = %s", (food_id,))
                inference_cache.invalidate("rec:")
                flash("Item availability updated.", "info")
            elif action == "delete_food":
                food_id = int(request.form.get("food_id"))
                has_orders = query_db("SELECT 1 AS hit FROM order_items WHERE food_id = %s LIMIT 1", (food_id,), one=True)
                if has_orders:
                    execute_db(
                        "UPDATE food_items SET is_archived = 1, is_available = 0, stock_quantity = 0 WHERE id = %s",
                        (food_id,),
                    )
                    flash("Food item archived (preserved in historical order records).", "info")
                else:
                    execute_db("DELETE FROM food_items WHERE id = %s", (food_id,))
                    flash("Food item deleted from catalog.", "warning")
                inference_cache.invalidate("rec:")
            else:
                raise ValueError("Unsupported menu management action.")
        except (TypeError, ValueError) as ve:
            flash(str(ve), "danger")

        return redirect(url_for("admin.menu_manage"))

    foods = query_db("""
        SELECT f.*, c.name as category_name
        FROM food_items f
        JOIN food_categories c ON f.category_id = c.id
        ORDER BY f.category_id ASC, f.name ASC
    """) or []
    categories = query_db("SELECT * FROM food_categories ORDER BY display_order ASC") or []

    return render_template("admin/menu_manage.html", foods=foods, categories=categories)


@admin_bp.route("/inventory", methods=["GET", "POST"])
@role_required(["admin"])
def inventory_manage():
    if request.method == "POST":
        action = request.form.get("action")

        try:
            if action == "restock":
                item_id = int(request.form.get("item_id"))
                qty = float(request.form.get("quantity"))
                if not math.isfinite(qty) or qty <= 0 or qty > 10000:
                    raise ValueError("Restock quantity must be positive and at most 10,000.")
                notes = request.form.get("notes", "").strip()[:300]
                cost_raw = request.form.get("cost_per_unit")
                cost_val = float(cost_raw) if cost_raw and float(cost_raw) > 0 else None
                inventory_service.restock_item(item_id, qty, cost_per_unit=cost_val, notes=notes, actor_user_id=session["user_id"])
                flash("Inventory restocked successfully (manual confirmation recorded).", "success")

            elif action == "log_waste":
                item_id = int(request.form.get("item_id"))
                qty = float(request.form.get("quantity"))
                if not math.isfinite(qty) or qty <= 0 or qty > 10000:
                    raise ValueError("Waste adjustment quantity must be positive and at most 10,000.")
                waste_type = (request.form.get("waste_type") or "WASTED").strip().upper()
                if waste_type not in inventory_service.VALID_WASTE_TYPES:
                    waste_type = "WASTED"
                notes = request.form.get("notes", "").strip()[:300]
                inventory_service.log_usage_or_waste(item_id, waste_type, qty, notes=notes, actor_user_id=session["user_id"])
                flash(f"{waste_type.title()} inventory adjustment logged and stock updated.", "warning")

            elif action == "add_item":
                item_name = (request.form.get("item_name") or "").strip()[:100]
                category = (request.form.get("category") or "General").strip()[:50]
                stock = float(request.form.get("current_stock"))
                unit = (request.form.get("unit") or "kg").strip()[:20]
                min_th = float(request.form.get("min_threshold"))
                max_cap = float(request.form.get("max_capacity"))
                cost = float(request.form.get("cost_per_unit"))
                expiry = max(1, int(request.form.get("expiry_days", 7) or 7))
                lead_days = max(1, int(request.form.get("supplier_lead_days", 2) or 2))

                if not item_name or not all(math.isfinite(v) for v in (stock, min_th, max_cap, cost)) or stock < 0 or min_th < 0 or max_cap <= 0 or cost < 0:
                    raise ValueError("Please provide valid positive material capacity, stock, and cost values.")

                init_status = inventory_service._compute_basic_status(stock, min_th, max_cap)
                execute_db("""
                    INSERT INTO inventory (
                        item_name, category, current_stock, unit, min_threshold, max_capacity,
                        cost_per_unit, expiry_days, supplier_lead_days, status, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                """, (item_name, category, stock, unit, min_th, max_cap, cost, expiry, lead_days, init_status))
                flash(f"Material '{item_name}' added to inventory.", "success")
        except (TypeError, ValueError) as ve:
            flash(str(ve), "danger")

        return redirect(url_for("admin.inventory_manage"))

    inv_data = inventory_service.get_all_inventory_with_ai_insights()
    transactions = query_db("""
        SELECT t.*, i.item_name, i.unit
        FROM inventory_transactions t
        JOIN inventory i ON t.inventory_id = i.id
        ORDER BY t.created_at DESC LIMIT 25
    """) or []

    return render_template(
        "admin/inventory.html",
        inv=inv_data,
        waste_analytics=inv_data.get("waste_summary", {}),
        transactions=transactions,
    )


@admin_bp.route("/orders")
@role_required(["admin"])
def orders_manage():
    status_filter = request.args.get("status", "ALL").strip().upper()
    if status_filter not in ("ALL", "PLACED", "ACCEPTED", "PREPARING", "READY", "COMPLETED", "CANCELLED"):
        status_filter = "ALL"
    search_q = request.args.get("q", "").strip()[:80]

    query = """
        SELECT o.*, u.name as student_name, u.phone as student_phone,
               GROUP_CONCAT(CONCAT(oi.quantity, 'x ', f.name) SEPARATOR ', ') as items_summary
        FROM orders o
        JOIN users u ON o.student_id = u.id
        JOIN order_items oi ON o.id = oi.order_id
        JOIN food_items f ON oi.food_id = f.id
        WHERE 1=1
    """
    params = []

    if status_filter != "ALL":
        query += " AND o.order_status = %s"
        params.append(status_filter)

    if search_q:
        query += " AND (o.order_number LIKE %s OR u.name LIKE %s)"
        params.extend([f"%{search_q}%", f"%{search_q}%"])

    query += " GROUP BY o.id, u.name, u.phone ORDER BY o.created_at DESC LIMIT 200"
    orders = query_db(query, tuple(params)) or []

    return render_template("admin/orders.html", orders=orders, status_filter=status_filter, search_q=search_q)


@admin_bp.route("/seats")
@role_required(["admin"])
def seats_manage():
    tables = query_db("SELECT * FROM seat_tables ORDER BY section, table_number") or []
    bookings = query_db("""
        SELECT b.*, t.table_number, t.section, u.name as student_name, u.phone as student_phone
        FROM seat_bookings b
        JOIN seat_tables t ON b.table_id = t.id
        JOIN users u ON b.student_id = u.id
        ORDER BY b.booking_date DESC, b.time_slot ASC LIMIT 25
    """) or []

    return render_template("admin/seats.html", tables=tables, bookings=bookings)


@admin_bp.route("/feedback-analytics")
@role_required(["admin"])
def feedback_analytics():
    analytics = feedback_analyzer.get_feedback_analytics()
    return render_template("admin/feedback_analytics.html", analytics=analytics)


@admin_bp.route("/users")
@role_required(["admin"])
def users_manage():
    # Project explicit non-credential fields; never select or pass password_hash to templates
    students = query_db("""
        SELECT id, name, email, phone, student_id, role, wallet_balance, dietary_pref, created_at
        FROM users WHERE role = 'student' ORDER BY created_at DESC
    """) or []
    staff_members = query_db("""
        SELECT id, name, email, phone, student_id, role, wallet_balance, dietary_pref, created_at
        FROM users WHERE role IN ('admin', 'staff') ORDER BY role ASC, name ASC
    """) or []
    return render_template("admin/users.html", students=students, staff_members=staff_members)


@admin_bp.route("/reports", methods=["GET", "POST"])
@role_required(["admin"])
def reports():
    if request.method == "POST":
        report_type = request.form.get("report_type", "sales").strip().lower()
        export_format = request.form.get("export_format", "pdf").strip().lower()
        if report_type not in ("sales", "inventory", "wastage", "demand"):
            flash("Invalid report type selected.", "danger")
            return redirect(url_for("admin.reports"))
        if export_format not in ("pdf", "csv"):
            flash("Invalid export format selected.", "danger")
            return redirect(url_for("admin.reports"))

        if export_format == "pdf":
            pdf_bytes = pdf_service.generate_admin_report_pdf(report_type)
            safe_fn = secure_filename(f"SmartCanteen_{report_type.title()}_Report_{datetime.date.today()}.pdf")
            resp = send_file(
                pdf_bytes,
                mimetype="application/pdf",
                as_attachment=True,
                download_name=safe_fn,
            )
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
            resp.headers["X-Content-Type-Options"] = "nosniff"
            return resp

        output = io.StringIO()
        writer = csv.writer(output)

        if report_type == "sales":
            orders = query_db("SELECT order_number, student_id, final_amount, payment_method, payment_status, order_status, created_at FROM orders ORDER BY created_at DESC") or []
            writer.writerow(["Order Number", "Student ID", "Final Amount", "Payment Method", "Payment Status", "Order Status", "Created At"])
            for o in orders:
                writer.writerow([sanitize_csv_cell(o[k]) for k in ("order_number", "student_id", "final_amount", "payment_method", "payment_status", "order_status", "created_at")])
        elif report_type == "wastage":
            waste = inventory_service.get_waste_analytics()
            writer.writerow(["Material", "Dominant Reason", "Total Qty", "Unit", "Waste Cost", "Events", "Recommendation"])
            for m in waste.get("frequently_wasted_materials", []):
                writer.writerow([sanitize_csv_cell(m.get(k)) for k in ("item_name", "dominant_reason", "total_qty", "unit", "waste_cost", "event_count", "recommendation")])
        elif report_type == "demand":
            preds = demand_predictor.predict_daily_demand(datetime.date.today() + datetime.timedelta(days=1)) or []
            writer.writerow(["Food Name", "Predicted Demand", "Pred Low", "Pred High", "Current Stock", "Recommended Prep", "Action"])
            for p in preds:
                writer.writerow([sanitize_csv_cell(p.get(k)) for k in ("food_name", "predicted_demand", "pred_low", "pred_high", "current_stock", "recommended_prep_qty", "prep_action")])
        else:
            items = query_db("SELECT item_name, category, current_stock, unit, min_threshold, cost_per_unit, status FROM inventory") or []
            writer.writerow(["Item Name", "Category", "Current Stock", "Unit", "Min Reorder", "Cost Per Unit", "Status"])
            for it in items:
                writer.writerow([sanitize_csv_cell(it[k]) for k in ("item_name", "category", "current_stock", "unit", "min_threshold", "cost_per_unit", "status")])

        output.seek(0)
        safe_csv = secure_filename(f"SmartCanteen_{report_type}_{datetime.date.today()}.csv")
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={safe_csv}",
                "Cache-Control": "no-store, no-cache, must-revalidate, private",
                "X-Content-Type-Options": "nosniff",
            },
        )

    return render_template("admin/reports.html")


@admin_bp.route("/dataset-analytics")
@role_required(["admin"])
def dataset_analytics():
    """Displays real-world >=1,000 genuine completed order collection progress, missingness & provenance."""
    analytics = dataset_service.get_analytics_summary()
    return render_template("admin/dataset_analytics.html", analytics=analytics)


@admin_bp.route("/dataset-export")
@role_required(["admin"])
def dataset_export():
    """Exports PII-free anonymized research dataset bundle (ZIP or single-table CSV) with manifest."""
    fmt = (request.args.get("format") or "zip").strip().lower()
    dataset_key = (request.args.get("dataset") or "").strip()
    include_legacy = request.args.get("include_legacy", "0").strip() == "1"

    try:
        if dataset_key:
            csv_text, fname = dataset_service.export_single_csv(dataset_key, include_legacy=include_legacy)
            safe_csv = secure_filename(fname) or "mealpe_dataset.csv"
            return Response(
                csv_text,
                mimetype="text/csv",
                headers={
                    "Content-Disposition": f"attachment; filename={safe_csv}",
                    "Cache-Control": "no-store, no-cache, must-revalidate, private",
                    "X-Content-Type-Options": "nosniff",
                },
            )
        if fmt != "zip":
            flash("Invalid dataset export format.", "danger")
            return redirect(url_for("admin.dataset_analytics"))

        zip_buf = dataset_service.export_anonymized_bundle_zip(include_legacy=include_legacy)
        suffix = "with_legacy" if include_legacy else "genuine_only"
        safe_zip = secure_filename(f"MealPe_Research_Dataset_{suffix}_{datetime.date.today()}.zip")
        resp = send_file(
            zip_buf,
            mimetype="application/zip",
            as_attachment=True,
            download_name=safe_zip,
        )
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        log_event(logging.INFO, "admin_dataset_exported", admin_id=session["user_id"], include_legacy=include_legacy)
        return resp
    except ValueError as ve:
        flash(str(ve), "danger")
        return redirect(url_for("admin.dataset_analytics"))

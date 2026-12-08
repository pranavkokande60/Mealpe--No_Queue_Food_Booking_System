import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify
from database.db import query_db, execute_db
from routes.auth_routes import login_required, role_required
from services.order_service import order_service
from services.rescue_service import rescue_service
from ai.demand_prediction import demand_predictor
from ai.prep_time_prediction import prep_time_predictor
from ai.rescue_optimizer import rescue_optimizer
from ai.crowd_prediction import crowd_predictor

staff_bp = Blueprint('staff', __name__, url_prefix='/staff')

@staff_bp.route('/dashboard')
@role_required(['staff', 'admin'])
def dashboard():
    # Fetch active kitchen orders grouped by status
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

    # Parse items list
    for o in orders:
        o['items_list'] = o['items_raw'].split('||') if o['items_raw'] else []

    # Enrich KDS orders with station mapping, pred vs actual/elapsed prep, delay alerts & prioritization
    orders = prep_time_predictor.enrich_kds_orders(orders)

    # Status counts for kitchen scoreboard
    placed_count = sum(1 for o in orders if o['order_status'] == 'PLACED')
    prep_count = sum(1 for o in orders if o['order_status'] in ['ACCEPTED', 'PREPARING'])
    ready_count = sum(1 for o in orders if o['order_status'] == 'READY')
    delayed_count = sum(1 for o in orders if o.get('delay_status') == 'DELAYED')

    # Pending staff food-safety verification & published rescue offers
    pending_safety_offers = rescue_service.get_pending_safety_offers()
    active_rescue_offers = rescue_service.get_active_offers()
    queue_status = prep_time_predictor.get_queue_status_and_recommendations()
    proactive_surplus = rescue_optimizer.get_proactive_surplus_recommendations()
    crowd_now = crowd_predictor.get_current_crowd_status()
    peak_warnings = crowd_predictor.get_peak_warnings(datetime.date.today())
    staffing_advisory = crowd_predictor.get_staffing_recommendations(datetime.date.today())

    return render_template(
        'staff/dashboard.html',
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
        now=datetime.datetime.now()
    )


@staff_bp.route('/rescue/verify/<int:offer_id>', methods=['POST'])
@role_required(['staff', 'admin'])
def verify_rescue_safety(offer_id):
    action = request.form.get('action', 'approve')
    notes = request.form.get('safety_notes', '').strip()
    is_safe = (action == 'approve')
    try:
        res = rescue_service.verify_offer_safety(
            offer_id=offer_id,
            staff_user_id=session['user_id'],
            is_safe=is_safe,
            notes=notes if notes else None,
        )
        if res['safety_verified']:
            flash(f"Rescue offer #{offer_id} verified safe & published to student Food Rescue counter!", 'success')
        else:
            flash(f"Rescue offer #{offer_id} marked unsafe and discarded per kitchen safety protocol.", 'warning')
    except Exception as e:
        flash(str(e), 'danger')
    return redirect(url_for('staff.dashboard'))


@staff_bp.route('/rescue/create-surplus', methods=['POST'])
@role_required(['staff', 'admin'])
def create_proactive_surplus():
    try:
        food_id = int(request.form.get('food_id'))
        quantity = int(request.form.get('quantity', 1) or 1)
        notes = request.form.get('safety_notes', '').strip()
        res = rescue_service.create_proactive_surplus_offer(
            food_id=food_id,
            staff_user_id=session['user_id'],
            quantity=quantity,
            notes=notes if notes else None,
        )
        flash(
            f"Published proactive surplus deal #{res['offer_id']}: {res['quantity_available']}x {res['food_name']} at ₹{res['rescue_price']:.2f} (10% OFF).",
            'success',
        )
    except Exception as e:
        flash(str(e), 'danger')
    return redirect(url_for('staff.dashboard'))

@staff_bp.route('/update-status/<int:order_id>/<string:new_status>', methods=['POST', 'GET'])
@role_required(['staff', 'admin'])
def update_status(order_id, new_status):
    try:
        order_service.update_order_status(order_id, new_status.upper())
        flash(f"Order #{order_id} updated to {new_status.upper()}.", 'success')
    except Exception as e:
        flash(str(e), 'danger')

    if request.is_json or request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        return jsonify({"success": True, "order_id": order_id, "new_status": new_status.upper()})

    return redirect(url_for('staff.dashboard'))


@staff_bp.route('/toggle-priority/<int:order_id>', methods=['POST'])
@role_required(['staff', 'admin'])
def toggle_priority(order_id):
    row = query_db("SELECT id, order_number, order_priority FROM orders WHERE id = %s", (order_id,), one=True)
    if not row:
        flash(f"Order #{order_id} not found.", 'danger')
    else:
        curr = str(row.get('order_priority') or 'NORMAL').upper()
        next_prio = 'NORMAL' if curr in ('HIGH', 'EXPRESS') else 'HIGH'
        execute_db("UPDATE orders SET order_priority = %s, updated_at = NOW() WHERE id = %s", (next_prio, order_id))
        flash(f"Order #{row['order_number']} priority set to {next_prio}.", 'info')
    return redirect(url_for('staff.dashboard'))

@staff_bp.route('/daily-demand')
@role_required(['staff', 'admin'])
def daily_demand():
    predictions = demand_predictor.predict_daily_demand(datetime.date.today())
    return render_template('staff/daily_demand.html', predictions=predictions, today=datetime.date.today())

@staff_bp.route('/inventory-quick', methods=['GET', 'POST'])
@role_required(['staff', 'admin'])
def inventory_quick():
    if request.method == 'POST':
        food_id = int(request.form.get('food_id'))
        stock_qty = int(request.form.get('stock_quantity', 50))
        is_avail = 1 if stock_qty > 0 else 0

        execute_db("""
            UPDATE food_items 
            SET stock_quantity = %s, is_available = %s 
            WHERE id = %s
        """, (stock_qty, is_avail, food_id))

        flash('Stock updated instantly for kitchen counter.', 'success')
        return redirect(url_for('staff.inventory_quick'))

    foods = query_db("""
        SELECT f.*, c.name as category_name 
        FROM food_items f 
        JOIN food_categories c ON f.category_id = c.id 
        ORDER BY f.category_id, f.name
    """) or []

    return render_template('staff/inventory_quick.html', foods=foods)

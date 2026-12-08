import datetime
import functools
import logging
import math
from flask import Blueprint, request, jsonify, session
from database.db import query_db, check_db_health
from routes.auth_routes import get_verified_session_user
from ai.chatbot import canteen_bot
from ai.recommendation import recommendation_engine
from ai.crowd_prediction import crowd_predictor
from ai.prep_time_prediction import prep_time_predictor
from ai.model_registry import model_registry
from ai.mlops_monitor import mlops_monitor, inference_cache
from ai.decision_support import decision_support
from services.order_service import order_service
from services.seat_service import seat_service
from services.notification_service import notification_service
from config import Config
from utils.logger import log_event

api_bp = Blueprint("api", __name__, url_prefix="/api")

PUBLIC_RESCUE_FIELDS = (
    "id",
    "food_id",
    "food_name",
    "description",
    "image_url",
    "is_veg",
    "prep_time_minutes",
    "calories",
    "rating",
    "spice_level",
    "category_name",
    "quantity_available",
    "original_price",
    "rescue_price",
    "discount_percent",
    "offer_status",
    "collection_point",
    "expires_at",
    "seconds_remaining",
    "mins_remaining",
    "time_remaining_str",
    "savings_amount",
    "urgency_level",
    "predicted_claim_prob",
    "recommended_window_minutes",
    "rescue_priority_score",
    "priority_rank",
    "model_mode_label",
)


def api_role_required(allowed_roles):
    def decorator(view):
        @functools.wraps(view)
        def wrapped(*args, **kwargs):
            user = get_verified_session_user()
            if not user:
                return jsonify({"success": False, "error": "Authentication required"}), 401
            role = user.get("role", "student")
            if role not in allowed_roles:
                log_event(
                    logging.WARNING,
                    "rbac_api_denied",
                    user_id=user["id"],
                    role=role,
                    path=request.path,
                    required_roles=list(allowed_roles),
                )
                return jsonify({"success": False, "error": "Forbidden: insufficient role permissions"}), 403
            return view(*args, **kwargs)
        return wrapped
    return decorator


@api_bp.route("/health")
def api_health():
    """Lightweight JSON readiness probe returning 200 when database is healthy, 503 if unavailable."""
    db_status = check_db_health()
    overall = "healthy" if db_status.get("connected") else "degraded"
    code = 200 if db_status.get("connected") else 503
    return jsonify({
        "status": overall,
        "db": "up" if db_status.get("connected") else "down",
        "db_latency_ms": db_status.get("latency_ms"),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }), code


@api_bp.route("/admin/system-health")
@api_role_required(["admin"])
def admin_system_health():
    """Detailed administrative health & production-readiness telemetry."""
    db_status = check_db_health()
    models = model_registry.list_all_models()
    model_states = {}
    for m_key, meta in models.items():
        art_name = meta.get("artifact_filename", "")
        ok = bool(art_name and model_registry.verify_artifact_integrity(art_name))
        model_states[m_key] = {
            "version": meta.get("version"),
            "algorithm": meta.get("algorithm"),
            "artifact_healthy": ok,
        }
    all_artifacts_ok = all(v["artifact_healthy"] for v in model_states.values()) if model_states else False
    overall = "HEALTHY" if (db_status.get("connected") and all_artifacts_ok) else "DEGRADED"
    return jsonify({
        "success": True,
        "status": overall,
        "database": db_status,
        "models": model_states,
        "security": {
            "csrf_enabled": bool(getattr(Config, "CSRF_ENABLED", True)),
            "ratelimit_enabled": bool(getattr(Config, "RATELIMIT_ENABLED", True)),
            "session_cookie_httponly": bool(getattr(Config, "SESSION_COOKIE_HTTPONLY", True)),
            "ephemeral_dev_secret_in_use": bool(getattr(Config, "USING_EPHEMERAL_SECRET", False)),
            "app_env": getattr(Config, "APP_ENV", "development"),
        },
        "cache_entries": inference_cache.size(),
        "realtime_transport": "rest_json_polling",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }), (200 if db_status.get("connected") else 503)


@api_bp.route("/chat", methods=["POST"])
def chat():
    """AI Chatbot message handler with input size/type validation."""
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({"success": False, "error": "Expected JSON request body."}), 400
    message = str(data.get("message") or "").strip()[:500]
    if not message:
        return jsonify({"reply": "Please ask me something about the menu, orders, or canteen seats!"})

    user = get_verified_session_user()
    user_id = user["id"] if user else None
    response_data = canteen_bot.process_message(message, user_id=user_id)
    return jsonify(response_data)


@api_bp.route("/cart/prep-time", methods=["POST"])
def get_cart_prep_time():
    """Calculates live AI estimated prep time, uncertainty bounds & queue congestion for items in cart."""
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({"success": False, "error": "Expected JSON payload."}), 400
    item_specs = data.get("items") if data.get("items") is not None else data.get("item_ids", [])
    if not isinstance(item_specs, list) or len(item_specs) > 50:
        return jsonify({"success": False, "error": "items must be a list of at most 50 entries."}), 400
    try:
        prep_info = order_service.calculate_smart_prep_time(item_specs)
    except (TypeError, ValueError) as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    return jsonify({
        "prep_minutes": prep_info["prep_minutes"],
        "eta_low_mins": prep_info.get("eta_low_mins", prep_info["prep_minutes"]),
        "eta_high_mins": prep_info.get("eta_high_mins", prep_info["prep_minutes"]),
        "pickup_time_str": prep_info["pickup_time_str"],
        "pickup_window_str": prep_info.get("pickup_window_str", prep_info["pickup_time_str"]),
        "active_queue": prep_info["active_queue_count"],
        "congestion_level": prep_info.get("congestion_level", "LOW"),
    })


@api_bp.route("/recommendations/interact", methods=["POST"])
def track_recommendation_interaction():
    """Logs student clicks/views/cart adds for continuous recommendation learning."""
    user = get_verified_session_user()
    if not user:
        return jsonify({"success": False, "error": "Authentication required"}), 401
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Expected JSON body"}), 400
    try:
        food_id = int(data.get("food_id"))
        position = max(0, min(100, int(data.get("position", 0) or 0)))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "food_id and position must be integers"}), 400
    if food_id <= 0:
        return jsonify({"success": False, "error": "food_id must be a positive integer"}), 400
    event_type = str(data.get("event_type") or "click").strip().lower()
    if event_type not in ("impression", "click", "cart_add", "order"):
        return jsonify({"success": False, "error": "Unsupported interaction event_type"}), 400
    recommendation_engine.record_interaction(user["id"], food_id, event_type=event_type, position=position)
    return jsonify({"success": True})


@api_bp.route("/recommendations/similar/<int:food_id>")
def get_similar_recommendations(food_id):
    """Returns TF-IDF content-similar dishes and frequently co-ordered combos."""
    similar = recommendation_engine.get_similar_items(food_id, limit=4)
    combos = recommendation_engine.get_frequently_bought_together(food_id, limit=3)
    return jsonify({
        "success": True,
        "food_id": food_id,
        "similar_items": similar,
        "frequently_bought_together": combos,
    })


@api_bp.route("/cart/validate-coupon", methods=["POST"])
def validate_coupon():
    """Validates active non-expired coupon and calculates discount."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"valid": False, "message": "Invalid JSON request body."}), 400
    code = str(data.get("code") or "").strip().upper()[:30]
    try:
        subtotal = float(data.get("subtotal", 0))
    except (TypeError, ValueError):
        return jsonify({"valid": False, "message": "Invalid order subtotal."}), 400
    if not math.isfinite(subtotal) or subtotal < 0 or subtotal > 100000:
        return jsonify({"valid": False, "message": "Invalid order subtotal."}), 400

    coupon = query_db(
        "SELECT * FROM coupons WHERE code = %s AND is_active = 1 AND expiry_date >= CURDATE()",
        (code,),
        one=True,
    )
    if not coupon:
        return jsonify({"valid": False, "message": "Invalid or expired coupon code."})

    min_order = float(coupon["min_order_amount"])
    if subtotal < min_order:
        return jsonify({"valid": False, "message": f"Coupon requires minimum order of ₹{int(min_order)}."})

    if float(coupon["discount_percent"]) > 0:
        discount = (subtotal * float(coupon["discount_percent"])) / 100.0
        discount = min(discount, float(coupon["max_discount"]))
    else:
        discount = min(float(coupon["discount_amount"]), subtotal)

    return jsonify({
        "valid": True,
        "code": code,
        "discount_amount": round(discount, 2),
        "message": f"Coupon applied! You saved ₹{int(discount)}.",
    })


@api_bp.route("/order/status/<int:order_id>")
def get_order_status(order_id):
    """Returns real-time status of an order for live tracking polling (owner or staff/admin)."""
    user = get_verified_session_user()
    if not user:
        return jsonify({"error": "Authentication required"}), 401
    order = query_db(
        "SELECT id, student_id, order_number, order_status, estimated_prep_time, actual_prep_minutes, pickup_time, updated_at FROM orders WHERE id = %s",
        (order_id,),
        one=True,
    )
    if not order:
        return jsonify({"error": "Not found"}), 404
    if int(order["student_id"]) != int(user["id"]) and user.get("role") not in ("staff", "admin"):
        return jsonify({"error": "Unauthorized"}), 403

    return jsonify({
        "order_id": order["id"],
        "order_number": order["order_number"],
        "status": order["order_status"],
        "prep_time": order["estimated_prep_time"],
        "actual_prep_minutes": order.get("actual_prep_minutes"),
        "pickup_time": order["pickup_time"],
    })


@api_bp.route("/order/<int:order_id>/cancel", methods=["POST"])
def cancel_order_api(order_id):
    """Cancels order via API if student owns it or staff/admin authorizes it."""
    user = get_verified_session_user()
    if not user:
        return jsonify({"success": False, "error": "Authentication required"}), 401

    data = request.get_json(silent=True) or {}
    reason = (data.get("reason") if isinstance(data, dict) else None) or request.form.get("reason")
    role = user.get("role", "student")

    try:
        res = order_service.cancel_order(order_id=order_id, user_id=user["id"], role=role, reason=reason)
        if res.get("refund_amount", 0) > 0:
            session["wallet_balance"] = res["new_wallet_balance"]
        return jsonify(res)
    except PermissionError as pe:
        return jsonify({"success": False, "error": str(pe)}), 403
    except ValueError as ve:
        code = 404 if "not found" in str(ve).lower() else 400
        return jsonify({"success": False, "error": str(ve)}), code
    except Exception as exc:
        log_event(logging.ERROR, "api_cancel_order_error", order_id=order_id, error=str(exc))
        return jsonify({"success": False, "error": "Unable to cancel order right now."}), 500


@api_bp.route("/seats/availability")
def check_seat_availability():
    """Returns 2D seat map data for selected date and slot."""
    booking_date = request.args.get("date", datetime.date.today().strftime("%Y-%m-%d"))
    time_slot = request.args.get("slot", "12:00 - 12:30")
    user = get_verified_session_user()
    layout = seat_service.get_table_layout_with_status(
        booking_date,
        time_slot,
        current_user_id=(user["id"] if user else None),
    )
    return jsonify(layout)


@api_bp.route("/notifications/unread-count")
def unread_notifications():
    """Returns unread notification count for active logged-in user."""
    user = get_verified_session_user()
    if not user:
        return jsonify({"count": 0, "notifications": []})

    count = notification_service.get_unread_count(user["id"])
    notifs = notification_service.get_user_notifications(user["id"], limit=5)
    return jsonify({"count": count, "notifications": notifs})


@api_bp.route("/notifications/mark-read", methods=["POST"])
def mark_notifications_read():
    user = get_verified_session_user()
    if not user:
        return jsonify({"success": False, "error": "Authentication required"}), 401
    notification_service.mark_all_read(user["id"])
    return jsonify({"success": True})


@api_bp.route("/kitchen/live-orders")
@api_role_required(["staff", "admin"])
def kitchen_live_orders():
    """Returns live JSON list of active kitchen orders & queue metrics for authorized KDS polling."""
    orders = query_db("""
        SELECT o.id, o.order_number, o.order_status, o.created_at, o.estimated_prep_time,
               o.special_instructions, o.is_rescue_order, o.collection_pin, o.order_priority,
               u.name as student_name,
               GROUP_CONCAT(CONCAT(oi.quantity, 'x ', f.name) SEPARATOR ', ') as items_summary
        FROM orders o
        JOIN users u ON o.student_id = u.id
        JOIN order_items oi ON o.id = oi.order_id
        JOIN food_items f ON oi.food_id = f.id
        WHERE o.order_status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'READY')
        GROUP BY o.id, u.name
        ORDER BY o.created_at ASC
    """) or []
    try:
        queue_status = prep_time_predictor.get_queue_status_and_recommendations()
    except Exception:
        queue_status = {"congestion_level": "NORMAL", "active_orders_count": len(orders)}
    return jsonify({"orders": orders, "queue_status": queue_status})


@api_bp.route("/admin/ai-metrics")
@api_role_required(["admin"])
def admin_ai_metrics():
    """Returns versioned AI model metrics, data quality & drift telemetry for admin monitoring."""
    return jsonify({
        "success": True,
        "models": model_registry.list_all_models(),
        "data_quality": mlops_monitor.get_data_quality_indicators(),
        "drift": mlops_monitor.detect_data_and_prediction_drift(),
    })


@api_bp.route("/admin/retrain-status")
@api_role_required(["admin"])
def admin_retrain_status():
    return jsonify({"success": True, "retrain": mlops_monitor.get_retrain_status()})


@api_bp.route("/admin/dataset-analytics")
@api_role_required(["admin"])
def admin_dataset_analytics_api():
    """Returns real-world dataset collection metrics, status separation & completeness audit."""
    from services.dataset_service import dataset_service
    return jsonify({"success": True, "analytics": dataset_service.get_analytics_summary()})


@api_bp.route("/admin/decision-support")
@api_role_required(["admin", "staff"])
def admin_unified_decision_support():
    """Returns validated unified cross-model decision-support brief across all 4 workflows & 8 AI modules."""
    date_str = (request.args.get("date") or "").strip()
    target_date = None
    if date_str:
        try:
            target_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            return jsonify({"success": False, "error": "Invalid date format; expected YYYY-MM-DD."}), 400

    sync_raw = str(request.args.get("sync", "1")).strip()
    if sync_raw not in ("0", "1"):
        return jsonify({"success": False, "error": "Invalid sync parameter; expected '0' or '1'."}), 400

    brief = decision_support.build_unified_decision_brief(
        target_date=target_date,
        sync_decisions=(sync_raw == "1"),
    )
    return jsonify({"success": True, "brief": brief})


@api_bp.route("/admin/decision-support/review/<int:decision_id>", methods=["POST"])
@api_role_required(["admin", "staff"])
def admin_review_decision_api(decision_id):
    """Human-in-the-loop approval or rejection endpoint with strict input validation."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Expected JSON request body."}), 400
    action = str(data.get("action") or "").strip().lower()
    if action not in ("approve", "reject"):
        return jsonify({"success": False, "error": "Invalid action; must be 'approve' or 'reject'."}), 400
    notes = str(data.get("review_notes") or "").strip()[:500] or None
    outcome = str(data.get("outcome_notes") or "").strip()[:500] or None

    user = get_verified_session_user()
    try:
        res = decision_support.review_decision(
            decision_id=decision_id,
            reviewer_user_id=user["id"],
            action=action,
            review_notes=notes,
            outcome_notes=outcome,
        )
        return jsonify(res)
    except PermissionError as pe:
        return jsonify({"success": False, "error": str(pe)}), 403
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 404


@api_bp.route("/crowd/observe", methods=["POST"])
@api_role_required(["staff", "admin"])
def record_crowd_observation_api():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Expected JSON request body."}), 400
    slot = str(data.get("time_slot") or "12:30 - 01:00").strip()
    if slot not in crowd_predictor.TIME_SLOTS:
        return jsonify({"success": False, "error": "Invalid time_slot provided."}), 400
    try:
        headcount = int(data.get("observed_headcount", 0))
        queue_len = int(data.get("observed_queue_length", 0))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "observed_headcount and observed_queue_length must be integers."}), 400
    if headcount < 0 or headcount > 2000 or queue_len < 0 or queue_len > 1000:
        return jsonify({"success": False, "error": "headcount and queue_length out of valid bounds."}), 400
    notes = str(data.get("notes") or "")[:300]
    counters = 2
    try:
        counters = max(1, min(10, int(data.get("active_counters_open", 2) or 2)))
    except (TypeError, ValueError):
        counters = 2
    user = get_verified_session_user()
    res = crowd_predictor.record_crowd_observation(
        slot,
        headcount,
        queue_len,
        observer_id=user["id"],
        notes=notes,
        active_counters_open=counters,
        observation_source="API",
    )
    return jsonify({"success": True, "observation": res})


@api_bp.route("/rescue/active-offers")
def get_active_rescue_offers():
    """Returns real-time list of active, non-expired Food Rescue deals with internal staff IDs stripped."""
    from services.rescue_service import rescue_service
    offers = rescue_service.get_active_offers()
    public_offers = [{k: o.get(k) for k in PUBLIC_RESCUE_FIELDS if k in o} for o in offers]
    return jsonify({
        "success": True,
        "count": len(public_offers),
        "offers": public_offers,
    })


@api_bp.route("/rescue/buy", methods=["POST"])
def purchase_rescue_offer_api():
    """API endpoint to atomically purchase a Food Rescue meal."""
    from services.rescue_service import rescue_service

    user = get_verified_session_user()
    if not user:
        return jsonify({"success": False, "error": "Please log in to purchase rescue meals."}), 401

    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Invalid payload."}), 400

    raw_offer_id = data.get("offer_id") or request.form.get("offer_id")
    raw_qty = data.get("quantity") if data.get("quantity") is not None else request.form.get("quantity", 1)
    payment_method = str(data.get("payment_method") or request.form.get("payment_method", "wallet")).strip().lower()

    if not raw_offer_id:
        return jsonify({"success": False, "error": "Offer ID is required."}), 400
    try:
        offer_id = int(raw_offer_id)
        quantity = int(raw_qty or 1)
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "offer_id and quantity must be valid integers."}), 400

    try:
        res = rescue_service.purchase_rescue_offer(
            offer_id=offer_id,
            buyer_student_id=user["id"],
            quantity=quantity,
            payment_method=payment_method,
        )
        session["wallet_balance"] = res["new_wallet_balance"]
        return jsonify(res)
    except PermissionError as pe:
        return jsonify({"success": False, "error": str(pe)}), 403
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as exc:
        log_event(logging.ERROR, "api_rescue_buy_error", offer_id=offer_id, error=str(exc))
        return jsonify({"success": False, "error": "Unable to complete Food Rescue purchase."}), 500


@api_bp.route("/rescue/stats")
def get_rescue_stats_api():
    """Returns environmental impact and financial statistics for Food Rescue."""
    from services.rescue_service import rescue_service
    stats = rescue_service.get_rescue_kpis()
    return jsonify({"success": True, "stats": stats})

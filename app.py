import os
import sys

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import datetime
import logging
import secrets
import time
from flask import Flask, render_template, session, redirect, url_for, request, jsonify, abort, g
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from database.db import init_app, query_db
from routes.auth_routes import auth_bp, get_verified_session_user
from routes.student_routes import student_bp
from routes.admin_routes import admin_bp
from routes.staff_routes import staff_bp
from routes.api_routes import api_bp, api_health
from utils.logger import configure_logging, get_logger, log_event
from utils.security import check_sliding_rate_limit


def _get_or_create_csrf_token() -> str:
    tok = session.get("_csrf_token")
    if not tok:
        tok = secrets.token_urlsafe(32)
        session["_csrf_token"] = tok
    return tok


def _wants_json_response() -> bool:
    return (
        request.path.startswith("/api/")
        or request.is_json
        or request.accept_mimetypes.best == "application/json"
    )


def create_app():
    configure_logging(getattr(Config, "LOG_DIR", os.path.join(BASE_DIR, "logs")), getattr(Config, "LOG_LEVEL", "INFO"))
    logger = get_logger("mealpe.app")

    app = Flask(__name__)
    app.config.from_object(Config)

    if getattr(Config, "TRUST_PROXY_COUNT", 0) > 0:
        n_px = int(Config.TRUST_PROXY_COUNT)
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=n_px, x_proto=n_px, x_host=n_px, x_port=n_px)

    if getattr(Config, "USING_EPHEMERAL_SECRET", False):
        logger.warning("ephemeral_secret_key_active", extra={"event": "ephemeral_secret_key_active"})

    init_app(app)

    app.register_blueprint(auth_bp)
    app.register_blueprint(student_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(staff_bp)
    app.register_blueprint(api_bp)

    @app.route("/health")
    @app.route("/healthz")
    def health_check():
        return api_health()

    @app.before_request
    def enforce_security_guards():
        g._req_start = time.perf_counter()
        g.request_id = secrets.token_hex(6)

        if request.path.startswith("/static/") or request.path in ("/health", "/healthz", "/api/health"):
            return None

        enforce_in_tests = bool(app.config.get("ENFORCE_SECURITY_IN_TESTS", False))
        if app.config.get("TESTING") and not enforce_in_tests:
            return None

        # 1. Sliding-window rate limiting on authentication and API gateways
        if getattr(Config, "RATELIMIT_ENABLED", True) and app.config.get("RATELIMIT_ENABLED", True):
            ip = request.remote_addr or "local"
            win = getattr(Config, "RATE_LIMIT_WINDOW_SECONDS", 60)
            if request.path.startswith("/auth/") and request.method == "POST":
                max_hits = int(app.config.get("RATE_LIMIT_AUTH_MAX", getattr(Config, "RATE_LIMIT_AUTH_MAX", 20)))
                allowed, retry_after = check_sliding_rate_limit(f"auth:{ip}", max_hits, win)
                if not allowed:
                    log_event(logging.WARNING, "rate_limit_auth_exceeded", ip=ip, path=request.path, retry_after=retry_after)
                    resp = jsonify({"success": False, "error": "Too many authentication requests. Please retry shortly."})
                    resp.status_code = 429
                    resp.headers["Retry-After"] = str(retry_after)
                    return resp
            elif request.path.startswith("/api/"):
                max_hits = int(app.config.get("RATE_LIMIT_API_MAX", getattr(Config, "RATE_LIMIT_API_MAX", 120)))
                allowed, retry_after = check_sliding_rate_limit(f"api:{ip}", max_hits, win)
                if not allowed:
                    log_event(logging.WARNING, "rate_limit_api_exceeded", ip=ip, path=request.path, retry_after=retry_after)
                    resp = jsonify({"success": False, "error": "API rate limit exceeded. Please slow down."})
                    resp.status_code = 429
                    resp.headers["Retry-After"] = str(retry_after)
                    return resp

        # 2. Session-bound CSRF validation across all state-changing methods
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and app.config.get("CSRF_ENABLED", getattr(Config, "CSRF_ENABLED", True)):
            sess_tok = session.get("_csrf_token")
            is_api_or_json = request.path.startswith("/api/") or request.is_json
            if sess_tok or not is_api_or_json:
                json_body = request.get_json(silent=True) if request.is_json else None
                req_tok = (
                    request.form.get("csrf_token")
                    or request.headers.get("X-CSRFToken")
                    or (json_body.get("csrf_token") if isinstance(json_body, dict) else None)
                )
                if not sess_tok or not req_tok or not secrets.compare_digest(str(sess_tok), str(req_tok)):
                    log_event(logging.WARNING, "csrf_validation_failed", path=request.path, method=request.method, ip=request.remote_addr)
                    if is_api_or_json:
                        return jsonify({"success": False, "error": "Invalid or missing CSRF token"}), 403
                    abort(403)
        elif request.method in ("GET", "HEAD"):
            _get_or_create_csrf_token()
        return None

    @app.after_request
    def apply_security_headers_and_audit(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com data:; "
            "img-src 'self' https: data:; "
            "connect-src 'self' https://cdn.jsdelivr.net; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'self'; form-action 'self';",
        )
        if app.config.get("SESSION_COOKIE_SECURE"):
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")

        if any(request.path.startswith(p) for p in ("/auth/", "/admin/", "/staff/", "/student/checkout", "/student/receipt")):
            response.headers.setdefault("Cache-Control", "no-store, no-cache, must-revalidate, private")
            response.headers.setdefault("Pragma", "no-cache")

        if hasattr(g, "request_id"):
            response.headers["X-Request-ID"] = g.request_id

        if not request.path.startswith("/static/"):
            dur_ms = round((time.perf_counter() - getattr(g, "_req_start", time.perf_counter())) * 1000.0, 2)
            lvl = logging.WARNING if response.status_code >= 400 else logging.INFO
            log_event(
                lvl,
                "http_request",
                request_id=getattr(g, "request_id", None),
                method=request.method,
                path=request.path,
                status=response.status_code,
                duration_ms=dur_ms,
                user_id=session.get("user_id"),
                role=session.get("user_role"),
            )
        return response

    @app.context_processor
    def inject_global_context():
        now = datetime.datetime.now()
        unread_notifs = 0
        verified_user = get_verified_session_user()
        if verified_user:
            try:
                res = query_db(
                    "SELECT COUNT(id) as cnt FROM notifications WHERE user_id = %s AND is_read = 0",
                    (verified_user["id"],),
                    one=True,
                )
                unread_notifs = res["cnt"] if res else 0
            except Exception:
                unread_notifs = 0

        return {
            "now": now,
            "csrf_token": _get_or_create_csrf_token,
            "unread_notifications_count": unread_notifs,
            "current_user": {
                "id": verified_user["id"],
                "name": verified_user["name"],
                "email": verified_user["email"],
                "role": verified_user["role"],
                "student_id": verified_user.get("student_id"),
                "wallet_balance": float(verified_user.get("wallet_balance") or 0.0),
            } if verified_user else None,
        }

    @app.template_filter("currency")
    def currency_filter(val):
        try:
            return f"₹{float(val):.2f}"
        except (ValueError, TypeError):
            return f"₹{val}"

    @app.template_filter("date_format")
    def date_format_filter(val, fmt="%d %b %Y, %I:%M %p"):
        if not val:
            return ""
        if isinstance(val, str):
            try:
                val = datetime.datetime.strptime(val.split(".")[0], "%Y-%m-%d %H:%M:%S")
            except Exception:
                return val
        return val.strftime(fmt)

    @app.route("/")
    def index():
        verified_user = get_verified_session_user()
        if verified_user:
            role = verified_user.get("role", "student")
            if role == "admin":
                return redirect(url_for("admin.dashboard"))
            if role == "staff":
                return redirect(url_for("staff.dashboard"))
            return redirect(url_for("student.dashboard"))

        from ai.recommendation import recommendation_engine
        from ai.crowd_prediction import crowd_predictor

        try:
            popular_dishes = recommendation_engine.get_trending_items(limit=6)
        except Exception:
            popular_dishes = query_db("SELECT * FROM food_items WHERE is_available = 1 AND stock_quantity > 0 ORDER BY total_orders DESC LIMIT 6") or []
        categories = query_db("SELECT * FROM food_categories ORDER BY display_order ASC") or []
        try:
            crowd_now = crowd_predictor.get_current_crowd_status()
        except Exception:
            crowd_now = {"crowd_level": "MEDIUM", "badge_class": "secondary", "occupancy_pct": 0, "estimated_wait": "5 mins"}

        return render_template(
            "index.html",
            popular_dishes=popular_dishes,
            categories=categories,
            crowd_now=crowd_now,
        )

    @app.errorhandler(400)
    def bad_request_error(e):
        if _wants_json_response():
            return jsonify({"success": False, "error": "Bad request."}), 400
        return render_template("404.html"), 400

    @app.errorhandler(403)
    def forbidden_error(e):
        if _wants_json_response():
            return jsonify({"success": False, "error": "Forbidden"}), 403
        return render_template("404.html"), 403

    @app.errorhandler(404)
    def page_not_found(e):
        if _wants_json_response():
            return jsonify({"success": False, "error": "Endpoint or resource not found"}), 404
        return render_template("404.html"), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        if _wants_json_response():
            return jsonify({"success": False, "error": "HTTP method not allowed"}), 405
        return render_template("404.html"), 405

    @app.errorhandler(413)
    def payload_too_large(e):
        if _wants_json_response():
            return jsonify({"success": False, "error": "Request payload exceeds maximum allowed size"}), 413
        return render_template("500.html"), 413

    @app.errorhandler(Exception)
    def unhandled_exception(e):
        if isinstance(e, HTTPException):
            if _wants_json_response():
                return jsonify({"success": False, "error": e.description}), e.code
            return render_template("500.html" if e.code >= 500 else "404.html"), e.code
        logger.exception("unhandled_server_error", extra={"event": "unhandled_server_error", "extra_data": {"path": request.path, "error": str(e)}})
        if _wants_json_response():
            return jsonify({"success": False, "error": "Internal server error"}), 500
        return render_template("500.html"), 500

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=Config.DEBUG)

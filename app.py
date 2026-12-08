import os
import sys

# Ensure current directory is in Python module search path
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import time
import secrets
import threading
import datetime
from collections import deque
from flask import Flask, render_template, session, redirect, url_for, request, jsonify, abort
from config import Config
from database.db import init_app, query_db
from routes.auth_routes import auth_bp
from routes.student_routes import student_bp
from routes.admin_routes import admin_bp
from routes.staff_routes import staff_bp
from routes.api_routes import api_bp
from ai.recommendation import recommendation_engine
from ai.crowd_prediction import crowd_predictor

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS = {}


def _check_rate_limit(bucket_key: str, max_hits: int, window_sec: int) -> bool:
    now = time.monotonic()
    with _RATE_LOCK:
        dq = _RATE_BUCKETS.setdefault(bucket_key, deque())
        while dq and dq[0] < now - window_sec:
            dq.popleft()
        if len(dq) >= max_hits:
            return False
        dq.append(now)
        return True


def _get_or_create_csrf_token() -> str:
    tok = session.get('_csrf_token')
    if not tok:
        tok = secrets.token_urlsafe(24)
        session['_csrf_token'] = tok
    return tok

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # Initialize database hooks
    init_app(app)

    # Register Blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(student_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(staff_bp)
    app.register_blueprint(api_bp)

    # Security Middleware: Sliding-Window Rate Limiting & Session CSRF Guard
    @app.before_request
    def enforce_security_guards():
        if app.config.get('TESTING'):
            return None

        # 1. Rate limiting on auth and API endpoints
        ip = request.remote_addr or 'local'
        win = getattr(Config, 'RATE_LIMIT_WINDOW_SECONDS', 60)
        if request.path.startswith('/auth/'):
            if not _check_rate_limit(f"auth:{ip}", getattr(Config, 'RATE_LIMIT_AUTH_MAX', 20), win):
                return jsonify({"error": "Too many authentication requests. Please retry shortly."}), 429
        elif request.path.startswith('/api/'):
            if not _check_rate_limit(f"api:{ip}", getattr(Config, 'RATE_LIMIT_API_MAX', 120), win):
                return jsonify({"error": "API rate limit exceeded. Please slow down."}), 429

        # 2. CSRF protection on browser POST requests (including pre-session HTML forms)
        if request.method == 'POST' and getattr(Config, 'CSRF_ENABLED', True):
            sess_tok = session.get('_csrf_token')
            is_api_or_json = request.path.startswith('/api/') or request.is_json
            if sess_tok or not is_api_or_json:
                req_tok = (
                    request.form.get('csrf_token')
                    or request.headers.get('X-CSRFToken')
                    or ((request.get_json(silent=True) or {}).get('csrf_token') if request.is_json else None)
                )
                if not sess_tok or not req_tok or not secrets.compare_digest(str(sess_tok), str(req_tok)):
                    if is_api_or_json:
                        return jsonify({"success": False, "error": "Invalid or missing CSRF token"}), 403
                    abort(403)
        elif request.method == 'GET':
            _get_or_create_csrf_token()
        return None

    # Context Processors & Global Filters
    @app.context_processor
    def inject_global_context():
        now = datetime.datetime.now()
        unread_notifs = 0
        if 'user_id' in session:
            try:
                res = query_db("SELECT COUNT(id) as cnt FROM notifications WHERE user_id = %s AND is_read = 0", (session['user_id'],), one=True)
                unread_notifs = res['cnt'] if res else 0
            except Exception:
                unread_notifs = 0

        return {
            'now': now,
            'csrf_token': _get_or_create_csrf_token,
            'unread_notifications_count': unread_notifs,
            'current_user': {
                'id': session.get('user_id'),
                'name': session.get('user_name'),
                'email': session.get('user_email'),
                'role': session.get('user_role'),
                'student_id': session.get('student_id'),
                'wallet_balance': session.get('wallet_balance', 500.0)
            } if 'user_id' in session else None
        }

    # Custom Jinja Filters
    @app.template_filter('currency')
    def currency_filter(val):
        try:
            return f"₹{float(val):.2f}"
        except (ValueError, TypeError):
            return f"₹{val}"

    @app.template_filter('date_format')
    def date_format_filter(val, fmt='%d %b %Y, %I:%M %p'):
        if not val:
            return ''
        if isinstance(val, str):
            try:
                val = datetime.datetime.strptime(val, '%Y-%m-%d %H:%M:%S')
            except Exception:
                return val
        return val.strftime(fmt)

    # Landing Page Route
    @app.route('/')
    def index():
        if 'user_id' in session:
            role = session.get('user_role', 'student')
            if role == 'admin':
                return redirect(url_for('admin.dashboard'))
            elif role == 'staff':
                return redirect(url_for('staff.dashboard'))
            else:
                return redirect(url_for('student.dashboard'))

        # Fetch featured dishes for landing showcase
        popular_dishes = recommendation_engine.get_trending_items(limit=6)
        categories = query_db("SELECT * FROM food_categories ORDER BY display_order ASC") or []
        crowd_now = crowd_predictor.get_current_crowd_status()

        return render_template(
            'index.html',
            popular_dishes=popular_dishes,
            categories=categories,
            crowd_now=crowd_now
        )

    # Error Handlers
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template('404.html'), 404

    @app.errorhandler(500)
    def internal_server_error(e):
        return render_template('500.html'), 500

    return app

app = create_app()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"[*] Starting Smart Canteen AI Platform on port {port}")
    app.run(host='0.0.0.0', port=port)

import functools
import logging
import math
import secrets
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, g, current_app
from database.db import query_db, execute_db
from utils.logger import get_logger, log_event
from utils.security import (
    hash_password,
    verify_password,
    validate_password_strength,
    validate_email,
    is_safe_redirect_url,
    check_auth_lockout,
    record_auth_failure,
    clear_auth_failures,
)

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")
logger = get_logger("mealpe.auth")


def get_verified_session_user():
    """Returns active DB user record matching current session, syncing role & clearing stale sessions."""
    uid = session.get("user_id")
    if not uid:
        return None
    cached = getattr(g, "_verified_user", None)
    if cached is not None and int(cached["id"]) == int(uid):
        return cached
    try:
        user = query_db(
            "SELECT id, name, email, phone, student_id, role, wallet_balance, dietary_pref, avatar_url, created_at FROM users WHERE id = %s",
            (int(uid),),
            one=True,
        )
    except Exception:
        return None
    if not user:
        session.clear()
        return None
    session["user_role"] = user["role"]
    session["wallet_balance"] = float(user.get("wallet_balance") or 0.0)
    g._verified_user = user
    return user


def login_required(view):
    @functools.wraps(view)
    def wrapped_view(**kwargs):
        user = get_verified_session_user()
        if not user:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))
        return view(**kwargs)
    return wrapped_view


def role_required(allowed_roles):
    def decorator(view):
        @functools.wraps(view)
        def wrapped_view(**kwargs):
            user = get_verified_session_user()
            if not user:
                flash("Please log in to continue.", "warning")
                return redirect(url_for("auth.login", next=request.full_path.rstrip("?")))
            user_role = user.get("role", "student")
            if user_role not in allowed_roles:
                log_event(
                    logging.WARNING,
                    "rbac_page_denied",
                    user_id=user["id"],
                    role=user_role,
                    path=request.path,
                    required_roles=list(allowed_roles),
                )
                flash("You are not authorized to access this section.", "danger")
                if user_role == "admin":
                    return redirect(url_for("admin.dashboard"))
                if user_role == "staff":
                    return redirect(url_for("staff.dashboard"))
                return redirect(url_for("student.dashboard"))
            return view(**kwargs)
        return wrapped_view
    return decorator


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if get_verified_session_user():
        return redirect(url_for("student.dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()[:100]
        email = request.form.get("email", "").strip().lower()[:120]
        phone = request.form.get("phone", "").strip()[:20]
        student_id = request.form.get("student_id", "").strip().upper()[:50]
        dietary_pref = request.form.get("dietary_pref", "veg").strip().lower()
        if dietary_pref not in ("veg", "all", "vegan"):
            dietary_pref = "veg"
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("All required fields must be filled.", "danger")
            return render_template("auth/register.html"), 400

        if not validate_email(email):
            flash("Please provide a valid institutional or personal email address.", "danger")
            return render_template("auth/register.html"), 400

        if password != confirm_password:
            flash("Passwords do not match. Please re-enter.", "danger")
            return render_template("auth/register.html"), 400

        pw_err = validate_password_strength(password)
        if pw_err:
            flash(pw_err, "danger")
            return render_template("auth/register.html"), 400

        existing_user = query_db(
            "SELECT id FROM users WHERE email = %s OR (student_id IS NOT NULL AND student_id = %s)",
            (email, student_id or None),
            one=True,
        )
        if existing_user:
            flash("An account with this email or Student ID already exists.", "warning")
            return render_template("auth/register.html"), 409

        pw_hash = hash_password(password)
        pseudo_user_id = f"USR-{secrets.token_hex(8).upper()}"
        execute_db("""
            INSERT INTO users (name, email, phone, student_id, password_hash, role, wallet_balance, dietary_pref, pseudo_user_id, created_at)
            VALUES (%s, %s, %s, %s, %s, 'student', 500.00, %s, %s, NOW())
        """, (name, email, phone, student_id if student_id else None, pw_hash, dietary_pref, pseudo_user_id))

        session["_csrf_token"] = secrets.token_urlsafe(32)
        log_event(logging.INFO, "auth_register_success", email=email, student_id=student_id or None)
        flash("Registration successful! Welcome to Smart Canteen. Please log in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("auth/register.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    existing = get_verified_session_user()
    if existing:
        role = existing.get("role", "student")
        if role == "admin":
            return redirect(url_for("admin.dashboard"))
        if role == "staff":
            return redirect(url_for("staff.dashboard"))
        return redirect(url_for("student.dashboard"))

    if request.method == "POST":
        login_identifier = request.form.get("identifier", "").strip()[:120]
        password = request.form.get("password", "")
        client_ip = request.remote_addr or "local"

        if not login_identifier or not password:
            flash("Please enter both Email/Student ID and Password.", "danger")
            return render_template("auth/login.html"), 400

        enforce_sec = not current_app.config.get("TESTING") or current_app.config.get("ENFORCE_SECURITY_IN_TESTS")
        if enforce_sec:
            locked, retry_secs = check_auth_lockout(login_identifier, client_ip)
            if locked:
                log_event(logging.WARNING, "auth_account_locked", identifier=login_identifier, ip=client_ip, retry_after=retry_secs)
                flash(f"Too many failed login attempts. Please wait {retry_secs} seconds before trying again.", "danger")
                return render_template("auth/login.html"), 429

        user = query_db(
            "SELECT * FROM users WHERE email = %s OR student_id = %s",
            (login_identifier.lower(), login_identifier.upper()),
            one=True,
        )

        is_valid, needs_rehash = verify_password(password, user["password_hash"]) if user else (False, False)

        if not user or not is_valid:
            if enforce_sec:
                now_locked, lock_secs = record_auth_failure(login_identifier, client_ip)
                log_event(logging.WARNING, "auth_login_failed", identifier=login_identifier, ip=client_ip, locked=now_locked)
                if now_locked:
                    flash(f"Too many failed login attempts. Account sign-in temporarily locked for {lock_secs} seconds.", "danger")
                    return render_template("auth/login.html"), 429
            flash("Invalid email/student ID or password.", "danger")
            return render_template("auth/login.html"), 401

        clear_auth_failures(login_identifier, client_ip)

        if needs_rehash:
            try:
                execute_db("UPDATE users SET password_hash = %s WHERE id = %s", (hash_password(password), user["id"]))
            except Exception:
                pass

        # Establish clean hardened session with rotated CSRF token
        session.clear()
        session.permanent = True
        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_email"] = user["email"]
        session["user_role"] = user["role"]
        session["student_id"] = user.get("student_id")
        session["wallet_balance"] = float(user.get("wallet_balance", 500.0))
        session["_csrf_token"] = secrets.token_urlsafe(32)

        log_event(logging.INFO, "auth_login_success", user_id=user["id"], role=user["role"], ip=client_ip)
        flash(f"Welcome back, {user['name']}!", "success")

        next_url = request.args.get("next") or request.form.get("next")
        if is_safe_redirect_url(next_url):
            return redirect(next_url)

        if user["role"] == "admin":
            return redirect(url_for("admin.dashboard"))
        if user["role"] == "staff":
            return redirect(url_for("staff.dashboard"))
        return redirect(url_for("student.dashboard"))

    return render_template("auth/login.html")


@auth_bp.route("/logout", methods=["POST"])
def logout():
    uid = session.get("user_id")
    session.clear()
    session["_csrf_token"] = secrets.token_urlsafe(32)
    if uid:
        log_event(logging.INFO, "auth_logout", user_id=uid)
    flash("You have been logged out successfully.", "info")
    return redirect(url_for("index"))


@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    user = query_db(
        "SELECT id, name, email, phone, student_id, role, wallet_balance, dietary_pref, avatar_url, created_at FROM users WHERE id = %s",
        (session["user_id"],),
        one=True,
    )
    if not user:
        session.clear()
        return redirect(url_for("auth.login"))

    if request.method == "POST":
        action = request.form.get("action", "update_profile")

        if action == "change_password":
            old_password = request.form.get("old_password", "")
            new_password = request.form.get("new_password", "")
            confirm_password = request.form.get("confirm_password", "")

            auth_row = query_db("SELECT password_hash FROM users WHERE id = %s", (session["user_id"],), one=True)
            valid_old, _ = verify_password(old_password, auth_row["password_hash"]) if auth_row else (False, False)
            if not valid_old:
                log_event(logging.WARNING, "auth_password_change_failed", user_id=session["user_id"])
                flash("Current password is incorrect.", "danger")
                return redirect(url_for("auth.profile"))

            pw_err = validate_password_strength(new_password)
            if pw_err:
                flash(pw_err, "warning")
                return redirect(url_for("auth.profile"))

            if new_password != confirm_password:
                flash("New password and confirmation do not match.", "danger")
                return redirect(url_for("auth.profile"))

            new_hash = hash_password(new_password)
            execute_db("UPDATE users SET password_hash = %s WHERE id = %s", (new_hash, session["user_id"]))
            session["_csrf_token"] = secrets.token_urlsafe(32)
            log_event(logging.INFO, "auth_password_changed", user_id=session["user_id"])
            flash("Password changed successfully!", "success")
            return redirect(url_for("auth.profile"))

        name = request.form.get("name", "").strip()[:100] or user["name"]
        phone = request.form.get("phone", "").strip()[:20]
        dietary_pref = request.form.get("dietary_pref", "veg").strip().lower()
        if dietary_pref not in ("veg", "non-veg", "all", "vegan"):
            dietary_pref = user.get("dietary_pref") or "veg"

        raw_topup = request.form.get("topup_amount", 0) or 0
        try:
            topup_amount = float(raw_topup)
        except (TypeError, ValueError):
            flash("Invalid wallet top-up amount.", "danger")
            return redirect(url_for("auth.profile"))

        if not math.isfinite(topup_amount) or topup_amount < 0 or topup_amount > 5000:
            flash("Wallet top-up must be between ₹0 and ₹5,000.", "danger")
            return redirect(url_for("auth.profile"))

        topup_clean = round(topup_amount, 2)
        execute_db("""
            UPDATE users
            SET name = %s, phone = %s, dietary_pref = %s, wallet_balance = wallet_balance + %s
            WHERE id = %s
        """, (name, phone, dietary_pref, topup_clean, session["user_id"]))

        refreshed = query_db("SELECT wallet_balance FROM users WHERE id = %s", (session["user_id"],), one=True)
        session["user_name"] = name
        session["wallet_balance"] = float(refreshed["wallet_balance"]) if refreshed else float(user["wallet_balance"])

        flash("Profile updated successfully!", "success")
        return redirect(url_for("auth.profile"))

    return render_template("student/profile.html", user=user)

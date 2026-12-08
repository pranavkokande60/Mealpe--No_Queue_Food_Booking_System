import concurrent.futures
import io
import os
import pickle
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import bcrypt
from werkzeug.datastructures import FileStorage

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def _setup_isolated_db():
    tmp_dir = tempfile.mkdtemp(prefix="mealpe_sec_test_")
    src_db = os.path.join(ROOT_DIR, "database", "smart_canteen.db")
    dst_db = os.path.join(tmp_dir, "test_canteen.db")
    shutil.copy2(src_db, dst_db)
    os.environ["MEALPE_DB_TYPE"] = "sqlite"
    os.environ["MEALPE_SQLITE_PATH"] = dst_db
    os.environ["MEALPE_BACKUP_DIR"] = os.path.join(tmp_dir, "backups")

    from config import Config
    Config.DB_TYPE = "sqlite"
    Config.SQLITE_PATH = dst_db
    Config.BACKUP_DIR = os.path.join(tmp_dir, "backups")
    return tmp_dir, dst_db


class SecurityAndReliabilityTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir, cls.db_path = _setup_isolated_db()
        from app import create_app

        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.app.config["DB_TYPE"] = "sqlite"
        cls.app.config["SQLITE_PATH"] = cls.db_path

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def setUp(self):
        from utils.security import reset_rate_limits
        reset_rate_limits()
        self.app.config["ENFORCE_SECURITY_IN_TESTS"] = False
        self.app.config["CSRF_ENABLED"] = True
        self.app.config["RATELIMIT_ENABLED"] = True
        self.app.config["RATE_LIMIT_AUTH_MAX"] = 20
        self.app.config["RATE_LIMIT_API_MAX"] = 120
        self.client = self.app.test_client()

    def tearDown(self):
        from utils.security import reset_rate_limits
        reset_rate_limits()
        self.app.config["ENFORCE_SECURITY_IN_TESTS"] = False

    def _get_user(self, role="student"):
        from database.db import query_db
        with self.app.app_context():
            return query_db("SELECT * FROM users WHERE role = %s ORDER BY id ASC LIMIT 1", (role,), one=True)

    def _login_session(self, client, user):
        with client.session_transaction() as sess:
            sess.clear()
            sess["user_id"] = user["id"]
            sess["user_name"] = user["name"]
            sess["user_email"] = user["email"]
            sess["user_role"] = user["role"]
            sess["student_id"] = user.get("student_id")
            sess["wallet_balance"] = float(user.get("wallet_balance", 500.0))
            sess["_csrf_token"] = "test-csrf-token-123"
        return "test-csrf-token-123"

    def test_01_password_hashing_72byte_safety_and_legacy_rehash(self):
        from utils.security import hash_password, validate_password_strength, verify_password

        long_pass = ("LongPassphrase!9_" * 10)[:130]
        hashed = hash_password(long_pass, rounds=4)
        self.assertTrue(hashed.startswith("$mealpe-sha256-bcrypt$"))
        ok, needs_rehash = verify_password(long_pass, hashed)
        self.assertTrue(ok)
        self.assertFalse(needs_rehash)

        ok_wrong, _ = verify_password(long_pass + "x", hashed)
        self.assertFalse(ok_wrong)

        # Legacy $2b$ hash must verify and signal automatic upgrade
        legacy_pw = "LegacyStrong!88"
        legacy_hash = bcrypt.hashpw(legacy_pw.encode("utf-8"), bcrypt.gensalt(rounds=4)).decode("utf-8")
        ok_leg, rehash_leg = verify_password(legacy_pw, legacy_hash)
        self.assertTrue(ok_leg)
        self.assertTrue(rehash_leg)

        # Locked placeholders fail closed
        self.assertEqual(verify_password("anything", "!LOCKED_SET_VIA_MANAGE_CREDENTIALS!"), (False, False))

        # Complexity & leaked-credential blocklist
        self.assertIsNotNone(validate_password_strength("short1"))
        self.assertIsNotNone(validate_password_strength("Admin@123"))
        self.assertIsNotNone(validate_password_strength("NoDigitsOrSymbols"))
        self.assertIsNone(validate_password_strength("CampusMeal!2026X"))

    def test_02_csrf_enforcement_across_mutating_methods_and_open_redirect(self):
        from utils.security import is_safe_redirect_url

        self.assertTrue(is_safe_redirect_url("/student/menu"))
        self.assertTrue(is_safe_redirect_url("/student/dashboard?tab=orders"))
        self.assertFalse(is_safe_redirect_url("//evil.example.com/phish"))
        self.assertFalse(is_safe_redirect_url("https://evil.example.com"))
        self.assertFalse(is_safe_redirect_url("/\\evil.example.com"))
        self.assertFalse(is_safe_redirect_url("javascript:alert(1)"))

        self.app.config["ENFORCE_SECURITY_IN_TESTS"] = True
        student = self._get_user("student")
        csrf_tok = self._login_session(self.client, student)

        # Missing CSRF on POST form must fail 403
        res_post_no_csrf = self.client.post("/auth/profile", data={"action": "topup", "amount": "50"})
        self.assertEqual(res_post_no_csrf.status_code, 403)
        self.assertEqual(self.client.post("/auth/logout").status_code, 403)

        # Missing CSRF on API POST when session exists must fail 403
        res_api_no_csrf = self.client.post("/api/notifications/mark-read", json={})
        self.assertEqual(res_api_no_csrf.status_code, 403)

        # Malformed/wrong CSRF on PATCH & DELETE must fail 403
        for m in ("PUT", "PATCH", "DELETE"):
            res_m = self.client.open("/api/notifications/mark-read", method=m, headers={"X-CSRFToken": "wrong-token"})
            self.assertEqual(res_m.status_code, 403)

        # Valid CSRF header allows POST
        res_ok = self.client.post("/api/notifications/mark-read", headers={"X-CSRFToken": csrf_tok}, json={})
        self.assertEqual(res_ok.status_code, 200)
        self.assertTrue(res_ok.get_json()["success"])

        # Open redirect payload on login screen never redirects offsite
        from utils.security import hash_password
        from database.db import execute_db

        temp_email = "redirect_check@college.edu"
        temp_pw = "SafeLoginTest!99"
        with self.app.app_context():
            execute_db("DELETE FROM users WHERE email = %s", (temp_email,))
            execute_db(
                "INSERT INTO users (name, email, password_hash, role, wallet_balance, dietary_pref) VALUES (%s, %s, %s, 'student', 100, 'veg')",
                ("Redirect Tester", temp_email, hash_password(temp_pw, rounds=4)),
            )

        c2 = self.app.test_client()
        login_page = c2.get("/auth/login?next=//evil.example.com")
        self.assertEqual(login_page.status_code, 200)
        with c2.session_transaction() as s2:
            c2_csrf = s2["_csrf_token"]
        res_redir = c2.post(
            "/auth/login?next=//evil.example.com",
            data={"identifier": temp_email, "password": temp_pw, "csrf_token": c2_csrf},
            follow_redirects=False,
        )
        self.assertEqual(res_redir.status_code, 302)
        self.assertTrue(res_redir.headers["Location"].endswith("/student/dashboard"))

    def test_03_rbac_idor_fail_closed_and_deleted_user_invalidation(self):
        from database.db import execute_db, query_db
        from utils.security import hash_password

        # Unauthenticated protected API -> 401
        self.assertEqual(self.client.get("/api/admin/system-health").status_code, 401)
        self.assertEqual(self.client.post("/api/notifications/mark-read", json={}).status_code, 401)
        self.assertEqual(self.client.get("/api/kitchen/live-orders").status_code, 401)

        student = self._get_user("student")
        self._login_session(self.client, student)

        # Student accessing admin or staff APIs -> 403
        self.assertEqual(self.client.get("/api/admin/system-health").status_code, 403)
        self.assertEqual(self.client.get("/api/kitchen/live-orders").status_code, 403)

        # Student accessing admin web page -> 302 redirect away
        r_adm = self.client.get("/admin/dashboard", follow_redirects=False)
        self.assertEqual(r_adm.status_code, 302)

        # IDOR protection on /api/order/status/<order_id>
        with self.app.app_context():
            other_order = query_db(
                "SELECT id FROM orders WHERE student_id != %s LIMIT 1",
                (student["id"],),
                one=True,
            )
        if other_order:
            r_idor = self.client.get(f"/api/order/status/{other_order['id']}")
            self.assertEqual(r_idor.status_code, 403)

        # Deleting session user fails closed on subsequent requests
        with self.app.app_context():
            execute_db(
                "INSERT INTO users (name, email, password_hash, role, wallet_balance) VALUES (%s, %s, %s, 'student', 100)",
                ("Ephemeral User", "ephemeral@college.edu", hash_password("TempPass!99", rounds=4)),
            )
            eph = query_db("SELECT * FROM users WHERE email = %s", ("ephemeral@college.edu",), one=True)

        c_eph = self.app.test_client()
        self._login_session(c_eph, eph)
        with self.app.app_context():
            execute_db("DELETE FROM users WHERE id = %s", (eph["id"],))
        r_after_del = c_eph.get("/student/dashboard", follow_redirects=False)
        self.assertEqual(r_after_del.status_code, 302)
        self.assertIn("/auth/login", r_after_del.headers["Location"])

    def test_04_auth_lockout_and_sliding_rate_limiting(self):
        self.app.config["ENFORCE_SECURITY_IN_TESTS"] = True
        self.app.config["RATE_LIMIT_AUTH_MAX"] = 25

        self.client.get("/auth/login")
        with self.client.session_transaction() as s:
            tok = s["_csrf_token"]

        max_tries = self.app.config.get("AUTH_LOCKOUT_MAX_ATTEMPTS", 5)
        locked_resp = None
        for _ in range(max_tries):
            locked_resp = self.client.post(
                "/auth/login",
                data={"identifier": "lockout_target@college.edu", "password": "WrongPassword1!", "csrf_token": tok},
            )
        self.assertIsNotNone(locked_resp)
        self.assertEqual(locked_resp.status_code, 429)

        # Sliding rate limit on /api/* returns 429 with Retry-After
        self.app.config["RATE_LIMIT_API_MAX"] = 3
        for _ in range(3):
            ok_r = self.client.get("/api/rescue/active-offers")
            self.assertEqual(ok_r.status_code, 200)
        limited_r = self.client.get("/api/rescue/active-offers")
        self.assertEqual(limited_r.status_code, 429)
        self.assertIn("Retry-After", limited_r.headers)

    def test_05_pdf_xml_safety_csv_formula_neutralization_and_upload_validation(self):
        from services.pdf_service import pdf_service
        from utils.security import sanitize_csv_cell, validate_upload_file

        # CSV formula injection neutralization
        for payload in ("=CMD|' /C calc'!A0", "+1+1", "-2+3", "@SUM(1,1)", "\t=1", "\r+2"):
            sanitized = sanitize_csv_cell(payload)
            self.assertTrue(sanitized.startswith("'"), f"Failed to neutralize {payload!r}")

        # ReportLab XML injection safety in receipt PDF
        student = self._get_user("student")
        with self.app.app_context():
            from database.db import execute_db, query_db
            execute_db(
                "INSERT INTO food_items (name, description, category_id, price, is_veg, is_available, stock_quantity) VALUES (%s, %s, 1, 50, 1, 1, 10)",
                ('Dosa <script>&<font color="red">X', "Desc & <tag>",),
            )
            bad_food = query_db("SELECT id FROM food_items WHERE name LIKE 'Dosa <script>%' ORDER BY id DESC LIMIT 1", one=True)
            execute_db(
                "INSERT INTO orders (student_id, order_number, total_amount, discount_amount, tax_amount, final_amount, payment_method, payment_status, order_status) VALUES (%s, %s, 50, 0, 2.5, 52.5, 'cash_on_pickup', 'PENDING', 'PLACED')",
                (student["id"], "ORD-XML-TEST-1"),
            )
            ord_row = query_db("SELECT id FROM orders WHERE order_number = 'ORD-XML-TEST-1'", one=True)
            execute_db(
                "INSERT INTO order_items (order_id, food_id, quantity, unit_price, subtotal) VALUES (%s, %s, 1, 50, 50)",
                (ord_row["id"], bad_food["id"]),
            )
            pdf_buf = pdf_service.generate_order_receipt_pdf(ord_row["id"])
            self.assertTrue(pdf_buf.getvalue().startswith(b"%PDF-"))

            for rep_type in ("sales", "inventory", "wastage", "demand"):
                rep_buf = pdf_service.generate_admin_report_pdf(rep_type)
                self.assertTrue(rep_buf.getvalue().startswith(b"%PDF-"))

        # Upload magic-byte & path-traversal rejection
        up_dir = os.path.join(self.tmp_dir, "uploads")
        spoofed_png = FileStorage(stream=io.BytesIO(b"<script>alert(1)</script>"), filename="evil.png")
        with self.assertRaises(ValueError):
            validate_upload_file(spoofed_png, up_dir)

        valid_png = FileStorage(stream=io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16), filename="../../nested/avatar.png")
        dest_path = validate_upload_file(valid_png, up_dir)
        self.assertEqual(os.path.dirname(dest_path), os.path.realpath(up_dir))
        self.assertEqual(os.path.basename(dest_path), "nested_avatar.png")
        self.assertEqual(os.path.commonpath([os.path.realpath(up_dir), dest_path]), os.path.realpath(up_dir))

    def test_06_log_redaction_secret_key_fail_fast_and_no_exposed_db_creds(self):
        from utils.logger import redact_dict, redact_sensitive_text

        redacted = redact_dict({
            "user": "student@college.edu",
            "password": "SuperSecretPassword!",
            "csrf_token": "tok12345",
            "collection_pin": "9876",
            "nested": {"secret_key": "abc"},
        })
        self.assertEqual(redacted["password"], "[REDACTED]")
        self.assertEqual(redacted["csrf_token"], "[REDACTED]")
        self.assertEqual(redacted["collection_pin"], "[REDACTED]")
        self.assertEqual(redacted["nested"]["secret_key"], "[REDACTED]")
        self.assertIn("[REDACTED]", redact_sensitive_text("Authorization: Bearer secret_token_xyz"))

        # APP_ENV=production without strong SECRET_KEY must fail fast
        env = os.environ.copy()
        env["APP_ENV"] = "production"
        env["SECRET_KEY"] = "weak-default"
        proc = subprocess.run(
            [sys.executable, "-c", "import config"],
            cwd=ROOT_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("SECRET_KEY", proc.stderr)

        # Live repo sqlite DB must contain zero known leaked demo passwords
        from scripts.manage_credentials import _sqlite_audit_or_rotate
        live_audit = _sqlite_audit_or_rotate(os.path.join(ROOT_DIR, "database", "smart_canteen.db"), rotate=False)
        self.assertTrue(live_audit["available"])
        self.assertEqual(live_audit["exposed_after"], 0)

    def test_07_concurrent_scarce_stock_order_and_idempotency_dedup(self):
        from database.db import execute_db, query_db
        from services.order_service import order_service

        student = self._get_user("student")
        with self.app.app_context():
            execute_db("UPDATE users SET wallet_balance = 1000.0 WHERE id = %s", (student["id"],))
            execute_db("UPDATE food_items SET stock_quantity = 2, is_available = 1 WHERE id = 1")
            food = query_db("SELECT * FROM food_items WHERE id = 1", one=True)

            # Duplicate idempotency_key must create only 1 order & deduct wallet once
            idem_key = "idem-test-unique-001"
            first = order_service.place_order(
                student["id"],
                [{"id": 1, "quantity": 1, "name": food["name"], "price": food["price"]}],
                payment_method="wallet",
                idempotency_key=idem_key,
            )
            second = order_service.place_order(
                student["id"],
                [{"id": 1, "quantity": 1, "name": food["name"], "price": food["price"]}],
                payment_method="wallet",
                idempotency_key=idem_key,
            )
            self.assertEqual(first["order_id"], second["order_id"])
            self.assertEqual(query_db("SELECT stock_quantity FROM food_items WHERE id = 1", one=True)["stock_quantity"], 1)

            # Reset stock to 2 and hammer with 6 concurrent threads
            execute_db("UPDATE food_items SET stock_quantity = 2, is_available = 1 WHERE id = 1")

        def _try_order(i):
            with self.app.app_context():
                try:
                    return order_service.place_order(
                        student["id"],
                        [{"id": 1, "quantity": 1, "name": "Test", "price": float(food["price"])}],
                        payment_method="cash_on_pickup",
                        idempotency_key=f"race-idem-{i}",
                    )
                except Exception as exc:
                    return {"error": str(exc)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_try_order, range(6)))

        successes = [r for r in results if "order_id" in r]
        self.assertEqual(len(successes), 2)
        with self.app.app_context():
            final_stock = query_db("SELECT stock_quantity FROM food_items WHERE id = 1", one=True)["stock_quantity"]
        self.assertEqual(final_stock, 0)

    def test_08_concurrent_seat_double_booking_and_rescue_race(self):
        from database.db import execute_db, query_db
        from services.seat_service import seat_service
        from services.rescue_service import rescue_service
        import datetime

        future_date = (datetime.date.today() + datetime.timedelta(days=3)).strftime("%Y-%m-%d")
        slot = seat_service.AVAILABLE_TIME_SLOTS[0]
        with self.app.app_context():
            students = query_db("SELECT id FROM users WHERE role = 'student' ORDER BY id ASC LIMIT 5")
            tables = query_db("SELECT id FROM seat_tables WHERE is_active = 1 ORDER BY id ASC LIMIT 1", one=True)
            execute_db("DELETE FROM seat_bookings WHERE table_id = %s AND booking_date = %s AND time_slot = %s", (tables["id"], future_date, slot))

        def _try_book(idx):
            sid = students[idx % len(students)]["id"]
            with self.app.app_context():
                try:
                    return seat_service.book_seat(sid, tables["id"], future_date, slot, guests_count=1)
                except Exception as exc:
                    return {"error": str(exc)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            seat_results = list(pool.map(_try_book, range(5)))

        self.assertEqual(sum(1 for r in seat_results if r.get("booking_code")), 1)

        # Concurrent Food Rescue claim on qty=1 verified offer created via staff workflow
        with self.app.app_context():
            staff = query_db("SELECT id FROM users WHERE role = 'staff' ORDER BY id ASC LIMIT 1", one=True)
            food = query_db("SELECT id FROM food_items WHERE is_available = 1 AND stock_quantity >= 2 ORDER BY id ASC LIMIT 1", one=True)
            offer_created = rescue_service.create_proactive_surplus_offer(
                food_id=food["id"],
                staff_user_id=staff["id"],
                quantity=1,
                notes="Concurrency test surplus",
            )
            offer_id = offer_created["offer_id"]

        def _try_rescue(idx):
            sid = students[idx % len(students)]["id"]
            with self.app.app_context():
                try:
                    return rescue_service.purchase_rescue_offer(offer_id, sid, quantity=1, payment_method="cash_on_pickup")
                except Exception as exc:
                    return {"error": str(exc)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            rescue_results = list(pool.map(_try_rescue, range(4)))
        self.assertEqual(sum(1 for r in rescue_results if "order_id" in r), 1)

    def test_09_database_backup_verify_and_restore_cycle(self):
        from database.backup import create_database_backup, restore_sqlite_backup, verify_backup

        bak_dir = os.path.join(self.tmp_dir, "cycle_backups")
        bak_res = create_database_backup(backup_dir=bak_dir, tag="regtest")
        self.assertTrue(bak_res["success"])
        self.assertEqual(bak_res["backend"], "sqlite")

        ver_res = verify_backup(bak_res["backup_path"])
        self.assertTrue(ver_res["valid"])
        self.assertTrue(ver_res["checksum_verified"])

        # Corrupt backup detection
        bad_bak = os.path.join(self.tmp_dir, "corrupt_bak.db")
        shutil.copy2(bak_res["backup_path"], bad_bak)
        shutil.copy2(bak_res["backup_path"] + ".sha256", bad_bak + ".sha256")
        with open(bad_bak, "wb") as f:
            f.write(b"NOT_A_VALID_SQLITE_FILE")
        with self.assertRaises(ValueError):
            verify_backup(bad_bak)

        restored_target = os.path.join(self.tmp_dir, "restored.db")
        res_restore = restore_sqlite_backup(bak_res["backup_path"], destination_db_path=restored_target)
        self.assertTrue(res_restore["restored"])
        conn = sqlite3.connect(restored_target)
        cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        conn.close()
        self.assertGreater(cnt, 0)

    def test_10_health_endpoints_api_errors_and_corrupted_pkl_recovery(self):
        from ai.model_registry import ModelRegistry

        # Healthy /health and /healthz
        for ep in ("/health", "/healthz", "/api/health"):
            r = self.client.get(ep)
            self.assertEqual(r.status_code, 200)
            payload = r.get_json()
            self.assertEqual(payload["status"], "healthy")
            self.assertEqual(payload["db"], "up")

        # Degraded /health returns 503 when DB fails
        with patch("routes.api_routes.check_db_health", return_value={"connected": False, "error": "Simulated outage"}):
            r_down = self.client.get("/health")
            self.assertEqual(r_down.status_code, 503)
            self.assertEqual(r_down.get_json()["status"], "degraded")

        # Admin system health telemetry
        admin = self._get_user("admin")
        self._login_session(self.client, admin)
        r_sys = self.client.get("/api/admin/system-health")
        self.assertEqual(r_sys.status_code, 200)
        self.assertEqual(r_sys.get_json()["realtime_transport"], "rest_json_polling")

        # Malformed API JSON must return JSON 400 (no HTML traceback)
        r_bad = self.client.post("/api/cart/prep-time", data="{bad_json", content_type="application/json")
        self.assertEqual(r_bad.status_code, 400)
        self.assertFalse(r_bad.get_json()["success"])

        # Corrupted active .pkl recovery from immutable archived snapshot
        reg_dir = os.path.join(self.tmp_dir, "reg_recovery")
        reg = ModelRegistry(models_dir=reg_dir)
        model_obj = {"weights": [1, 2, 3], "version": "1.0"}
        reg.register_model(
            model_key="demo_test_model",
            artifact_filename="demo_model.pkl",
            model_obj=model_obj,
            version="1.0",
            algorithm="UnitTestStub",
            hyperparameters={},
            feature_names=["a"],
            dataset_info={"rows": 10},
            metrics={"mae": 0.1},
        )
        self.assertTrue(reg.verify_artifact_integrity("demo_model.pkl"))
        with open(os.path.join(reg_dir, "demo_model.pkl"), "wb") as f:
            f.write(b"CORRUPTED_PICKLE_BYTES")
        self.assertFalse(reg.verify_artifact_integrity("demo_model.pkl"))
        recovered = reg.load_artifact("demo_model.pkl")
        self.assertEqual(recovered, model_obj)
        self.assertTrue(reg.verify_artifact_integrity("demo_model.pkl"))

    def test_11_realtime_polling_concurrency_and_socketio_status(self):
        # Socket.IO endpoint is not bundled in this REST-polling runtime
        r_sio = self.client.get("/socket.io/?EIO=4&transport=polling")
        self.assertEqual(r_sio.status_code, 404)

        staff = self._get_user("staff")
        student = self._get_user("student")

        c_staff = self.app.test_client()
        self._login_session(c_staff, staff)

        c_student = self.app.test_client()
        self._login_session(c_student, student)

        # Public/student polling endpoint never leaks student_id
        r_offers = c_student.get("/api/rescue/active-offers")
        self.assertEqual(r_offers.status_code, 200)
        for off in r_offers.get_json().get("offers", []):
            self.assertNotIn("source_student_id", off)

        def _hit_staff_kds(_i):
            c = self.app.test_client()
            self._login_session(c, staff)
            resp = c.get("/api/kitchen/live-orders")
            return resp.status_code

        def _hit_student_notifs(_i):
            c = self.app.test_client()
            self._login_session(c, student)
            resp = c.get("/api/notifications/unread-count")
            return resp.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            kds_codes = list(pool.map(_hit_staff_kds, range(10)))
            notif_codes = list(pool.map(_hit_student_notifs, range(10)))

        self.assertTrue(all(code == 200 for code in kds_codes))
        self.assertTrue(all(code == 200 for code in notif_codes))


if __name__ == "__main__":
    unittest.main(verbosity=2)

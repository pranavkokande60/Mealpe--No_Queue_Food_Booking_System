import datetime
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def _setup_isolated_db():
    tmp_dir = tempfile.mkdtemp(prefix="mealpe_ds_test_")
    src_db = os.path.join(ROOT_DIR, "database", "smart_canteen.db")
    dst_db = os.path.join(tmp_dir, "test_dataset_canteen.db")
    shutil.copy2(src_db, dst_db)
    os.environ["MEALPE_DB_TYPE"] = "sqlite"
    os.environ["MEALPE_SQLITE_PATH"] = dst_db
    from config import Config
    Config.DB_TYPE = "sqlite"
    Config.SQLITE_PATH = dst_db
    return tmp_dir, dst_db


class DatasetCollectionTestCase(unittest.TestCase):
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
        self.client = self.app.test_client()
        self.ctx = self.app.app_context()
        self.ctx.push()

    def tearDown(self):
        self.ctx.pop()

    def test_01_provenance_backfill_and_synthetic_exclusion(self):
        from database.db import query_db
        from services.dataset_service import dataset_service

        summary = dataset_service.get_analytics_summary()
        self.assertEqual(summary["target"]["genuine_completed_orders"], 0)
        self.assertGreaterEqual(summary["provenance_breakdown"]["SYNTHETIC"], 500)

        null_pseudos = query_db("SELECT COUNT(*) AS cnt FROM users WHERE pseudo_user_id IS NULL", one=True)["cnt"]
        self.assertEqual(null_pseudos, 0)
        null_snaps = query_db("SELECT COUNT(*) AS cnt FROM order_items WHERE food_name_snapshot IS NULL", one=True)["cnt"]
        self.assertEqual(null_snaps, 0)

    def test_02_order_lifecycle_timestamps_failed_and_strict_target_count(self):
        from database.db import query_db
        from services.order_service import order_service
        from services.dataset_service import dataset_service

        # 1. Genuine order progressing through full lifecycle
        placed = order_service.place_order(
            student_id=6,
            cart_items=[{"id": 1, "quantity": 1}],
            payment_method="upi",
            idempotency_key="ds-gen-001",
            is_advance_order=True,
            advance_slot_label="12:30 - 01:00",
        )
        oid = placed["order_id"]
        for st in ("ACCEPTED", "PREPARING", "READY", "COMPLETED"):
            self.assertTrue(order_service.update_order_status(oid, st))

        ord_row = query_db("SELECT * FROM orders WHERE id = %s", (oid,), one=True)
        self.assertIsNotNone(ord_row["order_uuid"])
        self.assertTrue(str(ord_row["pseudo_user_id"]).startswith("USR-"))
        self.assertIsNotNone(ord_row["accepted_at"])
        self.assertIsNotNone(ord_row["preparing_at"])
        self.assertIsNotNone(ord_row["ready_at"])
        self.assertIsNotNone(ord_row["completed_at"])
        self.assertIsNotNone(ord_row["actual_pickup_at"])
        self.assertIsNotNone(ord_row["actual_prep_minutes"])
        self.assertIsNotNone(ord_row["total_wait_minutes"])
        self.assertEqual(ord_row["prep_timing_quality"], "EXACT")
        self.assertEqual(ord_row["dataset_eligible"], 1)

        # 2. Failed attempt must NOT count toward completed target and must NOT reduce stock
        stock_before = query_db("SELECT stock_quantity FROM food_items WHERE id = 2", one=True)["stock_quantity"]
        fail_res = order_service.record_failed_order_attempt(
            student_id=6,
            cart_items=[{"id": 2, "quantity": 1}],
            payment_method="upi",
            failure_reason="UPI bank timeout",
            idempotency_key="ds-fail-001",
        )
        self.assertEqual(fail_res["order_status"], "FAILED")
        stock_after = query_db("SELECT stock_quantity FROM food_items WHERE id = 2", one=True)["stock_quantity"]
        self.assertEqual(stock_before, stock_after)

        # 3. Cancelled/Refunded & DEMO_TEST completed orders must remain excluded from genuine target count
        canc = order_service.place_order(student_id=7, cart_items=[{"id": 1, "quantity": 1}], payment_method="wallet", idempotency_key="ds-canc-001")
        order_service.cancel_order(canc["order_id"], user_id=7, reason="Class rescheduled")

        demo = order_service.place_order(student_id=7, cart_items=[{"id": 1, "quantity": 1}], payment_method="upi", idempotency_key="ds-demo-001", data_origin="DEMO_TEST")
        order_service.update_order_status(demo["order_id"], "COMPLETED")

        summary = dataset_service.get_analytics_summary()
        self.assertEqual(summary["target"]["genuine_completed_orders"], 1)
        self.assertGreaterEqual(summary["status_breakdown"]["failed"], 1)
        self.assertGreaterEqual(summary["status_breakdown"]["refunded"], 1)
        self.assertGreaterEqual(summary["provenance_breakdown"]["DEMO_TEST"], 1)

    def test_03_duplicate_idempotency_and_menu_soft_archive(self):
        from database.db import query_db
        from services.order_service import order_service

        r1 = order_service.place_order(student_id=6, cart_items=[{"id": 3, "quantity": 1}], payment_method="upi", idempotency_key="ds-idem-dup")
        r2 = order_service.place_order(student_id=6, cart_items=[{"id": 3, "quantity": 1}], payment_method="upi", idempotency_key="ds-idem-dup")
        self.assertTrue(r2.get("duplicate_prevented"))
        self.assertEqual(r1["order_id"], r2["order_id"])

        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        self.client.post("/admin/menu", data={"action": "delete_food", "food_id": 3}, follow_redirects=True)
        food3 = query_db("SELECT is_archived, is_available FROM food_items WHERE id = 3", one=True)
        self.assertIsNotNone(food3)
        self.assertEqual(food3["is_archived"], 1)
        self.assertEqual(food3["is_available"], 0)
        hist_cnt = query_db("SELECT COUNT(*) AS cnt FROM order_items WHERE food_id = 3", one=True)["cnt"]
        self.assertGreaterEqual(hist_cnt, 1)

    def test_04_secondary_streams_and_food_rescue_claims_logging(self):
        from database.db import query_db
        from services.seat_service import seat_service
        from services.order_service import order_service
        from services.rescue_service import rescue_service
        from ai.crowd_prediction import crowd_predictor

        # Booking with check-in & completion timestamps
        tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        bk = seat_service.book_seat(student_id=8, table_id=2, booking_date=tomorrow, time_slot="12:30 - 01:00", guests_count=2)
        seat_service.update_booking_status(bk["booking_id"], "CHECKED_IN")
        seat_service.update_booking_status(bk["booking_id"], "COMPLETED")
        bk_row = query_db("SELECT * FROM seat_bookings WHERE id = %s", (bk["booking_id"],), one=True)
        self.assertIsNotNone(bk_row["checked_in_at"])
        self.assertIsNotNone(bk_row["completed_at"])
        self.assertTrue(str(bk_row["pseudo_user_id"]).startswith("USR-"))

        # Crowd observation with counters & pseudo observer
        obs = crowd_predictor.record_crowd_observation("12:30 - 01:00", 35, 7, observer_id=3, notes="Lunch peak test", active_counters_open=3)
        obs_row = query_db("SELECT * FROM crowd_observations WHERE id = %s", (obs["id"],), one=True)
        self.assertEqual(obs_row["active_counters_open"], 3)
        self.assertTrue(str(obs_row["observer_pseudo_id"]).startswith("USR-"))

        # Feedback with PII-redacted export & low-signal detection
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        self.client.post("/student/feedback", data={
            "food_id": "1",
            "rating": "5",
            "comment": "Crisp dosa! Contact me at student@smartcanteen.com or 9876500001",
        }, follow_redirects=True)
        fb = query_db("SELECT * FROM feedback WHERE student_id = 6 ORDER BY id DESC LIMIT 1", one=True)
        self.assertEqual(fb["food_id"], 1)
        self.assertTrue(str(fb["pseudo_user_id"]).startswith("USR-"))

        # Food rescue claim audit table & inventory ledger snapshots
        prep_ord = order_service.place_order(student_id=7, cart_items=[{"id": 4, "quantity": 1}], payment_method="wallet", idempotency_key="ds-res-src")
        order_service.update_order_status(prep_ord["order_id"], "PREPARING")
        inv_tx = query_db("SELECT * FROM inventory_transactions WHERE order_id = %s", (prep_ord["order_id"],), one=True)
        self.assertIsNotNone(inv_tx)
        self.assertIsNotNone(inv_tx["stock_before"])
        self.assertIsNotNone(inv_tx["stock_after"])

        canc_res = order_service.cancel_order(prep_ord["order_id"], user_id=7, reason="Need to leave", require_rescue_safety=True)
        oid_offer = canc_res["rescue_offers"][0]["offer_id"]
        rescue_service.verify_offer_safety(oid_offer, staff_user_id=3, is_safe=True)
        claim = rescue_service.purchase_rescue_offer(oid_offer, buyer_student_id=8, quantity=1, payment_method="wallet", idempotency_key="ds-res-claim")
        order_service.update_order_status(claim["order_id"], "COMPLETED")
        frc = query_db("SELECT * FROM food_rescue_claims WHERE claim_order_id = %s", (claim["order_id"],), one=True)
        self.assertIsNotNone(frc)
        self.assertEqual(frc["claim_status"], "PICKED_UP")
        self.assertIsNotNone(frc["picked_up_at"])
        self.assertGreater(float(frc["measured_waste_avoided_kg"]), 0.0)

    def test_05_admin_analytics_page_and_pii_free_research_export(self):
        # Student denied admin dataset endpoints
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        res_denied = self.client.get("/api/admin/dataset-analytics")
        self.assertEqual(res_denied.status_code, 403)

        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        page = self.client.get("/admin/dataset-analytics")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Real-World Order Dataset Analytics", page.data)

        api_res = self.client.get("/api/admin/dataset-analytics")
        self.assertEqual(api_res.status_code, 200)
        payload = json.loads(api_res.data)
        self.assertTrue(payload["success"])
        self.assertEqual(payload["analytics"]["target"]["target_completed_orders"], 1000)

        zip_resp = self.client.get("/admin/dataset-export?format=zip&include_legacy=0")
        self.assertEqual(zip_resp.status_code, 200)
        self.assertEqual(zip_resp.mimetype, "application/zip")
        zf = zipfile.ZipFile(io.BytesIO(zip_resp.data))
        names = set(zf.namelist())
        self.assertIn("actual_fulfilled_sales.csv", names)
        self.assertIn("customer_demand_orders.csv", names)
        self.assertIn("kitchen_preparation.csv", names)
        self.assertIn("crowd_observations.csv", names)
        self.assertIn("food_rescue.csv", names)
        self.assertIn("customer_feedback.csv", names)
        self.assertIn("README_DATASET_MANIFEST.json", names)
        self.assertIn("DATA_DICTIONARY.md", names)

        fb_csv = zf.read("customer_feedback.csv").decode("utf-8")
        self.assertNotIn("student@smartcanteen.com", fb_csv)
        self.assertNotIn("9876500001", fb_csv)
        self.assertIn("[REDACTED_EMAIL]", fb_csv)
        self.assertIn("[REDACTED_PHONE]", fb_csv)


if __name__ == "__main__":
    unittest.main()

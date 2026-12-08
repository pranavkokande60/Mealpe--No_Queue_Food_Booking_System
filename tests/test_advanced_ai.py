import os
import sys
import json
import shutil
import tempfile
import datetime
import unittest

BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Isolate tests completely from live PostgreSQL / production SQLite DB
_TMP_DIR = tempfile.mkdtemp(prefix="mealpe_test_")
_TMP_DB = os.path.join(_TMP_DIR, "test_smart_canteen.db")
_SRC_DB = os.path.join(BASE_DIR, "database", "smart_canteen.db")
shutil.copy2(_SRC_DB, _TMP_DB)

os.environ["MEALPE_DB_TYPE"] = "sqlite"
os.environ["MEALPE_SQLITE_PATH"] = _TMP_DB

from app import create_app
from database.db import query_db, execute_db
from ai.demand_prediction import demand_predictor
from ai.crowd_prediction import crowd_predictor
from ai.recommendation import recommendation_engine
from ai.feedback_analysis import feedback_analyzer
from ai.prep_time_prediction import prep_time_predictor
from ai.rescue_optimizer import rescue_optimizer
from ai.waste_prediction import waste_predictor
from ai.model_registry import model_registry
from services.order_service import order_service
from services.rescue_service import rescue_service
from services.inventory_service import inventory_service


class AdvancedSmartCanteenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.app.config["DB_TYPE"] = "sqlite"
        cls.app.config["SQLITE_PATH"] = _TMP_DB
        with cls.app.app_context():
            demand_predictor.train_model()
            crowd_predictor.train_model()
            feedback_analyzer.train_and_evaluate()
            prep_time_predictor.train_model()

    @classmethod
    def tearDownClass(cls):
        try:
            shutil.rmtree(_TMP_DIR, ignore_errors=True)
        except Exception:
            pass

    def setUp(self):
        self.client = self.app.test_client()
        self.ctx = self.app.app_context()
        self.ctx.push()

    def tearDown(self):
        self.ctx.pop()

    def test_01_demand_forecasting_and_prep_plan(self):
        tomorrow = datetime.date.today() + datetime.timedelta(days=1)
        preds = demand_predictor.predict_daily_demand(tomorrow)
        self.assertGreater(len(preds), 10)
        first = preds[0]
        for key in ["predicted_demand", "pred_low", "pred_high", "confidence", "recommended_prep_qty", "shap_factors", "explanation"]:
            self.assertIn(key, first)
        self.assertLessEqual(first["pred_low"], first["predicted_demand"])
        self.assertGreaterEqual(first["pred_high"], first["predicted_demand"])

        plan = demand_predictor.generate_kitchen_prep_plan(tomorrow)
        self.assertIn("total_predicted_portions", plan)
        avp = demand_predictor.get_actual_vs_predicted_history(days=5)
        self.assertGreater(len(avp), 0)

        meta = model_registry.get_model_metadata("demand_forecasting")
        self.assertIsNotNone(meta)
        self.assertIn("rmse", meta["metrics"])
        self.assertIn("mape", meta["metrics"])

    def test_02_crowd_probabilities_and_surge_detection(self):
        slots = crowd_predictor.predict_hourly_crowd(datetime.date.today())
        self.assertEqual(len(slots), len(crowd_predictor.TIME_SLOTS))
        for s in slots:
            probs = s["class_probabilities"]
            self.assertAlmostEqual(sum(probs.values()), 1.0, delta=0.02)
            self.assertIn("operational_action", s)
            self.assertIn("is_surge", s)
        warnings = crowd_predictor.get_peak_warnings(datetime.date.today())
        self.assertIn("peak_slots", warnings)
        meta = model_registry.get_model_metadata("crowd_prediction")
        self.assertIn("confusion_matrix", meta["metrics"])

    def test_03_hybrid_recommendations_similarity_cold_start_and_eval(self):
        # Personalized student with history
        recs = recommendation_engine.get_recommendations_for_user(user_id=6, limit=5, max_budget=100.0)
        self.assertGreater(len(recs), 0)
        for r in recs:
            self.assertLessEqual(float(r["price"]), 100.0)
            self.assertIn("score_breakdown", r)
            self.assertFalse(r["score_breakdown"]["cold_start"])

        # Similar items via TF-IDF + cosine
        sim = recommendation_engine.get_similar_items(food_id=1, limit=3)
        self.assertEqual(len(sim), 3)
        self.assertGreater(sim[0]["similarity_score"], 0.0)

        # Co-occurrence combos
        combos = recommendation_engine.get_frequently_bought_together(food_id=1, limit=3)
        self.assertIsInstance(combos, list)

        # Cold-start new student (unused ID)
        cold_recs = recommendation_engine.get_recommendations_for_user(user_id=999999, limit=4)
        self.assertEqual(len(cold_recs), 4)
        self.assertTrue(cold_recs[0]["score_breakdown"]["cold_start"])

        # Offline ranking metrics
        ev = recommendation_engine.evaluate_offline(k=5)
        self.assertEqual(ev["status"], "evaluated")
        self.assertIn("ndcg_at_5", ev["improved"])

    def test_04_aspect_sentiment_negation_typos_and_analytics(self):
        # Negation reversal
        res_neg = feedback_analyzer.analyze_detailed("Samosa was not crispy and tasted terrible", rating=2)
        self.assertEqual(res_neg["sentiment"], "NEGATIVE")

        res_no_delay = feedback_analyzer.analyze_detailed("No delay at all pickup was quick and smooth", rating=5)
        self.assertEqual(res_no_delay["sentiment"], "POSITIVE")
        self.assertIn("Waiting Time", res_no_delay["aspects_detected"])

        # Misspelling tolerance
        res_typo = feedback_analyzer.analyze_detailed("Waitng time was slow and dishes taste delishus", rating=3)
        self.assertTrue(any(a in res_typo["aspects_detected"] for a in ["Waiting Time", "Taste"]))

        # Live analytics without hardcoded lists
        analytics = feedback_analyzer.get_feedback_analytics()
        self.assertIn("admin_recommendations", analytics)
        self.assertIn("declining_dishes", analytics)
        meta = model_registry.get_model_metadata("sentiment_analysis")
        self.assertGreaterEqual(meta["metrics"]["f1_score"], meta["baseline_metrics"]["sentiment_f1"])

    def test_05_rescue_safety_gate_duplicate_prevention_and_optimizer(self):
        # Ensure students have funds
        execute_db("UPDATE users SET wallet_balance = 500.00 WHERE id IN (6, 7, 8)")

        order_res = order_service.place_order(
            student_id=6,
            cart_items=[{"id": 1, "quantity": 1}],
            payment_method="wallet",
        )
        oid = order_res["order_id"]
        order_service.update_order_status(oid, "PREPARING")

        cancel_res = order_service.cancel_order(oid, user_id=6, role="student", reason="Lab started early")
        self.assertEqual(cancel_res["rescue_offers_created"], 1)
        offer_id = cancel_res["rescue_offers"][0]["offer_id"]

        # Unverified purchase must fail
        with self.assertRaises(ValueError):
            rescue_service.purchase_rescue_offer(offer_id, buyer_student_id=7)

        # Student cannot verify safety (RBAC)
        with self.assertRaises(PermissionError):
            rescue_service.verify_offer_safety(offer_id, staff_user_id=6, is_safe=True)

        # Staff confirms safety -> becomes AVAILABLE
        ver = rescue_service.verify_offer_safety(offer_id, staff_user_id=3, is_safe=True, notes="Sealed & hot")
        self.assertTrue(ver["safety_verified"])

        # Original cancelling student cannot buy own rescue meal
        with self.assertRaises(ValueError):
            rescue_service.purchase_rescue_offer(offer_id, buyer_student_id=6)

        # Peer student purchases successfully
        buy = rescue_service.purchase_rescue_offer(offer_id, buyer_student_id=7, quantity=1, payment_method="wallet")
        self.assertTrue(buy["success"])

        # Duplicate purchase by same student blocked
        with self.assertRaises(ValueError):
            rescue_service.purchase_rescue_offer(offer_id, buyer_student_id=7)

        timing = rescue_optimizer.evaluate_rescue_offer_timing(food_id=1)
        self.assertIn("predicted_claim_prob", timing)
        self.assertGreaterEqual(timing["recommended_window_minutes"], 20)

    def test_06_inventory_bom_and_prep_time_learning(self):
        inv_before = inventory_service.get_all_inventory_with_ai_insights()
        self.assertIn("forecast_daily_usage", inv_before["items"][0])
        self.assertIn("recommended_reorder_qty", inv_before["items"][0])

        # Place order triggers BOM raw material usage transaction + actual prep tracking
        o_res = order_service.place_order(student_id=6, cart_items=[{"id": 1, "quantity": 2}], payment_method="upi")
        oid = o_res["order_id"]
        usage_tx = query_db("SELECT * FROM inventory_transactions WHERE transaction_type = 'USAGE' ORDER BY id DESC LIMIT 1", one=True)
        self.assertIsNotNone(usage_tx)

        order_service.update_order_status(oid, "PREPARING")
        order_service.update_order_status(oid, "READY")
        updated = query_db("SELECT ready_at, actual_prep_minutes FROM orders WHERE id = %s", (oid,), one=True)
        self.assertIsNotNone(updated["ready_at"])
        self.assertIsNotNone(updated["actual_prep_minutes"])

        q_status = prep_time_predictor.get_queue_status_and_recommendations()
        self.assertIn("congestion_level", q_status)

        waste = waste_predictor.analyze_waste_risks()
        self.assertIn("rescue_conversion_pct", waste)

    def test_07_api_rbac_and_atomic_transaction_rollback(self):
        # 1. Unauthenticated access to staff kitchen endpoint rejected
        res_anon = self.client.get("/api/kitchen/live-orders")
        self.assertEqual(res_anon.status_code, 401)

        # 2. Student cannot access staff kitchen endpoint or admin AI metrics
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"

        self.assertEqual(self.client.get("/api/kitchen/live-orders").status_code, 403)
        self.assertEqual(self.client.get("/api/admin/ai-metrics").status_code, 403)
        self.assertEqual(self.client.get("/api/recommendations/similar/1").status_code, 200)

        # 3. Staff can access kitchen live orders
        with self.client.session_transaction() as sess:
            sess["user_id"] = 3
            sess["user_role"] = "staff"
        res_staff = self.client.get("/api/kitchen/live-orders")
        self.assertEqual(res_staff.status_code, 200)
        self.assertIn("queue_status", json.loads(res_staff.data))

        # 4. Atomic rollback on insufficient stock mid-cart leaves wallet untouched
        execute_db("UPDATE users SET wallet_balance = 500.00 WHERE id = 6")
        execute_db("UPDATE food_items SET stock_quantity = 0 WHERE id = 2")
        with self.assertRaises(ValueError):
            order_service.place_order(
                student_id=6,
                cart_items=[{"id": 1, "quantity": 1}, {"id": 2, "quantity": 5}],
                payment_method="wallet",
            )
        user_after = query_db("SELECT wallet_balance FROM users WHERE id = 6", one=True)
        self.assertAlmostEqual(float(user_after["wallet_balance"]), 500.00, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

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
_TMP_DIR = tempfile.mkdtemp(prefix="mealpe2_test_")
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
from ai.mlops_monitor import mlops_monitor, inference_cache
from ai.decision_support import decision_support
from services.order_service import order_service
from services.rescue_service import rescue_service
from services.inventory_service import inventory_service


class MealPe2AdvancedTests(unittest.TestCase):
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

    def test_01_demand_walk_forward_quantiles_and_slots(self):
        tomorrow = datetime.date.today() + datetime.timedelta(days=1)
        preds = demand_predictor.predict_daily_demand(tomorrow)
        self.assertGreater(len(preds), 10)
        first = preds[0]
        for key in [
            "predicted_demand", "pred_low", "pred_high", "confidence",
            "recommended_prep_qty", "shap_factors", "slot_breakdown", "is_unusual_demand"
        ]:
            self.assertIn(key, first)
        self.assertLessEqual(first["pred_low"], first["predicted_demand"])
        self.assertGreaterEqual(first["pred_high"], first["predicted_demand"])

        meta = model_registry.get_model_metadata("demand_forecasting")
        self.assertIn("Walk-Forward", meta["metrics"].get("validation_protocol", ""))
        self.assertNotIn("available_stock", meta["feature_names"])

    def test_02_crowd_calibration_brier_and_independent_observations(self):
        obs = crowd_predictor.record_crowd_observation("12:30 - 01:00", observed_headcount=45, observed_queue_length=10, observer_id=3, notes="Lunch audit")
        self.assertIn(obs["observed_level"], crowd_predictor.CLASSES)
        recent_obs = crowd_predictor.get_recent_crowd_observations(limit=5)
        self.assertGreater(len(recent_obs), 0)

        slots = crowd_predictor.predict_hourly_crowd(datetime.date.today())
        self.assertEqual(len(slots), len(crowd_predictor.TIME_SLOTS))
        for s in slots:
            self.assertAlmostEqual(sum(s["class_probabilities"].values()), 1.0, delta=0.02)

        meta = model_registry.get_model_metadata("crowd_prediction")
        self.assertIn("brier_score", meta["metrics"])

    def test_03_recsys_interactions_diversity_and_coverage(self):
        recommendation_engine.record_interaction(student_id=6, food_id=14, event_type="click", position=1)
        recommendation_engine.record_interaction(student_id=6, food_id=14, event_type="cart_add", position=1)

        recs = recommendation_engine.get_recommendations_for_user(user_id=6, limit=6, apply_diversity=True)
        self.assertEqual(len(recs), 6)
        cats = {int(r["category_id"]) for r in recs}
        self.assertGreaterEqual(len(cats), 2)

        ev = recommendation_engine.evaluate_offline(k=5)
        self.assertEqual(ev["status"], "evaluated")
        self.assertIn("coverage_at_5", ev["improved"])
        self.assertIn("diversity_at_5", ev["improved"])

    def test_04_absa_contrast_sarcasm_and_error_analysis(self):
        # Sarcasm test
        res_sarc = feedback_analyzer.analyze_detailed("Oh great, waited 25 mins only to get ice cold samosa", rating=2)
        self.assertEqual(res_sarc["sentiment"], "NEGATIVE")

        # Contrast clause test
        res_mix = feedback_analyzer.analyze_detailed("Masala dosa taste was super delicious though waiting queue took some time", rating=4)
        self.assertIn("Taste", res_mix["aspect_sentiments"])
        self.assertIn("Waiting Time", res_mix["aspect_sentiments"])

        meta = model_registry.get_model_metadata("sentiment_analysis")
        self.assertIn("aspect_per_class", meta["metrics"])
        self.assertIn("error_analysis", meta["extra"])

    def test_05_rescue_experiments_safety_and_inventory_safety_stock(self):
        inv = inventory_service.get_all_inventory_with_ai_insights()
        self.assertIn("safety_stock", inv["items"][0])

        timing = rescue_optimizer.evaluate_rescue_offer_timing(food_id=1)
        self.assertIn("strategy_variant", timing)
        self.assertIn(timing["strategy_variant"], rescue_optimizer.STRATEGY_VARIANTS)

        exps = rescue_optimizer.get_strategy_experiment_results()
        self.assertIsInstance(exps, list)

    def test_06_prep_uncertainty_delay_alerts_mlops_rollback_and_decision_support(self):
        # 1. Prep time uncertainty & early delay alerts
        prep = order_service.calculate_smart_prep_time([{"id": 1, "quantity": 2}])
        self.assertLessEqual(prep["eta_low_mins"], prep["prep_minutes"])
        self.assertGreaterEqual(prep["eta_high_mins"], prep["prep_minutes"])
        self.assertIn("pickup_window_str", prep)

        q_status = prep_time_predictor.get_queue_status_and_recommendations()
        self.assertIn("at_risk_orders", q_status)

        # 2. Decision Support generation & human-in-the-loop approval
        decs = decision_support.generate_and_sync_recommendations()
        self.assertGreater(len(decs), 0)
        first_dec = decs[0]

        with self.assertRaises(PermissionError):
            decision_support.review_decision(first_dec["id"], reviewer_user_id=6, action="approve")

        rev = decision_support.review_decision(first_dec["id"], reviewer_user_id=1, action="approve", review_notes="Confirmed with head chef")
        self.assertEqual(rev["status"], "APPROVED")

        # 3. MLOps Model Rollback & Drift Detection & Data Quality
        # Train demand twice so >=2 snapshots exist for rollback test
        demand_predictor.train_model()
        hist = model_registry.get_model_history("demand_forecasting")
        self.assertGreaterEqual(len(hist), 2)
        rb = model_registry.rollback_model("demand_forecasting")
        self.assertIn("rolled_back_at", rb)

        dq = mlops_monitor.get_data_quality_indicators()
        self.assertIn("completeness_score_pct", dq)
        drift = mlops_monitor.detect_data_and_prediction_drift()
        self.assertIn("overall_status", drift)

    def test_07_security_csrf_guard_and_rbac_apis(self):
        # 1. Unauthenticated /api/admin/retrain-status denied
        self.assertEqual(self.client.get("/api/admin/retrain-status").status_code, 401)

        # 2. Authenticated browser POST with TESTING=False without CSRF token blocked (403)
        self.app.config["TESTING"] = False
        try:
            with self.client.session_transaction() as sess:
                sess["user_id"] = 1
                sess["user_role"] = "admin"
                sess["_csrf_token"] = "valid-secret-token"

            bad_res = self.client.post("/admin/crowd-observation", data={"observed_headcount": 10})
            self.assertEqual(bad_res.status_code, 403)

            good_res = self.client.post(
                "/admin/crowd-observation",
                data={"csrf_token": "valid-secret-token", "time_slot": "01:00 - 01:30", "observed_headcount": 30, "observed_queue_length": 6},
            )
            self.assertEqual(good_res.status_code, 302)
        finally:
            self.app.config["TESTING"] = True


if __name__ == "__main__":
    unittest.main(verbosity=2)

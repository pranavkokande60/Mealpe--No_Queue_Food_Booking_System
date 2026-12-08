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
            "recommended_prep_qty", "shap_factors", "slot_breakdown", "is_unusual_demand", "demand_tier",
        ]:
            self.assertIn(key, first)
        self.assertLessEqual(first["pred_low"], first["predicted_demand"])
        self.assertGreaterEqual(first["pred_high"], first["predicted_demand"])
        self.assertIn(first["demand_tier"], ["HIGH", "MEDIUM", "LOW"])

        plan = demand_predictor.generate_kitchen_prep_plan(tomorrow)
        self.assertIn("high_demand_dishes", plan)
        self.assertIn("low_demand_dishes", plan)

        meta = model_registry.get_model_metadata("demand_forecasting")
        self.assertIn("Walk-Forward", meta["metrics"].get("validation_protocol", ""))
        self.assertIn("wape", meta["metrics"])
        self.assertIn("wape", meta["baseline_metrics"])
        self.assertNotIn("available_stock", meta["feature_names"])

        dq = meta["dataset_info"].get("data_quality", {})
        for k in ["has_sufficient_real_history", "missing_value_rows_dropped", "duplicate_order_lines_merged", "invalid_or_future_timestamps_dropped"]:
            self.assertIn(k, dq)
        self.assertGreater(len(meta["extra"].get("per_item_evaluation", [])), 5)
        self.assertGreater(len(meta["extra"].get("feature_evaluation", [])), 1)
        self.assertEqual(meta["dataset_info"].get("bootstrap_rows_in_eval", 0), 0)

        avp = demand_predictor.get_actual_vs_predicted_history(days=7)
        if avp:
            self.assertIn("forecast_error", avp[0])
            self.assertIn("abs_error", avp[0])

        # Verify Admin Dashboard & AI Control Center render new demand model comparison & prep UI cleanly
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        dash_res = self.client.get("/admin/dashboard")
        self.assertEqual(dash_res.status_code, 200)
        self.assertIn(b"Model Comparison", dash_res.data)
        self.assertIn(b"Actual vs. Predicted Demand", dash_res.data)

        ai_res = self.client.get("/admin/ai-control-center")
        self.assertEqual(ai_res.status_code, 200)
        self.assertIn(b"Per-Food-Item Backtest Error", ai_res.data)

    def test_02_crowd_calibration_brier_and_independent_observations(self):
        obs = crowd_predictor.record_crowd_observation("12:30 - 01:00", observed_headcount=45, observed_queue_length=10, observer_id=3, notes="Lunch audit")
        self.assertIn(obs["observed_level"], crowd_predictor.CLASSES)
        recent_obs = crowd_predictor.get_recent_crowd_observations(limit=5)
        self.assertGreater(len(recent_obs), 0)

        slots = crowd_predictor.predict_hourly_crowd(datetime.date.today())
        self.assertEqual(len(slots), len(crowd_predictor.TIME_SLOTS))
        for s in slots:
            self.assertAlmostEqual(sum(s["class_probabilities"].values()), 1.0, delta=0.02)
            self.assertIn("expected_wait_mins", s)
            self.assertIn("is_overloaded", s)

        stf = crowd_predictor.get_staffing_recommendations(datetime.date.today())
        self.assertTrue(stf["advisory_only"])
        self.assertIsInstance(stf["recommendations"], list)

        meta = model_registry.get_model_metadata("crowd_prediction")
        self.assertIn("brier_score", meta["metrics"])
        self.assertIn("macro_f1", meta["metrics"])
        self.assertIn("label_audit", meta["dataset_info"])
        self.assertIn("advance_forecast_metrics", meta["extra"])

        with self.client.session_transaction() as sess:
            sess["user_id"] = 3
            sess["user_role"] = "staff"
        kds_res = self.client.get("/staff/dashboard")
        self.assertEqual(kds_res.status_code, 200)
        self.assertIn(b"Advisory Kitchen & Staffing Guidance", kds_res.data)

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

        # Idiom, negation, and typo resilience tests
        res_idiom = feedback_analyzer.analyze_detailed("Chef accommodated my less spicy request without any issue", rating=5)
        self.assertEqual(res_idiom["sentiment"], "POSITIVE")

        res_wait = feedback_analyzer.analyze_detailed("Did not have to wait at all pickup pin worked instantly", rating=5)
        self.assertEqual(res_wait["sentiment"], "POSITIVE")

        res_clean = feedback_analyzer.analyze_detailed("Clealiness around trash bins was poor and smelled bad", rating=2)
        self.assertEqual(res_clean["primary_aspect"], "Cleanliness")
        self.assertEqual(res_clean["sentiment"], "NEGATIVE")

        # Multi-aspect feedback persistence and aggregation
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        fb_res = self.client.post("/student/feedback", data={
            "rating": 4,
            "comment": "Delicious masala dosa taste though waiting time was a bit slow",
        })
        self.assertEqual(fb_res.status_code, 302)
        analytics = feedback_analyzer.get_feedback_analytics()
        aspects_seen = {row["aspect"] for row in analytics["aspect_breakdown"]}
        self.assertIn("Taste", aspects_seen)
        self.assertIn("Waiting Time", aspects_seen)

        meta = model_registry.get_model_metadata("sentiment_analysis")
        self.assertIn("aspect_per_class", meta["metrics"])
        self.assertIn("error_analysis", meta["extra"])

    def test_05_rescue_experiments_safety_and_inventory_safety_stock(self):
        inv = inventory_service.get_all_inventory_with_ai_insights()
        self.assertIn("safety_stock", inv["items"][0])

        # Verify 100% BOM coverage across all food_items and diversified supplier_lead_days
        unmapped = query_db("SELECT id FROM food_items WHERE id NOT IN (SELECT DISTINCT food_id FROM food_ingredient_map)") or []
        self.assertEqual(len(unmapped), 0)
        leads = {int(it.get("supplier_lead_days") or 2) for it in inv["items"]}
        self.assertGreaterEqual(len(leads), 2)

        # Verify proactive surplus creation from staff dashboard preserves 10% policy
        with self.client.session_transaction() as sess:
            sess["user_id"] = 3
            sess["user_role"] = "staff"
        surplus_res = self.client.post("/staff/rescue/create-surplus", data={
            "food_id": 1,
            "quantity": 1,
            "safety_notes": "Fresh batch test surplus",
        })
        self.assertEqual(surplus_res.status_code, 302)
        proactive_offers = query_db("SELECT * FROM food_rescue_offers WHERE original_order_id IS NULL AND food_id = 1") or []
        self.assertGreaterEqual(len(proactive_offers), 1)
        self.assertEqual(int(proactive_offers[0]["discount_percent"]), 10)
        self.assertEqual(int(proactive_offers[0]["safety_verified"]), 1)

        # Verify recommendation interaction telemetry endpoint
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        int_res = self.client.post("/api/recommendations/interact", json={"food_id": 2, "event_type": "cart_add", "position": 1})
        self.assertEqual(int_res.status_code, 200)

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
        self.assertIn("is_overloaded", q_status)
        self.assertIn("wait_comparison_rows", q_status)
        wait_meta = model_registry.get_model_metadata("prep_time_prediction")
        self.assertGreaterEqual(len(wait_meta["extra"].get("model_comparison", [])), 3)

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

        # 2. Authenticated + pre-session browser POST with TESTING=False without CSRF token blocked (403)
        self.app.config["TESTING"] = False
        try:
            pre_sess_bad = self.client.post("/auth/login", data={"email": "student@smartcanteen.edu", "password": "x"})
            self.assertEqual(pre_sess_bad.status_code, 403)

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

        # 3. Negative and excessive wallet top-up amounts rejected safely
        before = float(query_db("SELECT wallet_balance FROM users WHERE id = 6", one=True)["wallet_balance"])
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        self.client.post("/auth/profile", data={"name": "Student Six", "topup_amount": "-250"})
        self.client.post("/auth/profile", data={"name": "Student Six", "topup_amount": "999999"})
        after = float(query_db("SELECT wallet_balance FROM users WHERE id = 6", one=True)["wallet_balance"])
        self.assertAlmostEqual(before, after, places=2)

    def test_08_inventory_tracking_cancellations_concurrency_and_waste(self):
        import concurrent.futures

        # Ensure a student has enough wallet balance for test orders
        execute_db("UPDATE users SET wallet_balance = wallet_balance + 1000 WHERE id = 6")

        # Pick a food item with BOM ingredients and ensure healthy starting stocks
        bom_rows = query_db("SELECT food_id, inventory_id, quantity_per_unit FROM food_ingredient_map LIMIT 5")
        self.assertTrue(len(bom_rows) > 0)
        fid = int(bom_rows[0]["food_id"])
        food_row = query_db("SELECT id, name, price, stock_quantity FROM food_items WHERE id = %s", (fid,), one=True)
        execute_db("UPDATE food_items SET stock_quantity = GREATEST(stock_quantity, 50), is_available = 1 WHERE id = %s", (fid,))

        boms_for_food = query_db("SELECT inventory_id, quantity_per_unit FROM food_ingredient_map WHERE food_id = %s", (fid,))
        self.assertGreater(len(boms_for_food), 0)

        before_stocks = {}
        for b in boms_for_food:
            iid = int(b["inventory_id"])
            execute_db("UPDATE inventory SET current_stock = current_stock + 25 WHERE id = %s", (iid,))
            row = query_db("SELECT current_stock FROM inventory WHERE id = %s", (iid,), one=True)
            before_stocks[iid] = float(row["current_stock"])

        # 1. Place order & verify exact BOM stock deduction + duplicate deduction prevention
        order_qty = 2
        res = order_service.place_order(
            student_id=6,
            cart_items=[{"id": fid, "quantity": order_qty}],
            payment_method="wallet",
        )
        self.assertIn("order_id", res)
        order_id = res["order_id"]
        order_num = res["order_number"]

        for b in boms_for_food:
            iid = int(b["inventory_id"])
            expected = round(before_stocks[iid] - (order_qty * float(b["quantity_per_unit"])), 3)
            actual = round(float(query_db("SELECT current_stock FROM inventory WHERE id = %s", (iid,), one=True)["current_stock"]), 3)
            self.assertAlmostEqual(actual, expected, places=2)

        dup_count = inventory_service.consume_for_order([{"id": fid, "quantity": order_qty}], order_number=order_num)
        self.assertEqual(dup_count, 0)

        # 2. Cancel PLACED order -> BOM ingredients restored once, duplicate restore prevented
        cancel_res = order_service.cancel_order(order_id, user_id=6, role="student", reason="Test cancellation restore")
        self.assertTrue(cancel_res["success"])
        for b in boms_for_food:
            iid = int(b["inventory_id"])
            restored_stock = round(float(query_db("SELECT current_stock FROM inventory WHERE id = %s", (iid,), one=True)["current_stock"]), 3)
            self.assertAlmostEqual(restored_stock, round(before_stocks[iid], 3), places=2)

        dup_restore = inventory_service.restore_for_order([{"food_id": fid, "quantity": order_qty}], order_number=order_num)
        self.assertEqual(dup_restore, 0)

        # 3. Concurrent inventory deductions and restocks preserve exact stock consistency
        target_iid = int(boms_for_food[0]["inventory_id"])
        per_unit = float(boms_for_food[0]["quantity_per_unit"])
        start_concurrent = float(query_db("SELECT current_stock FROM inventory WHERE id = %s", (target_iid,), one=True)["current_stock"])

        def _worker(idx):
            with self.app.app_context():
                if idx % 2 == 0:
                    inventory_service.restock_item(target_iid, 3.0, notes=f"Concurrent restock {idx}", reference_key=f"CONC_RESTOCK:{idx}")
                    return 3.0
                else:
                    # Only deduct against ingredients mapped to fid; compute net impact on target_iid
                    inventory_service.consume_for_order([{"id": fid, "quantity": 1}], order_number=f"CONC_ORD_{idx}")
                    return -per_unit

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            deltas = list(pool.map(_worker, range(6)))

        end_concurrent = float(query_db("SELECT current_stock FROM inventory WHERE id = %s", (target_iid,), one=True)["current_stock"])
        self.assertAlmostEqual(end_concurrent, round(start_concurrent + sum(deltas), 3), places=2)

        # 4. Waste management (EXPIRED / UNUSED / WASTED), validation guards & consistency checks
        with self.assertRaises(ValueError):
            inventory_service.log_usage_or_waste(target_iid, "INVALID_TYPE", 1.0)
        with self.assertRaises(ValueError):
            inventory_service.restock_item(target_iid, -5.0)

        inventory_service.log_usage_or_waste(target_iid, "EXPIRED", 1.5, notes="Expired milk batch test")
        inventory_service.log_usage_or_waste(target_iid, "UNUSED", 1.0, notes="Unused end of day test")
        inventory_service.log_usage_or_waste(target_iid, "WASTED", 0.5, notes="Spilled during prep test")

        waste_analytics = inventory_service.get_waste_analytics()
        self.assertGreaterEqual(waste_analytics["by_type"]["EXPIRED"]["qty"], 1.5)
        self.assertGreaterEqual(waste_analytics["by_type"]["UNUSED"]["qty"], 1.0)
        self.assertGreaterEqual(waste_analytics["by_type"]["WASTED"]["qty"], 0.5)
        self.assertTrue(len(waste_analytics["frequently_wasted_materials"]) > 0)
        self.assertTrue(len(waste_analytics["trend"]["dates"]) > 0)

        insights = inventory_service.get_all_inventory_with_ai_insights()
        self.assertIn("waste_summary", insights)
        self.assertIn("inconsistencies", insights)
        self.assertIn("expiring_soon_count", insights)
        sample_item = insights["items"][0]
        for key in ("actual_sales_used", "actual_daily_rate", "forecast_lead_usage", "stockout_risk", "expiry_alert_level", "days_until_expiry", "waste_rate_pct"):
            self.assertIn(key, sample_item)

        # 5. Admin /admin/inventory GET & POST (log_waste EXPIRED) routes
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        page = self.client.get("/admin/inventory")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Ingredient Wastage Trends", page.data)

        post_res = self.client.post(
            "/admin/inventory",
            data={"action": "log_waste", "item_id": target_iid, "waste_type": "EXPIRED", "quantity": "0.5", "notes": "Route expired check"},
        )
        self.assertEqual(post_res.status_code, 302)

    def test_09_prep_time_stations_chronological_validation_and_kds(self):
        # 1. Before any real actual_prep_minutes exist on isolated DB, engine honestly flags insufficient observed data
        baseline_clean = prep_time_predictor.train_model()
        if baseline_clean["dataset_info"]["observed_completed_orders"] < 10:
            self.assertFalse(baseline_clean["observed_validation"]["supported"])
            est_cold = prep_time_predictor.estimate_prep_and_queue([{"id": 1, "quantity": 1}])
            self.assertFalse(est_cold["delay_probability_supported"])
            self.assertIsNone(est_cold["delay_probability"])
            self.assertIn("expected_completion_time_str", est_cold)
            self.assertIn("pickup_time_str", est_cold)

        # 2. Populate 24 chronological completed lifecycle orders with real actual_prep_minutes & test chronological validation
        foods = query_db("SELECT id, prep_time_minutes FROM food_items ORDER BY id ASC LIMIT 6")
        self.assertGreaterEqual(len(foods), 3)
        base_dt = datetime.datetime.now() - datetime.timedelta(days=5)

        for i in range(24):
            f_row = foods[i % len(foods)]
            fid = int(f_row["id"])
            qty = 1 + (i % 3)
            prio = "HIGH" if i % 5 == 0 else "NORMAL"
            peak_offset = 4.0 if (i % 4 == 1) else 0.5
            act_mins = round(max(3.0, float(f_row["prep_time_minutes"]) + (qty - 1) * 1.4 + peak_offset - (1.2 if prio == "HIGH" else 0.0)), 2)
            created_dt = base_dt + datetime.timedelta(hours=i * 3)
            ready_dt = created_dt + datetime.timedelta(minutes=act_mins)
            oid = execute_db("""
                INSERT INTO orders (
                    order_number, student_id, total_amount, discount_amount, tax_amount, final_amount,
                    payment_method, payment_status, order_status, estimated_prep_time, pickup_time,
                    order_priority, preparing_at, ready_at, completed_at, actual_prep_minutes, created_at, updated_at
                ) VALUES (%s, %s, %s, 0, 5, %s, 'upi', 'PAID', 'COMPLETED', %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                f"ORD-PREP-{i:03d}", 6, 100.0, 105.0,
                int(round(act_mins)) - 1, ready_dt.strftime("%Y-%m-%d %H:%M:%S"), prio,
                created_dt.strftime("%Y-%m-%d %H:%M:%S"), ready_dt.strftime("%Y-%m-%d %H:%M:%S"),
                ready_dt.strftime("%Y-%m-%d %H:%M:%S"), act_mins,
                created_dt.strftime("%Y-%m-%d %H:%M:%S"), ready_dt.strftime("%Y-%m-%d %H:%M:%S"),
            ))
            execute_db(
                "INSERT INTO order_items (order_id, food_id, quantity, unit_price, subtotal) VALUES (%s, %s, %s, 100, %s)",
                (oid, fid, qty, 100.0 * qty),
            )

        trained = prep_time_predictor.train_model()
        obs_val = trained["observed_validation"]
        self.assertTrue(obs_val["supported"])
        self.assertGreaterEqual(obs_val["observed_count"], 24)
        self.assertEqual(obs_val["train_rows"] + obs_val["test_rows"], obs_val["observed_count"])
        self.assertGreaterEqual(obs_val["rmse"], obs_val["mae"])

        est_live = prep_time_predictor.estimate_prep_and_queue([{"id": foods[0]["id"], "quantity": 2}], priority="EXPRESS")
        self.assertTrue(est_live["delay_probability_supported"])
        self.assertIsNotNone(est_live["delay_probability"])
        self.assertGreaterEqual(est_live["delay_probability"], 0.0)
        self.assertLessEqual(est_live["delay_probability"], 1.0)
        self.assertGreater(est_live["pickup_time"], est_live["expected_completion_time"])
        self.assertEqual(est_live["order_priority"], "EXPRESS")

        # 3. Create overloaded kitchen station & aged DELAYED order and verify KDS / queue intelligence
        main_dish = query_db("""
            SELECT fi.id FROM food_items fi
            JOIN food_categories fc ON fi.category_id = fc.id
            WHERE fc.name = 'Main Course' LIMIT 1
        """, one=True) or foods[0]
        delayed_dt = datetime.datetime.now() - datetime.timedelta(minutes=25)
        delayed_oid = execute_db("""
            INSERT INTO orders (
                order_number, student_id, total_amount, discount_amount, tax_amount, final_amount,
                payment_method, payment_status, order_status, estimated_prep_time, pickup_time,
                order_priority, preparing_at, created_at, updated_at
            ) VALUES (%s, %s, %s, 0, 5, %s, 'upi', 'PAID', 'PREPARING', %s, %s, 'NORMAL', %s, %s, %s)
        """, (
            "ORD-DELAY-999", 6, 150.0, 155.0, 8,
            (delayed_dt + datetime.timedelta(minutes=9)).strftime("%Y-%m-%d %H:%M:%S"),
            delayed_dt.strftime("%Y-%m-%d %H:%M:%S"),
            delayed_dt.strftime("%Y-%m-%d %H:%M:%S"),
            delayed_dt.strftime("%Y-%m-%d %H:%M:%S"),
        ))
        execute_db(
            "INSERT INTO order_items (order_id, food_id, quantity, unit_price, subtotal) VALUES (%s, %s, %s, 50, 450)",
            (delayed_oid, int(main_dish["id"]), 9),
        )

        q_status = prep_time_predictor.get_queue_status_and_recommendations()
        self.assertIn("Hot Kitchen & Mains", q_status["overloaded_stations"])
        self.assertGreaterEqual(len(q_status["bottlenecks"]), 1)
        self.assertGreaterEqual(q_status["delayed_orders_count"], 1)
        self.assertGreaterEqual(len(q_status["priority_queue"]), 1)
        self.assertEqual(q_status["priority_queue"][0]["delay_status"], "DELAYED")
        self.assertIsNotNone(q_status["actual_vs_predicted_mae"])
        self.assertIsNotNone(q_status["actual_vs_predicted_rmse"])
        self.assertIsNotNone(q_status["demand_crowd_sync"]["crowd_level"])

        # 4. KDS route rendering & manual priority toggle
        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        kds_res = self.client.get("/staff/dashboard")
        self.assertEqual(kds_res.status_code, 200)
        self.assertIn(b"Station Workload &amp; Bottleneck Monitor", kds_res.data)
        self.assertIn(b"DELAYED", kds_res.data)
        self.assertIn(b"Pred vs Actual:", kds_res.data)

        prio_res = self.client.post(f"/staff/toggle-priority/{delayed_oid}")
        self.assertEqual(prio_res.status_code, 302)
        updated_prio = query_db("SELECT order_priority FROM orders WHERE id = %s", (delayed_oid,), one=True)["order_priority"]
        self.assertEqual(updated_prio, "HIGH")

    def test_10_recommender_personalization_cold_start_availability_and_eval(self):
        # 1. Strict unavailability & zero-stock exclusion across all recommendation surfaces
        zero_fid, unavail_fid = 20, 21
        orig_20 = query_db("SELECT is_available, stock_quantity FROM food_items WHERE id = %s", (zero_fid,), one=True)
        orig_21 = query_db("SELECT is_available, stock_quantity FROM food_items WHERE id = %s", (unavail_fid,), one=True)
        try:
            execute_db("UPDATE food_items SET stock_quantity = 0 WHERE id = %s", (zero_fid,))
            execute_db("UPDATE food_items SET is_available = 0 WHERE id = %s", (unavail_fid,))

            recs = recommendation_engine.get_recommendations_for_user(user_id=6, limit=25, apply_diversity=False)
            rec_ids = {int(r["id"]) for r in recs}
            self.assertNotIn(zero_fid, rec_ids)
            self.assertNotIn(unavail_fid, rec_ids)

            sim_ids = {int(r["id"]) for r in recommendation_engine.get_similar_items(food_id=1, limit=25)}
            self.assertNotIn(zero_fid, sim_ids)
            self.assertNotIn(unavail_fid, sim_ids)

            trend_ids = {int(r["id"]) for r in recommendation_engine.get_trending_items(limit=25)}
            self.assertNotIn(zero_fid, trend_ids)
            self.assertNotIn(unavail_fid, trend_ids)
        finally:
            if orig_20:
                execute_db("UPDATE food_items SET is_available = %s, stock_quantity = %s WHERE id = %s", (orig_20["is_available"], orig_20["stock_quantity"], zero_fid))
            if orig_21:
                execute_db("UPDATE food_items SET is_available = %s, stock_quantity = %s WHERE id = %s", (orig_21["is_available"], orig_21["stock_quantity"], unavail_fid))

        # 2. Budget & dietary personalization constraints + cold-start user diversity
        veg_budget_recs = recommendation_engine.get_recommendations_for_user(user_id=6, limit=6, max_budget=75.0, dietary_override="veg")
        self.assertGreater(len(veg_budget_recs), 0)
        for item in veg_budget_recs:
            self.assertLessEqual(float(item["price"]), 75.0)
            self.assertEqual(int(item["is_veg"]), 1)
            self.assertIn("ai_reason_details", item)
            self.assertIn("budget_fit", item["score_breakdown"])

        cs_uid = execute_db("""
            INSERT INTO users (name, email, phone, student_id, password_hash, role, wallet_balance, dietary_pref)
            VALUES ('Cold Start Tester', 'coldstart_test@mealpe.edu', '9999999999', 'CS100', 'hash', 'student', 120.0, 'veg')
        """)
        cs_recs = recommendation_engine.get_recommendations_for_user(user_id=cs_uid, limit=6)
        self.assertEqual(len(cs_recs), 6)
        self.assertTrue(all(r["score_breakdown"]["cold_start"] for r in cs_recs))
        self.assertTrue(all(int(r["is_veg"]) == 1 for r in cs_recs))
        self.assertGreaterEqual(len({int(r["category_id"]) for r in cs_recs}), 2)

        # 3. Offline evaluation includes zero-leakage protocol & cold-start metrics
        ev = recommendation_engine.evaluate_offline(k=5)
        self.assertEqual(ev["status"], "evaluated")
        self.assertEqual(ev["protocol"], "causal_leave_last_order_out_zero_leakage")
        for metric_key in ("precision_at_5", "recall_at_5", "ndcg_at_5", "coverage_at_5", "diversity_at_5", "novelty_at_5"):
            self.assertIn(metric_key, ev["baseline"])
            self.assertIn(metric_key, ev["improved"])
        self.assertIn("cold_start_evaluation", ev)
        self.assertGreater(ev["cold_start_evaluation"]["evaluated_users"], 0)
        self.assertIn("precision_at_5", ev["cold_start_evaluation"])

        # 4. Student dashboard filters, menu max_price, & Admin AI Control Center evaluation rendering
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        dash_res = self.client.get("/student/dashboard?budget=100&diet=veg")
        self.assertEqual(dash_res.status_code, 200)
        self.assertIn(b"Under", dash_res.data)
        menu_res = self.client.get("/student/menu?max_price=80")
        self.assertEqual(menu_res.status_code, 200)

        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        ai_res = self.client.get("/admin/ai-control-center")
        self.assertEqual(ai_res.status_code, 200)
        self.assertIn(b"Hybrid Food Recommender Offline Evaluation", ai_res.data)

    def test_11_absa_class_imbalance_spelling_mixed_trends_and_independent_eval(self):
        # 1. Spelling mistakes, elongations, negation, and low-signal/short text handling
        typo_pos = feedback_analyzer.analyze_detailed("Masala dosa tasted dilicious and chutney authentic", rating=5)
        self.assertEqual(typo_pos["primary_aspect"], "Taste")
        self.assertEqual(typo_pos["sentiment"], "POSITIVE")

        typo_qty = feedback_analyzer.analyze_detailed("Tiny quantitty of rice, felt insufficient", rating=2)
        self.assertEqual(typo_qty["primary_aspect"], "Quantity")
        self.assertEqual(typo_qty["sentiment"], "NEGATIVE")

        typo_wait = feedback_analyzer.analyze_detailed("Waitng time was way too sloooow in line", rating=2)
        self.assertEqual(typo_wait["primary_aspect"], "Waiting Time")
        self.assertEqual(typo_wait["sentiment"], "NEGATIVE")

        gibberish = feedback_analyzer.analyze_detailed("wgdjwvdwh", rating=5)
        self.assertTrue(gibberish["is_low_signal_or_ambiguous"])
        self.assertEqual(gibberish["primary_aspect"], "General")

        # 2. Mixed-sentiment DB storage accurately attributes per-aspect clause polarities
        mixed = feedback_analyzer.analyze_detailed(
            "Masala dosa taste was delicious though waiting time took 30 minutes", rating=4
        )
        self.assertTrue(mixed["has_mixed_sentiment"])
        self.assertEqual(mixed["aspect_sentiments"].get("Taste"), "POSITIVE")
        self.assertEqual(mixed["aspect_sentiments"].get("Waiting Time"), "NEGATIVE")

        before_wait_neg = next(
            (r["negative"] for r in feedback_analyzer.get_feedback_analytics()["aspect_breakdown"] if r["aspect"] == "Waiting Time"),
            0,
        )
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        post_mix = self.client.post("/student/feedback", data={
            "rating": 4,
            "comment": "Masala dosa taste was super delicious though waiting time took 30 minutes",
        })
        self.assertEqual(post_mix.status_code, 302)

        analytics = feedback_analyzer.get_feedback_analytics()
        after_wait_neg = next(
            (r["negative"] for r in analytics["aspect_breakdown"] if r["aspect"] == "Waiting Time"),
            0,
        )
        self.assertGreater(after_wait_neg, before_wait_neg)

        # 3. Verify Macro-F1, Confusion Matrix, per-aspect metrics & independent 42-review validation
        meta = model_registry.get_model_metadata("sentiment_analysis")
        metrics = meta["metrics"]
        for k in ("macro_precision", "macro_recall", "macro_f1", "confusion_matrix", "sentiment_per_class", "aspect_per_class"):
            self.assertIn(k, metrics)
        self.assertEqual(len(metrics["aspect_per_class"]), 7)
        ind = meta["extra"].get("independent_evaluation", {})
        self.assertTrue(ind.get("supported"))
        self.assertEqual(ind.get("sample_count"), 42)
        self.assertGreaterEqual(ind["sentiment"]["macro_f1"], 0.85)
        self.assertGreaterEqual(ind["aspect"]["macro_f1"], 0.90)

        # 4. Admin analytics fields (trends, frequent problems, dish feedback) & UI rendering
        self.assertIn("satisfaction_trends", analytics)
        self.assertIn("frequent_problems", analytics)
        self.assertIn("dish_feedback", analytics)
        self.assertIn("satisfaction_pct", analytics["aspect_breakdown"][0])

        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        res = self.client.get("/admin/feedback-analytics")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Satisfaction &amp; Negative Feedback Trends", res.data)
        self.assertIn(b"Sentiment Confusion Matrix", res.data)
        self.assertIn(b"Most Frequently Reported Problems", res.data)

    def test_12_food_rescue_surplus_rule_vs_ml_ranking_concurrency_and_kpis(self):
        import concurrent.futures

        # 1. Verify rule-based mode cleanly distinguished when finalized rescue offers < 50
        init_status = rescue_optimizer.get_claim_model_status()
        if init_status["finalized_samples"] < rescue_optimizer.MIN_SAMPLES_FOR_ML:
            self.assertFalse(init_status["is_ml_trained"])
            self.assertEqual(init_status["model_mode"], "rule_based_beta_binomial")

        # 2. Verify surplus detection uses actual sales, predicted demand, stock & availability
        surplus = rescue_optimizer.get_proactive_surplus_recommendations()
        self.assertGreater(len(surplus), 0)
        self.assertIn("actual_sales_today", surplus[0])
        self.assertIn("mins_to_close", surplus[0])
        self.assertIn("model_mode", surplus[0])

        # 3. Verify unsafe (DISCARDED) & expired offers can never be purchased or listed
        execute_db("UPDATE users SET wallet_balance = wallet_balance + 500 WHERE id IN (6, 7, 8, 9)")
        ord_res = order_service.place_order(student_id=6, cart_items=[{"id": 1, "quantity": 1}], payment_method="wallet")
        order_service.update_order_status(ord_res["order_id"], "PREPARING")
        cancel_res = order_service.cancel_order(ord_res["order_id"], user_id=6, role="student", reason="Unsafe discard test")
        self.assertAlmostEqual(cancel_res["cancellation_fee"], round(float(ord_res["final_amount"]) * 0.20, 2), places=2)
        self.assertAlmostEqual(cancel_res["refund_amount"], round(float(ord_res["final_amount"]) * 0.80, 2), places=2)

        offer_unsafe = query_db("SELECT id FROM food_rescue_offers WHERE original_order_id = %s", (ord_res["order_id"],), one=True)
        disc_res = rescue_service.verify_offer_safety(offer_unsafe["id"], staff_user_id=3, is_safe=False, notes="Dropped below safe temp")
        self.assertEqual(disc_res["status"], "DISCARDED")
        self.assertNotIn(int(offer_unsafe["id"]), [int(o["id"]) for o in rescue_service.get_active_offers()])
        with self.assertRaises(ValueError):
            rescue_service.purchase_rescue_offer(offer_unsafe["id"], buyer_student_id=7, quantity=1, payment_method="wallet")

        # Expired timestamp check persists EXPIRED state
        past_exp = (datetime.datetime.now() - datetime.timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
        exp_oid = execute_db("""
            INSERT INTO food_rescue_offers
            (original_order_id, original_student_id, food_id, food_name, quantity_available, quantity_claimed,
             original_price, rescue_price, discount_percent, offer_status, collection_point, expires_at,
             safety_verified, predicted_claim_prob, recommended_window_minutes, strategy_variant, created_at)
            VALUES (NULL, 3, 1, 'Masala Dosa', 1, 0, 60.0, 54.0, 10, 'AVAILABLE', 'Counter', %s, 1, 0.75, 45, 'standard_45m', NOW())
        """, (past_exp,))
        with self.assertRaises(ValueError):
            rescue_service.purchase_rescue_offer(exp_oid, buyer_student_id=7, quantity=1, payment_method="wallet")
        self.assertEqual(query_db("SELECT offer_status FROM food_rescue_offers WHERE id = %s", (exp_oid,), one=True)["offer_status"], "EXPIRED")

        # 4. Ranking: urgent (<15m) verified offer ranks above longer-window verified offer
        urgent_exp = (datetime.datetime.now() + datetime.timedelta(minutes=8)).strftime("%Y-%m-%d %H:%M:%S")
        later_exp = (datetime.datetime.now() + datetime.timedelta(minutes=50)).strftime("%Y-%m-%d %H:%M:%S")
        urg_id = execute_db("""
            INSERT INTO food_rescue_offers
            (original_order_id, original_student_id, food_id, food_name, quantity_available, quantity_claimed,
             original_price, rescue_price, discount_percent, offer_status, collection_point, expires_at,
             safety_verified, predicted_claim_prob, recommended_window_minutes, strategy_variant, created_at)
            VALUES (NULL, 3, 1, 'Masala Dosa', 1, 0, 60.0, 54.0, 10, 'AVAILABLE', 'Counter', %s, 1, 0.85, 25, 'urgent_short_window', NOW())
        """, (urgent_exp,))
        lat_id = execute_db("""
            INSERT INTO food_rescue_offers
            (original_order_id, original_student_id, food_id, food_name, quantity_available, quantity_claimed,
             original_price, rescue_price, discount_percent, offer_status, collection_point, expires_at,
             safety_verified, predicted_claim_prob, recommended_window_minutes, strategy_variant, created_at)
            VALUES (NULL, 3, 5, 'Mumbai Vada Pav', 1, 0, 25.0, 22.5, 10, 'AVAILABLE', 'Counter', %s, 1, 0.65, 45, 'standard_45m', NOW())
        """, (later_exp,))
        active_offers = rescue_service.get_active_offers()
        active_ids = [int(o["id"]) for o in active_offers]
        self.assertLess(active_ids.index(urg_id), active_ids.index(lat_id))
        self.assertEqual(active_offers[active_ids.index(urg_id)]["urgency_level"], "EXPIRING_SOON")

        # 5. Concurrent multi-student claim race on single portion (only 1 buyer may succeed!)
        def _race_claim(uid):
            with self.app.app_context():
                try:
                    rescue_service.purchase_rescue_offer(urg_id, buyer_student_id=uid, quantity=1, payment_method="wallet")
                    return "WIN"
                except ValueError:
                    return "LOST"

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            race_outcomes = list(pool.map(_race_claim, [6, 7, 8, 9]))
        self.assertEqual(race_outcomes.count("WIN"), 1)
        self.assertEqual(race_outcomes.count("LOST"), 3)
        urg_row = query_db("SELECT offer_status, quantity_available, quantity_claimed FROM food_rescue_offers WHERE id = %s", (urg_id,), one=True)
        self.assertEqual(urg_row["offer_status"], "CLAIMED")
        self.assertEqual(int(urg_row["quantity_available"]), 0)
        self.assertEqual(int(urg_row["quantity_claimed"]), 1)

        # Clean up temporary un-claimed test offer lat_id so it doesn't pollute
        execute_db("UPDATE food_rescue_offers SET offer_status = 'EXPIRED' WHERE id = %s", (lat_id,))

        # 6. Funnel KPIs, explicit measurement method & Admin Dashboard rendering
        kpis = rescue_service.get_rescue_kpis()
        for k in ("offers_published_count", "offers_claimed_count", "conversion_rate_pct", "rescued_portions", "unclaimed_portions", "food_waste_saved_kg", "waste_measurement_method", "claim_model_status"):
            self.assertIn(k, kpis)
        self.assertGreater(kpis["food_waste_saved_kg"], 0.0)

        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        dash = self.client.get("/admin/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.assertIn(b"Measured Waste Avoided", dash.data)
        self.assertIn(b"Offers Published / Claimed", dash.data)

        # 7. Verify >=50 balanced finalized offers activates chronological ML claim classifier cleanly
        temp_ids = []
        try:
            for idx in range(52):
                st = "CLAIMED" if idx % 3 != 0 else "EXPIRED"
                clm_q = 1 if st == "CLAIMED" else 0
                av_q = 0 if st == "CLAIMED" else 1
                p_orig = 30.0 if idx % 3 != 0 else 95.0
                win_m = 45 if idx % 3 != 0 else 25
                tid = execute_db("""
                    INSERT INTO food_rescue_offers
                    (original_order_id, original_student_id, food_id, food_name, quantity_available, quantity_claimed,
                     original_price, rescue_price, discount_percent, offer_status, collection_point, expires_at,
                     safety_verified, predicted_claim_prob, recommended_window_minutes, strategy_variant, created_at)
                    VALUES (NULL, 3, 1, 'ML Gate Test', %s, %s, %s, %s, 10, %s, 'Counter', NOW(), 1, 0.7, %s, 'adaptive_bayesian', NOW())
                """, (av_q, clm_q, p_orig, round(p_orig * 0.9, 2), st, win_m))
                temp_ids.append(tid)
            ml_status = rescue_optimizer.get_claim_model_status()
            self.assertTrue(ml_status["is_ml_trained"])
            self.assertEqual(ml_status["model_mode"], "supervised_logistic_regression")
            self.assertIn("holdout_accuracy", ml_status)
        finally:
            if temp_ids:
                ph = ", ".join(["%s"] * len(temp_ids))
                execute_db(f"DELETE FROM food_rescue_offers WHERE id IN ({ph})", tuple(temp_ids))

    def test_13_unified_decision_support_workflows_api_and_resilience(self):
        # 1. Verify unified brief connects all 8 AI modules & 4 required workflows with versions, timestamps & confidence
        brief = decision_support.build_unified_decision_brief()
        self.assertEqual(brief["system_health"], "HEALTHY")
        self.assertEqual(brief["degraded_modules_count"], 0)
        self.assertEqual(len(brief["modules_status"]), 8)
        for mod in brief["modules_status"]:
            self.assertEqual(mod["status"], "OK")
            self.assertTrue(bool(mod["model_version"]))
            self.assertTrue(bool(mod["predicted_at"]))

        wfs = brief["workflows"]
        self.assertIn("food_preparation", wfs)
        self.assertIn("peak_hour_management", wfs)
        self.assertIn("food_waste_prevention", wfs)
        self.assertIn("customer_experience", wfs)

        # Workflow A: Food Preparation (Demand + Inventory BOM + Kitchen Prep)
        wa = wfs["food_preparation"]
        self.assertIn("uncertainty_interval_totals", wa)
        self.assertIn("required_ingredients", wa)
        self.assertGreater(len(wa["suggested_preparations"]), 0)
        self.assertIn("kitchen_active_orders", wa)

        # Workflow B: Peak-Hour Management (Crowd + Wait + Overloaded Stations)
        wb = wfs["peak_hour_management"]
        self.assertIn("live_crowd_level", wb)
        self.assertIn("expected_wait_mins", wb)
        self.assertIn("overloaded_stations", wb)

        # Workflow C: Food Waste Prevention (Surplus + Inventory Expiry + Food Rescue)
        wc = wfs["food_waste_prevention"]
        self.assertIn("surplus_candidates", wc)
        self.assertIn("at_risk_ingredients_count", wc)
        self.assertIn("offers_claimed", wc)
        self.assertIn("unclaimed_portions", wc)
        self.assertIn("measured_waste_avoided_kg", wc)

        # Workflow D: Customer Experience (Recommendations + ABSA Sentiment)
        wd = wfs["customer_experience"]
        self.assertEqual(wd["recommender_status"], "evaluated")
        self.assertIsNotNone(wd["recommender_ndcg_at_5"])
        self.assertIn("frequent_problems", wd)
        self.assertIn("improvement_suggestions", wd)

        # 2. Graceful module failure resilience: simulate failure in Demand & Sentiment, verify isolation
        orig_pred_daily = demand_predictor.predict_daily_demand
        orig_fb_analytics = feedback_analyzer.get_feedback_analytics
        try:
            def _boom_demand(*args, **kwargs):
                raise RuntimeError("Simulated demand engine outage")
            def _boom_sentiment(*args, **kwargs):
                raise RuntimeError("Simulated NLP engine outage")

            demand_predictor.predict_daily_demand = _boom_demand
            feedback_analyzer.get_feedback_analytics = _boom_sentiment
            degraded_brief = decision_support.build_unified_decision_brief(sync_decisions=False)
            self.assertEqual(degraded_brief["system_health"], "DEGRADED")
            self.assertEqual(degraded_brief["degraded_modules_count"], 2)
            by_key = {m["module_key"]: m for m in degraded_brief["modules_status"]}
            self.assertEqual(by_key["demand_forecasting"]["status"], "DEGRADED")
            self.assertIn("Simulated demand engine outage", by_key["demand_forecasting"]["error"])
            self.assertEqual(by_key["sentiment_analysis"]["status"], "DEGRADED")
            self.assertEqual(by_key["crowd_prediction"]["status"], "OK")
        finally:
            demand_predictor.predict_daily_demand = orig_pred_daily
            feedback_analyzer.get_feedback_analytics = orig_fb_analytics

        # 3. Validated API input/output & RBAC checks + Human-in-the-Loop approval via API + Dashboard rendering
        with self.client.session_transaction() as sess:
            sess["user_id"] = 6
            sess["user_role"] = "student"
        self.assertEqual(self.client.get("/api/admin/decision-support").status_code, 403)

        with self.client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["user_role"] = "admin"
        self.assertEqual(self.client.get("/api/admin/decision-support?date=bad-date").status_code, 400)
        self.assertEqual(self.client.get("/api/admin/decision-support?sync=99").status_code, 400)

        api_res = self.client.get("/api/admin/decision-support")
        self.assertEqual(api_res.status_code, 200)
        payload = api_res.get_json()
        self.assertTrue(payload["success"])
        self.assertEqual(len(payload["brief"]["modules_status"]), 8)

        pending_decs = [d for d in payload["brief"]["decisions"] if d["status"] == "PENDING"]
        self.assertGreater(len(pending_decs), 0)
        target_dec_id = pending_decs[0]["id"]

        bad_act = self.client.post(f"/api/admin/decision-support/review/{target_dec_id}", json={"action": "auto_execute"})
        self.assertEqual(bad_act.status_code, 400)

        good_act = self.client.post(
            f"/api/admin/decision-support/review/{target_dec_id}",
            json={"action": "approve", "review_notes": "Approved via API E2E check"},
        )
        self.assertEqual(good_act.status_code, 200)
        self.assertEqual(good_act.get_json()["status"], "APPROVED")

        dash_res = self.client.get("/admin/ai-control-center")
        self.assertEqual(dash_res.status_code, 200)
        self.assertIn(b"WORKFLOW A: Food Preparation", dash_res.data)
        self.assertIn(b"WORKFLOW D: Customer Experience", dash_res.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)

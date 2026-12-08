import os
import sys
import time
import json
import datetime
import concurrent.futures
import numpy as np

BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import create_app
from config import Config
from ai.demand_prediction import demand_predictor
from ai.crowd_prediction import crowd_predictor
from ai.recommendation import recommendation_engine
from ai.feedback_analysis import feedback_analyzer
from ai.prep_time_prediction import prep_time_predictor
from ai.mlops_monitor import mlops_monitor
from services.rescue_service import rescue_service


def benchmark_system_performance(flask_app) -> dict:
    """
    Measures endpoint latency (p50, p95), concurrent-request handling, and error rate
    against Flask test_client without affecting external infrastructure.
    """
    endpoints = ["/", "/api/rescue/active-offers", "/api/recommendations/similar/1", "/student/menu"]
    latencies_ms = []
    errors = 0

    def _hit(path: str):
        c = flask_app.test_client()
        t0 = time.perf_counter()
        r = c.get(path)
        dt = (time.perf_counter() - t0) * 1000.0
        return dt, r.status_code

    # Sequential warm-up + sample pass
    for p in endpoints:
        for _ in range(3):
            ms, code = _hit(p)
            latencies_ms.append(ms)
            if code >= 500:
                errors += 1

    # Concurrent 8-worker burst test (24 requests)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_hit, endpoints[i % len(endpoints)]) for i in range(24)]
        for f in concurrent.futures.as_completed(futs):
            ms, code = f.result()
            latencies_ms.append(ms)
            if code >= 500:
                errors += 1

    arr = np.asarray(latencies_ms, dtype=float)
    total_reqs = len(arr)
    return {
        "total_requests": total_reqs,
        "concurrent_workers": 8,
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_latency_ms": round(float(np.mean(arr)), 2),
        "error_rate_pct": round((errors / max(1, total_reqs)) * 100.0, 2),
        "status": "measured_in_process_test_client",
    }


def run_full_evaluation_pipeline() -> dict:
    """
    MealPe 2.0 Reproducible Research-Grade Training & Evaluation Pipeline.
    Runs baseline-vs-improved benchmarks, MLOps data quality checks, and system latency profiling.
    """
    app = create_app()
    os.makedirs(Config.REPORTS_FOLDER, exist_ok=True)

    with app.app_context():
        print("[*] Running Demand Forecasting walk-forward benchmark...")
        demand_res = demand_predictor.train_model()

        print("[*] Running Crowd Density chronological calibration benchmark...")
        crowd_res = crowd_predictor.train_model()

        print("[*] Running Hybrid Recommendation offline evaluation (P@K, R@K, NDCG@K, Coverage, Diversity)...")
        rec_res = recommendation_engine.evaluate_offline(k=5)

        print("[*] Running ABSA Sentiment NLP untouched holdout benchmark & error analysis...")
        sent_res = feedback_analyzer.train_and_evaluate()

        print("[*] Running Kitchen Prep-Time & ETA Uncertainty benchmark...")
        prep_res = prep_time_predictor.train_model()

        print("[*] Collecting Food Rescue & Strategy Experiment KPIs...")
        rescue_res = rescue_service.get_rescue_kpis()

        print("[*] Collecting MLOps Data Quality & Drift Telemetry...")
        data_quality = mlops_monitor.get_data_quality_indicators()
        drift_summary = mlops_monitor.detect_data_and_prediction_drift()

    print("[*] Profiling System API Latency & Concurrency...")
    sys_perf = benchmark_system_performance(app)

    report = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "database_backend": os.environ.get("MEALPE_DB_TYPE") or Config.DB_TYPE,
        "models": {
            "demand_forecasting": demand_res,
            "crowd_prediction": crowd_res,
            "recommendation": rec_res,
            "sentiment_analysis": sent_res,
            "prep_time_prediction": prep_res,
            "food_rescue": rescue_res,
        },
        "mlops": {
            "data_quality": data_quality,
            "drift": drift_summary,
        },
        "system_performance": sys_perf,
    }

    json_path = os.path.join(Config.REPORTS_FOLDER, "model_evaluation_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    md_path = os.path.join(Config.REPORTS_FOLDER, "model_evaluation_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_format_markdown_report(report))

    print(f"[+] Saved reproducible JSON report -> {json_path}")
    print(f"[+] Saved reproducible Markdown report -> {md_path}")
    return report


def _format_markdown_report(report: dict) -> str:
    m = report["models"]
    dem = m["demand_forecasting"]
    crd = m["crowd_prediction"]
    rec = m["recommendation"]
    snt = m["sentiment_analysis"]
    prp = m["prep_time_prediction"]
    rsc = m["food_rescue"]
    sys_p = report.get("system_performance", {})
    dq = report.get("mlops", {}).get("data_quality", {})

    dem_b = dem.get("baseline_metrics", {})
    dem_m = dem.get("metrics", {})
    crd_b = crd.get("baseline_metrics", {})
    crd_m = crd.get("metrics", {})
    snt_b = snt.get("baseline_metrics", {})
    snt_m = snt.get("metrics", {})
    prp_b = prp.get("baseline_metrics", {})
    prp_m = prp.get("metrics", {})

    lines = [
        "# MealPe 2.0 AI/ML Reproducible Experimental Validation Report",
        "",
        f"- **Generated At:** `{report['generated_at']}`",
        f"- **Active DB Backend:** `{report['database_backend']}`",
        f"- **Data Completeness Score:** `{dq.get('completeness_score_pct')}%` (`distinct_order_days={dq.get('distinct_order_days')}`, `prep_duration_rows={dq.get('observed_prep_duration_rows')}`, `crowd_audits={dq.get('independent_crowd_observations')}`)",
        "",
        "## Baseline vs. Improved Model Summary",
        "",
        "| Model | Baseline | Improved | Evaluation Protocol & Source |",
        "|---|---|---|---|",
        (
            f"| **Demand Forecasting** | {dem_b.get('algorithm')} (R²={dem_b.get('r2')}, MAE={dem_b.get('mae')}, RMSE={dem_b.get('rmse')}, WAPE={dem_b.get('wape')}%) "
            f"| {dem_m.get('algorithm')} (R²={dem_m.get('r2')}, MAE={dem_m.get('mae')}, RMSE={dem_m.get('rmse')}, WAPE={dem_m.get('wape')}%) "
            f"| {dem_m.get('validation_protocol')}; source: `{dem.get('dataset_info', {}).get('source')}` |"
        ),
        (
            f"| **Crowd Prediction** | {crd_b.get('algorithm')} (Acc={crd_b.get('accuracy')}, F1={crd_b.get('f1_score')}, Brier={crd_b.get('brier_score')}) "
            f"| {crd_m.get('algorithm')} (Acc={crd_m.get('accuracy')}, P={crd_m.get('precision')}, R={crd_m.get('recall')}, F1={crd_m.get('f1_score')}, Brier={crd_m.get('brier_score')}) "
            f"| {crd_m.get('validation_protocol')}; source: `{crd.get('dataset_info', {}).get('source')}` |"
        ),
    ]

    if rec.get("status") == "evaluated":
        rb = rec["baseline"]
        ri = rec["improved"]
        k = rec["k"]
        lines.append(
            f"| **Recommendation** | {rb['algorithm']} (P@{k}={rb[f'precision_at_{k}']}, R@{k}={rb[f'recall_at_{k}']}, NDCG@{k}={rb[f'ndcg_at_{k}']}, Cov={rb[f'coverage_at_{k}']}, Div={rb[f'diversity_at_{k}']}) "
            f"| {ri['algorithm']} (P@{k}={ri[f'precision_at_{k}']}, R@{k}={ri[f'recall_at_{k}']}, NDCG@{k}={ri[f'ndcg_at_{k}']}, Cov={ri[f'coverage_at_{k}']}, Div={ri[f'diversity_at_{k}']}) "
            f"| Leave-last-order-out ({rec['evaluated_users']} users) |"
        )
    else:
        lines.append(
            f"| **Recommendation** | Popularity Baseline | Debiased Hybrid + MMR | `{rec.get('note', rec.get('status'))}` |"
        )

    lines.extend([
        (
            f"| **Sentiment Analysis** | {snt_b.get('algorithm')} (Acc={snt_b.get('sentiment_accuracy')}, F1={snt_b.get('sentiment_f1')}, Aspect F1={snt_b.get('aspect_f1')}) "
            f"| {snt_m.get('algorithm')} (Acc={snt_m.get('accuracy')}, F1={snt_m.get('f1_score')}, Aspect F1={snt_m.get('aspect_f1')}) "
            f"| {snt.get('dataset_info', {}).get('validation_protocol')} ({snt.get('dataset_info', {}).get('untouched_test_samples')}/{snt.get('dataset_info', {}).get('total_labelled_samples')} reviews) |"
        ),
        (
            f"| **Kitchen Prep Time** | {prp_b.get('algorithm')} (MAE={prp_b.get('mae')}m, RMSE={prp_b.get('rmse')}m) "
            f"| {prp_m.get('algorithm')} (MAE={prp_m.get('mae')}m, RMSE={prp_m.get('rmse')}m, R²={prp_m.get('r2')}) "
            f"| source: `{prp.get('dataset_info', {}).get('source')}` |"
        ),
        (
            f"| **Food Rescue** | Unverified auto-listing (45m fixed) "
            f"| Staff-safety-gated + Strategy Experiments "
            f"| Offers={rsc.get('total_offers_created')}, Resold={rsc.get('total_meals_resold')}, Conv={rsc.get('conversion_rate_pct')}%, Exp={rsc.get('expiry_rate_pct')}%, Saved={rsc.get('food_waste_saved_kg')} kg |"
        ),
        (
            f"| **System Performance** | Baseline uncached endpoints "
            f"| TTL Cache + WAL + Bulk Notifs "
            f"| p50={sys_p.get('p50_latency_ms')}ms, p95={sys_p.get('p95_latency_ms')}ms ({sys_p.get('concurrent_workers')} workers, err={sys_p.get('error_rate_pct')}%) |"
        ),
        "",
        "## Dataset Provenance & Limitations",
        f"- **Demand Forecasting:** {dem.get('dataset_info', {}).get('note')}.",
        f"- **Crowd Prediction:** {crd.get('dataset_info', {}).get('note')}.",
        f"- **Sentiment Analysis:** {snt.get('dataset_info', {}).get('transformer_justification')}. Test errors={snt.get('error_analysis', {}).get('total_test_errors')}.",
        f"- **Prep-Time Prediction:** Observed completed orders with `actual_prep_minutes` = `{prp.get('dataset_info', {}).get('observed_completed_orders')}`.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    run_full_evaluation_pipeline()

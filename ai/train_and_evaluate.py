import os
import sys
import json
import datetime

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
from services.rescue_service import rescue_service


def run_full_evaluation_pipeline() -> dict:
    """
    Reproducible end-to-end training & evaluation pipeline across all MealPe AI models.
    Outputs empirical metrics comparing Baseline vs Improved models without fabrication.
    """
    app = create_app()
    os.makedirs(Config.REPORTS_FOLDER, exist_ok=True)

    with app.app_context():
        print("[*] Running Demand Forecasting benchmark (chronological TimeSeriesSplit)...")
        demand_res = demand_predictor.train_model()

        print("[*] Running Crowd Density benchmark (5-fold StratifiedKFold)...")
        crowd_res = crowd_predictor.train_model()

        print("[*] Running Hybrid Recommendation offline evaluation (leave-last-order-out @K=5)...")
        rec_res = recommendation_engine.evaluate_offline(k=5)

        print("[*] Running Aspect-Based Sentiment NLP benchmark (labelled benchmark 5-fold CV)...")
        sent_res = feedback_analyzer.train_and_evaluate()

        print("[*] Running Kitchen Prep-Time & Queue estimator training...")
        prep_res = prep_time_predictor.train_model()

        print("[*] Collecting Food Rescue operational KPIs...")
        rescue_res = rescue_service.get_rescue_kpis()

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

    dem_b = dem.get("baseline_metrics", {})
    dem_m = dem.get("metrics", {})
    crd_b = crd.get("baseline_metrics", {})
    crd_m = crd.get("metrics", {})
    snt_b = snt.get("baseline_metrics", {})
    snt_m = snt.get("metrics", {})
    prp_b = prp.get("baseline_metrics", {})
    prp_m = prp.get("metrics", {})

    lines = [
        "# MealPe AI/ML Reproducible Evaluation Report",
        "",
        f"- **Generated At:** `{report['generated_at']}`",
        f"- **Active DB Backend:** `{report['database_backend']}`",
        "",
        "## Baseline vs. Improved Model Summary",
        "",
        "| Model | Baseline | Improved | Evaluation Metrics |",
        "|---|---|---|---|",
        (
            f"| **Demand Forecasting** | {dem_b.get('algorithm', 'RF Baseline')} (R²={dem_b.get('r2')}, MAE={dem_b.get('mae')}, RMSE={dem_b.get('rmse')}) "
            f"| {dem_m.get('algorithm')} (R²={dem_m.get('r2')}, MAE={dem_m.get('mae')}, RMSE={dem_m.get('rmse')}, MAPE={dem_m.get('mape')}%) "
            f"| Chronological 80/20 holdout + TimeSeriesSplit; source: `{dem.get('dataset_info', {}).get('source')}` |"
        ),
        (
            f"| **Crowd Prediction** | {crd_b.get('algorithm', 'RF Baseline')} (Acc={crd_b.get('accuracy')}, F1={crd_b.get('f1_score')}) "
            f"| {crd_m.get('algorithm')} (Acc={crd_m.get('accuracy')}, P={crd_m.get('precision')}, R={crd_m.get('recall')}, F1={crd_m.get('f1_score')}) "
            f"| 5-fold StratifiedKFold; source: `{crd.get('dataset_info', {}).get('source')}` |"
        ),
    ]

    if rec.get("status") == "evaluated":
        rb = rec["baseline"]
        ri = rec["improved"]
        k = rec["k"]
        lines.append(
            f"| **Recommendation** | {rb['algorithm']} (P@{k}={rb[f'precision_at_{k}']}, R@{k}={rb[f'recall_at_{k}']}, NDCG@{k}={rb[f'ndcg_at_{k}']}) "
            f"| {ri['algorithm']} (P@{k}={ri[f'precision_at_{k}']}, R@{k}={ri[f'recall_at_{k}']}, NDCG@{k}={ri[f'ndcg_at_{k}']}) "
            f"| Leave-last-order-out ({rec['evaluated_users']} users) |"
        )
    else:
        lines.append(
            f"| **Recommendation** | Popularity Baseline | Hybrid TF-IDF + SVD CF | `{rec.get('note', rec.get('status'))}` |"
        )

    lines.extend([
        (
            f"| **Sentiment Analysis** | {snt_b.get('algorithm')} (Acc={snt_b.get('sentiment_accuracy')}, F1={snt_b.get('sentiment_f1')}, Aspect F1={snt_b.get('aspect_f1')}) "
            f"| {snt_m.get('algorithm')} (Acc={snt_m.get('accuracy')}, F1={snt_m.get('f1_score')}, Aspect F1={snt_m.get('aspect_f1')}) "
            f"| 5-fold CV on {snt.get('dataset_info', {}).get('total_labelled_samples')} labelled reviews |"
        ),
        (
            f"| **Prep-Time Estimation** | {prp_b.get('algorithm')} (MAE={prp_b.get('mae')} min) "
            f"| {prp_m.get('algorithm')} (MAE={prp_m.get('mae')} min, R²={prp_m.get('r2')}) "
            f"| source: `{prp.get('dataset_info', {}).get('source')}` |"
        ),
        (
            f"| **Food Rescue Optimization** | Unverified auto-listing (45m fixed) "
            f"| Staff-safety-gated + Predictive Timing "
            f"| Offers={rsc.get('total_offers_created')}, Resold={rsc.get('total_meals_resold')}, Conv={rsc.get('conversion_rate_pct')}%, Saved={rsc.get('food_waste_saved_kg')} kg |"
        ),
        "",
        "## Dataset Provenance & Limitations",
        f"- **Demand Forecasting:** {dem.get('dataset_info', {}).get('note')} (`real_days={dem.get('dataset_info', {}).get('real_days')}`, `total_panel_rows={dem.get('dataset_info', {}).get('total_panel_rows')}`).",
        f"- **Crowd Prediction:** {crd.get('dataset_info', {}).get('note')} (`observed_orders={crd.get('dataset_info', {}).get('observed_orders_used')}`).",
        f"- **Sentiment Analysis:** Evaluated on `{snt.get('dataset_info', {}).get('benchmark_file')}` ({snt.get('dataset_info', {}).get('total_labelled_samples')} labelled reviews).",
        f"- **Prep-Time Prediction:** Observed completed orders with timestamps = `{prp.get('dataset_info', {}).get('observed_completed_orders')}` (new completed kitchen orders automatically enrich future retraining).",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    run_full_evaluation_pipeline()

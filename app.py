from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from ml_utils import MODEL_FEATURES, build_recommendations, validate_student_input


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

app = Flask(__name__)


def load_artifact(file_name: str):
    path = ARTIFACTS_DIR / file_name
    if not path.exists():
        return None

    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))

    return joblib.load(path)


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/teacher")
def teacher_dashboard():
    return render_template("teacher.html")


@app.get("/history")
def performance_history():
    return render_template("history.html")


@app.get("/api/dashboard")
def dashboard_data():
    metrics = load_artifact("metrics.json")
    if metrics is None:
        return jsonify({"error": "Run train_model.py first to generate dashboard data."}), 503

    return jsonify(metrics)


@app.get("/api/analytics")
def analytics_data():
    metrics = load_artifact("metrics.json")
    if metrics is None:
        return jsonify({"error": "Run train_model.py first to generate analytics data."}), 503

    dashboard = metrics.get("dashboard", {})
    return jsonify({
        "feature_importances": metrics.get("feature_importances", {}),
        "score_distribution": dashboard.get("score_distribution", {}),
        "grade_distribution": dashboard.get("grade_distribution", {}),
        "scatter_sample": dashboard.get("scatter_sample", []),
    })


@app.get("/api/history")
def history_data():
    metrics = load_artifact("metrics.json")
    if metrics is None:
        return jsonify({"error": "Run train_model.py first to generate history data."}), 503

    return jsonify(metrics.get("dashboard", {}).get("weekly_trends", {}))


@app.post("/predict")
def predict_risk():
    model_bundle = load_artifact("best_model.joblib")
    if model_bundle is None:
        return jsonify({"error": "Run train_model.py first to generate the trained model."}), 503

    payload = request.get_json(silent=True) or request.form.to_dict()

    try:
        student_values = validate_student_input(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    dataframe = pd.DataFrame([student_values], columns=MODEL_FEATURES)
    model = model_bundle["model"]
    prediction = int(model.predict(dataframe)[0])

    probability = None
    if hasattr(model, "predict_proba"):
        probability = round(float(model.predict_proba(dataframe)[0][1]), 4)

    return jsonify(
        {
            "prediction": "At Risk" if prediction == 1 else "Not At Risk",
            "risk_probability": probability,
            "model_name": model_bundle["model_name"],
            "recommendations": build_recommendations(student_values),
        }
    )


if __name__ == "__main__":
    app.run(debug=True)

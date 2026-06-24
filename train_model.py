from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ml_utils import MODEL_FEATURES, dashboard_summary, dataset_path, load_student_dataframe


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MAX_TRAINING_ROWS = 120_000
RANDOM_STATE = 42


def maybe_sample_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    if len(dataframe) <= MAX_TRAINING_ROWS:
        return dataframe

    sampled, _ = train_test_split(
        dataframe,
        train_size=MAX_TRAINING_ROWS,
        stratify=dataframe["at_risk"],
        random_state=RANDOM_STATE,
    )
    return sampled.reset_index(drop=True)


def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(model, x_train, x_test, y_train, y_test) -> dict:
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    return {
        "model": model,
        "predictions": predictions,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        },
    }


def extract_feature_importances(results: dict) -> dict:
    importances: dict[str, dict[str, float]] = {}
    for model_name, result in results.items():
        model = result["model"]
        estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
        if hasattr(estimator, "feature_importances_"):
            importances[model_name] = {
                feature: round(float(importance), 4)
                for feature, importance in zip(MODEL_FEATURES, estimator.feature_importances_)
            }
    return importances


def save_confusion_matrix(best_model, x_test, y_test, output_path: Path) -> list[list[int]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(5, 5))
    confusion_display = ConfusionMatrixDisplay.from_estimator(
        best_model,
        x_test,
        y_test,
        display_labels=["Not At Risk", "At Risk"],
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title("Best Model Confusion Matrix")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)

    confusion_matrix = confusion_display.confusion_matrix.astype(int).tolist()
    return confusion_matrix


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    full_dataframe = load_student_dataframe(dataset_path(PROJECT_ROOT))
    training_dataframe = maybe_sample_dataframe(full_dataframe)

    x = training_dataframe[MODEL_FEATURES]
    y = training_dataframe["at_risk"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    results = {}
    for model_name, model in build_models().items():
        print(f"Training {model_name}...")
        results[model_name] = evaluate_model(model, x_train, x_test, y_train, y_test)

    best_model_name, best_result = max(
        results.items(),
        key=lambda item: (item[1]["metrics"]["f1"], item[1]["metrics"]["accuracy"]),
    )

    confusion_matrix = save_confusion_matrix(
        best_result["model"],
        x_test,
        y_test,
        ARTIFACTS_DIR / "confusion_matrix.png",
    )

    for model_name, result in results.items():
        artifact_name = model_name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(
            {
                "model": result["model"],
                "model_name": model_name,
                "feature_names": MODEL_FEATURES,
            },
            ARTIFACTS_DIR / artifact_name,
        )

    joblib.dump(
        {
            "model": best_result["model"],
            "model_name": best_model_name,
            "feature_names": MODEL_FEATURES,
        },
        ARTIFACTS_DIR / "best_model.joblib",
    )

    metrics_payload = {
        "training_rows_used": int(len(training_dataframe)),
        "original_rows_available": int(len(full_dataframe)),
        "best_model": best_model_name,
        "model_metrics": {name: result["metrics"] for name, result in results.items()},
        "confusion_matrix": confusion_matrix,
        "feature_importances": extract_feature_importances(results),
        "dashboard": dashboard_summary(full_dataframe),
    }

    with (ARTIFACTS_DIR / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2)

    print(f"\nBest model: {best_model_name}")
    print(json.dumps(metrics_payload["model_metrics"], indent=2))
    print(f"Artifacts saved in {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()

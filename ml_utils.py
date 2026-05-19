from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATA_FILE = "student_performance.csv"
MODEL_FEATURES = [
    "marks_average",
    "attendance",
    "assignment_score",
    "participation",
]
REQUIRED_COLUMNS = [
    "weekly_self_study_hours",
    "attendance_percentage",
    "class_participation",
    "total_score",
    "grade",
]


def dataset_path(project_root: Path) -> Path:
    return project_root / DATA_FILE


def validate_columns(dataframe: pd.DataFrame) -> None:
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Missing required columns in CSV: {missing_text}")


def derive_assignment_score(dataframe: pd.DataFrame) -> pd.Series:
    assignment_score = (
        dataframe["total_score"] * 0.65
        + dataframe["weekly_self_study_hours"] * 0.8
        + dataframe["class_participation"] * 2.5
    )
    return assignment_score.clip(0, 100).round(2)


def derive_at_risk_label(dataframe: pd.DataFrame) -> pd.Series:
    risk_rules = [
        dataframe["attendance"] < 75,
        dataframe["marks_average"] < 60,
        dataframe["assignment_score"] < 60,
        (dataframe["marks_average"] < 70) & (dataframe["participation"] < 4),
        dataframe["grade"].isin(["D", "F"]),
    ]
    return pd.Series(np.logical_or.reduce(risk_rules).astype(int), index=dataframe.index)


def load_student_dataframe(csv_path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(csv_path)
    validate_columns(dataframe)

    prepared = dataframe.copy()
    prepared["marks_average"] = prepared["total_score"].round(2)
    prepared["attendance"] = prepared["attendance_percentage"].round(2)
    prepared["participation"] = prepared["class_participation"].round(2)
    prepared["assignment_score"] = derive_assignment_score(prepared)
    prepared["at_risk"] = derive_at_risk_label(prepared)
    return prepared


def dashboard_summary(dataframe: pd.DataFrame) -> dict:
    risk_counts = dataframe["at_risk"].value_counts().to_dict()
    return {
        "risk_distribution": {
            "At Risk": int(risk_counts.get(1, 0)),
            "Not At Risk": int(risk_counts.get(0, 0)),
        },
        "class_averages": {
            "marks_average": round(float(dataframe["marks_average"].mean()), 2),
            "attendance": round(float(dataframe["attendance"].mean()), 2),
            "assignment_score": round(float(dataframe["assignment_score"].mean()), 2),
            "participation": round(float(dataframe["participation"].mean()), 2),
        },
    }


def validate_student_input(payload: dict) -> dict:
    cleaned = {}
    for feature in MODEL_FEATURES:
        if feature not in payload:
            raise ValueError(f"Missing input field: {feature}")

        try:
            cleaned[feature] = round(float(payload[feature]), 2)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for {feature}") from exc

    return cleaned


def build_recommendations(student_values: dict) -> list[str]:
    recommendations: list[str] = []

    if student_values["attendance"] < 90:
        recommendations.append(
            "Attend at least 90% of classes and do a short daily revision after each lecture."
        )

    if student_values["assignment_score"] < 70:
        recommendations.append(
            "Use extra practice worksheets this week and review mistakes with the teacher."
        )

    if student_values["marks_average"] < 65:
        recommendations.append(
            "Focus on topic-wise videos and summary notes before the next assessment."
        )

    if student_values["participation"] < 4:
        recommendations.append(
            "Answer one question in each class and ask for feedback on weak topics."
        )

    default_recommendations = [
        "Keep a simple study tracker for attendance, assignments, and weekly scores.",
        "Set a fixed 30-minute revision slot every day for the next two weeks.",
        "Meet the class teacher once a week to review progress on weak topics.",
    ]

    for suggestion in default_recommendations:
        if len(recommendations) >= 3:
            break
        if suggestion not in recommendations:
            recommendations.append(suggestion)

    return recommendations[:3]

# Student At-Risk Prediction System

This project uses your existing `student_performance.csv` dataset to train two machine learning models and serve predictions through a Flask web app.

## What the project does

- trains `Logistic Regression` and `Random Forest`
- compares accuracy, precision, recall, and F1 score
- picks the best model based on F1 score
- saves the trained model and confusion matrix
- predicts whether a student is `At Risk`
- shows 3 personalized recommendations
- displays class risk distribution on a teacher dashboard

## Dataset mapping

Your CSV does not include `assignment_score` or an `at_risk` target column, so the training pipeline derives them from the real columns already present:

- `marks_average` -> `total_score`
- `attendance` -> `attendance_percentage`
- `participation` -> `class_participation`
- `assignment_score` -> weighted score derived from `total_score`, `weekly_self_study_hours`, and `class_participation`
- `at_risk` -> rule-based label using attendance, marks, assignment score, participation, and grade

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000` for the student page and `http://127.0.0.1:5000/teacher` for the teacher dashboard.

## Project structure

```text
mlPro/
├── app.py
├── artifacts/
├── docs/
├── ml_utils.py
├── requirements.txt
├── static/
├── student_performance.csv
├── templates/
└── train_model.py
```

## Submission checklist

- source code
- `artifacts/best_model.joblib`
- `artifacts/confusion_matrix.png`
- report from `docs/report.md`
- screenshots of both web pages
- 3-minute demo script from `docs/demo_script.md`

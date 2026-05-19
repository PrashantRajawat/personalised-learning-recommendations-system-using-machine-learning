# Project Report

## 1. Title

Student At-Risk Prediction System Using Flask and scikit-learn

## 2. Problem Statement

The goal of the system is to predict whether a student is at risk based on classroom performance indicators and provide simple recommendations for early intervention.

## 3. Objective

- predict student risk using four features
- compare Logistic Regression and Random Forest
- select the best model using evaluation metrics
- deploy the best model in a Flask web app
- provide personalized recommendations and a teacher dashboard

## 4. Dataset

Source file: `student_performance.csv`

Real columns used:

- `weekly_self_study_hours`
- `attendance_percentage`
- `class_participation`
- `total_score`
- `grade`

Derived project columns:

- `marks_average`
- `attendance`
- `assignment_score`
- `participation`
- `at_risk`

## 5. System Architecture

Use the diagram in `docs/architecture.mmd`.

## 6. ER Diagram

Use the diagram in `docs/er_diagram.mmd`.

## 7. System Flow

Use the diagram in `docs/system_flow.mmd`.

## 8. Model Development

### Logistic Regression

- baseline linear classifier
- uses feature scaling

### Random Forest

- ensemble tree classifier
- handles nonlinear patterns

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score

Paste the final metric values from `artifacts/metrics.json` after training.

## 9. Recommendation Engine

- low attendance -> attend 90% classes + short daily revision
- low assignment score -> extra practice worksheets
- low marks -> topic-wise videos and notes

## 10. Output Screens

Insert screenshots for:

- student prediction page
- recommendations output
- teacher dashboard chart
- confusion matrix image

## 11. Conclusion

Write a short summary of which model performed best and how the app can help teachers identify students who need support earlier.

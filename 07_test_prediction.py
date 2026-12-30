
import joblib
import pandas as pd

# Load trained models
regression_model = joblib.load(
    "models/linear_regression_regressor.pkl"
)

classification_model = joblib.load(
    "models/logistic_regression.pkl"
)

# Sample student details
student = pd.DataFrame([{
    "attendance_pct": 75,
    "study_hours_week": 10,
    "internal_marks_pct": 65,
    "assignment_completion_pct": 80,
    "previous_grade_pct": 70
}])

# Predict final score
predicted_score = regression_model.predict(student)[0]

# Predict support requirement
support_prediction = classification_model.predict(student)[0]

print("\n========== STUDENT PREDICTION ==========")

print("\nStudent Input:")
print(student.to_string(index=False))

print("\nPredicted Final Score:",
      round(predicted_score, 2))

if support_prediction == 1:
    print("Support Status: May Need Academic Support")
else:
    print("Support Status: No Support Flag Predicted")

print("\nNote: This is a model prediction.")
print("Faculty should review the student before taking action.")

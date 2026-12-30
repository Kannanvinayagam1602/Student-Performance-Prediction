
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Step 1: Load dataset
df = pd.read_csv("dataset/02_student_performance.csv")

print("DATASET LOADED SUCCESSFULLY")
print("Original Shape:", df.shape)

# Step 2: Select input features
features = [
    "attendance_pct",
    "study_hours_week",
    "internal_marks_pct",
    "assignment_completion_pct",
    "previous_grade_pct"
]

X = df[features]

# Step 3: Select regression target
y_regression = df["final_score"]

# Step 4: Select classification target
y_classification = df["needs_support"]

# Step 5: Check missing values
print("\nMISSING VALUES:")
print(X.isnull().sum())

# Step 6: Regression train-test split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X,
    y_regression,
    test_size=0.20,
    random_state=42
)

# Step 7: Classification train-test split
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X,
    y_classification,
    test_size=0.20,
    random_state=42,
    stratify=y_classification
)

# Step 8: Display regression split
print("\n========== REGRESSION DATA ==========")
print("Training records:", X_train_reg.shape[0])
print("Testing records:", X_test_reg.shape[0])

# Step 9: Display classification split
print("\n========== CLASSIFICATION DATA ==========")
print("Training records:", X_train_cls.shape[0])
print("Testing records:", X_test_cls.shape[0])

print("\nTraining class distribution:")
print(y_train_cls.value_counts())

print("\nTesting class distribution:")
print(y_test_cls.value_counts())

# Step 10: Save processed datasets
processed_data = {
    "X_train_reg": X_train_reg,
    "X_test_reg": X_test_reg,
    "y_train_reg": y_train_reg,
    "y_test_reg": y_test_reg,

    "X_train_cls": X_train_cls,
    "X_test_cls": X_test_cls,
    "y_train_cls": y_train_cls,
    "y_test_cls": y_test_cls,

    "features": features
}

joblib.dump(processed_data, "outputs/processed_data.pkl")

print("\nPROCESSED DATA SAVED SUCCESSFULLY!")
print("File: outputs/processed_data.pkl")

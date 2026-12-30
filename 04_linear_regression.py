
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load preprocessed data
data = joblib.load("outputs/processed_data.pkl")

X_train = data["X_train_reg"]
X_test = data["X_test_reg"]

y_train = data["y_train_reg"]
y_test = data["y_test_reg"]

# Step 2: Create Linear Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# Step 3: Train model
print("Training Linear Regression Model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Step 4: Predict test data
y_pred = model.predict(X_test)

# Step 5: Evaluate model
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# Step 6: Display results
print("\n========== LINEAR REGRESSION RESULTS ==========")

print("Mean Absolute Error (MAE):", round(mae, 3))

print("Mean Squared Error (MSE):", round(mse, 3))

print("Root Mean Squared Error (RMSE):", round(rmse, 3))

print("R2 Score:", round(r2, 3))

print("R2 Percentage:", round(r2 * 100, 2), "%")

# Step 7: Display actual vs predicted values
results = pd.DataFrame({
    "Actual Score": y_test.values,
    "Predicted Score": y_pred
})

print("\n========== SAMPLE PREDICTIONS ==========")
print(results.head(10).round(2))

# Step 8: Actual vs Predicted graph
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual Final Score")
plt.ylabel("Predicted Final Score")

plt.title("Actual vs Predicted Final Scores")

plt.savefig("outputs/linear_regression_results.png")

plt.show()

# Step 9: Residual analysis
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))

plt.scatter(y_pred, residuals, alpha=0.5)

plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Score")
plt.ylabel("Residual")

plt.title("Linear Regression Residual Analysis")

plt.savefig("outputs/linear_regression_residuals.png")

plt.show()

# Step 10: Feature coefficients
regressor = model.named_steps["regressor"]

coefficients = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": regressor.coef_
})

print("\n========== FEATURE COEFFICIENTS ==========")
print(coefficients)

# Step 11: Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/linear_regression.pkl")

# Save prediction results
results.to_csv(
    "outputs/linear_regression_predictions.csv",
    index=False
)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Location: models/linear_regression.pkl")

print("\nLINEAR REGRESSION COMPLETED!")

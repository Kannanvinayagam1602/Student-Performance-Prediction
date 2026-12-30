
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

data = joblib.load("outputs/processed_data.pkl")

X_train = data["X_train_reg"]
X_test = data["X_test_reg"]
y_train = data["y_train_reg"]
y_test = data["y_test_reg"]

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=5))
    ])
}

results = []

for name, model in models.items():

    print("\n==============================")
    print("TRAINING:", name)
    print("==============================")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    filename = name.lower().replace(" ", "_")

    joblib.dump(model, "models/" + filename + "_regressor.pkl")

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

comparison = pd.DataFrame(results)
comparison = comparison.sort_values(by="RMSE")

print("\n========== REGRESSION MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    "outputs/regression_comparison.csv",
    index=False
)

print("\nALL REGRESSION MODELS COMPLETED!")

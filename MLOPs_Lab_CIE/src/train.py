import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os
import joblib

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("watch_time_min", axis=1)
y = df["watch_time_min"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Set MLflow experiment
mlflow.set_experiment("streamcast-watch-time-min")

results = []

models = {
    "RandomForest": RandomForestRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

for name, model in models.items():
    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        # Log to MLflow
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })
        mlflow.set_tag("domain", "ott_streaming")

        mlflow.sklearn.log_model(model, name)

        results.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })

# Select best model by RMSE
best = min(results, key=lambda x: x["rmse"])

# Save best model
os.makedirs("models", exist_ok=True)
best_model = models[best["name"]]
joblib.dump(best_model, "models/best_model.pkl")

# Save JSON result
os.makedirs("results", exist_ok=True)

with open("results/step1_s1.json", "w") as f:
    json.dump({
        "experiment_name": "streamcast-watch-time-min",
        "models": results,
        "best_model": best["name"],
        "best_metric_name": "rmse",
        "best_metric_value": best["rmse"]
    }, f, indent=4)

print("✅ Task 1 completed. JSON saved.")
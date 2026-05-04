import pandas as pd
import numpy as np
import mlflow
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor
import json
import joblib
import os

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("watch_time_min", axis=1)
y = df["watch_time_min"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Parameter grid
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5]
}

model = GradientBoostingRegressor(random_state=42)

mlflow.set_experiment("streamcast-watch-time-min")

# Parent run
with mlflow.start_run(run_name="tuning-streamcast") as parent_run:

    grid = GridSearchCV(
        model,
        param_grid,
        cv=5,
        scoring="neg_root_mean_squared_error"
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    # Evaluate on test set
    preds = best_model.predict(X_test)
    best_mae = mean_absolute_error(y_test, preds)

    # Save tuned model
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")

    # Save JSON
    os.makedirs("results", exist_ok=True)

    with open("results/step2_s2.json", "w") as f:
        json.dump({
            "search_type": "grid",
            "n_folds": 5,
            "total_trials": len(grid.cv_results_["params"]),
            "best_params": grid.best_params_,
            "best_mae": best_mae,
            "best_cv_mae": -grid.best_score_,
            "parent_run_name": "tuning-streamcast"
        }, f, indent=4)

print("✅ Task 2 completed")
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import json
import os

# Load datasets
train_df = pd.read_csv("data/training_data.csv")
new_df = pd.read_csv("data/new_data.csv")

# Combine
combined_df = pd.concat([train_df, new_df])

X = combined_df.drop("watch_time_min", axis=1)
y = combined_df["watch_time_min"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load current best model (champion)
champion_model = joblib.load("models/best_model.pkl")

champ_preds = champion_model.predict(X_test)
champion_mae = mean_absolute_error(y_test, champ_preds)

# Retrain new model (same type as best model)
new_model = GradientBoostingRegressor(random_state=42)
new_model.fit(X_train, y_train)

new_preds = new_model.predict(X_test)
retrained_mae = mean_absolute_error(y_test, new_preds)

# Calculate improvement
improvement = champion_mae - retrained_mae

threshold = 0.5

if improvement >= threshold:
    action = "promoted"
    joblib.dump(new_model, "models/best_model.pkl")
else:
    action = "kept_champion"

# Save results
os.makedirs("results", exist_ok=True)

with open("results/step4_s8.json", "w") as f:
    json.dump({
        "original_data_rows": len(train_df),
        "new_data_rows": len(new_df),
        "combined_data_rows": len(combined_df),
        "champion_mae": champion_mae,
        "retrained_mae": retrained_mae,
        "improvement": improvement,
        "min_improvement_threshold": threshold,
        "action": action,
        "comparison_metric": "mae"
    }, f, indent=4)

print(" Task 4 completed")
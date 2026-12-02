
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(BASE_DIR / "dataset" / "study_data.csv")

# Input features
X = data[
    [
        "sleep_hours",
        "study_hours",
        "mobile_usage_hours",
        "energy_level",
        "subject_difficulty",
        "breaks_taken",
        "distractions"
    ]
]

# Output variable
y = data["productivity_score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    max_depth=10,
    min_samples_leaf=2
)

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

# Calculate performance
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# Save trained model
model_dir = BASE_DIR / "model"
model_dir.mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": list(X.columns),
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    },
    model_dir / "productivity_model.pkl"
)

# Display results
print("\n===================================")
print("       FOCUSFLOW MODEL TRAINED")
print("===================================")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.3f}")

print("\nModel saved successfully!")

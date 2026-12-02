
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(BASE_DIR / "dataset" / "study_data.csv")

# Input features
features = [
    "sleep_hours",
    "study_hours",
    "mobile_usage_hours",
    "energy_level",
    "subject_difficulty",
    "breaks_taken",
    "distractions"
]

X = data[features]
y = data["productivity_score"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Create and train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Model evaluation
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Save trained model
model_dir = BASE_DIR / "model"
model_dir.mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2
    },
    model_dir / "productivity_model.pkl"
)

# Display evaluation results
print("\n===================================")
print("  FOCUSFLOW LINEAR REGRESSION")
print("===================================")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.3f}")
print("\nModel saved successfully!")

# Plot 1: Actual vs Predicted values
plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions, alpha=0.7, label="Predictions")

minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Ideal prediction line"
)

plt.xlabel("Actual Productivity Score")
plt.ylabel("Predicted Productivity Score")
plt.title("Linear Regression: Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot 2: Residual plot
residuals = y_test - predictions

plt.figure(figsize=(8, 5))
plt.scatter(predictions, residuals, alpha=0.7)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Productivity Score")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid(True)
plt.tight_layout()
plt.show()

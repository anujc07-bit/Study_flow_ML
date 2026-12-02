
import pandas as pd
import numpy as np
from pathlib import Path

# Generate reproducible sample data
np.random.seed(42)

n = 600

sleep = np.round(np.random.uniform(3.5, 10, n), 1)
study = np.round(np.random.uniform(0.5, 10, n), 1)
mobile = np.round(np.random.uniform(0, 5, n), 1)

energy = np.random.randint(1, 11, n)
difficulty = np.random.randint(1, 6, n)
breaks = np.random.randint(0, 8, n)
distractions = np.random.randint(0, 11, n)

# Generate productivity-related scores
sleep_score = 100 - np.abs(sleep - 8) * 12
study_score = 100 - np.abs(study - 5) * 7
mobile_score = 100 - mobile * 10
energy_score = energy * 10
break_score = 100 - np.abs(breaks - 3) * 8
distraction_score = 100 - distractions * 7

# Calculate target productivity score
productivity = (
    0.18 * sleep_score +
    0.18 * study_score +
    0.14 * mobile_score +
    0.18 * energy_score +
    0.08 * break_score +
    0.18 * distraction_score +
    (3 - difficulty) * 2 +
    np.random.normal(0, 7, n)
)

productivity = np.clip(productivity, 0, 100)
productivity = np.round(productivity, 1)

# Create dataset
data = pd.DataFrame({
    "sleep_hours": sleep,
    "study_hours": study,
    "mobile_usage_hours": mobile,
    "energy_level": energy,
    "subject_difficulty": difficulty,
    "breaks_taken": breaks,
    "distractions": distractions,
    "productivity_score": productivity
})

# Save CSV file
folder = Path("dataset")
folder.mkdir(exist_ok=True)

data.to_csv(folder / "study_data.csv", index=False)

print("====================================")
print("     FOCUSFLOW DATASET CREATED")
print("====================================")
print("Total records:", len(data))
print("Total columns:", len(data.columns))
print("\nDataset preview:")
print(data.head())
print("\nDataset saved successfully!")


from pathlib import Path

import pandas as pd

from src.services.prediction_service import (
    predict_emissions,
    get_prediction_summary
)


# Load the audited dataset
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "experiment_b_audited_records.csv"
)

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)


# Select model input features
sample_data = df.head(10).copy()

# Generate predictions
results = predict_emissions(sample_data)

print("\nPREDICTION RESULTS")
print("------------------")

print(
    results[
        [
            "plant",
            "department",
            "predicted_emissions_kgco2e"
        ]
    ].to_string(index=False)
)


# Generate summary
summary = get_prediction_summary(results)

print("\nPREDICTION SUMMARY")
print("------------------")

for key, value in summary.items():
    print(f"{key}: {value}")

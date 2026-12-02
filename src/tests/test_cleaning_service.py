
from pathlib import Path
import pandas as pd

from src.services.cleaning_service import clean_dataset
from src.services.cleaning_service import validate_cleaned_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "manufacturing_co2_synthetic_dirty.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "manufacturing_co2_cleaned.csv"
)


# Load original dataset
df = pd.read_csv(DATA_PATH)

print("Original dataset:", df.shape)

# Run cleaning pipeline
cleaned_df, summary = clean_dataset(df)

# Save cleaned dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
cleaned_df.to_csv(OUTPUT_PATH, index=False)

print("\nCLEANING SUMMARY")
print("----------------")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nFinal dataset shape:", cleaned_df.shape)
print("Cleaned dataset saved:", OUTPUT_PATH)

print("\nDATASET VALIDATION")
print("------------------")

validation = validate_cleaned_dataset(cleaned_df)

for key, value in validation.items():
    print(f"{key}: {value}")

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.models.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" /
    "manufacturing_co2_synthetic_dirty.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "linear_regression_pipeline.joblib"
)


# --------------------------------------------------
# 2. DEFINE FEATURES AND TARGET
# --------------------------------------------------

numerical_features = [
    "production_volume_units",
    "rated_capacity_units",
    "machine_utilization_pct",
    "electricity_consumption_kwh",
    "renewable_electricity_share_pct",
    "grid_emission_factor_kgco2e_per_kwh",
    "natural_gas_consumption_m3",
    "diesel_consumption_litres",
    "lpg_consumption_kg",
    "biomass_consumption_kg",
    "refrigerant_leakage_kg",
    "refrigerant_gwp",
    "water_consumption_m3",
    "waste_generated_kg",
    "waste_recycled_pct",
    "raw_material_input_tonnes",
    "inbound_freight_tonne_km",
    "outbound_freight_tonne_km",
    "employee_commute_km_total",
    "employee_count",
    "business_travel_km"
]

categorical_features = [
    "plant",
    "department",
    "production_line",
    "product_type",
    "shift",
    "primary_fuel",
    "main_raw_material"
]

target = "total_emissions_kgco2e"


# --------------------------------------------------
# 3. LOAD RAW DATA
# --------------------------------------------------

df = pd.read_csv(RAW_DATA_PATH)

print("Original dataset shape:", df.shape)


# --------------------------------------------------
# 4. BASIC DETERMINISTIC CLEANING
# --------------------------------------------------

# Remove exact duplicate rows
df = df.drop_duplicates()

# Convert electricity consumption to numeric
df["electricity_consumption_kwh"] = pd.to_numeric(
    df["electricity_consumption_kwh"],
    errors="coerce"
)

# Apply the agreed absolute-value rule to negative readings
non_negative_columns = [
    "electricity_consumption_kwh",
    "natural_gas_consumption_m3",
    "water_consumption_m3",
    "waste_generated_kg"
]

for column in non_negative_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce").abs()


# --------------------------------------------------
# 5. PARSE DATES
# --------------------------------------------------

# The dataset contains ISO dates and slash-separated dates.
# We assume slash-separated dates use DD/MM/YYYY.
date_values = df["date"].astype("string").str.strip()

parsed_dates = pd.Series(
    pd.NaT,
    index=df.index,
    dtype="datetime64[ns]"
)

iso_mask = date_values.str.match(
    r"^\d{4}-\d{2}-\d{2}$",
    na=False
)

slash_mask = date_values.str.match(
    r"^\d{1,2}/\d{1,2}/\d{4}$",
    na=False
)

parsed_dates.loc[iso_mask] = pd.to_datetime(
    date_values.loc[iso_mask],
    format="%Y-%m-%d",
    errors="coerce"
)

parsed_dates.loc[slash_mask] = pd.to_datetime(
    date_values.loc[slash_mask],
    format="%d/%m/%Y",
    errors="coerce"
)

df["date"] = parsed_dates

# Rows without a valid date cannot be used in a chronological split
df = df.dropna(subset=["date"])

# The target must be available for supervised training
df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target])

print("Dataset after deterministic cleaning:", df.shape)


# --------------------------------------------------
# 6. SELECT MODEL FEATURES
# --------------------------------------------------

all_features = numerical_features + categorical_features

required_columns = all_features + [target, "date"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

X = df[all_features].copy()
y = df[target].copy()


# --------------------------------------------------
# 7. CHRONOLOGICAL TRAIN / TEST SPLIT
# --------------------------------------------------

# Split using unique dates so the same date cannot
# appear in both training and testing data.

unique_dates = np.sort(df["date"].unique())

split_index = int(len(unique_dates) * 0.80)
split_date = unique_dates[split_index]

train_mask = df["date"] < split_date
test_mask = df["date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training ends:", df.loc[train_mask, "date"].max())
print("Testing starts:", df.loc[test_mask, "date"].min())


# --------------------------------------------------
# 8. CREATE THE PREPROCESSING PIPELINE
# --------------------------------------------------

preprocessor = create_preprocessor(
    numerical_features=numerical_features,
    categorical_features=categorical_features
)


# --------------------------------------------------
# 9. CREATE THE MACHINE LEARNING PIPELINE
# --------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)


# --------------------------------------------------
# 10. TRAIN THE MODEL
# --------------------------------------------------

model.fit(X_train, y_train)

print("\nModel training completed.")


# --------------------------------------------------
# 11. MAKE PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)


# --------------------------------------------------
# 11A. SAVE ACTUAL VS PREDICTED RESULTS
# --------------------------------------------------

# 11A. DETAILED PREDICTION ANALYSIS

results = X_test.copy()

results["actual_emissions"] = y_test.values
results["predicted_emissions"] = predictions

results["error"] = (
    results["actual_emissions"] -
    results["predicted_emissions"]
)

results["absolute_error"] = results["error"].abs()

results["percentage_error"] = (
    results["absolute_error"] /
    results["actual_emissions"].abs().replace(0, np.nan)
) * 100

worst_predictions = results.sort_values(
    by="absolute_error",
    ascending=False
).head(10)

print("\n10 WORST PREDICTIONS WITH ORIGINAL FEATURES")
print("------------------------------------------")

print(
    worst_predictions[
        [
            "plant",
            "department",
            "production_volume_units",
            "electricity_consumption_kwh",
            "natural_gas_consumption_m3",
            "actual_emissions",
            "predicted_emissions",
            "absolute_error"
        ]
    ].to_string(index=False)
)

results_path = (
    PROJECT_ROOT / "data" / "processed" /
    "prediction_comparison.csv"
)

results.to_csv(results_path, index=False)

print("\nDetailed prediction report saved:", results_path)


# Save all input features for detailed investigation

worst_records_path = (
    PROJECT_ROOT / "data" / "processed" /
    "worst_prediction_records.csv"
)

worst_predictions.to_csv(
    worst_records_path,
    index=False
)

print(
    "\nComplete worst-record details saved to:",
    worst_records_path
)

# --------------------------------------------------
# 12. EVALUATE THE MODEL
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nLINEAR REGRESSION RESULTS")
print("-------------------------")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")


# --------------------------------------------------
# 13. COMPARE AGAINST A BASELINE
# --------------------------------------------------

baseline = DummyRegressor(strategy="mean")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)

print("\nBASELINE RESULTS")
print("----------------")
print(f"MAE:  {baseline_mae:.2f}")
print(f"RMSE: {baseline_rmse:.2f}")
print(f"R2:   {baseline_r2:.4f}")


# --------------------------------------------------
# 14. SAVE THE COMPLETE MODEL
# --------------------------------------------------

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_PATH)

print("\nComplete model saved to:", MODEL_PATH)

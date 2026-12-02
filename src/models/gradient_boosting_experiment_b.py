
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.models.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "experiment_b_audited_records.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "gradient_boosting_experiment_b.joblib"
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

df = df.drop_duplicates()

non_negative_columns = [
    "electricity_consumption_kwh",
    "natural_gas_consumption_m3",
    "water_consumption_m3",
    "waste_generated_kg"
]

for column in non_negative_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    ).abs()


# --------------------------------------------------
# 5. PARSE DATES
# --------------------------------------------------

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

df = df.dropna(subset=["date"])

df[target] = pd.to_numeric(
    df[target],
    errors="coerce"
)

df = df.dropna(subset=[target])

print("Dataset after cleaning:", df.shape)


# --------------------------------------------------
# 6. SELECT FEATURES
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
# 8. PREPROCESSING
# --------------------------------------------------

preprocessor = create_preprocessor(
    numerical_features=numerical_features,
    categorical_features=categorical_features
)


# --------------------------------------------------
# 9. RANDOM FOREST MODEL
# --------------------------------------------------

gradient_boosting = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    loss="squared_error",
    random_state=42
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", gradient_boosting)
    ]
)


# --------------------------------------------------
# 10. TRAIN
# --------------------------------------------------

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training completed.")


# --------------------------------------------------
# 11. PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)


# --------------------------------------------------
# 12. EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nGradient Boosting RESULTS")
print("---------------------")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")


# --------------------------------------------------
# 13. SAVE PREDICTIONS
# --------------------------------------------------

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

results_path = (
    PROJECT_ROOT / "data" / "processed" /
    "gradient_boosting_experiment_b_predictions.csv"
)

results_path.parent.mkdir(parents=True, exist_ok=True)

results.to_csv(results_path, index=False)

print("\nPrediction report saved:", results_path)


# --------------------------------------------------
# 14. SAVE MODEL
# --------------------------------------------------

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_PATH)

print("\nGradient Boosting model saved:", MODEL_PATH)

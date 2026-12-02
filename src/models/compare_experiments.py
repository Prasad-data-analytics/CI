
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline

from src.models.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"

MODEL_PATH = PROJECT_ROOT / "models"

EXPERIMENT_A_PATH = DATA_PATH / "experiment_a_all_records.csv"
EXPERIMENT_B_PATH = DATA_PATH / "experiment_b_audited_records.csv"


# --------------------------------------------------
# 2. FEATURES AND TARGET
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

all_features = numerical_features + categorical_features

target = "total_emissions_kgco2e"


# --------------------------------------------------
# 3. LOAD AND PREPARE DATA
# --------------------------------------------------

def load_experiment(path):

    df = pd.read_csv(path)

    # Remove exact duplicates
    df = df.drop_duplicates()

    # Apply the same deterministic cleaning as before
    non_negative_columns = [
        "electricity_consumption_kwh",
        "natural_gas_consumption_m3",
        "water_consumption_m3",
        "waste_generated_kg"
    ]

    for column in non_negative_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        ).abs()

    # Parse dates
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
        df[target], errors="coerce"
    )

    df = df.dropna(subset=[target])

    return df


# --------------------------------------------------
# 4. LOAD BOTH EXPERIMENTS
# --------------------------------------------------

experiment_a = load_experiment(EXPERIMENT_A_PATH)
experiment_b = load_experiment(EXPERIMENT_B_PATH)

print("EXPERIMENT DATA")
print("----------------")
print("A records:", len(experiment_a))
print("B records:", len(experiment_b))


# --------------------------------------------------
# 5. CREATE ONE SHARED DATE SPLIT
# --------------------------------------------------

# Use Experiment A to establish the date boundary.
# Apply that same boundary to both experiments.

unique_dates = np.sort(experiment_a["date"].unique())

split_index = int(len(unique_dates) * 0.80)

split_date = unique_dates[split_index]

print("\nSHARED CHRONOLOGICAL SPLIT")
print("--------------------------")
print("Split date:", split_date)


# --------------------------------------------------
# 6. TRAIN AND EVALUATE FUNCTION
# --------------------------------------------------

def train_and_evaluate(df, experiment_name):

    train_mask = df["date"] < split_date
    test_mask = df["date"] >= split_date

    X = df[all_features].copy()
    y = df[target].copy()

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    # Create preprocessing separately for each experiment
    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression())
        ]
    )

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    # Save the individual model
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    model_file = (
        MODEL_PATH /
        f"linear_regression_{experiment_name.lower()}.joblib"
    )

    joblib.dump(model, model_file)

    print(f"\n{experiment_name} RESULTS")
    print("--------------------------")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

    return {
        "experiment": experiment_name,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# --------------------------------------------------
# 7. RUN BOTH EXPERIMENTS
# --------------------------------------------------

results_a = train_and_evaluate(
    experiment_a,
    "Experiment_A"
)

results_b = train_and_evaluate(
    experiment_b,
    "Experiment_B"
)


# --------------------------------------------------
# 8. COMPARE RESULTS
# --------------------------------------------------

comparison = pd.DataFrame([
    results_a,
    results_b
])

print("\nFINAL EXPERIMENT COMPARISON")
print("---------------------------")
print(comparison.to_string(index=False))

comparison.to_csv(
    DATA_PATH / "experiment_comparison.csv",
    index=False
)

print("\nComparison saved successfully.")

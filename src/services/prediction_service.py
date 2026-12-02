
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tuned_gradient_boosting_experiment_b.joblib"
)

TARGET_COLUMN = "total_emissions_kgco2e"
PREDICTION_COLUMN = "predicted_emissions_kgco2e"
FINAL_COLUMN = "final_emissions_kgco2e"


# ==================================================
# 2. MODEL FEATURES
# ==================================================

NUMERICAL_FEATURES = [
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

CATEGORICAL_FEATURES = [
    "plant",
    "department",
    "production_line",
    "product_type",
    "shift",
    "primary_fuel",
    "main_raw_material"
]

REQUIRED_FEATURES = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)


# ==================================================
# 3. LOAD MODEL
# ==================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# ==================================================
# 4. VALIDATE UPLOADED DATA
# ==================================================

def validate_input(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    missing_columns = [
        column
        for column in REQUIRED_FEATURES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required model features are missing: {missing_columns}"
        )

    model_input = df[REQUIRED_FEATURES].copy()

    # Numerical feature conversion
    for column in NUMERICAL_FEATURES:

        model_input[column] = pd.to_numeric(
            model_input[column],
            errors="coerce"
        )

        if model_input[column].isna().all():
            raise ValueError(
                f"Column '{column}' contains no valid numeric values."
            )

    # Categorical feature conversion
    for column in CATEGORICAL_FEATURES:

        model_input[column] = (
            model_input[column]
            .astype("object")
            .where(model_input[column].notna(), np.nan)
        )

        if model_input[column].isna().all():
            raise ValueError(
                f"Column '{column}' contains no valid categorical values."
            )

    return model_input


# ==================================================
# 5. PREDICT EMISSIONS
# ==================================================

def predict_emissions(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    # Preserve original dataset
    results = df.copy()

    # Read actual emissions
    if TARGET_COLUMN in results.columns:

        actual_values = pd.to_numeric(
            results[TARGET_COLUMN],
            errors="coerce"
        )

        actual_values = actual_values.where(
            np.isfinite(actual_values),
            np.nan
        )

    else:

        actual_values = pd.Series(
            np.nan,
            index=results.index,
            dtype=float
        )

    # Identify records requiring actual emissions
    missing_mask = actual_values.isna()

    # Validate all model features
    model_input = validate_input(results)

    # Load trained model
    model = load_model()

    # Generate predictions for ALL records.
    # This enables comparison against existing actual values.
    predictions = model.predict(model_input)

    results[PREDICTION_COLUMN] = predictions

    # Preserve actual emissions values
    results[TARGET_COLUMN] = actual_values

    # Use actual emissions when available.
    # Otherwise use model predictions.
    results[FINAL_COLUMN] = (
        actual_values.combine_first(
            results[PREDICTION_COLUMN]
        )
    )

    # Track source of final emissions value
    results["emissions_source"] = np.where(
        actual_values.notna(),
        "Actual",
        "Predicted"
    )

    return results


# ==================================================
# 6. GENERATE PREDICTION SUMMARY
# ==================================================

def get_prediction_summary(results):

    if FINAL_COLUMN not in results.columns:
        raise ValueError(
            "Run predict_emissions() before generating summary."
        )

    final_values = results[FINAL_COLUMN]

    return {
        "total_records": len(results),

        "actual_records": int(
            (results["emissions_source"] == "Actual").sum()
        ),

        "predicted_records": int(
            (results["emissions_source"] == "Predicted").sum()
        ),

        "total_emissions": float(
            final_values.sum()
        ),

        "average_emissions": float(
            final_values.mean()
        ),

        "minimum_emissions": float(
            final_values.min()
        ),

        "maximum_emissions": float(
            final_values.max()
        )
    }

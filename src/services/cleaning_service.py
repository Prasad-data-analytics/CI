
import pandas as pd
import numpy as np


# ==================================================
# 1. CONFIGURATION
# ==================================================

TARGET_COLUMN = "total_emissions_kgco2e"
DATE_COLUMN = "date"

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


# ==================================================
# 2. DATA QUALITY ASSESSMENT
# ==================================================

def assess_data_quality(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing = df.isnull().sum()

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    negative_values = {
        column: int((df[column] < 0).sum())
        for column in numeric_columns
        if (df[column] < 0).any()
    }

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "total_missing_values": int(missing.sum()),
        "missing_values": {
            column: int(count)
            for column, count in missing.items()
            if count > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_values": negative_values
    }


# ==================================================
# 3. REMOVE DUPLICATES
# ==================================================

def remove_duplicates(df):

    cleaned_df = df.drop_duplicates().copy()

    removed_count = len(df) - len(cleaned_df)

    return cleaned_df, removed_count


# ==================================================
# 4. CONVERT NUMERICAL FEATURES
# ==================================================

def convert_numeric_columns(df):

    cleaned_df = df.copy()

    for column in NUMERICAL_FEATURES:

        if column in cleaned_df.columns:

            cleaned_df[column] = pd.to_numeric(
                cleaned_df[column],
                errors="coerce"
            )

    # Preserve target values without imputing them
    if TARGET_COLUMN in cleaned_df.columns:

        cleaned_df[TARGET_COLUMN] = pd.to_numeric(
            cleaned_df[TARGET_COLUMN],
            errors="coerce"
        )

    return cleaned_df


# ==================================================
# 5. IDENTIFY NEGATIVE VALUES
# ==================================================

def identify_negative_values(df):

    negative_report = {}

    for column in NUMERICAL_FEATURES:

        if column in df.columns:

            count = int((df[column] < 0).sum())

            if count > 0:
                negative_report[column] = count

    return negative_report


# ==================================================
# 6. PARSE DATES
# ==================================================

def parse_dates(df):

    cleaned_df = df.copy()

    if DATE_COLUMN not in cleaned_df.columns:
        return cleaned_df

    date_values = cleaned_df[DATE_COLUMN].astype("string")

    parsed_dates = pd.to_datetime(
        date_values,
        format="mixed",
        errors="coerce"
    )

    slash_mask = (
        date_values.str.contains("/", na=False)
        & parsed_dates.isna()
    )

    parsed_dates.loc[slash_mask] = pd.to_datetime(
        date_values.loc[slash_mask],
        format="%d/%m/%Y",
        errors="coerce"
    )

    cleaned_df[DATE_COLUMN] = parsed_dates

    return cleaned_df


# ==================================================
# 7. HANDLE MISSING FEATURE VALUES
# ==================================================

def handle_missing_values(df):

    cleaned_df = df.copy()

    # Impute numerical model features
    for column in NUMERICAL_FEATURES:

        if column in cleaned_df.columns:

            median_value = cleaned_df[column].median()

            if pd.notna(median_value):

                cleaned_df[column] = cleaned_df[column].fillna(
                    median_value
                )

    # Impute categorical model features
    for column in CATEGORICAL_FEATURES:

        if column in cleaned_df.columns:

            mode_values = cleaned_df[column].mode(
                dropna=True
            )

            if not mode_values.empty:

                cleaned_df[column] = cleaned_df[column].fillna(
                    mode_values.iloc[0]
                )

    # IMPORTANT:
    # Never impute the target column.
    # Missing actual emissions must remain missing.

    return cleaned_df


# ==================================================
# 8. COMPLETE DATA CLEANING
# ==================================================

def clean_dataset(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    original_rows = len(df)

    initial_quality = assess_data_quality(df)

    # Record target missing values before cleaning
    if TARGET_COLUMN in df.columns:

        original_target_missing = int(
            pd.to_numeric(
                df[TARGET_COLUMN],
                errors="coerce"
            ).isna().sum()
        )

    else:

        original_target_missing = None

    # Step 1: Remove duplicates
    cleaned_df, duplicates_removed = remove_duplicates(df)

    # Step 2: Convert numerical features
    cleaned_df = convert_numeric_columns(cleaned_df)

    # Step 3: Identify negative values
    negative_report = identify_negative_values(cleaned_df)

    # Step 4: Parse dates
    cleaned_df = parse_dates(cleaned_df)

    # Step 5: Remove invalid dates
    invalid_dates_removed = 0

    if DATE_COLUMN in cleaned_df.columns:

        valid_dates = cleaned_df[DATE_COLUMN].notna()

        invalid_dates_removed = int(
            (~valid_dates).sum()
        )

        cleaned_df = cleaned_df.loc[valid_dates].copy()

    # Step 6: Impute model features only
    cleaned_df = handle_missing_values(cleaned_df)

    # Step 7: Assess final quality
    final_quality = assess_data_quality(cleaned_df)

    # Target missing values after cleaning
    if TARGET_COLUMN in cleaned_df.columns:

        target_missing_after = int(
            cleaned_df[TARGET_COLUMN].isna().sum()
        )

    else:

        target_missing_after = None

    summary = {
        "original_rows": original_rows,
        "final_rows": len(cleaned_df),
        "duplicates_removed": duplicates_removed,
        "invalid_dates_removed": invalid_dates_removed,
        "negative_values_for_review": negative_report,
        "missing_values_before": initial_quality[
            "total_missing_values"
        ],
        "missing_values_after": final_quality[
            "total_missing_values"
        ],
        "remaining_missing_values": final_quality[
            "missing_values"
        ],
        "target_missing_before": original_target_missing,
        "target_missing_after": target_missing_after
    }

    return cleaned_df, summary


# ==================================================
# 9. VALIDATE CLEANED DATASET
# ==================================================

def validate_cleaned_dataset(df):

    required_features = (
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    )

    missing_columns = [
        column
        for column in required_features
        if column not in df.columns
    ]

    if missing_columns:

        return {
            "valid": False,
            "message": "Required model features are missing.",
            "missing_columns": missing_columns
        }

    missing_feature_values = {
        column: int(df[column].isna().sum())
        for column in required_features
        if df[column].isna().any()
    }

    invalid_numeric_columns = []

    for column in NUMERICAL_FEATURES:

        if not pd.api.types.is_numeric_dtype(df[column]):
            invalid_numeric_columns.append(column)

    # Target is optional for prediction.
    # Missing target values are allowed.
    target_missing = None

    if TARGET_COLUMN in df.columns:

        target_values = pd.to_numeric(
            df[TARGET_COLUMN],
            errors="coerce"
        )

        target_missing = int(target_values.isna().sum())

        invalid_target_values = int(
            (
                target_values.notna()
                & ~np.isfinite(target_values)
            ).sum()
        )

    else:

        invalid_target_values = 0

    is_valid = (
        not missing_feature_values
        and not invalid_numeric_columns
        and invalid_target_values == 0
    )

    return {
        "valid": is_valid,
        "total_rows": len(df),
        "required_features": len(required_features),
        "target_column": TARGET_COLUMN,
        "target_missing_values": target_missing,
        "missing_feature_values": missing_feature_values,
        "invalid_numeric_columns": invalid_numeric_columns,
        "invalid_target_values": invalid_target_values,
        "message": (
            "Dataset is ready for prediction."
            if is_valid
            else "Dataset requires further validation."
        )
    }

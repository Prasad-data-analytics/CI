
import pandas as pd
import numpy as np


# ==================================================
# 1. CONFIGURATION
# ==================================================

EMISSIONS_COLUMN = "final_emissions_kgco2e"

SUPPORTED_GROUP_COLUMNS = [
    "plant",
    "department",
    "production_line",
    "product_type",
    "shift",
    "primary_fuel",
    "main_raw_material"
]


# ==================================================
# 2. VALIDATE ANALYTICS INPUT
# ==================================================

def validate_analytics_input(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if EMISSIONS_COLUMN not in df.columns:
        raise ValueError(
            f"Missing required column: {EMISSIONS_COLUMN}. "
            "Run the prediction service first."
        )

    return df.copy()


# ==================================================
# 3. EMISSIONS BY CATEGORY
# ==================================================

def get_emissions_by_category(
    df,
    category_column,
    emissions_column=EMISSIONS_COLUMN
):

    df = validate_analytics_input(df)

    if category_column not in SUPPORTED_GROUP_COLUMNS:
        raise ValueError(
            f"Unsupported category: {category_column}"
        )

    if category_column not in df.columns:
        raise ValueError(
            f"Column not found: {category_column}"
        )

    data = df[
        [category_column, emissions_column]
    ].copy()

    data[emissions_column] = pd.to_numeric(
        data[emissions_column],
        errors="coerce"
    )

    data[emissions_column] = data[
        emissions_column
    ].replace([np.inf, -np.inf], np.nan)

    data = data.dropna(
        subset=[category_column, emissions_column]
    )

    if data.empty:
        raise ValueError(
            "No valid emissions data available for analysis."
        )

    result = (
        data.groupby(category_column)[emissions_column]
        .agg(
            total_emissions="sum",
            average_emissions="mean",
            record_count="count"
        )
        .reset_index()
        .sort_values(
            by="total_emissions",
            ascending=False
        )
    )

    return result.reset_index(drop=True)


# ==================================================
# 4. TOP EMITTING CATEGORIES
# ==================================================

def get_top_emitters(
    df,
    category_column="plant",
    top_n=5
):

    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    result = get_emissions_by_category(
        df,
        category_column
    )

    return result.head(top_n)


# ==================================================
# 5. OVERALL EMISSIONS SUMMARY
# ==================================================

def get_emissions_summary(df):

    df = validate_analytics_input(df)

    emissions = pd.to_numeric(
        df[EMISSIONS_COLUMN],
        errors="coerce"
    )

    emissions = emissions.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if emissions.empty:
        raise ValueError(
            "No valid emissions values available."
        )

    return {
        "total_records": len(df),
        "valid_emissions_records": len(emissions),
        "total_emissions": float(emissions.sum()),
        "average_emissions": float(emissions.mean()),
        "minimum_emissions": float(emissions.min()),
        "maximum_emissions": float(emissions.max())
    }

def get_monthly_emissions(
    df,
    plant=None,
    date_column="date",
    emissions_column=EMISSIONS_COLUMN
):

    df = validate_analytics_input(df)

    if date_column not in df.columns:
        raise ValueError(
            f"Date column not found: {date_column}"
        )

    data = df[
        [date_column, emissions_column]
    ].copy()

    if plant is not None:
        if "plant" not in df.columns:
            raise ValueError("Plant column not found.")

        data["plant"] = df["plant"]

        data = data[
            data["plant"].astype(str).str.casefold()
            == plant.casefold()
        ]

    data[date_column] = pd.to_datetime(
        data[date_column],
        errors="coerce"
    )

    data[emissions_column] = pd.to_numeric(
        data[emissions_column],
        errors="coerce"
    )

    data[emissions_column] = data[
        emissions_column
    ].replace([np.inf, -np.inf], np.nan)

    data = data.dropna(
        subset=[date_column, emissions_column]
    )

    if data.empty:
        raise ValueError(
            "No valid monthly emissions data available."
        )

    data["month"] = (
        data[date_column].dt.to_period("M")
    )

    result = (
        data.groupby("month")[emissions_column]
        .sum()
        .reset_index()
    )

    result["month"] = (
        result["month"].astype(str)
    )

    result = result.rename(
        columns={
            emissions_column: "total_emissions"
        }
    )

    return result

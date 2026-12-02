
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" /
    "manufacturing_co2_synthetic_dirty.csv"
)

df = pd.read_csv(DATA_PATH)

# Preserve the original row identity across experiments
df["_source_row_id"] = range(len(df))

# Convert relevant columns to numeric
numeric_columns = [
    "electricity_consumption_kwh",
    "renewable_electricity_share_pct",
    "grid_emission_factor_kgco2e_per_kwh",
    "scope2_purchased_electricity_kgco2e",
    "scope1_total_kgco2e",
    "scope2_total_kgco2e",
    "scope3_total_kgco2e",
    "total_emissions_kgco2e"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# --------------------------------------------------
# 1. CHECK SCOPE 2 CALCULATION
# --------------------------------------------------

df["calculated_scope2"] = (
    df["electricity_consumption_kwh"]
    * df["grid_emission_factor_kgco2e_per_kwh"]
    * (1 - df["renewable_electricity_share_pct"] / 100)
)

df["scope2_difference"] = (
    df["scope2_purchased_electricity_kgco2e"]
    - df["calculated_scope2"]
).abs()

print("\nSCOPE 2 CONSISTENCY")
print("-------------------")

print(
    "Average difference:",
    round(df["scope2_difference"].mean(), 2)
)

print(
    "Maximum difference:",
    round(df["scope2_difference"].max(), 2)
)


# --------------------------------------------------
# 2. CHECK TOTAL EMISSIONS CALCULATION
# --------------------------------------------------

df["calculated_total"] = (
    df["scope1_total_kgco2e"]
    + df["scope2_total_kgco2e"]
    + df["scope3_total_kgco2e"]
)

df["total_difference"] = (
    df["total_emissions_kgco2e"]
    - df["calculated_total"]
).abs()

print("\nTOTAL EMISSIONS CONSISTENCY")
print("---------------------------")

print(
    "Average difference:",
    round(df["total_difference"].mean(), 2)
)

print(
    "Maximum difference:",
    round(df["total_difference"].max(), 2)
)


# --------------------------------------------------
# 3. SHOW RECORDS WITH LARGEST DIFFERENCES
# --------------------------------------------------

print("\nTOP 10 SCOPE 2 DIFFERENCES")
print("--------------------------")

scope2_columns = [
    "electricity_consumption_kwh",
    "renewable_electricity_share_pct",
    "grid_emission_factor_kgco2e_per_kwh",
    "scope2_purchased_electricity_kgco2e",
    "calculated_scope2",
    "scope2_difference"
]

print(
    df.nlargest(10, "scope2_difference")[
        scope2_columns
    ].to_string(index=False)
)


print("\nTOP 10 TOTAL EMISSIONS DIFFERENCES")
print("----------------------------------")

total_columns = [
    "scope1_total_kgco2e",
    "scope2_total_kgco2e",
    "scope3_total_kgco2e",
    "total_emissions_kgco2e",
    "calculated_total",
    "total_difference"
]

print(
    df.nlargest(10, "total_difference")[
        total_columns
    ].to_string(index=False)
)


# --------------------------------------------------
# 4. COUNT RECORDS WITH SCOPE 2 DISCREPANCIES
# --------------------------------------------------

print("\nSCOPE 2 DISCREPANCY COUNTS")
print("--------------------------")

for threshold in [1, 10, 100, 500, 1000]:
    count = (df["scope2_difference"] > threshold).sum()

    percentage = (count / len(df)) * 100

    print(
        f"Difference > {threshold:>4} kgCO2e: "
        f"{count} records ({percentage:.2f}%)"
    )


# --------------------------------------------------
# 5. COUNT TOTAL EMISSIONS DISCREPANCIES
# --------------------------------------------------

print("\nTOTAL EMISSIONS DISCREPANCY COUNTS")
print("----------------------------------")

for threshold in [1, 10, 25, 50, 100]:
    count = (df["total_difference"] > threshold).sum()

    percentage = (count / len(df)) * 100

    print(
        f"Difference > {threshold:>4} kgCO2e: "
        f"{count} records ({percentage:.2f}%)"
    )


# --------------------------------------------------
# 6. UNDERSTAND THE DISTRIBUTION
# --------------------------------------------------

print("\nSCOPE 2 DIFFERENCE PERCENTILES")
print("------------------------------")

print(
    df["scope2_difference"].quantile(
        [0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]
    )
)

print("\nTOTAL EMISSIONS DIFFERENCE PERCENTILES")
print("--------------------------------------")

print(
    df["total_difference"].quantile(
        [0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]
    )
)


# --------------------------------------------------
# 7. CREATE TWO EXPERIMENTAL DATASETS
# --------------------------------------------------

# Experiment A: Keep all original records
experiment_a = df.copy()

# Experiment B: Exclude significant Scope 2 discrepancies



# Experiment A: Keep all records
experiment_a = df.copy()

# Experiment B: Exclude only confirmed Scope 2 discrepancies
# Keep records where the calculation could not be performed.
experiment_b = df[
    df["scope2_difference"].isna()
    | (df["scope2_difference"] <= 1)
].copy()

# Count confirmed discrepancies and missing calculations
confirmed_invalid = (
    df["scope2_difference"] > 1
).sum()

missing_calculations = (
    df["scope2_difference"].isna()
).sum()

# Save both datasets
processed_path = PROJECT_ROOT / "data" / "processed"
processed_path.mkdir(parents=True, exist_ok=True)

experiment_a.to_csv(
    processed_path / "experiment_a_all_records.csv",
    index=False
)

experiment_b.to_csv(
    processed_path / "experiment_b_audited_records.csv",
    index=False
)

print("\nEXPERIMENT DATASETS")
print("-------------------")
print("Experiment A records:", len(experiment_a))
print("Experiment B records:", len(experiment_b))
print("Confirmed discrepancies:", confirmed_invalid)
print("Missing Scope 2 calculations:", missing_calculations)
print("Records excluded:", len(experiment_a) - len(experiment_b))


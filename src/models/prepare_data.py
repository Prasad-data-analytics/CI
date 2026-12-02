
import pandas as pd

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/manufacturing_co2_cleaned.csv"
)

# Convert date
df["date"] = pd.to_datetime(df["date"])

# Sort records chronologically
df = df.sort_values("date")

# Define target
target = "total_emissions_kgco2e"

# Define operational features
features = [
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

X = df[features]
y = df[target]

# Calculate 80% training boundary
split_index = int(len(df) * 0.80)

# Split chronologically
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training and testing split completed!")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nTraining date range:")
print(df["date"].iloc[0], "to", df["date"].iloc[split_index - 1])

print("\nTesting date range:")
print(df["date"].iloc[split_index], "to", df["date"].iloc[-1])

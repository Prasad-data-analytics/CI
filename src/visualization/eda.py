
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/manufacturing_co2_cleaned.csv"
)

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Display basic information
print("Dataset loaded for EDA")
print("Shape:", df.shape)

# Create emissions distribution histogram
plt.figure(figsize=(10, 5))

plt.hist(
    df["total_emissions_kgco2e"],
    bins=30,
    edgecolor="black"
)

plt.title("Distribution of Total CO2 Emissions")
plt.xlabel("Total Emissions (kgCO2e)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.show()


# Plant-wise average emissions
plant_emissions = (
    df.groupby("plant")["total_emissions_kgco2e"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage emissions by plant:")
print(plant_emissions)

# Visualize plant-wise average emissions
plt.figure(figsize=(10, 5))

plant_emissions.plot(
    kind="bar",
    edgecolor="black"
)

plt.title("Average CO2 Emissions by Manufacturing Plant")
plt.xlabel("Manufacturing Plant")
plt.ylabel("Average Emissions (kgCO2e)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()


print("\nPlant Performance Analysis:")

plant_analysis = df.groupby("plant").agg(
    Total_Emissions=(
        "total_emissions_kgco2e", "sum"
    ),
    Average_Emissions=(
        "total_emissions_kgco2e", "mean"
    ),
    Total_Production=(
        "production_volume_units", "sum"
    ),
    Record_Count=(
        "record_id", "count"
    )
)

plant_analysis["Emissions_Per_Unit"] = (
    plant_analysis["Total_Emissions"] /
    plant_analysis["Total_Production"]
)

print(plant_analysis.round(2))


# Correlation analysis

print("\nCorrelation Analysis:")

# Select numerical columns
numeric_df = df.select_dtypes(include="number")

# Exclude calculated emissions columns to avoid leakage
emission_columns = [
    col for col in numeric_df.columns
    if col.startswith("scope")
]

numeric_df = numeric_df.drop(
    columns=emission_columns
)

# Calculate correlation with target
correlations = numeric_df.corr()[
    "total_emissions_kgco2e"
].sort_values(ascending=False)

print("\nCorrelation with total CO2 emissions:")
print(correlations)

# Create correlation heatmap
plt.figure(figsize=(12, 8))

import seaborn as sns

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    annot=False,
    linewidths=0.3
)

plt.title("Correlation Heatmap - CO2 Dataset")
plt.tight_layout()
plt.show()

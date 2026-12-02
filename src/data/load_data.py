import pandas as pd

def load_dataset():
    file_path = r"C:\Users\hp\OneDrive\Desktop\Prasad\carbon-intelligence\data\raw\manufacturing_co2_synthetic_dirty.csv"

    df=pd.read_csv(file_path)

    return df

if __name__ == "__main__":
    df = load_dataset()

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    print("\nDataset information:")
    print(df.info())

    print("\nDataset description:")
    print(df.describe())

    print("\nMissing values in each column:")
    print(df.isnull().sum())


print("\nMissing value analysis:")

missing_analysis = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (df.isnull().sum() / len(df)) * 100
})

missing_analysis = missing_analysis[
    missing_analysis["Missing_Count"] > 0
]

print(missing_analysis.sort_values(
    by="Missing_Percentage",
    ascending=False
))


print("\nDuplicate analysis:")

duplicate_count = df.duplicated().sum()

print("Total duplicate rows:", duplicate_count)

print("\nDuplicate record IDs:")
print(df["record_id"].duplicated().sum())

print("Duplicate record IDs:", df["record_id"].duplicated().sum())


print("\nData type investigation:")

columns_to_check = [
    "electricity_consumption_kwh",
    "natural_gas_consumption_m3",
    "water_consumption_m3",
    "waste_generated_kg"
]

for column in columns_to_check:
    print(f"\nColumn: {column}")
    print("Data type:", df[column].dtype)
    print("Sample unique values:")
    print(df[column].unique()[:10])


print("\nConverting electricity column to numeric:")

df["electricity_consumption_kwh"] = pd.to_numeric(
    df["electricity_consumption_kwh"],
    errors="coerce"
)

print(
    "New data type:",
    df["electricity_consumption_kwh"].dtype
)

print("\nNegative value analysis:")

columns_to_check = [
    "electricity_consumption_kwh",
    "natural_gas_consumption_m3",
    "water_consumption_m3",
    "waste_generated_kg"
]

for column in columns_to_check:
    negative_count = (df[column] < 0).sum()
    print(f"{column}: {negative_count}")


print("\nInspecting negative records:")

for column in columns_to_check:
    print(f"\nNegative records for: {column}")

    negative_records = df[df[column] < 0]

    print(
        negative_records[
            ["record_id", "date", "plant", column]
        ].head(10)
    )


print("\nConverting negative values to positive...")

for column in columns_to_check:
    df[column] = df[column].abs()

print("\nNegative values after conversion:")

for column in columns_to_check:
    print(f"{column}: {(df[column] < 0).sum()}")

print("\nConversion completed!")


print("\nRemoving duplicate records...")

before_count = len(df)

df = df.drop_duplicates()

after_count = len(df)

print("Records before:", before_count)
print("Records after:", after_count)
print("Duplicates removed:", before_count - after_count)


print("\nHandling missing values...")

numerical_columns = [
    "electricity_consumption_kwh",
    "natural_gas_consumption_m3",
    "machine_utilization_pct",
    "waste_recycled_pct"
]

categorical_columns = [
    "department",
    "primary_fuel"
]

# Fill numerical missing values with median
for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())

# Fill categorical missing values with mode
for column in categorical_columns:
    df[column] = df[column].fillna(df[column].mode()[0])

# Remove records with missing dates
df = df.dropna(subset=["date"])

print("\nRemaining missing values:")
print(df.isnull().sum().sum())

print("\nFinal dataset shape:", df.shape)


print("\nDate investigation:")

print("Current data type:", df["date"].dtype)

print("\nFirst 10 date values:")
print(df["date"].head(10))

print("\nSample unique date values:")
print(df["date"].dropna().unique()[:15])


print("\nChecking date format consistency:")

iso_format = df["date"].str.match(
    r"^\d{4}-\d{2}-\d{2}$",
    na=False
)

print("ISO format dates:", iso_format.sum())

print("Other format dates:", (~iso_format).sum())

print("\nExamples of other formats:")
print(df.loc[~iso_format, "date"].head(15))


print("\nDate format analysis:")

slash_dates = df.loc[
    df["date"].str.contains("/", na=False),
    "date"
]

first_part = slash_dates.str.split("/").str[0].astype(int)
second_part = slash_dates.str.split("/").str[1].astype(int)

day_first = (first_part > 12).sum()
month_first = (second_part > 12).sum()

ambiguous = (
    (first_part <= 12) &
    (second_part <= 12)
).sum()

print("DD/MM/YYYY confirmed:", day_first)
print("MM/DD/YYYY confirmed:", month_first)
print("Ambiguous dates:", ambiguous)
print("Total slash-format dates:", len(slash_dates))


print("\nConverting dates...")

# Convert ISO dates
iso_mask = df["date"].str.match(
    r"^\d{4}-\d{2}-\d{2}$",
    na=False
)

df.loc[iso_mask, "date"] = pd.to_datetime(
    df.loc[iso_mask, "date"],
    format="%Y-%m-%d",
    errors="coerce"
).astype("string")

# Convert slash-format dates using DD/MM/YYYY
slash_mask = df["date"].str.contains("/", na=False)

df.loc[slash_mask, "date"] = pd.to_datetime(
    df.loc[slash_mask, "date"],
    format="%d/%m/%Y",
    errors="coerce"
).astype("string")

# Convert the entire column to datetime
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

print("Date conversion completed!")
print("Date data type:", df["date"].dtype)
print("Invalid dates:", df["date"].isna().sum())


import os

# Create processed folder if it does not exist
os.makedirs("data/processed", exist_ok=True)

# Save cleaned dataset
output_path = "data/processed/manufacturing_co2_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("File location:", output_path)
print("Final dataset shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())

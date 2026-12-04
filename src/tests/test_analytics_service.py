
import pandas as pd

from src.services.analytics_service import (
    get_emissions_by_category,
    get_top_emitters,
    get_emissions_summary
)

# Sample dataset for testing
df = pd.DataFrame({
    "plant": [
        "Plant A",
        "Plant A",
        "Plant B",
        "Plant B",
        "Plant C"
    ],
    "department": [
        "Production",
        "Packaging",
        "Production",
        "Assembly",
        "Production"
    ],
    "final_emissions_kgco2e": [
        1000,
        2000,
        3000,
        1500,
        4000
    ]
})

# Test 1: Emissions by plant
print("\n--- EMISSIONS BY PLANT ---")

plant_analysis = get_emissions_by_category(
    df,
    "plant"
)

print(plant_analysis)

# Test 2: Emissions by department
print("\n--- EMISSIONS BY DEPARTMENT ---")

department_analysis = get_emissions_by_category(
    df,
    "department"
)

print(department_analysis)

# Test 3: Top two emitting plants
print("\n--- TOP TWO PLANTS ---")

top_plants = get_top_emitters(
    df,
    category_column="plant",
    top_n=2
)

print(top_plants)

# Test 4: Overall summary
print("\n--- OVERALL SUMMARY ---")

summary = get_emissions_summary(df)

print(summary)


import pandas as pd

from src.services.analytics_service import (
    get_monthly_emissions
)

df = pd.DataFrame({
    "date": [
        "2026-01-10",
        "2026-01-20",
        "2026-02-10",
        "2026-02-20",
        "2026-03-10"
    ],
    "plant": [
        "Plant A",
        "Plant B",
        "Plant A",
        "Plant B",
        "Plant A"
    ],
    "final_emissions_kgco2e": [
        1000,
        2000,
        3000,
        1500,
        4000
    ]
})

print("\n--- ALL PLANTS: MONTHLY EMISSIONS ---")

monthly = get_monthly_emissions(df)
print(monthly)

print("\n--- PLANT A: MONTHLY EMISSIONS ---")

plant_a = get_monthly_emissions(
    df,
    plant="Plant A"
)
print(plant_a)

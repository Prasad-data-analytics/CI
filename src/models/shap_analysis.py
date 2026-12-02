
from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "tuned_gradient_boosting_experiment_b.joblib"
)

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "experiment_b_audited_records.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


# --------------------------------------------------
# 2. LOAD MODEL AND DATA
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

df = pd.read_csv(DATA_PATH)

print("Model and dataset loaded.")


# --------------------------------------------------
# 3. PREPARE FEATURES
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

X = df[all_features].copy()


# --------------------------------------------------
# 4. SELECT A SAMPLE
# --------------------------------------------------

# Use a reproducible sample to reduce SHAP computation time.

X_sample = X.sample(
    n=min(500, len(X)),
    random_state=42
)


# --------------------------------------------------
# 5. TRANSFORM FEATURES
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]

X_transformed = preprocessor.transform(X_sample)

feature_names = preprocessor.get_feature_names_out()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names,
    index=X_sample.index
)

print("Features transformed:", X_transformed_df.shape)


# --------------------------------------------------
# 6. CREATE SHAP EXPLAINER
# --------------------------------------------------

regressor = model.named_steps["regressor"]

explainer = shap.TreeExplainer(regressor)

shap_values = explainer.shap_values(
    X_transformed_df
)

print("SHAP values calculated.")


# --------------------------------------------------
# 7. SHAP SUMMARY PLOT
# --------------------------------------------------

plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_transformed_df,
    max_display=20,
    show=False
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 8. SHAP BAR PLOT
# --------------------------------------------------

plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_transformed_df,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 9. SAVE SHAP VALUES
# --------------------------------------------------

shap_df = pd.DataFrame(
    shap_values,
    columns=feature_names,
    index=X_sample.index
)

shap_df.to_csv(
    OUTPUT_DIR / "shap_values.csv",
    index=True
)

print("\nSHAP analysis completed.")
print("SHAP plots and values saved.")

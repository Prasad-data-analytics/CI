
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.models.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "experiment_b_audited_records.csv"
)


# --------------------------------------------------
# 2. FEATURES AND TARGET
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

target = "total_emissions_kgco2e"


# --------------------------------------------------
# 3. LOAD AND CLEAN DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

df = df.drop_duplicates()

non_negative_columns = [
    "electricity_consumption_kwh",
    "natural_gas_consumption_m3",
    "water_consumption_m3",
    "waste_generated_kg"
]

for column in non_negative_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    ).abs()


# Parse dates using the same assumption as previous experiments

date_values = df["date"].astype("string").str.strip()

parsed_dates = pd.Series(
    pd.NaT,
    index=df.index,
    dtype="datetime64[ns]"
)

iso_mask = date_values.str.match(
    r"^\d{4}-\d{2}-\d{2}$",
    na=False
)

slash_mask = date_values.str.match(
    r"^\d{1,2}/\d{1,2}/\d{4}$",
    na=False
)

parsed_dates.loc[iso_mask] = pd.to_datetime(
    date_values.loc[iso_mask],
    format="%Y-%m-%d",
    errors="coerce"
)

parsed_dates.loc[slash_mask] = pd.to_datetime(
    date_values.loc[slash_mask],
    format="%d/%m/%Y",
    errors="coerce"
)

df["date"] = parsed_dates

df[target] = pd.to_numeric(
    df[target],
    errors="coerce"
)

df = df.dropna(subset=["date", target])

print("Dataset after cleaning:", df.shape)


# --------------------------------------------------
# 4. FEATURES AND CHRONOLOGICAL SPLIT
# --------------------------------------------------

all_features = numerical_features + categorical_features

X = df[all_features].copy()
y = df[target].copy()

unique_dates = np.sort(df["date"].unique())

split_index = int(len(unique_dates) * 0.80)
split_date = unique_dates[split_index]

train_mask = df["date"] < split_date
test_mask = df["date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

print("Training ends:", df.loc[train_mask, "date"].max())
print("Testing starts:", df.loc[test_mask, "date"].min())


# --------------------------------------------------
# 5. CREATE PIPELINE
# --------------------------------------------------

preprocessor = create_preprocessor(
    numerical_features=numerical_features,
    categorical_features=categorical_features
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            GradientBoostingRegressor(
                random_state=42,
                loss="squared_error"
            )
        )
    ]
)


# --------------------------------------------------
# 6. DEFINE HYPERPARAMETER GRID
# --------------------------------------------------

param_grid = {
    "regressor__n_estimators": [100, 200, 300],
    "regressor__learning_rate": [0.01, 0.05, 0.1],
    "regressor__max_depth": [2, 3, 4],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__subsample": [0.8, 1.0]
}


# --------------------------------------------------
# 7. TIME SERIES CROSS-VALIDATION
# --------------------------------------------------

time_cv = TimeSeriesSplit(n_splits=3)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=time_cv,
    n_jobs=-1,
    verbose=2
)

print("\nStarting hyperparameter tuning...")

grid_search.fit(X_train, y_train)


# --------------------------------------------------
# 8. BEST PARAMETERS
# --------------------------------------------------

print("\nBEST HYPERPARAMETERS")
print("--------------------")

print(grid_search.best_params_)

print(
    "\nBest cross-validation MAE:",
    -grid_search.best_score_
)


# --------------------------------------------------
# 9. FINAL TEST EVALUATION
# --------------------------------------------------

best_model = grid_search.best_estimator_

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nTUNED GRADIENT BOOSTING RESULTS")
print("--------------------------------")

print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")


# --------------------------------------------------
# 10. SAVE BEST MODEL
# --------------------------------------------------

import joblib

model_path = (
    PROJECT_ROOT / "models" /
    "tuned_gradient_boosting_experiment_b.joblib"
)

model_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(best_model, model_path)

print("\nTuned model saved:", model_path)


# --------------------------------------------------
# 11. SAVE TUNING RESULTS
# --------------------------------------------------

cv_results = pd.DataFrame(grid_search.cv_results_)

results_path = (
    PROJECT_ROOT / "data" / "processed" /
    "gradient_boosting_tuning_results.csv"
)

cv_results.to_csv(results_path, index=False)

print("Tuning results saved:", results_path)

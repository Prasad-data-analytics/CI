
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "tuned_gradient_boosting_experiment_b.joblib"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "feature_importance.csv"
)

PLOT_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "feature_importance.png"
)


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

print("Tuned Gradient Boosting model loaded.")


# --------------------------------------------------
# 3. EXTRACT PREPROCESSOR AND REGRESSOR
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

feature_names = preprocessor.get_feature_names_out()

importance_values = regressor.feature_importances_


# --------------------------------------------------
# 4. CREATE FEATURE IMPORTANCE DATAFRAME
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance_values
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTOP 20 IMPORTANT FEATURES")
print("-------------------------")

print(
    importance_df.head(20).to_string(index=False)
)


# --------------------------------------------------
# 5. SAVE FEATURE IMPORTANCE
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

importance_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nFeature importance saved:", OUTPUT_PATH)


# --------------------------------------------------
# 6. VISUALIZE TOP 20 FEATURES
# --------------------------------------------------

top_features = importance_df.head(20).sort_values(
    by="importance",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Top 20 Feature Importance - Gradient Boosting")

plt.tight_layout()

plt.savefig(PLOT_PATH, dpi=300)

plt.show()

print("\nFeature importance chart saved:", PLOT_PATH)

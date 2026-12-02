
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "prediction_comparison.csv"
)


# Load prediction results
results = pd.read_csv(RESULTS_PATH)

# Calculate residual statistics
print("\nERROR ANALYSIS")
print("----------------")

print("Mean error:", round(results["error"].mean(), 2))
print("Median absolute error:", round(results["absolute_error"].median(), 2))
print("Maximum absolute error:", round(results["absolute_error"].max(), 2))

print("\nError summary:")
print(results["error"].describe())


# Plot 1: Actual vs Predicted
plt.figure(figsize=(8, 6))

sns.scatterplot(
    data=results,
    x="actual_emissions",
    y="predicted_emissions"
)

plt.xlabel("Actual Emissions (kgCO2e)")
plt.ylabel("Predicted Emissions (kgCO2e)")
plt.title("Actual vs Predicted Emissions")

plt.tight_layout()
plt.show()


# Plot 2: Distribution of Errors
plt.figure(figsize=(8, 6))

sns.histplot(
    data=results,
    x="error",
    kde=True
)

plt.xlabel("Prediction Error (kgCO2e)")
plt.title("Distribution of Prediction Errors")

plt.tight_layout()
plt.show()


# Plot 3: Absolute Error
plt.figure(figsize=(8, 6))

sns.boxplot(
    data=results,
    y="absolute_error"
)

plt.ylabel("Absolute Error (kgCO2e)")
plt.title("Distribution of Absolute Prediction Errors")

plt.tight_layout()
plt.show()

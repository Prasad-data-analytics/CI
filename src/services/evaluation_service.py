
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


ACTUAL_COLUMN = "total_emissions_kgco2e"
PREDICTED_COLUMN = "predicted_emissions_kgco2e"


def evaluate_predictions(results):

    required_columns = [
        ACTUAL_COLUMN,
        PREDICTED_COLUMN
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in results.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing evaluation columns: {missing_columns}"
        )

    evaluation_data = results[
        required_columns
    ].copy()

    evaluation_data = evaluation_data.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(evaluation_data) < 2:
        raise ValueError(
            "At least two records with actual and predicted "
            "values are required for evaluation."
        )

    actual = evaluation_data[ACTUAL_COLUMN]
    predicted = evaluation_data[PREDICTED_COLUMN]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    non_zero_actual = actual != 0

    if non_zero_actual.any():

        mape = (
            np.abs(
                (
                    actual[non_zero_actual]
                    - predicted[non_zero_actual]
                ) / actual[non_zero_actual]
            ).mean()
            * 100
        )

    else:
        mape = np.nan

    evaluation_data["prediction_error"] = (
        predicted - actual
    )

    evaluation_data["absolute_error"] = (
        np.abs(predicted - actual)
    )

    evaluation_data["absolute_percentage_error"] = (
        np.where(
            actual.to_numpy() != 0,
            np.abs(
                (predicted.to_numpy() - actual.to_numpy())
                / actual.to_numpy()
            ) * 100,
            np.nan
        )
    )

    metrics = {
        "evaluation_records": len(evaluation_data),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape)
    }

    return metrics, evaluation_data

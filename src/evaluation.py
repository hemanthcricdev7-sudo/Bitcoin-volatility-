import numpy as np
import pandas as pd


def summarize_model(result, model_name: str) -> dict:
    return {
        "model": model_name,
        "loglikelihood": result.loglikelihood,
        "aic": result.aic,
        "bic": result.bic,
    }


def qlike_loss(realized_var: pd.Series, forecast_var: pd.Series) -> float:
    aligned = pd.concat([realized_var, forecast_var], axis=1).dropna()
    aligned.columns = ["rv", "h"]

    if (aligned["h"] <= 0).any():
        raise ValueError("Forecast variance must be strictly positive.")

    loss = np.log(aligned["h"]) + aligned["rv"] / aligned["h"]
    return float(loss.mean())


def mse_loss(realized_var: pd.Series, forecast_var: pd.Series) -> float:
    aligned = pd.concat([realized_var, forecast_var], axis=1).dropna()
    aligned.columns = ["rv", "h"]
    return float(((aligned["rv"] - aligned["h"]) ** 2).mean())
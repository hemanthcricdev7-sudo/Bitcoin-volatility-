import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def fit_arima(series: pd.Series, order: tuple[int, int, int] = (1, 0, 1)):
    model = ARIMA(series.dropna(), order=order)
    result = model.fit()
    return result


def extract_arima_residuals(result) -> pd.Series:
    resid = result.resid
    resid.name = "arima_resid"
    return resid
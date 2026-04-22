import pandas as pd
from arch import arch_model


def fit_garch_model(
    series: pd.Series,
    mean: str = "Constant",
    vol: str = "GARCH",
    p: int = 1,
    o: int = 0,
    q: int = 1,
    dist: str = "t",
):
    am = arch_model(
        series.dropna(),
        mean=mean,
        vol=vol,
        p=p,
        o=o,
        q=q,
        dist=dist,
    )
    res = am.fit(disp="off")
    return res


def make_vol_forecast(result, horizon: int = 5, simulations: int = 2000) -> pd.DataFrame:
    try:
        forecast = result.forecast(horizon=horizon)
    except ValueError as e:
        if "Analytic forecasts not available for horizon > 1" in str(e):
            forecast = result.forecast(
                horizon=horizon,
                method="simulation",
                simulations=simulations,
            )
        else:
            raise

    return forecast.variance.copy()
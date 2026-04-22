import numpy as np
import pandas as pd


def prepare_returns(df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values("Date").reset_index(drop=True)

    out["log_return"] = np.log(out[price_col] / out[price_col].shift(1))
    out["log_return_pct"] = 100.0 * out["log_return"]

    out = out.dropna().reset_index(drop=True)
    return out


def train_test_split_time(
    df: pd.DataFrame,
    date_col: str,
    split_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df[date_col] <= split_date].copy()
    test = df[df[date_col] > split_date].copy()

    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty set.")

    return train, test
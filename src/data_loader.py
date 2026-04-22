from pathlib import Path
import pandas as pd
import yfinance as yf


def download_price_data(
    ticker: str,
    start_date: str,
    end_date: str,
    save_path: Path | None = None,
) -> pd.DataFrame:
    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False)

    if df.empty:
        raise ValueError(f"No data downloaded for ticker={ticker}")

    df = df.reset_index()

    # Flatten possible multi-index columns
    df.columns = [
        col[0] if isinstance(col, tuple) else col
        for col in df.columns
    ]

    if save_path is not None:
        df.to_csv(save_path, index=False)

    return df


def load_local_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path, parse_dates=["Date"])
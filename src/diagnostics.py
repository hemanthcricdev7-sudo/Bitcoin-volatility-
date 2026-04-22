import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def run_stationarity_test(series: pd.Series) -> dict:
    result = adfuller(series.dropna())
    return {
        "adf_stat": result[0],
        "p_value": result[1],
        "n_lags": result[2],
        "n_obs": result[3],
    }


def run_ljung_box(series: pd.Series, lags: int = 10) -> pd.DataFrame:
    return acorr_ljungbox(series.dropna(), lags=[lags], return_df=True)


def run_arch_test(series: pd.Series) -> dict:
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(series.dropna())
    return {
        "lm_stat": lm_stat,
        "lm_pvalue": lm_pvalue,
        "f_stat": f_stat,
        "f_pvalue": f_pvalue,
    }


def plot_price_and_returns(df: pd.DataFrame, output_dir, asset_name: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["Date"], df["Close"])
    ax.set_title(f"{asset_name} Close Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    fig.tight_layout()
    fig.savefig(output_dir / f"{asset_name.lower()}_close.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["Date"], df["log_return_pct"])
    ax.set_title(f"{asset_name} Daily Log Returns (%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Return (%)")
    fig.tight_layout()
    fig.savefig(output_dir / f"{asset_name.lower()}_returns.png")
    plt.close(fig)


def plot_return_histogram(df: pd.DataFrame, output_dir, asset_name: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["log_return_pct"].dropna(), bins=50)
    ax.set_title(f"Distribution of {asset_name} Daily Log Returns (%)")
    ax.set_xlabel("Log Return (%)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(output_dir / f"{asset_name.lower()}_return_hist.png")
    plt.close(fig)


def plot_conditional_volatility_comparison(
    dates: pd.Series,
    returns: pd.Series,
    fitted_models: dict,
    output_dir,
    asset_name: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(dates, returns.abs(), label="|Returns|", linewidth=1)
    ax1.set_title(f"{asset_name} Absolute Returns")
    ax1.set_ylabel("Absolute Return")
    ax1.legend()

    for model_name, res in fitted_models.items():
        vol = pd.Series(
            res.conditional_volatility.to_numpy(),
            index=dates.iloc[-len(res.conditional_volatility):].to_numpy(),
        )
        ax2.plot(vol.index, vol.values, label=model_name, linewidth=2)

    ax2.set_title(f"{asset_name} Fitted Conditional Volatility")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Conditional Volatility")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"{asset_name.lower()}_conditional_volatility_comparison.png")
    plt.close(fig)


def plot_variance_clustering(
    dates: pd.Series,
    returns: pd.Series,
    fitted_models: dict,
    output_dir,
    asset_name: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(dates, returns**2, label="Squared Returns", linewidth=1, alpha=0.8)
    ax1.set_title(f"{asset_name} Squared Returns")
    ax1.set_ylabel("Squared Return")
    ax1.legend()

    for model_name, res in fitted_models.items():
        cond_var = pd.Series(
            res.conditional_volatility.to_numpy() ** 2,
            index=dates.iloc[-len(res.conditional_volatility):].to_numpy(),
        )
        ax2.plot(cond_var.index, cond_var.values, label=f"{model_name} variance", linewidth=2)

    ax2.set_title(f"{asset_name} Fitted Conditional Variance")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Conditional Variance")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"{asset_name.lower()}_variance_clustering_comparison.png")
    plt.close(fig)


def plot_best_model_volatility(
    dates: pd.Series,
    returns: pd.Series,
    best_model_res,
    best_model_name: str,
    output_dir,
    asset_name: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(dates, returns.abs(), label="|Returns|", linewidth=1)
    ax1.set_title(f"{asset_name} Absolute Returns")
    ax1.set_ylabel("Absolute Return")
    ax1.legend()

    best_vol = pd.Series(
        best_model_res.conditional_volatility.to_numpy(),
        index=dates.iloc[-len(best_model_res.conditional_volatility):].to_numpy(),
    )
    ax2.plot(best_vol.index, best_vol.values, label=f"{best_model_name} conditional volatility", linewidth=2)
    ax2.set_title(f"{asset_name} Best Model Conditional Volatility: {best_model_name}")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Conditional Volatility")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_dir / f"{asset_name.lower()}_best_model_volatility_fit.png")
    plt.close(fig)


def plot_best_model_volatility_same_chart(
    dates: pd.Series,
    returns: pd.Series,
    best_model_res,
    best_model_name: str,
    output_dir,
    asset_name: str,
) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.plot(dates, returns.abs(), label="|Returns|", linewidth=1, alpha=0.6)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Absolute Return")

    ax2 = ax1.twinx()
    best_vol = pd.Series(
        best_model_res.conditional_volatility.to_numpy(),
        index=dates.iloc[-len(best_model_res.conditional_volatility):].to_numpy(),
    )
    ax2.plot(best_vol.index, best_vol.values, label=f"{best_model_name} volatility", linewidth=2)
    ax2.set_ylabel("Conditional Volatility")

    ax1.set_title(f"{asset_name}: |Returns| vs {best_model_name} Conditional Volatility")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_dir / f"{asset_name.lower()}_best_model_volatility_same_chart.png")
    plt.close(fig)


def plot_btc_vs_gold_best_model_volatility(
    btc_dates: pd.Series,
    btc_best_model_res,
    btc_best_model_name: str,
    gold_dates: pd.Series,
    gold_best_model_res,
    gold_best_model_name: str,
    output_dir,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))

    btc_vol = pd.Series(
        btc_best_model_res.conditional_volatility.to_numpy(),
        index=btc_dates.iloc[-len(btc_best_model_res.conditional_volatility):].to_numpy(),
    )

    gold_vol = pd.Series(
        gold_best_model_res.conditional_volatility.to_numpy(),
        index=gold_dates.iloc[-len(gold_best_model_res.conditional_volatility):].to_numpy(),
    )

    ax.plot(btc_vol.index, btc_vol.values, label=f"Bitcoin ({btc_best_model_name})", linewidth=2)
    ax.plot(gold_vol.index, gold_vol.values, label=f"Gold ({gold_best_model_name})", linewidth=2)

    ax.set_title("Bitcoin vs Gold: Best-Model Conditional Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("Conditional Volatility")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "btc_vs_gold_best_model_volatility.png")
    plt.close(fig)
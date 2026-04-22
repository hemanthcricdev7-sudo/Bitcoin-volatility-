import pandas as pd

from src.config import ProjectConfig
from src.data_loader import download_price_data
from src.preprocess import prepare_returns, train_test_split_time
from src.diagnostics import (
    run_stationarity_test,
    run_ljung_box,
    run_arch_test,
    plot_price_and_returns,
    plot_return_histogram,
    plot_conditional_volatility_comparison,
    plot_variance_clustering,
    plot_best_model_volatility,
    plot_best_model_volatility_same_chart,
    plot_btc_vs_gold_best_model_volatility,
)
from src.mean_model import fit_arima, extract_arima_residuals
from src.volatility_model import fit_garch_model, make_vol_forecast
from src.evaluation import summarize_model
from src.utils import save_dataframe


def run_asset_pipeline(config: ProjectConfig, ticker: str, asset_name: str) -> dict:
    print(f"\n{'=' * 80}")
    print(f"RUNNING PIPELINE FOR {asset_name} ({ticker})")
    print(f"{'=' * 80}")

    asset_slug = asset_name.lower().replace(" ", "_")

    raw_path = config.data_dir / f"{asset_slug}_daily.csv"
    raw_df = download_price_data(
        ticker=ticker,
        start_date=config.start_date,
        end_date=config.end_date,
        save_path=raw_path,
    )

    df = prepare_returns(raw_df, price_col=config.price_col)

    clean_path = config.data_dir / f"{asset_slug}_daily_returns.csv"
    df.to_csv(clean_path, index=False)

    asset_plot_dir = config.plots_dir / asset_slug
    asset_table_dir = config.tables_dir / asset_slug
    asset_forecast_dir = config.forecasts_dir / asset_slug

    asset_plot_dir.mkdir(parents=True, exist_ok=True)
    asset_table_dir.mkdir(parents=True, exist_ok=True)
    asset_forecast_dir.mkdir(parents=True, exist_ok=True)

    plot_price_and_returns(df, asset_plot_dir, asset_name)
    plot_return_histogram(df, asset_plot_dir, asset_name)

    adf_result = run_stationarity_test(df[config.return_col])
    lb_result = run_ljung_box(df[config.return_col], lags=10)
    arch_result = run_arch_test(df[config.return_col])

    print(f"\n{asset_name} - ADF Test:")
    print(adf_result)

    print(f"\n{asset_name} - Ljung-Box Test:")
    print(lb_result)

    print(f"\n{asset_name} - ARCH Test:")
    print(arch_result)

    diagnostics_df = pd.DataFrame(
        [
            {
                "asset": asset_name,
                "adf_stat": adf_result["adf_stat"],
                "adf_p_value": adf_result["p_value"],
                "ljung_box_stat_lag10": lb_result.iloc[0]["lb_stat"],
                "ljung_box_p_value_lag10": lb_result.iloc[0]["lb_pvalue"],
                "arch_lm_stat": arch_result["lm_stat"],
                "arch_lm_p_value": arch_result["lm_pvalue"],
                "arch_f_stat": arch_result["f_stat"],
                "arch_f_p_value": arch_result["f_pvalue"],
            }
        ]
    )
    diagnostics_df.to_csv(asset_table_dir / "diagnostics_summary.csv", index=False)

    train_df, test_df = train_test_split_time(
        df=df,
        date_col="Date",
        split_date=config.train_end,
    )

    train_returns = train_df[config.return_col].reset_index(drop=True)
    test_returns = test_df[config.return_col].reset_index(drop=True)
    train_dates = train_df["Date"].reset_index(drop=True)

    arima_res = fit_arima(train_returns, order=config.arima_order)
    print(f"\n{asset_name} - ARIMA Summary:")
    print(arima_res.summary())

    arima_resid = extract_arima_residuals(arima_res)
    _ = arima_resid
    _ = test_returns

    model_specs = {
        "garch_normal": dict(mean="Constant", vol="GARCH", p=1, o=0, q=1, dist="normal"),
        "garch_t": dict(mean="Constant", vol="GARCH", p=1, o=0, q=1, dist="t"),
        "gjr_garch_t": dict(mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t"),
        "egarch_t": dict(mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="t"),
    }

    summaries = []
    fitted_models = {}

    for model_name, spec in model_specs.items():
        res = fit_garch_model(train_returns, **spec)
        fitted_models[model_name] = res
        summary_row = summarize_model(res, model_name)
        summary_row["asset"] = asset_name
        summaries.append(summary_row)

        print(f"\n{asset_name} - {model_name} summary:")
        print(res.summary())

    summary_df = pd.DataFrame(summaries).sort_values("aic").reset_index(drop=True)

    print(f"\n{asset_name} - Model comparison:")
    print(summary_df)

    save_dataframe(summary_df, asset_table_dir / "model_comparison.csv")

    plot_models = {
        k: v for k, v in fitted_models.items()
        if k in ["garch_t", "gjr_garch_t", "egarch_t"]
    }

    plot_conditional_volatility_comparison(
        dates=train_dates,
        returns=train_returns,
        fitted_models=plot_models,
        output_dir=asset_plot_dir,
        asset_name=asset_name,
    )

    plot_variance_clustering(
        dates=train_dates,
        returns=train_returns,
        fitted_models=plot_models,
        output_dir=asset_plot_dir,
        asset_name=asset_name,
    )

    best_model_name = summary_df.iloc[0]["model"]
    best_model_res = fitted_models[best_model_name]

    print(f"\n{asset_name} - Best model: {best_model_name}")

    plot_best_model_volatility(
        dates=train_dates,
        returns=train_returns,
        best_model_res=best_model_res,
        best_model_name=best_model_name,
        output_dir=asset_plot_dir,
        asset_name=asset_name,
    )

    plot_best_model_volatility_same_chart(
        dates=train_dates,
        returns=train_returns,
        best_model_res=best_model_res,
        best_model_name=best_model_name,
        output_dir=asset_plot_dir,
        asset_name=asset_name,
    )

    forecast_var = make_vol_forecast(best_model_res, horizon=5)
    save_dataframe(forecast_var, asset_forecast_dir / "variance_forecast.csv")

    print(f"\n{asset_name} - 5-step ahead variance forecast:")
    print(forecast_var.tail())

    return {
        "asset_name": asset_name,
        "ticker": ticker,
        "train_dates": train_dates,
        "train_returns": train_returns,
        "best_model_name": best_model_name,
        "best_model_res": best_model_res,
        "summary_df": summary_df,
    }


def main() -> None:
    config = ProjectConfig()
    config.make_dirs()

    assets = {
        "BTC-USD": "Bitcoin",
        "GC=F": "Gold",
    }

    results = {}

    for ticker, asset_name in assets.items():
        results[asset_name] = run_asset_pipeline(
            config=config,
            ticker=ticker,
            asset_name=asset_name,
        )

    plot_btc_vs_gold_best_model_volatility(
        btc_dates=results["Bitcoin"]["train_dates"],
        btc_best_model_res=results["Bitcoin"]["best_model_res"],
        btc_best_model_name=results["Bitcoin"]["best_model_name"],
        gold_dates=results["Gold"]["train_dates"],
        gold_best_model_res=results["Gold"]["best_model_res"],
        gold_best_model_name=results["Gold"]["best_model_name"],
        output_dir=config.plots_dir,
    )

    comparison_rows = []
    for asset_name, result in results.items():
        best_row = result["summary_df"].iloc[0].to_dict()
        comparison_rows.append(best_row)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(config.tables_dir / "btc_vs_gold_best_model_summary.csv", index=False)

    print("\nBTC vs Gold comparison summary:")
    print(comparison_df)


if __name__ == "__main__":
    main()
"""Testes de fumaça (smoke tests) para geração e exportação dos gráficos."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from brent_ts.decomposition import analyze_components
from brent_ts.forecasting import evaluate_models, forecast_future, temporal_train_test_split
from brent_ts.visualization import (
    plot_acf_pacf,
    plot_decomposition,
    plot_future_forecast,
    plot_model_comparison,
    plot_seasonality_and_cycles,
    plot_time_series,
)


def test_all_plots_generate_and_save(
    synthetic_monthly_series: pd.Series, tmp_path: Path
) -> None:
    analysis = analyze_components(synthetic_monthly_series, period=12)
    train, test = temporal_train_test_split(synthetic_monthly_series, test_size=12)
    metrics_df, evaluations = evaluate_models(train, test, arima_order=(1, 1, 1))
    fc = forecast_future(synthetic_monthly_series, model_type="ARIMA", steps=12, arima_order=(1, 1, 1))

    figs = [
        (plot_time_series(synthetic_monthly_series, synthetic_monthly_series, save_path=tmp_path / "ts.png"), "ts.png"),
        (plot_decomposition(analysis, save_path=tmp_path / "decomp.png"), "decomp.png"),
        (plot_seasonality_and_cycles(synthetic_monthly_series, save_path=tmp_path / "seas.png"), "seas.png"),
        (plot_acf_pacf(synthetic_monthly_series, lags=18, save_path=tmp_path / "acf.png"), "acf.png"),
        (plot_model_comparison(train, test, evaluations, metrics_df, save_path=tmp_path / "comp.png"), "comp.png"),
        (plot_future_forecast(synthetic_monthly_series, fc, save_path=tmp_path / "fc.png"), "fc.png"),
    ]

    for fig, filename in figs:
        assert isinstance(fig, Figure)
        out_file = tmp_path / filename
        assert out_file.exists()
        assert out_file.stat().st_size > 1000
        plt.close(fig)

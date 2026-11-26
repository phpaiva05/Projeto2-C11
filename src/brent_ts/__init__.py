"""Pacote de análise e previsão de séries temporais do Petróleo Brent (Projeto 2 - C11)."""

from brent_ts.config import ProjectConfig
from brent_ts.data_loader import (
    clean_brent_data,
    get_data_quality_report,
    load_raw_brent_data,
    resample_monthly,
)
from brent_ts.decomposition import (
    DecompositionAnalysis,
    StationarityTestResult,
    analyze_components,
    compute_component_strengths,
    run_stationarity_tests,
)
from brent_ts.forecasting import (
    ForecastResult,
    ModelEvaluation,
    compute_metrics,
    evaluate_models,
    expanding_window_cv,
    forecast_future,
    select_best_arima_order,
    temporal_train_test_split,
)
from brent_ts.visualization import (
    plot_acf_pacf,
    plot_decomposition,
    plot_future_forecast,
    plot_model_comparison,
    plot_seasonality_and_cycles,
    plot_time_series,
)

__all__ = [
    "ProjectConfig",
    "load_raw_brent_data",
    "clean_brent_data",
    "resample_monthly",
    "get_data_quality_report",
    "StationarityTestResult",
    "DecompositionAnalysis",
    "run_stationarity_tests",
    "compute_component_strengths",
    "analyze_components",
    "ModelEvaluation",
    "ForecastResult",
    "compute_metrics",
    "temporal_train_test_split",
    "select_best_arima_order",
    "evaluate_models",
    "expanding_window_cv",
    "forecast_future",
    "plot_time_series",
    "plot_decomposition",
    "plot_seasonality_and_cycles",
    "plot_acf_pacf",
    "plot_model_comparison",
    "plot_future_forecast",
]

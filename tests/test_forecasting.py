"""Testes para métricas, split temporal, modelagem, backtesting e previsão futura."""

import numpy as np
import pandas as pd
import pytest

from brent_ts.forecasting import (
    compute_metrics,
    evaluate_models,
    expanding_window_cv,
    forecast_future,
    select_best_arima_order,
    temporal_train_test_split,
)


def test_compute_metrics_exact_values() -> None:
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["MAE"] == pytest.approx(15.0)
    assert metrics["RMSE"] == pytest.approx(np.sqrt((100.0 + 400.0) / 2.0))
    assert metrics["MAPE (%)"] == pytest.approx(10.0)
    assert metrics["sMAPE (%)"] > 0.0


def test_compute_metrics_mismatched_shapes_raises() -> None:
    with pytest.raises(ValueError, match="Dimensões incompatíveis"):
        compute_metrics(np.array([1.0, 2.0]), np.array([1.0]))


def test_temporal_train_test_split_chronology_no_leakage(
    synthetic_monthly_series: pd.Series,
) -> None:
    train, test = temporal_train_test_split(synthetic_monthly_series, test_size=12)
    assert len(train) == len(synthetic_monthly_series) - 12
    assert len(test) == 12
    assert train.index.max() < test.index.min()


def test_temporal_train_test_split_invalid_size(synthetic_monthly_series: pd.Series) -> None:
    with pytest.raises(ValueError):
        temporal_train_test_split(synthetic_monthly_series, test_size=0)
    with pytest.raises(ValueError):
        temporal_train_test_split(synthetic_monthly_series, test_size=len(synthetic_monthly_series))


def test_evaluate_models_returns_sorted_metrics(synthetic_monthly_series: pd.Series) -> None:
    train, test = temporal_train_test_split(synthetic_monthly_series, test_size=12)
    metrics_df, evaluations = evaluate_models(train, test, arima_order=(1, 1, 1))
    assert len(metrics_df) == 7
    assert metrics_df["RMSE"].is_monotonic_increasing
    assert set(metrics_df["Modelo"]) == set(evaluations.keys())
    for ev in evaluations.values():
        assert len(ev.predictions) == 12
        assert ev.predictions.isna().sum() == 0


def test_expanding_window_cv_runs_cleanly(synthetic_monthly_series: pd.Series) -> None:
    cv_summary = expanding_window_cv(
        synthetic_monthly_series, horizon=6, n_splits=3, arima_order=(1, 1, 0)
    )
    assert len(cv_summary) == 4
    assert cv_summary["RMSE"].is_monotonic_increasing


def test_select_best_arima_order(synthetic_monthly_series: pd.Series) -> None:
    order = select_best_arima_order(
        synthetic_monthly_series.iloc[:-12], p_values=(0, 1), d_values=(1,), q_values=(0, 1)
    )
    assert len(order) == 3
    assert order[1] == 1


@pytest.mark.parametrize("model_type", ["ARIMA", "HOLT_WINTERS"])
def test_forecast_future_valid_intervals(
    synthetic_monthly_series: pd.Series, model_type: str
) -> None:
    result = forecast_future(
        synthetic_monthly_series,
        model_type=model_type,
        steps=12,
        arima_order=(1, 1, 1),
    )
    assert len(result.mean) == 12
    assert result.mean.index.min() > synthetic_monthly_series.index.max()
    assert (result.lower_ci >= 0.0).all()
    assert (result.lower_ci <= result.mean).all()
    assert (result.mean <= result.upper_ci).all()

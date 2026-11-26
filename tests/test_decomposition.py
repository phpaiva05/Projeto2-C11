"""Testes para decomposição STL/Clássica, força de componentes e estacionariedade."""

import numpy as np
import pandas as pd
import pytest

from brent_ts.decomposition import (
    analyze_components,
    compute_component_strengths,
    run_stationarity_tests,
)


def test_stationarity_tests_on_random_walk() -> None:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2000-01-31", periods=200, freq="ME")
    rw = pd.Series(np.cumsum(rng.normal(0.0, 1.0, size=200)) + 100.0, index=idx)

    results = run_stationarity_tests(rw)
    assert len(results) == 4
    diff_adf = [r for r in results if "ADF" in r.test_name and "1ª Diferença" in r.series_label][0]
    assert diff_adf.is_stationary is True


def test_component_strengths_detects_strong_trend_and_seasonality(
    synthetic_monthly_series: pd.Series,
) -> None:
    analysis = analyze_components(synthetic_monthly_series, period=12)
    assert analysis.trend_strength > 0.90
    assert analysis.seasonal_strength > 0.90
    assert analysis.linear_slope_per_year == pytest.approx(6.0, abs=0.5)


def test_analyze_components_on_real_brent(real_monthly_series: pd.Series) -> None:
    analysis = analyze_components(real_monthly_series, period=12)
    assert analysis.trend_strength > 0.85
    assert analysis.seasonal_strength < 0.25
    assert analysis.linear_slope_per_year > 0
    assert len(analysis.monthly_profile) == 12
    assert len(analysis.stationarity_tests) == 4


def test_compute_component_strengths_bounds() -> None:
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    ft, fs = compute_component_strengths(s, pd.Series([0.0] * 4), pd.Series([0.1, -0.1, 0.1, -0.1]))
    assert 0.0 <= ft <= 1.0
    assert 0.0 <= fs <= 1.0

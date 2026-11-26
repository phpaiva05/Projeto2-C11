"""Fixtures compartilhadas para os testes do pacote brent_ts."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from brent_ts.config import ProjectConfig
from brent_ts.data_loader import clean_brent_data, load_raw_brent_data, resample_monthly


@pytest.fixture(scope="session")
def project_config() -> ProjectConfig:
    return ProjectConfig()


@pytest.fixture(scope="session")
def real_monthly_series(project_config: ProjectConfig) -> pd.Series:
    df_raw = load_raw_brent_data(project_config.dataset_path)
    daily = clean_brent_data(df_raw)
    return resample_monthly(daily, freq=project_config.resample_freq)


@pytest.fixture
def synthetic_mixed_date_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": [
                "20-May-87",
                "21-May-87",
                "Oct 25, 2022",
                "Oct 26, 2022",
                "21-May-87",  # duplicata intencional
            ],
            "Price": [18.63, 18.45, 91.76, 92.93, 18.50],
        }
    )


@pytest.fixture
def synthetic_monthly_series() -> pd.Series:
    """Série mensal sintética determinística (120 meses) com tendência + sazonalidade clara."""
    rng = np.random.default_rng(42)
    idx = pd.date_range("2010-01-31", periods=120, freq="ME")
    t = np.arange(len(idx), dtype=float)
    trend = 30.0 + 0.5 * t
    seasonal = 10.0 * np.sin(2.0 * np.pi * t / 12.0)
    noise = rng.normal(0.0, 0.5, size=len(idx))
    return pd.Series(trend + seasonal + noise, index=idx, name="Price")

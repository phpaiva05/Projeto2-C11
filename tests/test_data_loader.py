"""Testes unitários e de integração para ingestão, limpeza e reamostragem de dados."""

from pathlib import Path

import pandas as pd
import pytest

from brent_ts.data_loader import (
    clean_brent_data,
    get_data_quality_report,
    load_raw_brent_data,
    resample_monthly,
)


def test_load_raw_brent_data_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_brent_data(tmp_path / "nao_existe.csv")


def test_load_raw_brent_data_invalid_columns(tmp_path: Path) -> None:
    csv_file = tmp_path / "invalid.csv"
    csv_file.write_text("Data,Valor\n2020-01-01,50.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Colunas obrigatórias ausentes"):
        load_raw_brent_data(csv_file)


def test_clean_brent_data_mixed_formats_and_dedup(synthetic_mixed_date_df: pd.DataFrame) -> None:
    series = clean_brent_data(synthetic_mixed_date_df)
    assert isinstance(series.index, pd.DatetimeIndex)
    assert series.index.is_monotonic_increasing
    assert len(series) == 4  # duplicata removida mantendo o último valor
    assert series.loc[pd.Timestamp("1987-05-21")] == pytest.approx(18.50)
    assert series.loc[pd.Timestamp("2022-10-26")] == pytest.approx(92.93)


def test_clean_brent_data_rejects_negative_prices() -> None:
    df = pd.DataFrame({"Date": ["20-May-87", "21-May-87"], "Price": [18.5, -5.0]})
    with pytest.raises(ValueError, match="preços negativos"):
        clean_brent_data(df)


def test_clean_brent_data_rejects_invalid_dates() -> None:
    df = pd.DataFrame({"Date": ["data_invalida"], "Price": [50.0]})
    with pytest.raises(ValueError, match="Falha ao converter"):
        clean_brent_data(df)


def test_resample_monthly_interpolates_gaps() -> None:
    idx = pd.to_datetime(["2020-01-15", "2020-03-15"])
    daily = pd.Series([40.0, 60.0], index=idx, name="Price")
    monthly = resample_monthly(daily, freq="ME", interpolate_gaps=True)
    assert len(monthly) == 3
    assert monthly.isna().sum() == 0
    assert 40.0 < monthly.iloc[1] < 60.0


def test_real_dataset_integrity(project_config) -> None:
    df_raw = load_raw_brent_data(project_config.dataset_path)
    daily = clean_brent_data(df_raw)
    monthly = resample_monthly(daily)
    report = get_data_quality_report(df_raw, daily, monthly)

    assert report["raw_rows"] == 9011
    assert report["daily_observations"] == 9011
    assert report["monthly_observations"] == 427
    assert report["date_formats_detected"]["other"] == 0
    assert report["min_price"] == pytest.approx(9.10, abs=0.01)
    assert report["max_price"] == pytest.approx(143.95, abs=0.01)

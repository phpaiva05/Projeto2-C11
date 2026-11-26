"""Ingestão, validação, limpeza e reamostragem da série de preços do Petróleo Brent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_COLUMNS = {"Date", "Price"}


def load_raw_brent_data(csv_path: str | Path) -> pd.DataFrame:
    """Carrega o arquivo CSV bruto e valida a presença das colunas esperadas."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de dataset não encontrado: {path}")

    df = pd.read_csv(path)
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Colunas obrigatórias ausentes no CSV: {sorted(missing_cols)}. "
            f"Encontradas: {list(df.columns)}"
        )

    if df.empty:
        raise ValueError("O arquivo CSV está vazio.")

    return df


def clean_brent_data(df: pd.DataFrame) -> pd.Series:
    """Converte datas em formatos mistos, valida valores e retorna série diária ordenada."""
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing_cols)}")

    cleaned = df[["Date", "Price"]].copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], format="mixed", errors="coerce")
    if cleaned["Date"].isna().any():
        bad_count = int(cleaned["Date"].isna().sum())
        raise ValueError(f"Falha ao converter {bad_count} registro(s) de data.")

    cleaned["Price"] = pd.to_numeric(cleaned["Price"], errors="coerce")
    if cleaned["Price"].isna().any():
        cleaned = cleaned.dropna(subset=["Price"])

    if (cleaned["Price"] < 0).any():
        raise ValueError("Foram encontrados preços negativos inválidos na série.")

    cleaned = (
        cleaned.sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .set_index("Date")
    )

    series = cleaned["Price"].astype(float)
    series.name = "Price"
    return series


def resample_monthly(
    daily_series: pd.Series,
    freq: str = "ME",
    agg: str = "mean",
    interpolate_gaps: bool = True,
) -> pd.Series:
    """Agrega a série diária para frequência mensal (fim de mês) com índice regular."""
    if not isinstance(daily_series.index, pd.DatetimeIndex):
        raise TypeError("A série de entrada deve possuir um DatetimeIndex.")
    if daily_series.empty:
        raise ValueError("Não é possível reamostrar uma série vazia.")

    valid_aggs = {"mean", "median", "last", "first"}
    if agg not in valid_aggs:
        raise ValueError(f"Agregação '{agg}' inválida. Use uma de {sorted(valid_aggs)}.")

    monthly = getattr(daily_series.resample(freq), agg)()
    monthly = monthly.asfreq(freq)

    if monthly.isna().any():
        if interpolate_gaps:
            monthly = monthly.interpolate(method="time")
        else:
            raise ValueError("Existem meses sem observações após a reamostragem.")

    monthly.name = daily_series.name or "Price"
    return monthly


def get_data_quality_report(
    df_raw: pd.DataFrame,
    daily_series: pd.Series,
    monthly_series: pd.Series,
) -> dict[str, Any]:
    """Gera um dicionário estruturado de auditoria e estatísticas descritivas do dataset."""
    date_str = df_raw["Date"].astype(str)
    fmt_short = int(date_str.str.match(r"^\d{2}-[A-Za-z]{3}-\d{2}$").sum())
    fmt_long = int(date_str.str.match(r"^[A-Za-z]{3} \d{2}, \d{4}$").sum())

    return {
        "raw_rows": int(len(df_raw)),
        "columns": list(df_raw.columns),
        "raw_nulls": {col: int(df_raw[col].isna().sum()) for col in df_raw.columns},
        "date_formats_detected": {
            "dd-Mon-yy": fmt_short,
            "Mon dd, YYYY": fmt_long,
            "other": int(len(df_raw) - fmt_short - fmt_long),
        },
        "daily_observations": int(len(daily_series)),
        "monthly_observations": int(len(monthly_series)),
        "date_start": daily_series.index.min().strftime("%Y-%m-%d"),
        "date_end": daily_series.index.max().strftime("%Y-%m-%d"),
        "min_price": float(daily_series.min()),
        "min_price_date": daily_series.idxmin().strftime("%Y-%m-%d"),
        "max_price": float(daily_series.max()),
        "max_price_date": daily_series.idxmax().strftime("%Y-%m-%d"),
        "mean_price": float(daily_series.mean()),
        "median_price": float(daily_series.median()),
        "std_price": float(daily_series.std()),
    }

"""Decomposição de séries temporais, diagnóstico de componentes e testes de estacionariedade."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import DecomposeResult, STL, seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss


@dataclass(frozen=True)
class StationarityTestResult:
    """Resultado consolidado de um teste estatístico de estacionariedade (ADF ou KPSS)."""

    test_name: str
    series_label: str
    statistic: float
    p_value: float
    is_stationary: bool
    interpretation: str


@dataclass
class DecompositionAnalysis:
    """Resultado completo da análise de tendência, sazonalidade, ciclos e estacionariedade."""

    stl_result: DecomposeResult
    classical_result: DecomposeResult
    trend_strength: float
    seasonal_strength: float
    linear_slope_per_month: float
    linear_slope_per_year: float
    linear_r2: float
    linear_p_value: float
    kruskal_stat: float
    kruskal_p_value: float
    monthly_profile: pd.DataFrame
    stationarity_tests: list[StationarityTestResult]


def run_stationarity_tests(
    series: pd.Series,
    alpha: float = 0.05,
) -> list[StationarityTestResult]:
    """Executa testes ADF e KPSS na série em nível e na primeira diferença."""
    clean = series.dropna()
    if len(clean) < 12:
        raise ValueError("São necessárias pelo menos 12 observações para testes de estacionariedade.")

    diff1 = clean.diff().dropna()
    results: list[StationarityTestResult] = []

    for label, s in [("Série em nível (Mensal)", clean), ("1ª Diferença (Δ Preço)", diff1)]:
        adf_stat, adf_p, *_ = adfuller(s, autolag="AIC", result_object=False)
        adf_stationary = bool(adf_p < alpha)
        results.append(
            StationarityTestResult(
                test_name="ADF (Augmented Dickey-Fuller)",
                series_label=label,
                statistic=float(adf_stat),
                p_value=float(adf_p),
                is_stationary=adf_stationary,
                interpretation=(
                    "Rejeita H0 (raiz unitária) → Estacionária"
                    if adf_stationary
                    else "Não rejeita H0 (raiz unitária) → Não estacionária"
                ),
            )
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
        kpss_stationary = bool(kpss_p >= alpha)
        results.append(
            StationarityTestResult(
                test_name="KPSS",
                series_label=label,
                statistic=float(kpss_stat),
                p_value=float(kpss_p),
                is_stationary=kpss_stationary,
                interpretation=(
                    "Não rejeita H0 (estacionariedade) → Estacionária"
                    if kpss_stationary
                    else "Rejeita H0 (estacionariedade) → Não estacionária"
                ),
            )
        )

    return results


def compute_component_strengths(
    trend: pd.Series,
    seasonal: pd.Series,
    resid: pd.Series,
) -> tuple[float, float]:
    """Calcula a força da tendência (F_T) e da sazonalidade (F_S) segundo Wang, Smith & Hyndman (2006)."""
    var_resid = float(np.var(resid))
    var_trend_resid = float(np.var(trend + resid))
    var_seas_resid = float(np.var(seasonal + resid))

    f_trend = max(0.0, 1.0 - var_resid / var_trend_resid) if var_trend_resid > 0 else 0.0
    f_seasonal = max(0.0, 1.0 - var_resid / var_seas_resid) if var_seas_resid > 0 else 0.0
    return f_trend, f_seasonal


def analyze_components(
    monthly_series: pd.Series,
    period: int = 12,
    classical_model: str = "multiplicative",
) -> DecompositionAnalysis:
    """Executa decomposição STL e Clássica, métricas de força de tendência/sazonalidade e testes."""
    if len(monthly_series) < 2 * period:
        raise ValueError(
            f"A série precisa de pelo menos {2 * period} observações para decomposição com período {period}."
        )

    stl_res = STL(monthly_series, period=period, robust=True).fit()
    classical_res = seasonal_decompose(
        monthly_series,
        model=classical_model,
        period=period,
        extrapolate_trend="period",
    )

    f_trend, f_seasonal = compute_component_strengths(
        stl_res.trend, stl_res.seasonal, stl_res.resid
    )

    x = np.arange(len(monthly_series), dtype=float)
    lin = stats.linregress(x, monthly_series.to_numpy(dtype=float))

    groups = [
        monthly_series[monthly_series.index.month == m].to_numpy(dtype=float)
        for m in range(1, 13)
    ]
    non_empty_groups = [g for g in groups if len(g) > 0]
    kw_stat, kw_p = stats.kruskal(*non_empty_groups)

    month_names = [
        "Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
        "Jul", "Ago", "Set", "Out", "Nov", "Dez",
    ]
    profile = (
        monthly_series.groupby(monthly_series.index.month)
        .agg(["mean", "median", "std", "count"])
        .rename(index={i + 1: name for i, name in enumerate(month_names)})
    )

    stationarity = run_stationarity_tests(monthly_series)

    return DecompositionAnalysis(
        stl_result=stl_res,
        classical_result=classical_res,
        trend_strength=float(f_trend),
        seasonal_strength=float(f_seasonal),
        linear_slope_per_month=float(lin.slope),
        linear_slope_per_year=float(lin.slope * 12.0),
        linear_r2=float(lin.rvalue ** 2),
        linear_p_value=float(lin.pvalue),
        kruskal_stat=float(kw_stat),
        kruskal_p_value=float(kw_p),
        monthly_profile=profile,
        stationarity_tests=stationarity,
    )

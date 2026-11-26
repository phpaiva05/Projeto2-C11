"""Funções de visualização de alta legibilidade para notebook e slides de apresentação."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from brent_ts.decomposition import DecompositionAnalysis
from brent_ts.forecasting import ForecastResult, ModelEvaluation


PALETTE = {
    "primary": "#0B559F",
    "secondary": "#E07A5F",
    "accent": "#2A9D8F",
    "muted": "#6C757D",
    "highlight": "#D62828",
    "band": "#90CAF9",
}


def _apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_if_requested(fig: Figure, save_path: str | Path | None, dpi: int = 160) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")


def plot_time_series(
    daily: pd.Series,
    monthly: pd.Series,
    events: dict[str, tuple[str, float]] | None = None,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota a série histórica completa (diária + média mensal) com eventos/ciclos anotados."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(daily.index, daily.values, color=PALETTE["primary"], alpha=0.35, lw=0.9, label="Preço Diário (USD/barril)")
    ax.plot(monthly.index, monthly.values, color=PALETTE["primary"], lw=2.0, label="Média Mensal (USD/barril)")

    if events:
        for date_str, (label, y_offset) in events.items():
            ts = pd.Timestamp(date_str)
            if monthly.index.min() <= ts <= monthly.index.max():
                nearest_idx = monthly.index.get_indexer([ts], method="nearest")[0]
                x_pt = monthly.index[nearest_idx]
                y_pt = float(monthly.iloc[nearest_idx])
                ax.scatter([x_pt], [y_pt], color=PALETTE["highlight"], s=35, zorder=5)
                ax.annotate(
                    label,
                    xy=(x_pt, y_pt),
                    xytext=(0, y_offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#222222",
                    bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF8E7", "ec": "#D4A373", "alpha": 0.92},
                    arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
                )

    ax.set_title("Série Temporal do Preço do Petróleo Brent (1987 – 2022)")
    ax.set_xlabel("Ano")
    ax.set_ylabel("Preço (USD / barril)")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", frameon=True)
    ax.set_ylim(0, max(float(daily.max()) * 1.15, 160))
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_decomposition(
    analysis: DecompositionAnalysis,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota os 4 componentes da decomposição STL com indicadores de força de tendência e sazonalidade."""
    _apply_style()
    stl = analysis.stl_result
    fig, axes = plt.subplots(4, 1, figsize=(14, 9.5), sharex=True)

    panels = [
        (stl.observed, "Série Observada (Média Mensal)", PALETTE["primary"]),
        (stl.trend, f"Tendência (Força F_T = {analysis.trend_strength:.2f})", PALETTE["secondary"]),
        (stl.seasonal, f"Sazonalidade (Força F_S = {analysis.seasonal_strength:.2f})", PALETTE["accent"]),
        (stl.resid, "Resíduo / Ruído e Choques Irregulares", PALETTE["muted"]),
    ]

    for ax, (data, title, color) in zip(axes, panels):
        ax.plot(data.index, data.values, color=color, lw=1.6)
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.set_ylabel("USD")

    axes[3].axhline(0, color="#333333", ls="--", lw=0.8, alpha=0.7)
    axes[3].set_xlabel("Ano")
    fig.suptitle("Decomposição STL da Série Mensal do Petróleo Brent", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_seasonality_and_cycles(
    monthly: pd.Series,
    save_path: str | Path | None = None,
) -> Figure:
    """Mostra distribuição mensal (evidência de ausência de sazonalidade) e ciclos anuais."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    month_labels = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
    month_groups = [monthly[monthly.index.month == m].values for m in range(1, 13)]
    bp = ax1.boxplot(month_groups, tick_labels=month_labels, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#CFE2F3")
        patch.set_edgecolor(PALETTE["primary"])
    ax1.set_title("Distribuição de Preços por Mês do Ano\n(Ausência de Sazonalidade Marcada)")
    ax1.set_xlabel("Mês do Calendário")
    ax1.set_ylabel("Preço Mensal (USD / barril)")

    annual = monthly.resample("YE").mean()
    rolling_5y = monthly.rolling(window=60, min_periods=12).mean()
    ax2.bar(annual.index.year, annual.values, color="#B8D4E8", edgecolor=PALETTE["primary"], alpha=0.8, label="Média Anual")
    ax2.plot(rolling_5y.index.year + (rolling_5y.index.month - 1) / 12.0, rolling_5y.values, color=PALETTE["highlight"], lw=2.3, label="Média Móvel (5 anos)")
    ax2.set_title("Ciclos Econômicos e Geopolíticos (Média Anual vs. 5 Anos)")
    ax2.set_xlabel("Ano")
    ax2.set_ylabel("Preço Médio (USD / barril)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_acf_pacf(
    monthly: pd.Series,
    lags: int = 24,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota ACF e PACF da primeira diferença da série para identificação Box-Jenkins."""
    _apply_style()
    diff1 = monthly.diff().dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    plot_acf(diff1, lags=lags, ax=ax1, color=PALETTE["primary"])
    ax1.set_title("ACF — 1ª Diferença (Δ Preço Mensal)")
    ax1.set_xlabel("Defasagem (meses)")

    plot_pacf(diff1, lags=lags, ax=ax2, method="ywm", color=PALETTE["secondary"])
    ax2.set_title("PACF — 1ª Diferença (Δ Preço Mensal)")
    ax2.set_xlabel("Defasagem (meses)")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_model_comparison(
    train: pd.Series,
    test: pd.Series,
    evaluations: dict[str, ModelEvaluation],
    metrics_df: pd.DataFrame,
    zoom_months: int = 36,
    save_path: str | Path | None = None,
) -> Figure:
    """Compara visualmente as previsões no holdout e o ranking de RMSE entre modelos."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.4, 1.0]})

    train_zoom = train.iloc[-zoom_months:]
    ax1.plot(train_zoom.index, train_zoom.values, color="#444444", lw=1.8, label="Treino (recorte)")
    ax1.plot(test.index, test.values, color="black", lw=2.5, marker="o", ms=4, label="Real (Teste)")

    top_models = metrics_df["Modelo"].head(4).tolist()
    colors = [PALETTE["accent"], PALETTE["primary"], PALETTE["secondary"], "#8E44AD"]
    for name, color in zip(top_models, colors):
        preds = evaluations[name].predictions
        ax1.plot(preds.index, preds.values, lw=2.0, ls="--", color=color, label=name)

    ax1.axvline(test.index[0], color=PALETTE["highlight"], ls=":", lw=1.3, alpha=0.8)
    ax1.set_title("Comparação de Previsões no Conjunto de Teste (Holdout)")
    ax1.set_xlabel("Data")
    ax1.set_ylabel("Preço (USD / barril)")
    ax1.legend(loc="upper left", fontsize=8.5)

    ordered = metrics_df.sort_values("RMSE", ascending=True)
    y_pos = np.arange(len(ordered))
    bar_colors = [PALETTE["accent"] if i == 0 else PALETTE["primary"] for i in range(len(ordered))]
    ax2.barh(y_pos, ordered["RMSE"], color=bar_colors, alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ordered["Modelo"], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("RMSE (USD / barril) — menor é melhor")
    ax2.set_title("Ranking dos Modelos por RMSE (Holdout)")

    for i, val in enumerate(ordered["RMSE"]):
        ax2.text(val + 0.3, i, f"{val:.2f}", va="center", fontsize=9)

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_future_forecast(
    history: pd.Series,
    forecast: ForecastResult,
    zoom_years: int = 6,
    save_path: str | Path | None = None,
) -> Figure:
    """Plota o histórico recente e a previsão futura com banda de confiança de 95%."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 6))

    cutoff = history.index.max() - pd.DateOffset(years=zoom_years)
    hist_zoom = history[history.index >= cutoff]

    ax.plot(hist_zoom.index, hist_zoom.values, color=PALETTE["primary"], lw=2.2, label="Histórico Real (Média Mensal)")
    ax.plot(
        forecast.mean.index,
        forecast.mean.values,
        color=PALETTE["highlight"],
        lw=2.5,
        marker="o",
        ms=4.5,
        label=f"Previsão Futura — {forecast.model_name}",
    )
    ax.fill_between(
        forecast.mean.index,
        forecast.lower_ci.values,
        forecast.upper_ci.values,
        color=PALETTE["band"],
        alpha=0.35,
        label="Intervalo de Confiança (95%)",
    )

    ax.axvline(history.index[-1], color="#555555", ls="--", lw=1.2)
    ax.set_title(f"Previsão de Preços Futuros do Petróleo Brent ({len(forecast.mean)} Meses) — {forecast.model_name}")
    ax.set_xlabel("Data")
    ax.set_ylabel("Preço (USD / barril)")
    ax.legend(loc="upper left", frameon=True)
    ax.set_ylim(0, max(float(forecast.upper_ci.max()), float(hist_zoom.max())) * 1.12)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig

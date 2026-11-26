"""Modelagem, validação temporal, seleção de modelos e previsão futura de séries temporais."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


@dataclass(frozen=True)
class ModelEvaluation:
    """Armazena previsões e métricas de um modelo avaliado no conjunto de teste."""

    name: str
    predictions: pd.Series
    metrics: dict[str, float]
    aic: float | None = None


@dataclass(frozen=True)
class ForecastResult:
    """Resultado de previsão futura com intervalo de confiança."""

    model_name: str
    mean: pd.Series
    lower_ci: pd.Series
    upper_ci: pd.Series
    fitted_values: pd.Series
    aic: float | None = None


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    """Calcula MAE, RMSE, MAPE (%) e sMAPE (%) entre valores reais e previstos."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Dimensões incompatíveis: y_true={yt.shape}, y_pred={yp.shape}")
    if len(yt) == 0:
        raise ValueError("Os vetores de avaliação não podem ser vazios.")

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))

    non_zero = yt != 0
    mape = float(np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100.0) if np.any(non_zero) else float("nan")
    denom = np.abs(yt) + np.abs(yp)
    smape = float(np.mean(np.where(denom > 0, 2.0 * np.abs(yt - yp) / denom, 0.0)) * 100.0)

    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape, "sMAPE (%)": smape}


def temporal_train_test_split(
    series: pd.Series,
    test_size: int = 12,
) -> tuple[pd.Series, pd.Series]:
    """Realiza divisão cronológica estrita (sem embaralhamento / sem data leakage)."""
    if test_size <= 0 or test_size >= len(series):
        raise ValueError(
            f"test_size ({test_size}) deve ser maior que 0 e menor que o tamanho da série ({len(series)})."
        )
    train = series.iloc[:-test_size].copy()
    test = series.iloc[-test_size:].copy()
    return train, test


def select_best_arima_order(
    train: pd.Series,
    p_values: tuple[int, ...] = (0, 1, 2),
    d_values: tuple[int, ...] = (1,),
    q_values: tuple[int, ...] = (0, 1, 2),
) -> tuple[int, int, int]:
    """Seleciona a melhor ordem ARIMA(p, d, q) pelo critério AIC exclusivamente nos dados de treino."""
    best_aic = float("inf")
    best_order = (1, 1, 1)

    for p in p_values:
        for d in d_values:
            for q in q_values:
                if p == 0 and q == 0:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = SARIMAX(
                            train,
                            order=(p, d, q),
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                        ).fit(disp=False)
                    if np.isfinite(model.aic) and model.aic < best_aic:
                        best_aic = float(model.aic)
                        best_order = (p, d, q)
                except Exception:
                    continue

    return best_order


def _fit_and_predict_single(
    model_name: str,
    train: pd.Series,
    steps: int,
    arima_order: tuple[int, int, int] = (1, 1, 1),
    seasonal_period: int = 12,
) -> tuple[pd.Series, float | None]:
    """Ajusta um modelo específico em `train` e retorna (previsões, AIC)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_name == "Naive (Passeio Aleatório)":
            future_idx = pd.date_range(
                start=train.index[-1], periods=steps + 1, freq=train.index.freq or "ME"
            )[1:]
            preds = pd.Series(float(train.iloc[-1]), index=future_idx)
            return preds, None

        if model_name == "Suavização Exponencial Simples (SES)":
            fit = SimpleExpSmoothing(train, initialization_method="estimated").fit()
            return fit.forecast(steps), float(fit.aic)

        if model_name == "Holt (Tendência Amortecida)":
            fit = Holt(train, damped_trend=True, initialization_method="estimated").fit()
            return fit.forecast(steps), float(fit.aic)

        if model_name == "Holt-Winters (Aditivo Amortecido)":
            fit = ExponentialSmoothing(
                train,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=seasonal_period,
                initialization_method="estimated",
            ).fit()
            return fit.forecast(steps), float(fit.aic)

        if model_name == "Holt-Winters (Multiplicativo Amortecido)":
            fit = ExponentialSmoothing(
                train,
                trend="add",
                damped_trend=True,
                seasonal="mul",
                seasonal_periods=seasonal_period,
                initialization_method="estimated",
            ).fit()
            return fit.forecast(steps), float(fit.aic)

        if model_name.startswith("ARIMA"):
            fit = SARIMAX(
                train,
                order=arima_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            return fit.forecast(steps), float(fit.aic)

        if model_name.startswith("SARIMA"):
            fit = SARIMAX(
                train,
                order=arima_order,
                seasonal_order=(1, 0, 1, seasonal_period),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            return fit.forecast(steps), float(fit.aic)

    raise ValueError(f"Modelo desconhecido: {model_name}")


def evaluate_models(
    train: pd.Series,
    test: pd.Series,
    arima_order: tuple[int, int, int] | None = None,
    seasonal_period: int = 12,
) -> tuple[pd.DataFrame, dict[str, ModelEvaluation]]:
    """Treina e compara modelos clássicos de séries temporais no conjunto de holdout."""
    order = arima_order or select_best_arima_order(train)
    horizon = len(test)

    model_names = [
        "Naive (Passeio Aleatório)",
        "Suavização Exponencial Simples (SES)",
        "Holt (Tendência Amortecida)",
        "Holt-Winters (Aditivo Amortecido)",
        "Holt-Winters (Multiplicativo Amortecido)",
        f"ARIMA{order}",
        f"SARIMA{order}(1,0,1,{seasonal_period})",
    ]

    evaluations: dict[str, ModelEvaluation] = {}
    rows: list[dict[str, float | str | None]] = []

    for name in model_names:
        preds, aic = _fit_and_predict_single(
            model_name=name,
            train=train,
            steps=horizon,
            arima_order=order,
            seasonal_period=seasonal_period,
        )
        preds = pd.Series(preds.to_numpy(dtype=float), index=test.index, name=name)
        metrics = compute_metrics(test, preds)
        evaluations[name] = ModelEvaluation(name=name, predictions=preds, metrics=metrics, aic=aic)
        rows.append({"Modelo": name, **metrics, "AIC": aic})

    metrics_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return metrics_df, evaluations


def expanding_window_cv(
    series: pd.Series,
    horizon: int = 6,
    n_splits: int = 5,
    arima_order: tuple[int, int, int] = (1, 1, 0),
    seasonal_period: int = 12,
) -> pd.DataFrame:
    """Executa validação cruzada temporal (expanding-window) em múltiplas janelas históricas."""
    min_train = max(3 * seasonal_period, 36)
    required = min_train + n_splits * horizon
    if len(series) < required:
        raise ValueError(
            f"Série muito curta ({len(series)}) para {n_splits} janelas de horizonte {horizon}."
        )

    model_names = [
        "Naive (Passeio Aleatório)",
        "Holt (Tendência Amortecida)",
        "Holt-Winters (Multiplicativo Amortecido)",
        f"ARIMA{arima_order}",
    ]

    records: list[dict[str, float | str | int]] = []
    total_len = len(series)

    for split_idx in range(n_splits):
        test_end = total_len - (n_splits - 1 - split_idx) * horizon
        test_start = test_end - horizon
        train_fold = series.iloc[:test_start]
        test_fold = series.iloc[test_start:test_end]

        for name in model_names:
            preds, _ = _fit_and_predict_single(
                model_name=name,
                train=train_fold,
                steps=horizon,
                arima_order=arima_order,
                seasonal_period=seasonal_period,
            )
            metrics = compute_metrics(test_fold, preds.to_numpy(dtype=float))
            records.append(
                {
                    "Modelo": name,
                    "Fold": split_idx + 1,
                    "Início Teste": test_fold.index[0].strftime("%Y-%m"),
                    "Fim Teste": test_fold.index[-1].strftime("%Y-%m"),
                    **metrics,
                }
            )

    cv_df = pd.DataFrame(records)
    summary = (
        cv_df.groupby("Modelo", as_index=False)[["MAE", "RMSE", "MAPE (%)", "sMAPE (%)"]]
        .mean()
        .sort_values("RMSE")
        .reset_index(drop=True)
    )
    return summary


def forecast_future(
    series: pd.Series,
    model_type: str = "ARIMA",
    steps: int = 12,
    arima_order: tuple[int, int, int] | None = None,
    seasonal_period: int = 12,
    alpha: float = 0.05,
) -> ForecastResult:
    """Ajusta o modelo escolhido na série completa e gera previsão futura com intervalo de confiança."""
    if steps <= 0:
        raise ValueError("O horizonte de previsão (steps) deve ser positivo.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_type.upper() == "ARIMA":
            order = arima_order or select_best_arima_order(series)
            fit = SARIMAX(
                series,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            fc = fit.get_forecast(steps=steps)
            mean = fc.predicted_mean
            ci = fc.conf_int(alpha=alpha)
            lower = ci.iloc[:, 0].clip(lower=0.0)
            upper = ci.iloc[:, 1]
            return ForecastResult(
                model_name=f"ARIMA{order}",
                mean=mean,
                lower_ci=lower,
                upper_ci=upper,
                fitted_values=fit.fittedvalues,
                aic=float(fit.aic),
            )

        if model_type.upper() == "HOLT_WINTERS":
            fit = ExponentialSmoothing(
                series,
                trend="add",
                damped_trend=True,
                seasonal="mul",
                seasonal_periods=seasonal_period,
                initialization_method="estimated",
            ).fit()
            mean = fit.forecast(steps)
            resid_std = float(np.std(fit.resid, ddof=1))
            z = 1.959963984540054 if abs(alpha - 0.05) < 1e-6 else 1.6448536269514722
            horizon_scale = np.sqrt(np.arange(1, steps + 1, dtype=float))
            margin = z * resid_std * horizon_scale
            lower = (mean - margin).clip(lower=0.0)
            upper = mean + margin
            return ForecastResult(
                model_name="Holt-Winters (Multiplicativo Amortecido)",
                mean=mean,
                lower_ci=lower,
                upper_ci=upper,
                fitted_values=fit.fittedvalues,
                aic=float(fit.aic),
            )

    raise ValueError(f"model_type '{model_type}' não suportado. Use 'ARIMA' ou 'HOLT_WINTERS'.")

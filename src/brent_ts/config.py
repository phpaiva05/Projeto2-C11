"""Configurações centrais do projeto de análise de séries temporais do Petróleo Brent."""

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_HISTORICAL_EVENTS: dict[str, tuple[str, float]] = {
    "1990-10-31": ("Guerra do Golfo\n(1990)", 18.0),
    "1998-12-31": ("Crise Asiática\n(1998)", 20.0),
    "2008-07-31": ("Pico 2008 / Crise\nFinanceira Global", -28.0),
    "2014-12-31": ("Boom Shale Oil\n(2014-2016)", 22.0),
    "2020-04-30": ("Pandemia\nCOVID-19", 24.0),
    "2022-03-31": ("Guerra\nRússia-Ucrânia", -26.0),
}


@dataclass(frozen=True)
class ProjectConfig:
    """Parâmetros globais de ingestão, modelagem e visualização."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    dataset_filename: str = "BrentOilPrices.csv"
    figures_subdir: str = "reports/figures"
    resample_freq: str = "ME"
    seasonal_period: int = 12
    test_horizon: int = 12
    forecast_horizon: int = 12
    confidence_alpha: float = 0.05
    historical_events: dict[str, tuple[str, float]] = field(
        default_factory=lambda: dict(DEFAULT_HISTORICAL_EVENTS)
    )

    @property
    def dataset_path(self) -> Path:
        return self.project_root / self.dataset_filename

    @property
    def figures_dir(self) -> Path:
        return self.project_root / self.figures_subdir

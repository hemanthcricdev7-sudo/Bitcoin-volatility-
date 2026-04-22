from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectConfig:
    start_date: str = "2020-01-01"
    end_date: str = "2026-01-01"

    return_col: str = "log_return_pct"
    price_col: str = "Close"

    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    plots_dir: Path = output_dir / "plots"
    tables_dir: Path = output_dir / "tables"
    forecasts_dir: Path = output_dir / "forecasts"

    train_end: str = "2024-12-31"

    arima_order: tuple[int, int, int] = (1, 0, 1)

    def make_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.forecasts_dir.mkdir(parents=True, exist_ok=True)
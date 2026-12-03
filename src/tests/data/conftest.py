from pathlib import Path

import pandas as pd
import pytest

from src.data.analysis import AnalysisBundle, run_full_analysis
from src.data.cleaning import CleaningResult, clean_dataset


def _make_eda_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "crop": ["Wheat", "Rice", "Cotton"][idx % 3],
                "province": ["Punjab", "Sindh", "KP"][idx % 3],
                "season": "Rabi" if idx % 2 == 0 else "Kharif",
                "year": 2020 + (idx % 4),
                "area_ha": 10.0 + idx * 1.5,
                "yield_t_ha": 2.0 + (idx % 5) * 0.4,
                "production_t": (10.0 + idx * 1.5) * (2.0 + (idx % 5) * 0.4),
                "high_risk": 1 if idx % 3 == 0 else 0,
            }
            for idx in range(24)
        ]
    )


@pytest.fixture
def eda_df() -> pd.DataFrame:
    return _make_eda_df()


@pytest.fixture(scope="session")
def eda_clean_and_analysis() -> tuple[pd.DataFrame, CleaningResult, AnalysisBundle]:
    raw_df = _make_eda_df()
    clean_res = clean_dataset(raw_df)
    bundle = run_full_analysis(clean_res.data, clean_res.schema, raw_text_df=raw_df)
    return raw_df, clean_res, bundle


@pytest.fixture
def eda_csv_path(tmp_path: Path, eda_df: pd.DataFrame) -> Path:
    path = tmp_path / "eda.csv"
    eda_df.to_csv(path, index=False)
    return path

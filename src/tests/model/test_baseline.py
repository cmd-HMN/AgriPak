from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common.errors import InputNotFoundError
from src.model.baseline import load_split_folder, train_evaluate_logistic
from src.model.cli import main as model_cli_main
from src.preprocess.splitting import save_train_test_split, split_train_test


@pytest.fixture(scope="module")
def sample_splits(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    rows = [
        {
            "rainfall_mm": 250.0 + idx * 3.0 if idx % 3 == 0 else 750.0 + idx * 2.0,
            "temperature_c": 22.0 + (idx % 10),
            "fertilizer_used": 0 if idx % 3 == 0 else 1,
            "irrigation_used": 0 if idx % 4 == 0 else 1,
            "crop": ["Wheat", "Rice", "Cotton"][idx % 3],
            "low_yield_risk": 1 if idx % 3 == 0 else 0,
        }
        for idx in range(60)
    ]
    splits_dir = tmp_path_factory.mktemp("baseline_splits") / "splits"
    saved = save_train_test_split(
        split_train_test(
            pd.DataFrame(rows),
            target_column="low_yield_risk",
            test_size=0.2,
            random_state=42,
        ),
        splits_dir,
    )
    return splits_dir, saved.train_df, saved.test_df


def test_train_evaluate_logistic(
    sample_splits: tuple[Path, pd.DataFrame, pd.DataFrame],
) -> None:
    splits_dir, train_df, test_df = sample_splits
    metrics = train_evaluate_logistic(
        train_df, test_df, target_column="low_yield_risk", random_state=42
    )
    assert 0.0 <= metrics.accuracy <= 1.0
    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    assert 0.0 <= metrics.f1 <= 1.0
    assert 0.0 <= metrics.roc_auc <= 1.0
    assert metrics.train_rows == 48
    assert metrics.test_rows == 12

    disk_train, disk_test = load_split_folder(splits_dir)
    from_disk = train_evaluate_logistic(
        disk_train, disk_test, target_column="low_yield_risk", random_state=42
    )
    assert from_disk.f1 == metrics.f1


def test_load_split_folder_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(InputNotFoundError):
        load_split_folder(tmp_path / "missing_dir")


def test_model_cli_baseline_and_missing_exit_code(
    tmp_path: Path, sample_splits: tuple[Path, pd.DataFrame, pd.DataFrame]
) -> None:
    splits_dir, _, _ = sample_splits
    metrics_json = tmp_path / "metrics.json"
    log_dir = tmp_path / "log"
    rc = model_cli_main(
        [
            "baseline",
            "--input",
            str(splits_dir),
            "--output",
            str(metrics_json),
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc == 0
    assert metrics_json.is_file()

    missing_rc = model_cli_main(
        ["baseline", "--input", str(tmp_path / "nope"), "--log-dir", str(log_dir)]
    )
    assert missing_rc == 3

from pathlib import Path

import pandas as pd
import pytest

from src.common.errors import EmptyDataError, ReportWriteError
from src.common.validation import (
    UNIDENTIFIED,
    ensure_not_overwriting_input,
    is_identified,
    require_non_empty,
)


def test_is_identified(clean_df: pd.DataFrame) -> None:
    assert is_identified("crop", clean_df) is True
    assert is_identified("missing", clean_df) is False
    assert is_identified(UNIDENTIFIED, clean_df) is False
    assert is_identified(None) is False
    assert is_identified("crop") is True


def test_require_non_empty(clean_df: pd.DataFrame) -> None:
    assert require_non_empty(clean_df).equals(clean_df)
    with pytest.raises(EmptyDataError):
        require_non_empty(pd.DataFrame(), context="test")


def test_ensure_not_overwriting_input(tmp_path: Path) -> None:
    f1 = tmp_path / "a.csv"
    f2 = tmp_path / "b.csv"
    f1.write_text("x\n1\n", encoding="utf-8")
    ensure_not_overwriting_input(f1, f2)
    with pytest.raises(ReportWriteError):
        ensure_not_overwriting_input(f1, f1)

"""Tests for UCI Student Performance dataset validation."""

from pathlib import Path

import pandas as pd
import pytest

from student_performance.validation import (
    CATEGORICAL_COLUMNS,
    EXPECTED_COLUMNS,
    EXPECTED_ROW_COUNTS,
    GRADE_COLUMNS,
    INTEGER_COLUMNS,
    validate_dataframe,
    validate_dataset,
)


def make_valid_dataframe() -> pd.DataFrame:
    """Build a tiny in-memory frame for checking validator behavior only."""
    values = {
        column: ["GP"] if column in CATEGORICAL_COLUMNS else [15]
        for column in EXPECTED_COLUMNS
    }
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


def test_validation_accepts_expected_schema_and_basic_types() -> None:
    result = validate_dataframe(make_valid_dataframe(), dataset_name="sample.csv")

    assert result.is_valid
    assert result.row_count == 1
    assert result.column_count == 33
    assert result.columns == EXPECTED_COLUMNS
    assert set(INTEGER_COLUMNS).issubset(result.dtypes)
    assert set(CATEGORICAL_COLUMNS).issubset(result.dtypes)
    assert result.grade_ranges == {column: (15, 15) for column in GRADE_COLUMNS}


def test_validation_reports_duplicates_missing_values_and_invalid_grades() -> None:
    dataframe = make_valid_dataframe()
    dataframe.loc[0, "G1"] = None
    dataframe.loc[0, "G3"] = 21
    dataframe = pd.concat([dataframe, dataframe], ignore_index=True)

    result = validate_dataframe(dataframe, dataset_name="sample.csv")

    assert not result.is_valid
    assert result.duplicate_rows == 1
    assert result.total_missing_values == 2
    assert "duplicate record" in " ".join(result.errors)
    assert "missing values" in " ".join(result.errors)
    assert "Grade values in G3" in " ".join(result.errors)


@pytest.mark.parametrize("filename", ("student-mat.csv", "student-por.csv"))
def test_csv_validation_accepts_expected_subject_schema_and_counts(
    filename: str, subject_csv_directory: Path
) -> None:
    path = subject_csv_directory / filename
    result = validate_dataset(path)

    assert result.is_valid, result.errors
    assert result.row_count == EXPECTED_ROW_COUNTS[filename]
    assert result.column_count == 33
    assert result.duplicate_rows == 0
    assert result.total_missing_values == 0
    assert set(GRADE_COLUMNS).issubset(result.columns)
    assert set(result.grade_ranges) == set(GRADE_COLUMNS)
    for minimum, maximum in result.grade_ranges.values():
        assert minimum is not None and maximum is not None
        assert 0 <= minimum <= maximum <= 20


@pytest.mark.parametrize("filename", ("student-mat.csv", "student-por.csv"))
def test_csv_validation_rejects_incorrect_subject_row_counts(
    filename: str, subject_csv_directory: Path
) -> None:
    path = subject_csv_directory / filename
    frame = pd.read_csv(path, sep=";").iloc[:-1]
    frame.to_csv(path, sep=";", index=False)

    result = validate_dataset(path)

    assert not result.is_valid
    assert any(f"Expected {EXPECTED_ROW_COUNTS[filename]} rows" in error for error in result.errors)

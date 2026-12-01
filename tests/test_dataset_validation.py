"""Tests for UCI Student Performance dataset validation."""

from pathlib import Path

import pandas as pd
import pytest

from student_performance.validation import (
    CATEGORICAL_COLUMNS,
    CATEGORY_LEVELS,
    EXPECTED_COLUMNS,
    EXPECTED_ROW_COUNTS,
    GRADE_COLUMNS,
    INTEGER_COLUMNS,
    INTEGER_RANGES,
    validate_dataframe,
    validate_dataset,
)


def make_valid_dataframe() -> pd.DataFrame:
    """Build a tiny in-memory frame for checking validator behavior only."""
    values = {
        column: [CATEGORY_LEVELS[column][0]] if column in CATEGORICAL_COLUMNS
        else [15 if column in GRADE_COLUMNS else INTEGER_RANGES[column][0]]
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


@pytest.mark.parametrize(("column", "value"), [
    ("school", "unknown"), ("sex", "F "), ("Mjob", 17),
    ("studytime", 0), ("Medu", 5), ("failures", 4), ("absences", -1),
    ("health", 6), ("age", 0),
])
def test_validation_rejects_unexpected_domains_without_cleaning_input(column, value) -> None:
    frame = make_valid_dataframe()
    if isinstance(value, int) and column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    before = frame.copy(deep=True)
    result = validate_dataframe(frame)
    assert not result.is_valid
    assert any(column in error for error in result.errors)
    pd.testing.assert_frame_equal(frame, before)


def test_validation_reports_duplicate_column_names_without_crashing() -> None:
    frame = make_valid_dataframe()
    frame.columns = ["G3" if name == "G2" else name for name in frame.columns]
    result = validate_dataframe(frame)
    assert not result.is_valid
    assert "duplicate column names" in " ".join(result.errors)


def test_wrong_delimiter_is_rejected_as_schema_error(tmp_path) -> None:
    path = tmp_path / "sample.csv"
    make_valid_dataframe().to_csv(path, index=False)
    result = validate_dataset(path)
    assert not result.is_valid
    assert "Missing expected columns" in " ".join(result.errors)


def test_validation_cli_combines_integrity_and_schema_checks(subject_csv_directory, monkeypatch, capsys, tmp_path) -> None:
    import json
    from hashlib import sha256
    from scripts import validate_data
    from student_performance import data_sources

    # Reference identities here belong only to the temporary software fixtures.
    for name in data_sources.OFFICIAL_CSV_SHA256:
        monkeypatch.setitem(data_sources.OFFICIAL_CSV_SHA256, name,
                            sha256((subject_csv_directory / name).read_bytes()).hexdigest())
    output = tmp_path / "validation.json"
    assert validate_data.main(["--data-dir", str(subject_csv_directory), "--output", str(output)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text()) == payload
    assert all(row["is_valid"] for row in payload["datasets"])
    assert [row["row_count"] for row in payload["datasets"]] == [395, 649]
    source = subject_csv_directory / "student-mat.csv"
    source.write_bytes(source.read_bytes() + b"\n")
    assert validate_data.main(["--data-dir", str(subject_csv_directory)]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().out


def test_validation_report_cannot_overwrite_raw_input(subject_csv_directory) -> None:
    from scripts import validate_data

    source = subject_csv_directory / "student-mat.csv"
    original = source.read_bytes()
    with pytest.raises(SystemExit) as error:
        validate_data.main(["--data-dir", str(subject_csv_directory), "--output", str(source)])
    assert error.value.code == 2
    assert source.read_bytes() == original

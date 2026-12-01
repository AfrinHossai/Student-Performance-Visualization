"""Schema and quality checks for the UCI Student Performance CSV files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pandas.api import types as ptypes


EXPECTED_COLUMNS = (
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
    "G3",
)
GRADE_COLUMNS = ("G1", "G2", "G3")
INTEGER_COLUMNS = (
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    *GRADE_COLUMNS,
)
CATEGORICAL_COLUMNS = tuple(
    column for column in EXPECTED_COLUMNS if column not in INTEGER_COLUMNS
)
EXPECTED_ROW_COUNTS = {"student-mat.csv": 395, "student-por.csv": 649}
GRADE_MINIMUM = 0
GRADE_MAXIMUM = 20
CATEGORY_LEVELS = {
    "school": ("GP", "MS"), "sex": ("F", "M"), "address": ("R", "U"),
    "famsize": ("LE3", "GT3"), "Pstatus": ("A", "T"),
    "Mjob": ("teacher", "health", "services", "at_home", "other"),
    "Fjob": ("teacher", "health", "services", "at_home", "other"),
    "reason": ("home", "reputation", "course", "other"),
    "guardian": ("mother", "father", "other"),
    **{name: ("yes", "no") for name in (
        "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic",
    )},
}
INTEGER_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4),
    "traveltime": (1, 4), "studytime": (1, 4),
    # Preserve the 0–3 codes actually present in the reference subject files.
    "failures": (0, 3), "absences": (0, 93),
    **{name: (1, 5) for name in ("famrel", "freetime", "goout", "Dalc", "Walc", "health")},
}


@dataclass(frozen=True)
class DatasetValidationResult:
    """Measured dataset properties and validation issues."""

    dataset_name: str
    source_path: str
    row_count: int
    column_count: int
    columns: tuple[str, ...]
    duplicate_rows: int
    missing_values: dict[str, int]
    dtypes: dict[str, str]
    grade_ranges: dict[str, tuple[int | float, int | float] | None]
    errors: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        """Whether the dataset satisfies the configured checks."""
        return not self.errors

    @property
    def total_missing_values(self) -> int:
        """Return the total number of missing cells."""
        return sum(self.missing_values.values())


def validate_dataframe(
    dataframe: pd.DataFrame,
    *,
    dataset_name: str = "in-memory dataset",
    source_path: str | Path = "<in-memory>",
) -> DatasetValidationResult:
    """Validate the expected UCI schema and core data quality constraints."""
    columns = tuple(str(column) for column in dataframe.columns)
    errors: list[str] = []

    if dataframe.empty:
        errors.append("Dataset contains no rows.")
    if dataframe.columns.has_duplicates:
        errors.append("Dataset contains duplicate column names.")

    if columns != EXPECTED_COLUMNS:
        missing_columns = [column for column in EXPECTED_COLUMNS if column not in columns]
        unexpected_columns = [column for column in columns if column not in EXPECTED_COLUMNS]
        if missing_columns:
            errors.append("Missing expected columns: " + ", ".join(missing_columns))
        if unexpected_columns:
            errors.append("Unexpected columns: " + ", ".join(unexpected_columns))
        if not missing_columns and not unexpected_columns:
            errors.append("Columns are present but not in the expected order.")

    expected_rows = EXPECTED_ROW_COUNTS.get(dataset_name)
    if expected_rows is not None and len(dataframe) != expected_rows:
        errors.append(
            f"Expected {expected_rows} rows for {dataset_name}; found {len(dataframe)}."
        )

    duplicate_rows = int(dataframe.duplicated().sum())
    if duplicate_rows:
        errors.append(f"Found {duplicate_rows} duplicate record(s).")

    missing_values = {
        str(column): int(count)
        for column, count in dataframe.isna().sum().items()
        if int(count) > 0
    }
    if missing_values:
        details = ", ".join(f"{column}={count}" for column, count in missing_values.items())
        errors.append(f"Found missing values: {details}.")

    dtypes = {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()}
    for column in INTEGER_COLUMNS:
        if columns.count(column) == 1 and not ptypes.is_integer_dtype(dataframe[column].dtype):
            errors.append(f"Expected integer values in {column}; found {dataframe[column].dtype}.")
    for column in CATEGORICAL_COLUMNS:
        if columns.count(column) != 1:
            continue
        observed = dataframe[column].dropna()
        if not observed.map(lambda value: isinstance(value, str)).all():
            errors.append(f"Expected categorical text in {column}; found non-text values.")
        if not observed.isin(CATEGORY_LEVELS[column]).all():
            errors.append(f"Unexpected category in {column}; allowed levels: {', '.join(CATEGORY_LEVELS[column])}.")

    for column, (lower, upper) in INTEGER_RANGES.items():
        if columns.count(column) != 1 or not ptypes.is_numeric_dtype(dataframe[column].dtype):
            continue
        observed = dataframe[column].dropna()
        if ((observed < lower) | (observed > upper)).any():
            errors.append(f"Values in {column} must be within {lower}–{upper} for the reference dataset.")

    grade_ranges: dict[str, tuple[int | float, int | float] | None] = {}
    for column in GRADE_COLUMNS:
        if columns.count(column) != 1:
            grade_ranges[column] = None
            continue
        series = dataframe[column]
        if not ptypes.is_numeric_dtype(series.dtype):
            grade_ranges[column] = None
            errors.append(f"Grade column {column} must be numeric; found {series.dtype}.")
            continue
        observed = series.dropna()
        if observed.empty:
            grade_ranges[column] = None
            errors.append(f"Grade column {column} has no observed values.")
            continue
        minimum = observed.min().item() if hasattr(observed.min(), "item") else observed.min()
        maximum = observed.max().item() if hasattr(observed.max(), "item") else observed.max()
        grade_ranges[column] = (minimum, maximum)
        if (observed < GRADE_MINIMUM).any() or (observed > GRADE_MAXIMUM).any():
            errors.append(
                f"Grade values in {column} must be within {GRADE_MINIMUM}–{GRADE_MAXIMUM}; "
                f"observed range is {minimum}–{maximum}."
            )

    return DatasetValidationResult(
        dataset_name=dataset_name,
        source_path=str(source_path),
        row_count=len(dataframe),
        column_count=len(columns),
        columns=columns,
        duplicate_rows=duplicate_rows,
        missing_values=missing_values,
        dtypes=dtypes,
        grade_ranges=grade_ranges,
        errors=tuple(errors),
    )


def validate_dataset(path: str | Path) -> DatasetValidationResult:
    """Read a semicolon-delimited UCI CSV and return its validation results."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {dataset_path}")
    dataframe = pd.read_csv(dataset_path, sep=";")
    return validate_dataframe(
        dataframe,
        dataset_name=dataset_path.name,
        source_path=dataset_path,
    )

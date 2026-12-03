"""Validated data, aggregation, metrics, and inference helpers for the dashboard."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from student_performance.validation import CATEGORY_LEVELS, INTEGER_RANGES, EXPECTED_ROW_COUNTS, validate_dataframe


SUBJECT_FILES = {
    "Mathematics": "student-mat.csv",
    "Portuguese": "student-por.csv",
}
SUBJECTS = tuple(SUBJECT_FILES)
MODEL_ORDER = ("Dummy baseline", "Linear Regression", "Random Forest")
TARGET_COLUMN = "G3"
EXCLUDED_PREDICTORS = frozenset({"G1", "G2", "G3", "absences"})
GRADE_COLUMNS = ("G1", "G2", "G3")
ASSOCIATION_FACTORS = ("studytime", "absences", "failures", "Medu", "Fedu")

FACTOR_LABELS = {
    "studytime": "Weekly study time",
    "absences": "School absences",
    "failures": "Past class failures",
    "Medu": "Mother's education",
    "Fedu": "Father's education",
}
STUDYTIME_LABELS = {
    1: "1 · under 2 hours/week",
    2: "2 · 2–5 hours/week",
    3: "3 · 5–10 hours/week",
    4: "4 · over 10 hours/week",
}
EDUCATION_LABELS = {
    0: "0 · none",
    1: "1 · primary",
    2: "2 · grades 5–9",
    3: "3 · secondary",
    4: "4 · higher",
}
FEATURE_GROUPS = {
    "Student and family": (
        "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
        "Mjob", "Fjob", "reason", "guardian",
    ),
    "Study and school support": (
        "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
        "activities", "nursery", "higher", "internet", "romantic",
    ),
    "Daily routine and wellbeing": (
        "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    ),
}
FEATURE_LABELS = {
    "school": "School (recorded code)", "sex": "Recorded sex", "age": "Age (years)",
    "address": "Home address type", "reason": "Reason for choosing school",
    "guardian": "Guardian", "nursery": "Attended nursery school",
    "Pstatus": "Parents living together",
    "Medu": "Mother's education",
    "Fedu": "Father's education",
    "Mjob": "Mother's occupation",
    "Fjob": "Father's occupation",
    "famsize": "Family size category",
    "traveltime": "Travel time category",
    "studytime": "Weekly study time category",
    "failures": "Past class failures category",
    "schoolsup": "Extra educational support",
    "famsup": "Family educational support",
    "paid": "Paid extra classes",
    "activities": "Extracurricular activities",
    "higher": "Wants higher education",
    "internet": "Internet access at home",
    "romantic": "In a romantic relationship",
    "famrel": "Family relationship quality",
    "freetime": "Free time after school",
    "goout": "Going out with friends",
    "Dalc": "Workday alcohol use category",
    "Walc": "Weekend alcohol use category",
    "health": "Self-reported health category",
}


def attribute_distribution(dataframe: pd.DataFrame, field: str) -> pd.DataFrame:
    """Count the four dashboard attributes without changing source categories."""
    labels = {
        "sex": {"F": "F", "M": "M"},
        "school": {"GP": "GP", "MS": "MS"},
        "schoolsup": {"yes": "Yes", "no": "No"},
        "failures": {0: "Zero", 1: "One or more"},
    }
    if field not in labels:
        raise ValueError(f"Unsupported student attribute: {field}")
    if dataframe.empty or field not in dataframe:
        raise ValueError("Attribute distributions require non-empty validated records.")
    values = dataframe[field].gt(0).astype(int) if field == "failures" else dataframe[field]
    counts = values.value_counts().reindex(labels[field], fill_value=0)
    return pd.DataFrame({
        "category": list(labels[field].values()),
        "count": counts.to_numpy(),
        "percent": counts.to_numpy() * 100.0 / len(dataframe),
    })


def load_validated_subject_data(data_directory: str | Path) -> dict[str, pd.DataFrame]:
    """Load each subject file independently and enforce the repository validator."""
    root = Path(data_directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory is missing: {root}")
    frames: dict[str, pd.DataFrame] = {}
    for subject, filename in SUBJECT_FILES.items():
        source = root / filename
        if not source.is_file():
            raise FileNotFoundError(f"{subject} dataset is missing: {source}")
        frame = pd.read_csv(source, sep=";")
        result = validate_dataframe(frame, dataset_name=filename, source_path=source)
        if not result.is_valid:
            raise ValueError(f"{subject} dataset failed validation: " + "; ".join(result.errors))
        frame.attrs["subject"] = subject
        frames[subject] = frame
    return frames


def load_model_metrics(path: str | Path) -> pd.DataFrame:
    """Load generated held-out scores without deriving or filling missing metrics."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Model metrics file is missing: {source}")
    metrics = pd.read_csv(source)
    required = {"subject", "model", "train_n", "test_n", "mae", "rmse", "r2"}
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError("Model metrics file is missing columns: " + ", ".join(sorted(missing)))
    if metrics.empty or metrics.duplicated(["subject", "model"]).any():
        raise ValueError("Model metrics file must contain unique subject/model rows.")
    if not set(metrics["subject"]).issubset(SUBJECTS):
        raise ValueError("Model metrics file contains an unknown subject.")
    if not set(metrics["model"]).issubset(MODEL_ORDER):
        raise ValueError("Model metrics file contains an unknown model.")
    for column in ("train_n", "test_n", "mae", "rmse", "r2"):
        metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
        if metrics[column].isna().any() or not np.isfinite(metrics[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Model metrics contain missing or non-finite values in {column}.")
    if (metrics[["train_n", "test_n"]] <= 0).any().any():
        raise ValueError("Model metrics must report positive training and test sample sizes.")
    if ((metrics[["train_n", "test_n"]] % 1) != 0).any().any():
        raise ValueError("Model metrics must report integer sample sizes.")
    if (metrics[["mae", "rmse"]] < 0).any().any():
        raise ValueError("Model MAE and RMSE values cannot be negative.")
    return metrics


def load_artifact_manifest(path: str | Path) -> dict[str, Any]:
    """Read the local manifest generated with the fitted model artifacts."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Model artifact manifest is missing: {source}")
    try:
        manifest = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Could not read model artifact manifest: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("subjects"), dict):
        raise ValueError("Model artifact manifest has an invalid structure.")
    return manifest


def prediction_feature_columns(
    manifest: dict[str, Any], subject: str, dataframe: pd.DataFrame
) -> tuple[str, ...]:
    """Return the exact subject feature schema after checking leakage exclusions."""
    try:
        subject_record = manifest["subjects"][subject]
        columns = tuple(subject_record["predictor_columns"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Manifest does not define predictor features for {subject}.") from exc
    if not columns or len(set(columns)) != len(columns):
        raise ValueError(f"Manifest has an invalid predictor schema for {subject}.")
    forbidden = EXCLUDED_PREDICTORS.intersection(columns)
    if forbidden:
        raise ValueError(
            f"Model manifest contains excluded predictor(s): " + ", ".join(sorted(forbidden))
        )
    expected = tuple(column for column in dataframe.columns if column not in EXCLUDED_PREDICTORS)
    if columns != expected:
        raise ValueError(
            f"Model feature schema for {subject} does not match the validated dataset. "
            "Regenerate the model artifacts before using the prediction demo."
        )
    return columns


def model_artifact_path(
    artifact_directory: str | Path,
    manifest: dict[str, Any],
    subject: str,
    model_name: str,
) -> Path:
    """Resolve a subject model by basename, avoiding stale absolute manifest paths."""
    try:
        recorded = manifest["subjects"][subject]["artifacts"][model_name]
    except (KeyError, TypeError) as exc:
        raise FileNotFoundError(f"No saved {model_name} artifact is registered for {subject}.") from exc
    filename = Path(str(recorded)).name
    expected_filename = f"{_slug(subject)}_{_slug(model_name)}.joblib"
    if filename != expected_filename:
        raise ValueError(
            f"Manifest artifact name does not match {subject} / {model_name}; "
            "regenerate the model artifacts before using the prediction demo."
        )
    return Path(artifact_directory) / expected_filename


def _slug(value: str) -> str:
    """Match the model artifact naming convention from the experiment module."""
    return "_".join("".join(char.lower() if char.isalnum() else " " for char in value).split())


def load_model_artifact(path: str | Path) -> Any:
    """Load an existing local joblib model; this helper never trains a model."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Fitted model artifact is missing: {source}")
    try:
        return joblib.load(source)
    except (EOFError, ImportError, IndexError, KeyError, TypeError, pickle.UnpicklingError) as exc:
        raise ValueError("Could not load the saved model. Restore a trusted compatible local artifact; see README setup.") from exc


def cohort_filter_defaults(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Select every recorded category and the full absence range for one subject."""
    if dataframe.empty:
        raise ValueError("Cohort filter defaults require a non-empty subject dataset.")
    fields = {"schools": "school", "sexes": "sex", "studytimes": "studytime",
              "failures": "failures", "medu": "Medu", "fedu": "Fedu"}
    return {**{key: sorted(dataframe[column].dropna().unique().tolist()) for key, column in fields.items()},
            "absences": (int(dataframe.absences.min()), int(dataframe.absences.max()))}


def filter_subject_data(
    dataframe: pd.DataFrame,
    *,
    schools: Sequence[Any] | None = None,
    sexes: Sequence[Any] | None = None,
    studytimes: Sequence[Any] | None = None,
    failures: Sequence[Any] | None = None,
    medu: Sequence[Any] | None = None,
    fedu: Sequence[Any] | None = None,
    absences: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Return records satisfying every requested filter; empty selections mean no rows."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Dashboard filters require a pandas DataFrame.")
    selections = {
        "school": schools,
        "sex": sexes,
        "studytime": studytimes,
        "failures": failures,
        "Medu": medu,
        "Fedu": fedu,
    }
    filtered = dataframe
    for column, values in selections.items():
        if values is not None:
            if column not in filtered.columns:
                raise ValueError(f"Cannot filter on missing column {column}.")
            filtered = filtered.loc[filtered[column].isin(values)]
    if absences is not None:
        if "absences" not in filtered.columns:
            raise ValueError("Cannot filter on missing column absences.")
        low, high = absences
        if low > high:
            raise ValueError("Absence filter minimum cannot exceed its maximum.")
        filtered = filtered.loc[filtered["absences"].between(low, high, inclusive="both")]
    return filtered.copy()


def grade_distribution(dataframe: pd.DataFrame, grades: Sequence[str] = GRADE_COLUMNS) -> pd.DataFrame:
    """Summarize selected grade columns as score counts and within-grade percentages."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("Grade distribution requires a non-empty DataFrame.")
    if not grades:
        raise ValueError("Select at least one grade column.")
    unknown = set(grades).difference(GRADE_COLUMNS)
    if unknown:
        raise ValueError("Unknown grade column(s): " + ", ".join(sorted(unknown)))
    rows: list[dict[str, Any]] = []
    for grade in grades:
        if grade not in dataframe.columns:
            raise ValueError(f"Grade column {grade} is missing.")
        values = pd.to_numeric(dataframe[grade], errors="coerce").dropna()
        if values.empty:
            continue
        numeric_values = values.to_numpy(dtype=float)
        if not np.isfinite(numeric_values).all() or (
            (numeric_values < 0) | (numeric_values > 20) | (numeric_values % 1 != 0)
        ).any():
            raise ValueError(f"{grade} values must be finite integer grades in the range 0–20.")
        for score in range(21):
            count = int((values == score).sum())
            rows.append(
                {
                    "grade": grade,
                    "score": score,
                    "count": count,
                    "percent": 100.0 * count / len(values),
                }
            )
    return pd.DataFrame(rows)


def association_summary(dataframe: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Aggregate G3 descriptives by one supported study, absence, or parent factor."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("Association summaries require a non-empty DataFrame.")
    if factor not in ASSOCIATION_FACTORS:
        raise ValueError(f"Unsupported association factor: {factor}")
    missing = [column for column in (factor, "G3") if column not in dataframe.columns]
    if missing:
        raise ValueError("Required association column(s) are missing: " + ", ".join(missing))
    working = dataframe[[factor, "G3"]].dropna().copy()
    if working.empty:
        return pd.DataFrame(columns=["category", "n", "mean", "median", "std", "q1", "q3"])
    if not pd.api.types.is_numeric_dtype(working["G3"].dtype):
        raise TypeError("G3 must be numeric for an association summary.")
    grade_values = working["G3"].to_numpy(dtype=float)
    if not np.isfinite(grade_values).all() or ((grade_values < 0) | (grade_values > 20)).any():
        raise ValueError("G3 values must be finite and within the 0–20 grade scale.")
    working = working.sort_values(factor, kind="stable")

    if factor == "absences":
        labels = ("0", "1", "2–3", "4–5", "6–10", "11+")
        working["category"] = pd.cut(
            working[factor],
            bins=[-1, 0, 1, 3, 5, 10, np.inf],
            labels=labels,
            include_lowest=True,
            ordered=True,
        )
    elif factor == "studytime":
        working["category"] = working[factor].map(STUDYTIME_LABELS).fillna(working[factor].astype(str))
    elif factor in ("Medu", "Fedu"):
        working["category"] = working[factor].map(EDUCATION_LABELS).fillna(working[factor].astype(str))
    else:
        working["category"] = working[factor].astype(str)

    summary = (
        working.groupby("category", sort=False, observed=False)["G3"]
        .agg(
            n="count",
            mean="mean",
            median="median",
            std="std",
            q1=lambda values: values.quantile(0.25),
            q3=lambda values: values.quantile(0.75),
        )
        .reset_index()
    )
    return summary.loc[summary["n"] > 0].reset_index(drop=True)


def build_prediction_frame(
    feature_values: dict[str, Any], feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Create one correctly ordered inference row and reject leakage or missing fields."""
    columns = tuple(feature_columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Prediction feature schema must contain unique feature names.")
    forbidden = EXCLUDED_PREDICTORS.intersection(columns)
    if forbidden:
        raise ValueError("Prediction features include excluded columns: " + ", ".join(sorted(forbidden)))
    if set(feature_values) != set(columns):
        missing = set(columns).difference(feature_values)
        extra = set(feature_values).difference(columns)
        details = []
        if missing:
            details.append("missing " + ", ".join(sorted(missing)))
        if extra:
            details.append("unexpected " + ", ".join(sorted(extra)))
        raise ValueError("Prediction input does not match the model schema: " + "; ".join(details))
    values = [feature_values[column] for column in columns]
    if any(not pd.api.types.is_scalar(value) for value in values):
        raise ValueError("Each prediction input must be one scalar value.")
    if any(pd.isna(value) for value in values):
        raise ValueError("Prediction inputs cannot contain missing values.")
    for column, value in zip(columns, values):
        if column in CATEGORY_LEVELS and value not in CATEGORY_LEVELS[column]:
            raise ValueError(f"Prediction input {column} has an unrecognized category.")
        if column in INTEGER_RANGES:
            low, high = INTEGER_RANGES[column]
            if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or float(value) % 1 != 0 or not low <= value <= high):
                raise ValueError(f"Prediction input {column} must be an integer in {low}–{high}.")
    return pd.DataFrame([dict(zip(columns, values))], columns=columns)


def predict_single_grade(model: Any, prediction_frame: pd.DataFrame, feature_columns: Sequence[str]) -> float:
    """Call an already-loaded estimator for exactly one row; never fit or retrain."""
    expected = tuple(feature_columns)
    if tuple(prediction_frame.columns) != expected or len(prediction_frame) != 1:
        raise ValueError("Prediction frame must contain one row in the exact model feature order.")
    fitted_columns = getattr(model, "feature_names_in_", None)
    if fitted_columns is not None and tuple(str(column) for column in fitted_columns) != expected:
        raise ValueError("Loaded model feature names do not match the selected subject schema.")
    predictions = np.asarray(model.predict(prediction_frame), dtype=float).reshape(-1)
    if predictions.size != 1 or not np.isfinite(predictions[0]):
        raise ValueError("Loaded model did not return one finite grade estimate.")
    return float(predictions[0])

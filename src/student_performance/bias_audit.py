"""Descriptive subgroup errors from saved estimators; never fit or export student rows."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from student_performance.dashboard_logic import (
    MODEL_ORDER,
    SUBJECT_FILES,
    load_artifact_manifest,
    load_model_artifact,
    load_model_metrics,
    load_validated_subject_data,
    model_artifact_path,
    prediction_feature_columns,
)
from student_performance.modeling import calculate_regression_metrics


MIN_GROUP_N = 20
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
RESULTS_START = "<!-- SUBGROUP_RESULTS_START -->"
RESULTS_END = "<!-- SUBGROUP_RESULTS_END -->"


@dataclass(frozen=True)
class BiasAudit:
    """Aggregate outputs only; neither predictions nor student attributes are retained."""

    subgroup_metrics: pd.DataFrame
    verification: pd.DataFrame
    provenance: pd.DataFrame
    predictor_columns: Mapping[str, tuple[str, ...]]


def subgroup_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Use documented, fixed one-attribute groups without identifying intersections."""
    required = {"sex", "age", "address", "school", "famsize", "Medu", "Fedu"}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Subgroup inputs require complete sex, age, address, school, famsize, Medu, Fedu.")
    for column in ("age", "Medu", "Fedu"):
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"{column} must be numeric for the documented subgroup bands.")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values % 1 != 0).any():
            raise ValueError(f"{column} must contain finite integer codes.")
    for column in ("Medu", "Fedu"):
        if not frame[column].between(0, 4).all():
            raise ValueError(f"{column} must use education codes 0 through 4.")
    if not frame["age"].between(15, 22).all():
        raise ValueError("age must be within the documented 15–22 range.")
    labels = frame[["sex", "address", "school", "famsize"]].astype(str).copy()
    labels["age_band"] = np.where(frame["age"] < 18, "15–17", "18–22")
    for column in ("Medu", "Fedu"):
        labels[f"{column}_band"] = np.where(frame[column] <= 2, "0–2", "3–4")
    return labels


def summarize_subgroup_errors(
    actual: pd.Series,
    predictions: Mapping[str, np.ndarray],
    labels: pd.DataFrame,
    *,
    subject: str,
    min_group_n: int = MIN_GROUP_N,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    random_state: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Summarize aligned held-out errors, suppressing errors for undersized groups.

    Bootstrap intervals resample absolute errors for a fixed model and subgroup.
    They assume independent records and exclude fitting and split uncertainty.
    """
    if not isinstance(actual, pd.Series) or not actual.index.equals(labels.index):
        raise ValueError("Actual grades and subgroup labels must have the same ordered index.")
    if actual.empty or not actual.index.is_unique or labels.empty or labels.isna().any().any():
        raise ValueError("Subgroup evaluation requires nonempty, unique, complete held-out rows.")
    if min_group_n < 2 or n_resamples < 2:
        raise ValueError("Minimum group size and bootstrap resamples must each be at least two.")
    y_true = actual.to_numpy(dtype=float)
    if not np.isfinite(y_true).all():
        raise ValueError("Actual grades must be finite.")
    if not predictions:
        raise ValueError("At least one existing model's predictions are required.")
    records: list[dict[str, Any]] = []
    for model_name, predicted in predictions.items():
        y_pred = np.asarray(predicted, dtype=float)
        if y_pred.shape != y_true.shape or not np.isfinite(y_pred).all():
            raise ValueError("Predictions must be finite and match the held-out grade vector.")
        error = y_pred - y_true
        for attribute in labels:
            counts = labels[attribute].value_counts()
            has_small_group = bool((counts < min_group_n).any())
            for group in sorted(labels[attribute].unique(), key=str):
                mask = labels[attribute].to_numpy() == group
                group_error = error[mask]
                n = len(group_error)
                row = {
                    "subject": subject, "model": model_name, "attribute": attribute,
                    "group": str(group), "n": n, "mae": np.nan, "rmse": np.nan,
                    "mean_error_pred_minus_actual": np.nan,
                    "mae_ci_low": np.nan, "mae_ci_high": np.nan,
                    "status": f"withheld: n < {min_group_n}",
                }
                if n >= min_group_n and has_small_group:
                    # Overall metrics are public: publishing every other group
                    # would let a reader recover the small group's mean errors.
                    row["status"] = "withheld: complementary suppression"
                elif n >= min_group_n:
                    absolute_error = np.abs(group_error)
                    # Reset per group: repeatable results independent of model/group order.
                    rng = np.random.default_rng(random_state)
                    resampled = rng.choice(absolute_error, size=(n_resamples, n), replace=True)
                    low, high = np.quantile(resampled.mean(axis=1), [0.025, 0.975])
                    row.update(
                        mae=float(absolute_error.mean()),
                        rmse=float(np.sqrt(np.mean(group_error**2))),
                        mean_error_pred_minus_actual=float(group_error.mean()),
                        mae_ci_low=float(low), mae_ci_high=float(high),
                        status="descriptive; fixed-model bootstrap only",
                    )
                records.append(row)
    return pd.DataFrame(records)


def verify_holdout_metrics(
    actual: pd.Series,
    predicted: np.ndarray,
    saved: pd.Series,
    *,
    train_n: int,
) -> dict[str, float]:
    """Fail before reporting if replayed predictions disagree with saved evaluation."""
    if int(saved["test_n"]) != len(actual) or int(saved["train_n"]) != train_n:
        raise ValueError("Reconstructed split sizes do not match the saved evaluation.")
    calculated = calculate_regression_metrics(actual, predicted)
    # Original metrics were serialized to 8 significant digits, not full precision.
    for metric, value in calculated.items():
        if float(f"{value:.8g}") != float(saved[metric]):
            raise ValueError(f"Replayed {metric} does not match saved metrics; no subgroup report produced.")
    return calculated


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_saved_models(
    data_directory: str | Path,
    artifact_directory: str | Path,
    metrics_path: str | Path,
) -> BiasAudit:
    """Replay the manifest split and saved-model inference, validating every model.

    The earlier experiment did not persist row-level predictions or split indices.
    Raw order and manifest settings reconstruct the split; matching saved overall
    metrics is a consistency check, not proof of the original records' identity.
    """
    data_dir, artifacts_dir, metrics_source = map(Path, (data_directory, artifact_directory, metrics_path))
    manifest_path = artifacts_dir / "model_artifact_manifest.json"
    manifest = load_artifact_manifest(manifest_path)
    frames = load_validated_subject_data(data_dir)
    metrics = load_model_metrics(metrics_source)
    if (manifest.get("target") != "G3"
            or set(manifest.get("excluded_predictors", [])) != {"G1", "G2", "G3", "absences"}
            or not isinstance(manifest.get("random_state"), int)
            or not isinstance(manifest.get("test_size"), (int, float))
            or not 0 < manifest["test_size"] < 1):
        raise ValueError("The manifest must define the original G3 exclusions and deterministic split.")
    summaries, verification, provenance = [], [], []
    schemas = {}
    for subject, frame in frames.items():
        record = manifest["subjects"][subject]
        if record.get("rows") != len(frame):
            raise ValueError(f"{subject} row count does not match the saved manifest.")
        columns = prediction_feature_columns(manifest, subject, frame)
        schemas[subject] = columns
        train_positions, test_positions = train_test_split(
            np.arange(len(frame)), random_state=manifest["random_state"],
            test_size=manifest["test_size"],
        )
        if record.get("test_n") != len(test_positions) or record.get("train_n") != len(train_positions):
            raise ValueError(f"{subject} split sizes do not match the manifest.")
        holdout = frame.iloc[test_positions]
        predictions = {}
        for model_name in MODEL_ORDER:
            saved_rows = metrics.loc[(metrics["subject"] == subject) & (metrics["model"] == model_name)]
            if len(saved_rows) != 1:
                raise ValueError(f"Exactly one saved metric row is required for {subject} / {model_name}.")
            artifact_path = model_artifact_path(artifacts_dir, manifest, subject, model_name)
            estimator = load_model_artifact(artifact_path)
            if tuple(getattr(estimator, "feature_names_in_", ())) != columns:
                raise ValueError(f"Saved model inputs differ from the manifest for {subject} / {model_name}.")
            predicted = np.asarray(estimator.predict(holdout.loc[:, list(columns)]), dtype=float)
            measured = verify_holdout_metrics(
                holdout["G3"], predicted, saved_rows.iloc[0], train_n=len(train_positions)
            )
            predictions[model_name] = predicted
            verification.append({"subject": subject, "model": model_name, "test_n": len(holdout), **measured})
            provenance.append({
                "subject": subject, "model": model_name, "source_file": SUBJECT_FILES[subject],
                "source_sha256": _sha256(data_dir / SUBJECT_FILES[subject]),
                "artifact_file": artifact_path.name, "artifact_sha256": _sha256(artifact_path),
                "manifest_sha256": _sha256(manifest_path), "metrics_sha256": _sha256(metrics_source),
                "random_state": manifest["random_state"], "test_size": manifest["test_size"],
                "test_n": len(holdout),
            })
        summaries.append(summarize_subgroup_errors(
            holdout["G3"], predictions, subgroup_labels(holdout), subject=subject,
        ))
    return BiasAudit(pd.concat(summaries, ignore_index=True), pd.DataFrame(verification), pd.DataFrame(provenance), schemas)


def render_subgroup_results(audit: BiasAudit) -> str:
    """Render all preselected groups for LR/RF plus baseline sex comparisons."""
    def interval(row: pd.Series) -> str:
        if pd.isna(row["mae"]):
            if row["status"] == "withheld: complementary suppression":
                return "withheld (complement)"
            return f"withheld (n < {MIN_GROUP_N})"
        return f"{row['mae']:.3f} [{row['mae_ci_low']:.3f}, {row['mae_ci_high']:.3f}]"

    sections = ["### Overall consistency check\n\nAll six saved estimators reproduce the committed overall MAE, RMSE, and R² to the saved CSV precision. No model was fitted or changed.\n",
                "| Subject | Model | Held-out n | MAE | RMSE | R² |",
                "| --- | --- | --- | --- | --- | --- |"]
    for row in audit.verification.itertuples(index=False):
        sections.append(f"| {row.subject} | {row.model} | {row.test_n} | {row.mae:.3f} | {row.rmse:.3f} | {row.r2:.3f} |")
    for subject, subset in audit.subgroup_metrics.groupby("subject", sort=False):
        sections.extend([
            f"\n### {subject}: descriptive subgroup errors\n",
            "Each cell is MAE [pointwise 95% bootstrap interval], in grade points. Counts are the same for all three models.\n",
            "| Attribute | Recorded group / band | Held-out n | Linear Regression | Random Forest |",
            "| --- | --- | --- | --- | --- |",
        ])
        for (attribute, group), rows in subset.groupby(["attribute", "group"], sort=False):
            indexed = rows.set_index("model")
            linear, forest = indexed.loc["Linear Regression"], indexed.loc["Random Forest"]
            sections.append(f"| {attribute} | {group} | {int(linear['n'])} | {interval(linear)} | {interval(forest)} |")
    sections.extend([
        "\n### Dummy baseline: sex groups\n",
        "The baseline ignores all input attributes and predicts the training mean. Its subgroup errors can still differ when group grade distributions differ. All baseline subgroup summaries are included in the CSV.\n",
        "| Subject | Recorded sex | Held-out n | Baseline MAE [95% interval] |",
        "| --- | --- | --- | --- |",
    ])
    baseline = audit.subgroup_metrics.loc[
        (audit.subgroup_metrics["model"] == "Dummy baseline") & (audit.subgroup_metrics["attribute"] == "sex")
    ]
    for _, row in baseline.iterrows():
        sections.append(f"| {row['subject']} | {row['group']} | {int(row['n'])} | {interval(row)} |")
    return "\n".join(sections)


def update_subgroup_section(report: str, audit: BiasAudit) -> str:
    """Keep authored ethics guidance intact while replacing only measured results."""
    if report.count(RESULTS_START) != 1 or report.count(RESULTS_END) != 1:
        raise ValueError("The ethics report must contain exactly one pair of subgroup markers.")
    before, remainder = report.split(RESULTS_START)
    if RESULTS_END not in remainder:
        raise ValueError("Subgroup markers must appear in start/end order.")
    _, after = remainder.split(RESULTS_END)
    return f"{before}{RESULTS_START}\n\n{render_subgroup_results(audit)}\n\n{RESULTS_END}{after}"

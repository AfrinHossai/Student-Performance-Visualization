"""Run and report subject-specific, leakage-safe grade prediction experiments."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from student_performance.modeling import MODEL_ORDER, SubjectModelResult, train_subject_models
from student_performance.validation import validate_dataframe


SUBJECT_FILES = {
    "Mathematics": "student-mat.csv",
    "Portuguese": "student-por.csv",
}

def load_validated_subject_datasets(data_directory: str | Path) -> dict[str, pd.DataFrame]:
    """Read and validate the two raw files independently; never join subjects."""
    data_dir = Path(data_directory)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {data_dir}")

    frames: dict[str, pd.DataFrame] = {}
    for subject, filename in SUBJECT_FILES.items():
        source = data_dir / filename
        if not source.is_file():
            raise FileNotFoundError(f"Required {subject} file is missing: {source}")
        dataframe = pd.read_csv(source, sep=";")
        validation = validate_dataframe(dataframe, dataset_name=filename, source_path=source)
        if not validation.is_valid:
            raise ValueError(
                f"{subject} dataset failed existing validation: " + "; ".join(validation.errors)
            )
        dataframe.attrs["subject"] = subject
        frames[subject] = dataframe
    return frames


def _make_model_figures(predictions: pd.DataFrame, output_directory: Path, subject: str) -> tuple[Path, Path]:
    """Draw diagnostics from existing predictions without fitting or altering models."""
    from student_performance.static_plots import create_model_figures

    return create_model_figures(predictions, output_directory, subject)


def _markdown_table(dataframe: pd.DataFrame, *, float_format: str = ".3f") -> str:
    """Format a concise pipe table without requiring tabulate."""
    if dataframe.empty:
        return "(No rows.)"
    columns = [str(column) for column in dataframe.columns]
    rows = [[str(value) for value in row] for row in dataframe.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _best_model_comparison(metrics: pd.DataFrame, subject: str) -> str:
    rows = metrics.loc[metrics["subject"] == subject].set_index("model")
    baseline_mae = float(rows.loc["Dummy baseline", "mae"])
    candidates = rows.loc[["Linear Regression", "Random Forest"]]
    best_name = str(candidates["mae"].idxmin())
    best_mae = float(candidates.loc[best_name, "mae"])
    if best_mae < baseline_mae:
        reduction = (baseline_mae - best_mae) / baseline_mae * 100.0
        return (
            f"{best_name} had the lowest held-out MAE ({best_mae:.3f}), an {reduction:.1f}% "
            f"reduction from the dummy baseline ({baseline_mae:.3f})."
        )
    return (
        f"Neither fitted model beat the dummy baseline on held-out MAE ({baseline_mae:.3f}); "
        f"the lowest non-baseline MAE was {best_mae:.3f} ({best_name})."
    )


def _write_model_report(
    *,
    path: Path,
    metrics: pd.DataFrame,
    results: dict[str, SubjectModelResult],
    figure_paths: dict[str, tuple[Path, Path]],
    analysis_command: str,
) -> None:
    result_sections: list[str] = []
    for subject, result in results.items():
        subject_metrics = metrics.loc[metrics["subject"] == subject, ["model", "train_n", "test_n", "mae", "rmse", "r2"]].copy()
        subject_metrics[["mae", "rmse", "r2"]] = subject_metrics[["mae", "rmse", "r2"]].round(3)
        cv_params = ", ".join(f"{key.removeprefix('regressor__')}={value!r}" for key, value in result.best_rf_params.items())
        permutation = result.permutation_importances.loc[
            result.permutation_importances["model"] == "Random Forest"
        ].sort_values("importance_mean", ascending=False).head(5)
        importance_table = permutation[["feature", "importance_mean", "importance_std"]].copy()
        importance_table["importance_mean"] = importance_table["importance_mean"].map(lambda value: _fmt(float(value)))
        importance_table["importance_std"] = importance_table["importance_std"].map(lambda value: _fmt(float(value)))
        coefficient_table = result.linear_coefficients.sort_values(
            "absolute_coefficient", ascending=False
        ).head(5)[["feature", "coefficient"]].copy()
        coefficient_table["coefficient"] = coefficient_table["coefficient"].map(lambda value: _fmt(float(value)))
        figures = figure_paths[subject]
        formerly_hidden = int((result.predictions["residual"].abs() > 10.5).sum())
        result_sections.append(
            f"""### {subject} (n={result.train_size + result.test_size}; train n={result.train_size}; test n={result.test_size})

{_markdown_table(subject_metrics)}

{_best_model_comparison(metrics, subject)}

The Random Forest selected `{cv_params}` using 5-fold training-only cross-validation (mean CV MAE {_fmt(result.best_rf_cv_mae)}). The held-out metrics above use the same fixed split for all three models.

![{subject} held-out actual vs predicted](figures/{figures[0].name})

The three model panels share grade-point scales, with the full 0–20 target range and padding for boundary points. The dashed diagonal represents perfect predictions. The baseline is horizontal because it predicts one training mean; fitted predictions concentrate in a narrower range than the observed grades, with substantial errors at the extremes. Panels contain the same held-out records and provide descriptive diagnostics, not independent samples or calibrated prediction intervals.

![{subject} held-out residuals](figures/{figures[1].name})

Residuals are actual minus predicted in grade points: negative values mean overprediction. The previous fixed ±10.5 view would hide {formerly_hidden} model–record points on this holdout; the corrected symmetric data-aware limits display all residuals without changing predictions or scores. Large errors remain visible, including overprediction of some zero-grade records. The two subject files may share students; these diagnostics do not establish external validity. See the [static visualization inventory](static_visualization_audit.md) for sources, axes, and review notes.

Top Random Forest permutation importance on the test set (importance is the mean increase in MAE after shuffling a source feature; negative values indicate the shuffled feature happened to score better):

{_markdown_table(importance_table)}

Largest absolute standardized linear coefficients (numeric columns were standardized; categorical indicators are relative to their dropped reference level):

{_markdown_table(coefficient_table)}

These model explanations describe predictive behavior for this fitted sample. They are not estimates of causal influence. The permutation ranking uses a small held-out sample and should be treated as uncertain.
"""
        )

    full_metrics = metrics[["subject", "model", "train_n", "test_n", "mae", "rmse", "r2"]].copy()
    full_metrics[["mae", "rmse", "r2"]] = full_metrics[["mae", "rmse", "r2"]].round(3)
    text = f"""# Early Prediction Model Evaluation: UCI Student Performance

## Reproducibility

Run from the repository root after installing project and development dependencies and downloading the official UCI files:

```bash
{analysis_command}
./.venv/bin/python -m pytest -q
```

The script reads each semicolon-delimited raw file independently, validates it with `src/student_performance/validation.py`, and does not modify or concatenate raw records. The models and subject identity remain separate throughout.

## Research question and leakage control

The task is early prediction of numeric final grade `G3` (0–20), separately for Mathematics and Portuguese. `G1`, `G2`, and `G3` are removed from the predictor frame; `G3` is used only as the target. Cumulative `absences` is also excluded because its observation window may extend beyond an early prediction point. The remaining demographic, family, school, and questionnaire fields are used as predictors. The project EDA found strong contemporaneous associations between earlier grades and `G3`; using `G1` or `G2` would leak information from later grading periods into an early prediction task.

## Data and preprocessing

The data come from the official [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student%2Bperformance). The validated source files contain 395 Mathematics records and 649 Portuguese records, each with 33 columns, no duplicate rows, and no missing values. The experiments use 80% training and 20% test partitions generated by `train_test_split(random_state=42)` separately for each subject. All three models use the same subject-specific held-out partition. Numeric missing-value imputation uses the training median; categorical missing-value imputation uses the training mode; categories are one-hot encoded with unknown levels ignored. These operations live inside scikit-learn Pipelines and ColumnTransformers, so each RF cross-validation fold fits its own preprocessing. Linear Regression also standardizes numeric columns. The baseline predicts the training-set mean.

Random Forest hyperparameter selection uses 5-fold shuffled `KFold(random_state=42)` on training data only, with mean absolute error as the selection score. The conservative grid uses 200 trees, `max_depth` in {{`None`, 12}}, `min_samples_leaf` in {{2, 5}}, and `max_features` in {{1.0, `sqrt`}}. No test data is used for fitting or tuning. The same test predictions are used to report MAE, RMSE, and R² for all models.

## Held-out results

MAE and RMSE are grade points on the 0–20 scale; lower is better. R² is unitless. These are single-holdout estimates, not confidence intervals.

{_markdown_table(full_metrics)}

{''.join(result_sections)}

## Interpretability

Raw-feature permutation importance is the increase in held-out MAE after randomly shuffling one input column; a larger positive value means predictions relied more on that feature in this particular fitted model and holdout. Correlated fields can share or mask importance, and the small test sets make rankings unstable. Linear coefficients are conditional model coefficients, not effects under an intervention. Neither measure supports causal claims.

## Limitations

- The Mathematics test set is small, so its point estimates and importance rankings can vary substantially with a different split. A single holdout does not quantify uncertainty; scores are descriptive for this split.
- The source covers two secondary schools in Portugal. Questionnaire fields may contain measurement or response bias, and external performance is unknown.
- The subject datasets may include some of the same students. They were analyzed independently rather than concatenated, but a student could fall in a training partition for one subject and a test partition for the other. Cross-subject comparisons are therefore not independent.
- `absences` is excluded conservatively because its timing is not documented for the proposed early prediction point. Other covariates are treated as available at prediction time based on their field definitions; timing should be confirmed before deployment.
- The model explanations are predictive summaries, not causal estimates. No claims about intervention effects are made.
- The saved `.joblib` models are local artifacts under `models/artifacts/`, excluded from Git. They should be loaded only in a trusted environment and may require compatible scikit-learn versions.

## Outputs

Comparison metrics: `reports/tables/model_metrics.csv`. Random Forest training CV results: `reports/tables/model_rf_cv_search.csv`. Test-set permutation importance: `reports/tables/model_permutation_importance.csv`. Linear coefficients: `reports/tables/model_linear_coefficients.csv`. Local model artifacts are saved separately under `models/artifacts/` for later integration.
"""
    path.write_text(text, encoding="utf-8")


def run_model_experiments(
    data_directory: str | Path,
    report_directory: str | Path,
    artifact_directory: str | Path,
    *,
    analysis_command: str = "./.venv/bin/python scripts/run_model_experiments.py",
    random_state: int = 42,
    test_size: float = 0.20,
    cv_splits: int = 5,
    permutation_repeats: int = 20,
) -> dict[str, Any]:
    """Run both subject experiments, writing tables, plots, report, and artifacts."""
    frames = load_validated_subject_datasets(data_directory)
    report_dir = Path(report_directory)
    figures_dir = report_dir / "figures"
    tables_dir = report_dir / "tables"
    artifacts_dir = Path(artifact_directory)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, SubjectModelResult] = {}
    figure_paths: dict[str, tuple[Path, Path]] = {}
    manifest: dict[str, Any] = {
        "target": "G3",
        "excluded_predictors": ["G1", "G2", "G3", "absences"],
        "random_state": random_state,
        "test_size": test_size,
        "cv_splits": cv_splits,
        "package_versions": {
            package: version(package)
            for package in ("numpy", "pandas", "scikit-learn", "matplotlib")
        },
        "subjects": {},
    }
    metrics_parts: list[pd.DataFrame] = []
    cv_parts: list[pd.DataFrame] = []
    importance_parts: list[pd.DataFrame] = []
    coefficient_parts: list[pd.DataFrame] = []

    for subject, dataframe in frames.items():
        result = train_subject_models(
            dataframe,
            subject=subject,
            artifact_directory=artifacts_dir,
            random_state=random_state,
            test_size=test_size,
            cv_splits=cv_splits,
            permutation_repeats=permutation_repeats,
        )
        results[subject] = result
        metrics_parts.append(result.metrics)
        cv_parts.append(result.rf_cv_results)
        importance_parts.append(result.permutation_importances)
        coefficient_parts.append(result.linear_coefficients)
        figure_paths[subject] = _make_model_figures(result.predictions, figures_dir, subject)
        manifest["subjects"][subject] = {
            "rows": len(dataframe),
            "predictor_columns": list(result.feature_columns),
            "train_n": result.train_size,
            "test_n": result.test_size,
            "best_random_forest_params": result.best_rf_params,
            "best_random_forest_cv_mae": result.best_rf_cv_mae,
            "artifacts": {name: str(path) for name, path in result.artifact_paths.items()},
        }

    metrics = pd.concat(metrics_parts, ignore_index=True)
    cv_results = pd.concat(cv_parts, ignore_index=True)
    importances = pd.concat(importance_parts, ignore_index=True)
    coefficients = pd.concat(coefficient_parts, ignore_index=True)
    metrics.to_csv(tables_dir / "model_metrics.csv", index=False, float_format="%.8g")
    cv_results.to_csv(tables_dir / "model_rf_cv_search.csv", index=False, float_format="%.8g")
    importances.to_csv(tables_dir / "model_permutation_importance.csv", index=False, float_format="%.8g")
    coefficients.to_csv(tables_dir / "model_linear_coefficients.csv", index=False, float_format="%.8g")
    manifest_path = artifacts_dir / "model_artifact_manifest.json"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report_path = report_dir / "model_evaluation.md"
    _write_model_report(
        path=report_path,
        metrics=metrics,
        results=results,
        figure_paths=figure_paths,
        analysis_command=analysis_command,
    )
    return {
        "metrics": metrics,
        "results": results,
        "figures": tuple(path for paths in figure_paths.values() for path in paths),
        "tables": (
            tables_dir / "model_metrics.csv",
            tables_dir / "model_rf_cv_search.csv",
            tables_dir / "model_permutation_importance.csv",
            tables_dir / "model_linear_coefficients.csv",
        ),
        "report_path": report_path,
        "artifact_manifest": manifest_path,
    }

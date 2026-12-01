"""Reproducible, subject-separated exploratory summaries for UCI Student Performance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu, spearmanr

from student_performance.validation import validate_dataframe


SUBJECT_FILES = {
    "Mathematics": "student-mat.csv",
    "Portuguese": "student-por.csv",
}
GRADE_COLUMNS = ("G1", "G2", "G3")
GRADE_VALUES = tuple(range(21))
ORDINAL_FACTORS = ("studytime", "absences", "failures", "Medu", "Fedu")
CATEGORICAL_FACTORS = (
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "higher",
    "internet",
    "romantic",
)
FACTOR_LABELS = {
    "studytime": "Weekly study time",
    "absences": "School absences",
    "failures": "Past class failures",
    "Medu": "Mother's education",
    "Fedu": "Father's education",
    "school": "School",
    "sex": "Sex",
    "address": "Home address",
    "famsize": "Family size",
    "Pstatus": "Parents' cohabitation",
    "schoolsup": "School support",
    "famsup": "Family support",
    "paid": "Paid subject classes",
    "activities": "Extracurricular activities",
    "higher": "Higher education aspiration",
    "internet": "Internet access",
    "romantic": "Romantic relationship",
}
SUBJECT_COLORS = {"Mathematics": "#0072B2", "Portuguese": "#D55E00"}


@dataclass(frozen=True)
class EDAArtifacts:
    """Paths and tables produced by a full EDA run."""

    grade_summary: pd.DataFrame
    grade_distribution: pd.DataFrame
    associations: pd.DataFrame
    categorical_groups: pd.DataFrame
    figures: tuple[Path, ...]
    report_path: Path
    statistical_report_path: Path | None = None


def _check_subject_frames(
    subject_frames: Mapping[str, pd.DataFrame], required_columns: Sequence[str] = ()
) -> None:
    if not isinstance(subject_frames, Mapping) or not subject_frames:
        raise ValueError("Provide a non-empty mapping of subject names to DataFrames.")
    for subject, dataframe in subject_frames.items():
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("Every subject must have a non-empty string name.")
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"Data for {subject!r} must be a pandas DataFrame.")
        if dataframe.empty:
            raise ValueError(f"Data for {subject!r} contains no rows.")
        missing = [column for column in required_columns if column not in dataframe.columns]
        if missing:
            raise ValueError(
                f"Data for {subject!r} is missing required column(s): "
                + ", ".join(missing)
            )


def load_subject_datasets(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load and validate each subject file independently using semicolon delimiters."""
    data_directory = Path(data_dir)
    if not data_directory.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {data_directory}")

    subject_frames: dict[str, pd.DataFrame] = {}
    for subject, filename in SUBJECT_FILES.items():
        source_path = data_directory / filename
        if not source_path.is_file():
            raise FileNotFoundError(f"Required {subject} dataset is missing: {source_path}")
        dataframe = pd.read_csv(source_path, sep=";")
        validation = validate_dataframe(
            dataframe,
            dataset_name=filename,
            source_path=source_path,
        )
        if not validation.is_valid:
            raise ValueError(
                f"{subject} dataset failed validation: " + "; ".join(validation.errors)
            )
        dataframe.attrs["subject"] = subject
        subject_frames[subject] = dataframe
    return subject_frames


def _validated_grade_values(
    series: pd.Series, *, subject: str, grade: str
) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(series.dtype):
        raise TypeError(f"{subject} {grade} must be numeric; found {series.dtype}.")
    values = series.dropna()
    if values.empty:
        raise ValueError(f"{subject} {grade} contains no observed values.")
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{subject} {grade} contains non-finite values.")
    if ((array < 0) | (array > 20) | (array % 1 != 0)).any():
        raise ValueError(f"{subject} {grade} values must be integers in the range 0–20.")
    return values


def summarize_grades(
    subject_frames: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-subject grade statistics and discrete score frequencies."""
    _check_subject_frames(subject_frames, GRADE_COLUMNS)
    summary_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []

    for subject, dataframe in subject_frames.items():
        for grade in GRADE_COLUMNS:
            series = dataframe[grade]
            values = _validated_grade_values(series, subject=subject, grade=grade)
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            summary_rows.append(
                {
                    "subject": subject,
                    "grade": grade,
                    "n": int(values.count()),
                    "missing_n": int(series.isna().sum()),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "median": float(values.median()),
                    "q1": q1,
                    "q3": q3,
                    "iqr": q3 - q1,
                    "min": int(values.min()),
                    "max": int(values.max()),
                }
            )
            counts = values.value_counts().reindex(GRADE_VALUES, fill_value=0)
            for score, count in counts.items():
                distribution_rows.append(
                    {
                        "subject": subject,
                        "grade": grade,
                        "score": int(score),
                        "count": int(count),
                        "percent": 100.0 * int(count) / int(values.count()),
                    }
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(distribution_rows)


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Return Benjamini–Hochberg adjusted p-values, preserving input order."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid_indices = np.flatnonzero(np.isfinite(values))
    if not len(valid_indices):
        return adjusted

    order = np.argsort(values[valid_indices])
    sorted_indices = valid_indices[order]
    sorted_p = values[sorted_indices]
    ranks = np.arange(1, len(sorted_p) + 1, dtype=float)
    sorted_adjusted = sorted_p * len(sorted_p) / ranks
    sorted_adjusted = np.minimum.accumulate(sorted_adjusted[::-1])[::-1]
    adjusted[sorted_indices] = np.clip(sorted_adjusted, 0.0, 1.0)
    return adjusted


def benjamini_yekutieli(p_values: Sequence[float]) -> np.ndarray:
    """Adjust the same finite-p family for arbitrary dependence between tests.

    BY multiplies the BH adjustment by the harmonic sum H_m and caps at 1.
    Missing p-values remain missing and are excluded from the family size.
    This does not correct invalid individual p-values or dependent observations.
    """
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or np.isinf(values).any() or ((values < 0) | (values > 1)).any():
        raise ValueError("p-values must be a one-dimensional sequence in [0, 1] or NaN.")
    m = int(np.isfinite(values).sum())
    harmonic = np.sum(1.0 / np.arange(1, m + 1))
    return np.minimum(1.0, benjamini_hochberg(values) * harmonic)


def association_sensitivity(associations: pd.DataFrame) -> pd.DataFrame:
    """Add a BY sensitivity check without changing any original test results."""
    results = associations.copy(deep=True)
    results["q_value_by"] = benjamini_yekutieli(results["p_value"].to_numpy())
    results["significant_by_0_05"] = results["q_value_by"] < 0.05
    return results


def _association_record(
    *,
    subject: str,
    factor: str,
    method: str,
    n: int,
    statistic: float = np.nan,
    p_value: float = np.nan,
    effect_size_name: str = "",
    effect_size: float = np.nan,
    status: str = "tested",
    **details: Any,
) -> dict[str, Any]:
    return {
        "subject": subject,
        "factor": factor,
        "factor_label": FACTOR_LABELS.get(factor, factor),
        "method": method,
        "n": n,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "effect_size_name": effect_size_name,
        "effect_size": float(effect_size),
        "status": status,
        **details,
    }


def analyze_g3_associations(
    subject_frames: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test subject-specific G3 associations using rank-based methods.

    Numeric and ordinal factors use Spearman correlation. Categorical factors use
    Mann–Whitney U for two groups or Kruskal–Wallis for more than two groups.
    Missing values are omitted pairwise; no grades or predictors are imputed.
    """
    factors = (*ORDINAL_FACTORS, *CATEGORICAL_FACTORS)
    _check_subject_frames(subject_frames, ("G3", *factors))
    records: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []

    for subject, dataframe in subject_frames.items():
        if not pd.api.types.is_numeric_dtype(dataframe["G3"].dtype):
            raise TypeError(f"{subject} G3 must be numeric.")
        for factor in ORDINAL_FACTORS:
            if not pd.api.types.is_numeric_dtype(dataframe[factor].dtype):
                raise TypeError(f"{subject} {factor} must be numeric or ordinal numeric.")
            pair = dataframe[[factor, "G3"]].dropna()
            n = len(pair)
            if n < 3 or pair[factor].nunique() < 2 or pair["G3"].nunique() < 2:
                records.append(
                    _association_record(
                        subject=subject,
                        factor=factor,
                        method="Spearman rank correlation",
                        n=n,
                        effect_size_name="Spearman rho",
                        status="not testable: insufficient variation or n < 3",
                    )
                )
                continue
            result = spearmanr(pair[factor], pair["G3"])
            records.append(
                _association_record(
                    subject=subject,
                    factor=factor,
                    method="Spearman rank correlation",
                    n=n,
                    statistic=result.statistic,
                    p_value=result.pvalue,
                    effect_size_name="Spearman rho",
                    effect_size=result.statistic,
                )
            )

        for factor in CATEGORICAL_FACTORS:
            pair = dataframe[[factor, "G3"]].dropna()
            levels = sorted(pair[factor].unique().tolist(), key=str)
            grouped = [(level, pair.loc[pair[factor] == level, "G3"]) for level in levels]
            for level, values in grouped:
                group_rows.append(
                    {
                        "subject": subject,
                        "factor": factor,
                        "factor_label": FACTOR_LABELS[factor],
                        "level": str(level),
                        "n": int(values.count()),
                        "mean_g3": float(values.mean()),
                        "median_g3": float(values.median()),
                        "q1_g3": float(values.quantile(0.25)),
                        "q3_g3": float(values.quantile(0.75)),
                    }
                )

            n = len(pair)
            if len(grouped) < 2 or any(len(values) < 2 for _, values in grouped):
                records.append(
                    _association_record(
                        subject=subject,
                        factor=factor,
                        method="Categorical rank comparison",
                        n=n,
                        effect_size_name="",
                        status="not testable: fewer than two adequately sized groups",
                    )
                )
                continue

            if len(grouped) == 2:
                level_1, values_1 = grouped[0]
                level_2, values_2 = grouped[1]
                result = mannwhitneyu(values_1, values_2, alternative="two-sided")
                effect_size = 2.0 * result.statistic / (len(values_1) * len(values_2)) - 1.0
                records.append(
                    _association_record(
                        subject=subject,
                        factor=factor,
                        method="Mann–Whitney U",
                        n=n,
                        statistic=result.statistic,
                        p_value=result.pvalue,
                        effect_size_name="Rank-biserial r",
                        effect_size=effect_size,
                        group_1=str(level_1),
                        n_1=len(values_1),
                        median_g3_1=float(values_1.median()),
                        group_2=str(level_2),
                        n_2=len(values_2),
                        median_g3_2=float(values_2.median()),
                    )
                )
            else:
                result = kruskal(*(values for _, values in grouped))
                k = len(grouped)
                effect_size = max(0.0, (result.statistic - k + 1) / (n - k))
                records.append(
                    _association_record(
                        subject=subject,
                        factor=factor,
                        method="Kruskal–Wallis H",
                        n=n,
                        statistic=result.statistic,
                        p_value=result.pvalue,
                        effect_size_name="Epsilon squared",
                        effect_size=effect_size,
                    )
                )

    associations = pd.DataFrame(records)
    for column in ("n_1", "n_2"):
        if column in associations.columns:
            associations[column] = pd.array(associations[column], dtype="Int64")
    associations["q_value"] = benjamini_hochberg(associations["p_value"].to_numpy())
    associations["significant_fdr_0_05"] = associations["q_value"] < 0.05
    group_summary = pd.DataFrame(group_rows)
    return associations, group_summary


def _save_figure(figure: plt.Figure, path: Path) -> Path:
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def _association_label(
    associations: pd.DataFrame, subject: str, factor: str
) -> str:
    if associations.empty:
        return ""
    match = associations.loc[
        (associations["subject"] == subject) & (associations["factor"] == factor)
    ]
    if match.empty:
        return ""
    row = match.iloc[0]
    if not np.isfinite(row["q_value"]):
        return "not testable"
    if row["method"] == "Spearman rank correlation":
        return f"rho={row['effect_size']:.2f}, q={row['q_value']:.3g}"
    return f"q={row['q_value']:.3g}"


def create_eda_figures(
    subject_frames: Mapping[str, pd.DataFrame],
    output_directory: str | Path,
    *,
    grade_distribution: pd.DataFrame | None = None,
    associations: pd.DataFrame | None = None,
) -> tuple[Path, ...]:
    """Create publication-ready plots with subject data shown in separate panels."""
    _check_subject_frames(
        subject_frames,
        ("G1", "G2", "G3", *ORDINAL_FACTORS, *CATEGORICAL_FACTORS),
    )
    figures_directory = Path(output_directory)
    figures_directory.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.9)
    subjects = list(subject_frames)
    outputs: list[Path] = []
    if associations is None:
        associations, _ = analyze_g3_associations(subject_frames)

    if grade_distribution is None:
        _, grade_distribution = summarize_grades(subject_frames)
    figure, axes = plt.subplots(
        len(subjects), 3, figsize=(13.0, 3.7 * len(subjects)),
        sharex=True, sharey=True, squeeze=False,
    )
    for row, subject in enumerate(subjects):
        for column, grade in enumerate(GRADE_COLUMNS):
            axis = axes[row, column]
            subset = grade_distribution.loc[
                (grade_distribution["subject"] == subject)
                & (grade_distribution["grade"] == grade)
            ]
            axis.bar(
                subset["score"],
                subset["percent"],
                width=0.86,
                color=SUBJECT_COLORS.get(subject, "#0072B2"),
                edgecolor="white",
                linewidth=0.35,
            )
            axis.set_title(f"{subject}: {grade}", loc="left", fontweight="bold")
            axis.set_xticks(range(0, 21, 2))
            axis.set_xlim(-0.7, 20.7)
            axis.set_ylim(bottom=0)
            axis.grid(axis="y", alpha=0.25)
            axis.grid(axis="x", visible=False)
            if column == 0:
                axis.set_ylabel("Students (%)")
            if row == 1:
                axis.set_xlabel("Grade (0–20)")
    figure.suptitle("Grade distributions by subject and grading period", fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    outputs.append(_save_figure(figure, figures_directory / "eda_grade_distributions.png"))

    ordinal_labels = {
        "studytime": "Weekly study time (category)",
        "failures": "Past class failures",
        "Medu": "Mother's education",
        "Fedu": "Father's education",
    }
    ordinal_factors = ("studytime", "failures", "Medu", "Fedu")
    figure, axes = plt.subplots(
        len(ordinal_factors),
        len(subjects),
        figsize=(6.25 * len(subjects), 13.0),
        sharey=True,
        squeeze=False,
    )
    for column, subject in enumerate(subjects):
        for row, factor in enumerate(ordinal_factors):
            axis = axes[row, column]
            dataframe = subject_frames[subject]
            order = sorted(dataframe[factor].dropna().unique().tolist())
            sns.boxplot(
                data=dataframe,
                x=factor,
                y="G3",
                order=order,
                color=SUBJECT_COLORS.get(subject, "#0072B2"),
                showfliers=False,
                width=0.65,
                linewidth=0.9,
                ax=axis,
            )
            axis.set_title(
                f"{ordinal_labels[factor]} ({_association_label(associations, subject, factor)})",
                loc="left",
                fontsize=9,
                fontweight="bold",
            )
            axis.set_xlabel("Category code")
            axis.set_ylim(-0.5, 20.5)
            axis.set_yticks(range(0, 21, 5))
            if column == 0:
                axis.set_ylabel("Final grade G3 (0–20)")
            else:
                axis.set_ylabel("")
    for column, subject in enumerate(subjects):
        axes[0, column].set_title(
            f"{subject} — {ordinal_labels['studytime']} "
            f"({_association_label(associations, subject, 'studytime')})",
            loc="left",
            fontsize=9,
            fontweight="bold",
        )
    figure.suptitle(
        "Final grade distributions across ordinal student factors",
        y=1.01,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.005,
        "Studytime: 1 <2 h, 2=2–5 h, 3=5–10 h, 4 >10 h; education: 0 none, 1 primary, "
        "2 grades 5–9, 3 secondary, 4 higher. Boxplots omit plotted outliers; all records "
        "remain included in the tests and summary tables.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    outputs.append(
        _save_figure(figure, figures_directory / "eda_ordinal_g3_associations.png")
    )

    figure, axes = plt.subplots(
        1, len(subjects), figsize=(6.0 * len(subjects), 5.0), sharey=True, squeeze=False
    )
    for axis, subject in zip(axes.flat, subjects):
        dataframe = subject_frames[subject]
        sns.scatterplot(
            data=dataframe,
            x="absences",
            y="G3",
            alpha=0.18,
            s=18,
            color=SUBJECT_COLORS.get(subject, "#0072B2"),
            edgecolor=None,
            rasterized=True,
            ax=axis,
        )
        medians = dataframe.groupby("absences", dropna=True)["G3"].agg(["median", "size"])
        common = medians.loc[medians["size"] >= 5]
        axis.plot(
            common.index,
            common["median"],
            color="#222222",
            marker="o",
            markersize=3.5,
            linewidth=1.2,
            label="Median G3 where n ≥ 5",
        )
        absence_label = _association_label(associations, subject, "absences")
        axis.set_title(
            f"{subject} (n={len(dataframe)}; {absence_label})",
            loc="left",
            fontweight="bold",
        )
        axis.set_xlabel("Recorded absences")
        axis.set_ylabel("Final grade G3 (0–20)")
        axis.set_ylim(-0.5, 20.5)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Final grade and absences, shown separately by subject", fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    outputs.append(_save_figure(figure, figures_directory / "eda_absences_g3_associations.png"))

    for subject in subjects:
        dataframe = subject_frames[subject]
        figure, axes = plt.subplots(3, 4, figsize=(15.0, 9.2), sharey=True)
        for axis, factor in zip(axes.flat, CATEGORICAL_FACTORS):
            order = sorted(dataframe[factor].dropna().unique().tolist(), key=str)
            sns.boxplot(
                data=dataframe,
                x=factor,
                y="G3",
                order=order,
                color=SUBJECT_COLORS.get(subject, "#0072B2"),
                showfliers=False,
                width=0.65,
                linewidth=0.8,
                ax=axis,
            )
            counts = dataframe[factor].value_counts(dropna=True)
            axis.set_xticks(range(len(order)))
            axis.set_xticklabels(
                [f"{level}\n(n={int(counts[level])})" for level in order], fontsize=7
            )
            axis.set_title(
                f"{FACTOR_LABELS[factor]} ({_association_label(associations, subject, factor)})",
                fontsize=8,
                fontweight="bold",
            )
            axis.set_xlabel("")
            axis.set_ylim(-0.5, 20.5)
            axis.set_yticks(range(0, 21, 5))
        for axis in axes[:, 0]:
            axis.set_ylabel("Final grade G3 (0–20)")
        for axis in axes[:, 1:].flat:
            axis.set_ylabel("")
        figure.suptitle(
            f"Final grade by selected categorical factors — {subject}",
            y=1.01,
            fontweight="bold",
        )
        figure.text(
            0.5,
            0.005,
            "Boxplots omit plotted outliers; category sample sizes are shown on the x-axis. "
            "The two subjects are displayed in separate figures.",
            ha="center",
            fontsize=8,
        )
        figure.tight_layout(rect=(0, 0.035, 1, 0.97))
        safe_subject = subject.lower()
        outputs.append(
            _save_figure(
                figure,
                figures_directory / f"eda_categorical_g3_{safe_subject}.png",
            )
        )

    return tuple(outputs)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(value: Any) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "—"
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(cell(value) for value in headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def _statistical_findings(associations: pd.DataFrame) -> str:
    """Explain selected, already-tested questions using the supplied results."""
    explanations = {
        "failures": "A negative rho means more past failures went with lower final grades; it does not mean failures caused the difference.",
        "studytime": "Positive rho means higher study-time categories went with higher grade ranks in these records. The categories are not exact hours. A result below the threshold in one subject and above it in another is not a test of a difference between subjects.",
        "absences": "A rho close to zero means little overall monotonic association; it does not rule out a curved relationship or differences in subgroups. All recorded zero grades remain included.",
        "higher": "The medians describe the groups; U compares their grade distributions. Aspiration was not randomly assigned, so this does not show that changing aspiration raises grades.",
        "schoolsup": "Support may be directed toward students already struggling. A lower grade in the support group cannot establish that support is harmful.",
    }
    findings = []
    for factor, explanation in explanations.items():
        matches = associations.loc[
            (associations["factor"] == factor) & np.isfinite(associations["p_value"])
        ]
        if matches.empty:
            continue
        results = []
        for row in matches.itertuples(index=False):
            if row.method == "Spearman rank correlation":
                estimate = f"rho={row.effect_size:.3f}"
            elif row.method == "Mann–Whitney U":
                estimate = (
                    f"{row.group_1} median {row.median_g3_1:.1f} (n={int(row.n_1)}) vs "
                    f"{row.group_2} median {row.median_g3_2:.1f} (n={int(row.n_2)}), "
                    f"U={row.statistic:g}, rank-biserial r={row.effect_size:.3f}"
                )
            else:
                continue
            decision = "below" if row.q_value < 0.05 else "not below"
            results.append(
                f"{row.subject}: {estimate}, p={row.p_value:.4g}, "
                f"BH q={row.q_value:.4g} ({decision} 0.05)"
            )
        if results:
            findings.append(
                f"- **{FACTOR_LABELS[factor]}.** " + "; ".join(results) + ". " + explanation
            )
    return "\n\n".join(findings)


def _dependence_interpretation(sensitivity: pd.DataFrame) -> str:
    tested = np.isfinite(sensitivity["p_value"])
    bh = tested & (sensitivity["q_value"] < 0.05)
    by = tested & sensitivity["significant_by_0_05"]
    changed = sensitivity.loc[bh & ~by]
    text = (
        f"Of {int(tested.sum())} testable comparisons, {int(bh.sum())} have BH q < 0.05 "
        f"and {int(by.sum())} have BY q < 0.05. "
    )
    if not changed.empty:
        examples = [
            f"{row.subject} / {row.factor_label} "
            f"(BH q={row.q_value:.4g}; BY q={row.q_value_by:.4g})"
            for row in changed.itertuples(index=False)
        ]
        text += "The BH findings that do not meet the BY threshold are: " + "; ".join(examples) + ". "
    text += (
        "The original BH results and figure labels are retained. "
        "BY checks sensitivity to dependence among tests; it does not resolve "
        "confounding, school clustering, or approximate individual p-values."
    )
    return text


def render_statistical_analysis(associations: pd.DataFrame) -> str:
    """Render hypotheses, assumptions, all results, and a dependence sensitivity check."""
    def number(value: float, specification: str = ".4g") -> str:
        return format(value, specification) if np.isfinite(value) else "—"

    sensitivity = association_sensitivity(associations)
    result_sections = []
    for subject, subset in sensitivity.groupby("subject", sort=False):
        rows = []
        for row in subset.itertuples(index=False):
            if row.method == "Spearman rank correlation":
                method, statistic = "Spearman", f"rho={number(row.statistic, '.3f')}"
                effect = f"rho={number(row.effect_size, '.3f')}"
                groups = str(row.n)
            elif row.method == "Mann–Whitney U":
                method, statistic = "Mann–Whitney", f"U={row.statistic:g}"
                effect = f"r={row.effect_size:.3f}"
                groups = f"{row.group_1}: {int(row.n_1)}; {row.group_2}: {int(row.n_2)}"
            else:
                method, statistic = row.method, number(row.statistic)
                effect = f"{row.effect_size_name}={number(row.effect_size, '.3f')}"
                groups = str(row.n)
            rows.append(
                (row.factor_label, method, groups, statistic, number(row.p_value),
                 number(row.q_value), number(row.q_value_by), effect, row.status)
            )
        table = _markdown_table(
            ("Factor", "Method", "n / group sizes", "Statistic", "Raw p", "BH q", "BY q", "Effect", "Status"),
            rows,
        )
        result_sections.append(f"### {subject}\n\n{table}")
    results = "\n\n".join(result_sections)
    findings = _statistical_findings(associations)
    dependence = _dependence_interpretation(sensitivity)
    methods = associations.loc[np.isfinite(associations["p_value"]), "method"].value_counts()
    method_counts = "; ".join(f"{name}: {count}" for name, count in methods.items())
    return f"""# Statistical Analysis: Methods, Findings, and Limits

## Scope and audit

This companion to [the EDA report](eda_report.md) addresses the CS133 criterion, **multiple appropriate tests with interpretation**. The audit reproduced all four existing EDA tables from the validated official UCI files, with no substantive numerical discrepancies. Existing observed statistics, raw p-values, BH adjustments, effect sizes, grade summaries, and figures are preserved. The improvement adds explicit hypotheses, assumptions, interpretations, and a BY sensitivity check of the same subject-by-factor hypotheses.

Mathematics has 395 records and Portuguese has 649, each with 33 columns, no missing cells, and no duplicate rows within that file; see [data validation](data_validation.md). Records may describe the same students across subjects. We analyze each file separately and neither pool records nor test a difference between subject populations. Matching the two subject sample sizes to unique student counts would be unjustified.

Executed methods: {method_counts}. These are two test families applied to multiple research questions. The Kruskal–Wallis branch exists for categories with more than two levels, but none of the selected categorical factors requires it in these official files. It is not counted as an additional executed test.

## Research questions and test selection

| Question within each subject | Null hypothesis | Test and reason |
| --- | --- | --- |
| Does G3 tend to increase or decrease as weekly study time, past failures, mother's education, father's education, or recorded absences increase? | Population Spearman rho is zero for that factor and G3. | Two-sided Spearman rank correlation uses ordering without assuming equal spacing between category codes or normally distributed grades. It targets monotonic association. |
| Does the distribution of G3 differ between the two recorded levels of school, sex, address, family size, parental cohabitation, school support, family support, paid classes, activities, higher education aspiration, internet access, or romantic relationship? | The two groups have the same G3 distribution. | Two-sided Mann–Whitney U compares ranked grades between distinct groups within a subject without requiring normality. Group labels define categories, not a numeric scale. |

These null hypotheses apply separately to every corresponding row in the results below. The alternatives allow either direction; directions were not selected after seeing the data. Rank methods suit the bounded 0–20 grades and numerous ties. There is no need to assume equal variance to test equality of distributions with U; interpreting it specifically as a median shift would require similarly shaped distributions, which has not been established. Medians are descriptive context, not the tested null.

## Assumptions and effect sizes

- Each test treats student records within a subject as independent observations. Separate subject analysis avoids double counting across subjects, but shared schools or classrooms may still induce dependence. With only two schools, these data cannot support strong claims about a general population of schools. Independence is a design assumption, not proven by the absence of duplicate rows.
- Spearman rho is the correlation of average ranks, ranges from -1 to 1, and is both the statistic and effect size. Positive values indicate higher ranks occurring together; negative values indicate the reverse. A rho of 0.275 is not a 27.5% increase in grades, and a near-zero rho need not exclude a non-monotonic pattern. The code omits missing pairs and requires at least three pairs and variation in both variables.
- Spearman p-values use SciPy's asymptotic approximation. SciPy cautions that its accuracy is strongest above 500 observations; Mathematics (395) is below that guidance and Portuguese (649) is above it. Mathematics p-values should therefore be treated as approximate; no permutation calibration or confidence intervals are claimed. See the [Spearman documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).
- For U, group 1 is the first label sorted as text and the reported U belongs to that group. The signed effect is **r = 2U/(n1 × n2) − 1**. Equivalently, r is the probability that a group-1 grade exceeds a group-2 grade minus the reverse probability, counting ties as zero difference. Positive r favors group 1; negative r favors group 2. Its magnitude is not a grade-point gap or an intervention effect. For `higher`, group 1 is `no` and group 2 is `yes`, so negative r favors `yes`.
- All official binary groups have at least 20 observations, and grades contain ties. SciPy's automatic U method therefore uses the asymptotic normal approximation with tie and continuity corrections, verified against an explicit asymptotic call. No exact p-values are claimed. See the [Mann–Whitney documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html).

## Multiple comparisons and dependence

The original family contains all 17 factors × 2 subjects, including unremarkable results. BH adjustment is across the entire family, not separately per method or subject. In these reports, q means an adjusted p-value. The 0.05 cutoff is applied to q, not to an unadjusted p-value. A p-value describes how unusual the statistic is under the null and test assumptions; it is not the probability that the null is true. False discovery rate is an expected fraction of false discoveries among rejected hypotheses, not a 5% chance that each individual finding is wrong.

BH control requires independent tests or a suitable positive dependence structure. The factors are related, G3 is reused, and students may occur in both subject files, so we do not assert independence or prove that positive dependence condition. The added Benjamini–Yekutieli (BY) sensitivity check permits arbitrary dependence among valid test p-values. It adjusts the same family using the harmonic factor H_m = sum(1/i, i=1…m), where m is the number of finite p-values; for the official 34 tests H_m is about 4.11821. BY q = min(1, H_m × BH q). Untestable rows, if any, keep missing q-values and are excluded from m. See [SciPy's FDR methods and assumptions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html).

{dependence}

## Findings in presentation language

{findings}

Smaller p-values do not necessarily mean larger or more educationally useful differences. Results not meeting an adjusted threshold provide insufficient evidence under that rule; they do not prove that a relationship is absent. Similar directions in the two subjects are descriptive consistency, not independent replication, because students may overlap. We have not tested whether the two correlation estimates differ.

## Complete results, including comparisons above the threshold

Rho is both statistic and effect for Spearman. U is the observed statistic for binary comparisons and r is the signed rank-biserial effect. Group order is explicit. Values below are rounded for readability; [the unchanged primary CSV](tables/eda_g3_associations.csv) and [the supplemental sensitivity CSV](tables/eda_g3_dependence_sensitivity.csv) retain full precision. The category medians and quartiles remain in [the group summaries](tables/eda_categorical_group_summary.csv).

{results}

## Limitations and reproducibility

This is exploratory observational analysis of two Portuguese secondary schools. Questionnaire error, selection into support or aspiration groups, and confounding by prior achievement, family circumstances, and school may explain associations. No covariate-adjusted or causal effects are estimated. Tests are not automatically valid for a national student population. Confidence intervals and permutation or cluster-aware inference remain possible extensions, not completed analyses.

The [grade distributions](figures/eda_grade_distributions.png), [ordinal boxplots](figures/eda_ordinal_g3_associations.png), [absence scatterplots](figures/eda_absences_g3_associations.png), and categorical boxplots support interpretation. Boxplot outlier markers are hidden for readability, but the tests include all observations, including recorded zero grades; no zeros are reclassified as missing or deleted. These figures report the original BH values and are not relabeled as BY findings.

Run `./.venv/bin/python scripts/run_eda.py` after the documented [dataset setup](../README.md#installation-and-dataset-setup) to regenerate the EDA tables, figures, and both reports. Research calculations read only the official CSVs; small deterministic fixtures in automated tests exercise software behavior and are never substituted into research reports. Raw files are never overwritten. This analysis does not train models or modify the dashboard, model evaluation results, or presentation.
"""


def render_eda_report(
    grade_summary: pd.DataFrame,
    associations: pd.DataFrame,
    *,
    analysis_command: str = "./.venv/bin/python scripts/run_eda.py",
) -> str:
    """Render the concise Markdown EDA report from measured results."""
    grade_rows = []
    for row in grade_summary.itertuples(index=False):
        grade_rows.append(
            (
                row.subject,
                row.grade,
                row.n,
                f"{row.mean:.2f}",
                f"{row.std:.2f}",
                f"{row.median:.1f}",
                f"{row.q1:.1f}–{row.q3:.1f}",
                f"{row.min}–{row.max}",
            )
        )
    grade_table = _markdown_table(
        ("Subject", "Grade", "n", "Mean", "SD", "Median", "IQR", "Min–max"),
        grade_rows,
    )
    sample_table = _markdown_table(
        ("Subject", "Records"),
        [(row.subject, row.n) for row in grade_summary.itertuples(index=False) if row.grade == "G3"],
    )
    findings = _statistical_findings(associations)
    dependence = _dependence_interpretation(association_sensitivity(associations))
    test_count = int(np.isfinite(associations["p_value"]).sum())

    significant = associations.loc[associations["significant_fdr_0_05"]].sort_values(
        ["q_value", "subject", "factor"]
    )
    if significant.empty:
        association_section = (
            "No tested association had a Benjamini–Hochberg adjusted q-value below 0.05. "
            "The complete results, including effect sizes and unadjusted p-values, are in "
            "`reports/tables/eda_g3_associations.csv`."
        )
    else:
        association_rows = []
        for row in significant.itertuples(index=False):
            if row.method == "Spearman rank correlation":
                effect = f"rho={row.effect_size:.3f}"
                comparison = "Ordinal/numeric factor"
            elif row.method == "Mann–Whitney U":
                effect = f"rank-biserial r={row.effect_size:.3f}"
                comparison = (
                    f"{row.group_1} median {row.median_g3_1:.1f} (n={int(row.n_1)}) vs "
                    f"{row.group_2} median {row.median_g3_2:.1f} (n={int(row.n_2)})"
                )
            else:
                effect = f"epsilon²={row.effect_size:.3f}"
                comparison = "Multiple categories"
            association_rows.append(
                (
                    row.subject,
                    row.factor_label,
                    row.method,
                    row.n,
                    effect,
                    comparison,
                    f"{row.q_value:.4g}",
                )
            )
        association_section = _markdown_table(
            ("Subject", "Factor", "Test", "n", "Effect size", "Observed groups", "q-value"),
            association_rows,
        )

    return f"""# Exploratory Data Analysis: UCI Student Performance

## Reproducibility

Run from the repository root after installing the project and development dependencies:

```bash
{analysis_command}
./.venv/bin/python -m pytest -q
```

The analysis reads `student-mat.csv` and `student-por.csv` from `data/raw/` with `sep=";"` and does not modify the raw files. It retains subject identity throughout and never concatenates the two datasets because records may overlap. Summary tables are written under `reports/tables/`; publication-quality figures are written under `reports/figures/`.

## Figures and tables

- [Grade distributions by subject and period](figures/eda_grade_distributions.png)
- [Ordinal factors and G3 distributions](figures/eda_ordinal_g3_associations.png)
- [Absences and G3 by subject](figures/eda_absences_g3_associations.png)
- [Categorical factors and G3 — Mathematics](figures/eda_categorical_g3_mathematics.png)
- [Categorical factors and G3 — Portuguese](figures/eda_categorical_g3_portuguese.png)

The score-level frequency table is `tables/eda_grade_distribution.csv`; descriptive statistics are in `tables/eda_grade_summary.csv`. Association tests and category-level summaries are in `tables/eda_g3_associations.csv` and `tables/eda_categorical_group_summary.csv`.

## Sample sizes and descriptive grade statistics

{sample_table}

The table reports sample standard deviation. Grade summaries and score-by-score frequencies for `G1`, `G2`, and `G3` are also available in `reports/tables/eda_grade_summary.csv` and `reports/tables/eda_grade_distribution.csv`.

{grade_table}

## Associations with final grade G3

Spearman rank correlations were used for ordinal/numeric factors (`studytime`, `absences`, `failures`, `Medu`, and `Fedu`). The selected categorical factors each had two observed groups and were compared with two-sided Mann–Whitney U tests. These official data use two statistical methods; the reusable Kruskal–Wallis branch for multi-level categorical inputs was not needed. Effect sizes are Spearman rho and signed rank-biserial r. Benjamini–Hochberg q-values adjust across all {test_count} testable subject-by-factor comparisons; q < 0.05 defines the highlighted results below. These are associations and do not establish causal effects.

{association_section}

All test results and category-level G3 summaries are in `reports/tables/eda_g3_associations.csv` and `reports/tables/eda_categorical_group_summary.csv`.

## Statistical analysis for a CS133 presentation

**Why these tests?** Study time and parental education are ordered codes, absences and failures are counts, and grades are bounded with ties. Spearman asks whether higher factor ranks tend to occur with higher or lower G3 ranks; its null is rho = 0. Mann–Whitney asks whether the two recorded category groups have the same G3 distribution. Both are two-sided and avoid requiring normally distributed grades. Each comparison is within one subject. Neither test compares Mathematics students against Portuguese students as independent populations.

**How to read the numbers.** Rho shows direction and strength of monotonic association, not a percentage change in grades. Rank-biserial r = 2U/(n1 × n2) − 1 compares group 1 with group 2 in the displayed order: negative favors group 2, positive favors group 1. Medians describe the groups; U is not solely a test of medians unless their distribution shapes are comparable. P-values are evidence under assumptions, not probabilities that a null hypothesis is true; q-values adjust for the many comparisons. An adjusted result does not establish a cause or an important practical effect.

{findings}

**Dependence and sensitivity.** {dependence} BH's usual FDR guarantee requires independence or suitable positive dependence among tests, which is not established here. The supplemental BY adjustment allows arbitrary dependence among valid p-values. See [the statistical analysis companion](statistical_analysis.md) for all observed statistics, raw p-values, both adjustments, effect sizes, hypotheses, and assumptions.

**What remains uncertain?** Individual tests assume independent observations within each subject, although students share schools and possibly classrooms. The files may overlap in students, so matching directions are not independent replication. Spearman p-values are approximate, particularly for Mathematics (n=395), below SciPy's greater-than-500 guidance. A result above the adjusted threshold is not proof of no association. There are no confidence intervals, permutation calibration, or controls for confounding in this EDA. [SciPy documents the Spearman approximation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).

## Missing data and target leakage

The validated raw files contain no missing cells. The analysis uses pairwise complete observations for each association and does not impute values. Any incomplete inputs passed to the reusable functions are handled by dropping missing values per calculation; each table records the resulting sample size or missing count.

`G1` and `G2` are summarized as grades only in this EDA; this command does not train predictive models. UCI notes that `G3` is strongly correlated with `G1` and `G2`. Using those later-period grades in an early-stage prediction task would risk target leakage because they would not be available at the intended prediction time. The separate model evaluation results are unchanged.

## Limitations

The dataset covers two Portuguese secondary schools and includes questionnaire-derived fields, which limits generalizability and can introduce measurement or response bias. The categorical comparisons and rank correlations are observational, and the reported q-values account for multiple testing but do not remove confounding. The selected factors and data checks do not establish causal relationships or broader educational effects. See the [UCI dataset description](https://archive.ics.uci.edu/dataset/320/student%2Bperformance) for source details and the original [Cortez (2008) citation](https://doi.org/10.24432/C5TG7T).
"""


def run_eda(
    data_dir: str | Path,
    report_dir: str | Path,
    *,
    analysis_command: str = "./.venv/bin/python scripts/run_eda.py",
) -> EDAArtifacts:
    """Load, summarize, plot, and report EDA results without joining subjects."""
    subject_frames = load_subject_datasets(data_dir)
    grade_summary, grade_distribution = summarize_grades(subject_frames)
    associations, categorical_groups = analyze_g3_associations(subject_frames)

    reports_directory = Path(report_dir)
    tables_directory = reports_directory / "tables"
    figures_directory = reports_directory / "figures"
    tables_directory.mkdir(parents=True, exist_ok=True)
    grade_summary.to_csv(tables_directory / "eda_grade_summary.csv", index=False)
    grade_distribution.to_csv(tables_directory / "eda_grade_distribution.csv", index=False)
    associations.to_csv(tables_directory / "eda_g3_associations.csv", index=False)
    categorical_groups.to_csv(
        tables_directory / "eda_categorical_group_summary.csv", index=False
    )
    association_sensitivity(associations).to_csv(
        tables_directory / "eda_g3_dependence_sensitivity.csv", index=False
    )
    figures = create_eda_figures(
        subject_frames,
        figures_directory,
        grade_distribution=grade_distribution,
        associations=associations,
    )
    report_path = reports_directory / "eda_report.md"
    report_path.write_text(
        render_eda_report(
            grade_summary,
            associations,
            analysis_command=analysis_command,
        ),
        encoding="utf-8",
    )
    statistical_report_path = reports_directory / "statistical_analysis.md"
    statistical_report_path.write_text(
        render_statistical_analysis(associations), encoding="utf-8"
    )
    return EDAArtifacts(
        grade_summary=grade_summary,
        grade_distribution=grade_distribution,
        associations=associations,
        categorical_groups=categorical_groups,
        figures=figures,
        report_path=report_path,
        statistical_report_path=statistical_report_path,
    )

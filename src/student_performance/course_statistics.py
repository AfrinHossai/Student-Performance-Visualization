"""Subject-specific G3 summaries and the four predefined course comparisons."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.stats import ttest_ind

from student_performance.data_sources import verify_csv_integrity
from student_performance.eda import SUBJECT_FILES, load_subject_datasets


ALPHA = 0.05
COMPARISONS = (
    ("failures", "Zero previous failures", "One or more previous failures"),
    ("schoolsup", "Extra school support", "No extra school support"),
)


@dataclass(frozen=True)
class CourseStatisticsArtifacts:
    """Aggregate results and the report written by a validated research run."""

    descriptives: pd.DataFrame
    welch_tests: pd.DataFrame
    report_path: Path


def _summary(values: np.ndarray) -> dict:
    n = len(values)
    q1, q3 = np.quantile(values, [0.25, 0.75]) if n else (np.nan, np.nan)
    iqr = q3 - q1
    return {
        "n": n,
        "mean": float(values.mean()) if n else np.nan,
        "median": float(np.median(values)) if n else np.nan,
        "std": float(values.std(ddof=1)) if n >= 2 else np.nan,
        "min": float(values.min()) if n else np.nan,
        "max": float(values.max()) if n else np.nan,
        "zero_n": int((values == 0).sum()),
        "iqr_outlier_n": int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()),
    }


def analyze_course_statistics(
    subject_frames: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize G3 and compare fixed groups without pooling or dropping records.

    Research loading also requires reference-byte and full-schema validation.
    This calculation layer accepts smaller software fixtures, but rejects missing,
    non-finite, out-of-range, or unknown analysis values rather than cleaning them.
    """
    if set(subject_frames) != set(SUBJECT_FILES):
        raise ValueError("Provide Mathematics and Portuguese separately.")
    descriptive_rows, test_rows = [], []
    for subject in SUBJECT_FILES:
        frame = subject_frames[subject]
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{subject} must be a DataFrame.")
        if frame.empty or frame.columns.has_duplicates or not {"G3", "failures", "schoolsup"}.issubset(frame.columns):
            raise ValueError(f"{subject} needs nonempty, unique G3, failures, and schoolsup columns.")
        for column, upper in (("G3", 20), ("failures", 3)):
            if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]):
                raise ValueError(f"{subject} {column} must contain numeric integer values.")
            values = frame[column].to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(values).all() or ((values < 0) | (values > upper) | (values % 1 != 0)).any():
                raise ValueError(f"{subject} {column} must contain finite integers in 0–{upper}; no missing values.")
        if not frame["schoolsup"].isin(["yes", "no"]).all():
            raise ValueError(f"{subject} schoolsup must contain only yes/no; no missing values.")

        grades = frame["G3"].to_numpy(dtype=float)
        descriptive_rows.append({"subject": subject, "grade": "G3", "factor": "overall", "group": "All records", **_summary(grades)})
        for factor, group_1, group_2 in COMPARISONS:
            mask = (frame["failures"] == 0 if factor == "failures" else frame["schoolsup"] == "yes").to_numpy(dtype=bool)
            groups = (grades[mask], grades[~mask])
            summaries = [_summary(group) for group in groups]
            row = {
                "subject": subject, "grade": "G3", "factor": factor,
                "method": "Welch's two-sample t-test", "alternative": "two-sided",
                "group_1": group_1, "group_2": group_2,
                "mean_difference": summaries[0]["mean"] - summaries[1]["mean"],
                "statistic": np.nan, "degrees_of_freedom": np.nan, "p_value": np.nan,
                "nominal_alpha": ALPHA, "reject_h0_nominal": False,
                "status": "tested", "assumption_notes": "",
            }
            for index, (label, summary) in enumerate(zip((group_1, group_2), summaries), start=1):
                descriptive_rows.append({"subject": subject, "grade": "G3", "factor": factor, "group": label, **summary})
                row.update({f"{key}_{index}": value for key, value in summary.items()})
            if min(summary["n"] for summary in summaries) < 2:
                row["status"] = "not tested: insufficient data (need at least 2 per group)"
            else:
                variance_terms = np.array([summary["std"] ** 2 / summary["n"] for summary in summaries])
                if variance_terms.sum() == 0:
                    row["status"] = "not tested: both groups have zero variance"
                else:
                    result = ttest_ind(*groups, equal_var=False, alternative="two-sided", nan_policy="raise")
                    df = variance_terms.sum() ** 2 / sum(
                        term ** 2 / (summary["n"] - 1)
                        for term, summary in zip(variance_terms, summaries)
                    )
                    if not np.isfinite([result.statistic, result.pvalue, df]).all():
                        raise ValueError(f"Non-finite Welch result for {subject} / {factor}.")
                    row.update(statistic=float(result.statistic), degrees_of_freedom=float(df),
                               p_value=float(result.pvalue), reject_h0_nominal=bool(result.pvalue < ALPHA))
            notes = ["Independent records assumed; school/classroom clustering unverified."]
            if min(summary["n"] for summary in summaries) < 30:
                notes.append("At least one group has n < 30; mean approximation may be unreliable for nonnormal grades.")
            if any(summary["std"] == 0 for summary in summaries):
                notes.append("At least one group has zero sample variance.")
            notes.append("Bounded tied grades; zeros and IQR outliers retained; equal variances not required.")
            row["assumption_notes"] = " ".join(notes)
            test_rows.append(row)
    return pd.DataFrame(descriptive_rows), pd.DataFrame(test_rows)


def _table(headers, rows) -> str:
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ])


def render_course_report(descriptives: pd.DataFrame, tests: pd.DataFrame, hashes: Mapping[str, str]) -> str:
    """Render measured results, hypotheses, diagnostics, and presentation wording."""
    def number(value):
        return f"{value:.17g}" if np.isfinite(value) else "—"

    summary_table = _table(
        ("Subject", "Grouping", "Group", "n", "Mean", "Median", "Sample SD", "Min", "Max", "Zeros", "IQR outliers"),
        [(r.subject, r.factor, r.group, r.n, number(r.mean), number(r.median), number(r.std),
          number(r.min), number(r.max), r.zero_n, r.iqr_outlier_n) for r in descriptives.itertuples(index=False)],
    )
    test_table = _table(
        ("Subject", "Comparison (group 1 vs group 2)", "Mean difference", "t", "df", "Actual p-value", "Nominal decision", "Status"),
        [(r.subject, f"{r.group_1} vs {r.group_2}", number(r.mean_difference), number(r.statistic),
          number(r.degrees_of_freedom), number(r.p_value),
          ("Reject H0" if r.reject_h0_nominal else "Do not reject H0") if r.status == "tested" else "Not tested", r.status)
         for r in tests.itertuples(index=False)],
    )
    findings = []
    for r in tests.itertuples(index=False):
        if r.status != "tested":
            findings.append(f"- **{r.subject}, {r.factor}:** {r.status}.")
            continue
        decision = "reject H0" if r.reject_h0_nominal else "do not reject H0"
        findings.append(f"- **{r.subject}, {r.group_1} versus {r.group_2}:** n={r.n_1}/{r.n_2}, "
                        f"means {number(r.mean_1)}/{number(r.mean_2)}, difference {number(r.mean_difference)} grade points; "
                        f"t={number(r.statistic)}, df={number(r.degrees_of_freedom)}, p={number(r.p_value)}; {decision} at nominal 0.05.")
    provenance = "\n".join(f"- `{name}`: SHA-256 `{digest}`" for name, digest in hashes.items())
    diagnostics = "\n".join(f"- **{r.subject}, {r.factor}:** {r.assumption_notes}" for r in tests.itertuples(index=False))
    return f"""# Course Statistical Analysis: Final Grade G3

The selected main CS133 analysis uses the **mean, median, sample standard deviation, four two-sided Welch's two-sample t-tests, null and alternative hypotheses, and p-values**. Earlier Spearman and Mann–Whitney work, its BH/BY adjustments, and existing figures remain [supplementary analysis](statistical_analysis.md). Those rank tests address different hypotheses and are not the selected course tests.

## Data and reproducibility

Run `python scripts/run_course_statistics.py` from the repository root after the [documented setup](../README.md#setup-and-reproduction). Use `--data-dir PATH` for the original CSV directory and `--report-dir PATH` for separate outputs. Both files pass reference SHA-256, full schema/order, 395/649 row-count, category/range, missing-value, and duplicate checks before any report is written. They are loaded with semicolon delimiters and analyzed separately; records may overlap across subjects, so counts do not identify unique students or independent replications. No rows are dropped or imputed. Zero grades and extreme observations remain included.

{provenance}

Environment: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, SciPy {scipy.__version__}. Calculations are deterministic; floating-point values may vary slightly across environments. CSVs retain unrounded floating-point output; displayed results use 17 significant digits.

Outputs: this report, [grade descriptives](tables/course_grade_descriptives.csv), and [Welch tests](tables/course_welch_tests.csv). This command writes only these three outputs. It does not train models or change existing data, figures, metrics, dashboard, or presentation files.

## Hypotheses and method

The four predefined comparisons are failures=0 versus failures≥1 and schoolsup=yes versus schoolsup=no, each within Mathematics and within Portuguese. Group 1 is always zero failures or extra school support; group 2 is one or more failures or no extra school support. The mean difference and t-statistic use group 1 minus group 2.

For **each** comparison, **H0: the two population mean G3 grades are equal (μ1 = μ2)**. **H1: the two population mean G3 grades are different (μ1 ≠ μ2)**. Medians and sample standard deviations describe the distributions; the tested hypothesis concerns means, not medians.

Sample SD uses n−1 in the variance denominator. Welch's method allows unequal variances and group sizes. With v1=s1²/n1 and v2=s2²/n2, t=(mean1−mean2)/sqrt(v1+v2) and the Welch–Satterthwaite df=(v1+v2)²/[v1²/(n1−1)+v2²/(n2−1)]. Two-sided p-values use the theoretical t distribution via SciPy `ttest_ind(equal_var=False, alternative="two-sided")`; see [SciPy's method documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html). These are calculated p-values, not threshold labels, permutation p-values, or claims of exact finite-sample calibration for nonnormal data.

**p < 0.05 is the nominal threshold** for rejecting H0. A p-value describes the probability, under H0 and the assumptions, of a statistic at least as extreme in either direction. It is not the probability that H0 is true. Failure to reject H0 does not prove equal means.

**Four tests create a multiple-comparison risk.** The p-values and decisions here are unadjusted; they do not control a family-wide error rate. At four independent true nulls, the chance of at least one false rejection would be 1−0.95⁴ ≈ 18.55%; independence between these tests is not established. A Bonferroni family-wise threshold would be 0.05/4=0.0125, offered as context rather than an additional selected analysis. The earlier 34-test BH/BY family remains separate and is not applied to these four p-values.

## Descriptives and assumption checks

{summary_table}

Before testing, the code checks finite integer grades in 0–20, valid group assignments, at least two observations per group, and positive combined sampling variance. A group with n<2 is insufficient: its test is not run and inferential fields stay blank. Both constant groups also prevent testing. A single constant group is flagged and permitted if the other group has positive variance. Two observations is only a computational minimum, not assurance of adequate power or a reliable approximation. Groups below 30 are flagged for caution.

The table checks observed group sizes, spread, range, zero grades, and extreme observations outside Q1−1.5×IQR or Q3+1.5×IQR (linear-interpolated quartiles). Outliers are diagnostic flags, not reasons for deletion. Grades are discrete, bounded, and tied; exact normality is not asserted. With larger groups the sampling-mean approximation is more plausible, but skew, outliers, unequal group sizes, and clustering can still affect calibration. No normality or equal-variance pretest selects the method.

{diagnostics}

Independent observations within and between groups are a design assumption, not established by no duplicate rows. Shared schools/classrooms may cause dependence. The two-school observational sample is not a random sample of all students. These tests do not account for clustering or adjust for confounding.

## Four predefined Welch results

{test_table}

## Presentation wording and limitations

{chr(10).join(findings)}

Use the overall/group means, medians, and sample SDs above to introduce final-grade distributions, then state H0/H1 and explain each Welch statistic and actual p-value. Distinguish nominal evidence from the risk of four comparisons. **Associations do not establish causation.** Support may be directed toward students already struggling; a lower support-group mean does not show that support harms achievement. Previous achievement, family circumstances, selection, and school differences can explain observed gaps. Similar subject patterns are not independent replication, and no cross-subject difference is tested. Practical importance must be judged from grade-point gaps and spread, not p-values alone. Cluster-aware inference, covariate adjustment, confidence intervals, and external validation remain outside this course analysis.
"""


def run_course_statistics(data_dir: str | Path, report_dir: str | Path) -> CourseStatisticsArtifacts:
    """Validate both original files before calculating or writing any outputs."""
    hashes = {filename: verify_csv_integrity(Path(data_dir) / filename) for filename in SUBJECT_FILES.values()}
    frames = load_subject_datasets(data_dir)
    descriptives, tests = analyze_course_statistics(frames)
    report = render_course_report(descriptives, tests, hashes)
    destination = Path(report_dir)
    tables = destination / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    descriptives.to_csv(tables / "course_grade_descriptives.csv", index=False)
    tests.to_csv(tables / "course_welch_tests.csv", index=False)
    report_path = destination / "course_statistical_analysis.md"
    report_path.write_text(report, encoding="utf-8")
    return CourseStatisticsArtifacts(descriptives, tests, report_path)

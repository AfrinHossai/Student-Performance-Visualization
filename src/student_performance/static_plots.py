"""Readable static research figures with explicit scales and deterministic output."""

from contextlib import contextmanager
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from student_performance.eda import CATEGORICAL_FACTORS, FACTOR_LABELS, ORDINAL_FACTORS
from student_performance.modeling import MODEL_ORDER


SUBJECT_COLORS = {"Mathematics": "#0072B2", "Portuguese": "#A64B00"}
OVERLAP_NOTE = "Subjects may share students; these panels do not compare independent populations."
STUDY_LABELS = {1: "Under 2 h", 2: "2–5 h", 3: "5–10 h", 4: "Over 10 h"}
EDUCATION_LABELS = {0: "None", 1: "Primary", 2: "Grades 5–9", 3: "Secondary", 4: "Higher"}


@contextmanager
def static_style():
    """Scope font and contrast changes to static plots, leaving other views alone."""
    with matplotlib.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
        "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "text.color": "#18232F", "axes.labelcolor": "#18232F",
        "xtick.color": "#18232F", "ytick.color": "#18232F",
        "axes.edgecolor": "#687583", "axes.spines.top": False,
        "axes.spines.right": False, "axes.facecolor": "white",
        "figure.facecolor": "white", "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#DDE3E8", "grid.linewidth": 0.7, "legend.fontsize": 10,
    }):
        yield


def save_static_figure(figure, path: Path, title: str, note: str) -> Path:
    """Reserve physical space for titles and notes, and omit time-varying metadata."""
    height = figure.get_figheight()
    figure.suptitle(title, fontsize=16, fontweight="bold", y=1 - 0.12 / height)
    figure.text(0.5, 0.12 / height, note, ha="center", va="bottom", fontsize=10, linespacing=1.4)
    figure.tight_layout(rect=(0, 0.85 / height, 1, 1), h_pad=2.6, w_pad=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12, metadata={
        "Software": "Student Performance Visualization", "Title": title, "Description": note,
    })
    plt.close(figure)
    return path


def _association_label(associations, subject, factor):
    row = associations.loc[(associations.subject == subject) & (associations.factor == factor)].iloc[0]
    if not np.isfinite(row.q_value):
        return "not testable"
    prefix = f"rho={row.effect_size:.3f}; " if row.method == "Spearman rank correlation" else ""
    return f"{prefix}BH q={row.q_value:.3g}"


def _grade_axis(axis):
    axis.set_ylim(-0.6, 20.6)
    axis.set_yticks(range(0, 21, 5))
    axis.set_ylabel("Final grade G3 (grade points, 0–20)")
    axis.grid(axis="x", visible=False)


def _boxplot(axis, frame, factor, color, labels=None):
    pair = frame[[factor, "G3"]].dropna()
    levels = sorted(pair[factor].unique(), key=lambda value: value if isinstance(value, (int, float, np.number)) else str(value))
    groups = [pair.loc[pair[factor] == level, "G3"].to_numpy() for level in levels]
    artists = axis.boxplot(groups, patch_artist=True, widths=0.55, showfliers=True,
        medianprops={"color": "#111111", "linewidth": 1.6},
        boxprops={"edgecolor": "#18232F"}, whiskerprops={"color": "#18232F"},
        capprops={"color": "#18232F"},
        flierprops={"marker": "o", "markersize": 3, "markeredgecolor": "#4B5563", "markerfacecolor": "none"})
    for box in artists["boxes"]:
        box.set_facecolor(color)
        box.set_alpha(0.6)
    axis.set_xticks(range(1, len(levels) + 1))
    axis.set_xticklabels([f"{(labels or {}).get(level, str(level))}\n(n={len(values)})" for level, values in zip(levels, groups)])
    _grade_axis(axis)


@static_style()
def plot_eda_figures(subject_frames, output_directory, grade_distribution, associations):
    """Plot the existing summaries and associations without changing their estimates."""
    directory = Path(output_directory)
    subjects = list(subject_frames)
    outputs = []
    colors = {subject: SUBJECT_COLORS.get(subject, "#0072B2") for subject in subjects}
    figure, axes = plt.subplots(len(subjects), 3, figsize=(13, 3.4 * len(subjects) + 1), sharex=True, sharey=True, squeeze=False)
    for row, subject in enumerate(subjects):
        for column, grade in enumerate(("G1", "G2", "G3")):
            axis = axes[row, column]
            subset = grade_distribution.loc[(grade_distribution.subject == subject) & (grade_distribution.grade == grade)]
            axis.bar(subset.score, subset.percent, width=.85, color=colors[subject], edgecolor="white", linewidth=.5)
            axis.set_title(f"{subject}: {grade}\n(n={int(subset['count'].sum())})")
            axis.set_xlim(-.7, 20.7)
            axis.set_ylim(0, float(grade_distribution.percent.max()) * 1.12)
            axis.set_xticks(range(0, 21, 5))
            axis.set_ylabel("Records within period (%)" if column == 0 else "")
            axis.grid(axis="x", visible=False)
            if row == len(subjects) - 1:
                axis.set_xlabel("Recorded grade (points, 0–20)")
    outputs.append(save_static_figure(figure, directory / "eda_grade_distributions.png",
        "Grade distributions by subject and grading period",
        "One bar per integer score; percentages use each subject-period's nonmissing records. Zero grades are retained.\n" + OVERLAP_NOTE))

    figure, axes = plt.subplots(2, len(subjects), figsize=(6.3 * len(subjects), 8.8), sharey=True, squeeze=False)
    for column, subject in enumerate(subjects):
        for row, factor in enumerate(("studytime", "failures")):
            axis = axes[row, column]
            _boxplot(axis, subject_frames[subject], factor, colors[subject], STUDY_LABELS if factor == "studytime" else None)
            axis.set_title(f"{subject}: {FACTOR_LABELS[factor]}\n{_association_label(associations, subject, factor)}")
            axis.set_xlabel("Weekly study time category" if factor == "studytime" else "Recorded past-failure category")
    outputs.append(save_static_figure(figure, directory / "eda_ordinal_g3_associations.png",
        "Final grades across study time and past failures",
        "Box = Q1–Q3; line = median; whiskers reach observations within 1.5 × IQR of the box; circles = outliers.\n" + OVERLAP_NOTE))

    figure, axes = plt.subplots(1, len(subjects), figsize=(6.3 * len(subjects), 5.8), sharex=True, sharey=True, squeeze=False)
    max_absences = max(frame.absences.max() for frame in subject_frames.values())
    for axis, subject in zip(axes.flat, subjects):
        frame = subject_frames[subject]
        pairs = frame[["absences", "G3"]].dropna()
        counts = pairs.groupby(["absences", "G3"]).size().rename("n").reset_index()
        axis.scatter(counts.absences, counts.G3, s=10 * counts.n, color=colors[subject], alpha=.7, edgecolors="#18232F", linewidths=.35)
        medians = pairs.groupby("absences").G3.agg(["median", "size"])
        common = medians.loc[medians["size"] >= 5]
        axis.scatter(common.index, common["median"], marker="D", s=25, facecolors="white", edgecolors="#111111", zorder=4, label="Median where n ≥ 5")
        for size in (1, 5, 10):
            axis.scatter([], [], s=10 * size, color="#CBD5E1", edgecolors="#18232F", label=f"{size} record(s)")
        axis.set_title(f"{subject} (n={len(pairs)})\n{_association_label(associations, subject, 'absences')}")
        axis.set_xlabel("Recorded absences (count; shared scale)")
        axis.set_xlim(-3.5, max_absences + 3.5)
        _grade_axis(axis)
        axis.set_ylim(-1.5, 21.5)
        axis.legend(loc="upper right", framealpha=1, ncol=2, fontsize=9)
    outputs.append(save_static_figure(figure, directory / "eda_absences_g3_associations.png",
        "Recorded absences and final grade",
        "Bubble area is proportional to the number of identical (absence, grade) pairs; no jitter or connecting trend line.\n" + OVERLAP_NOTE))

    figure, axes = plt.subplots(2, len(subjects), figsize=(6.3 * len(subjects), 9), sharey=True, squeeze=False)
    for column, subject in enumerate(subjects):
        for row, factor in enumerate(("Medu", "Fedu")):
            axis = axes[row, column]
            groups = subject_frames[subject][[factor, "G3"]].dropna().groupby(factor).G3
            summary = groups.agg(n="count", median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75))
            positions = np.arange(len(summary))
            axis.errorbar(positions, summary["median"], yerr=[summary["median"] - summary.q1, summary.q3 - summary["median"]],
                fmt="o" if column % 2 == 0 else "D", color=colors[subject], ecolor="#18232F", capsize=5, markersize=7, linewidth=1.5)
            axis.set_xticks(positions)
            axis.set_xticklabels([f"{EDUCATION_LABELS.get(level, str(level))}\n(n={int(count)})" for level, count in zip(summary.index, summary.n)])
            axis.set_title(f"{subject}: {FACTOR_LABELS[factor]}\n{_association_label(associations, subject, factor)}")
            axis.set_xlabel("Recorded parental education category")
            _grade_axis(axis)
    outputs.append(save_static_figure(figure, directory / "eda_parental_education.png",
        "Final grades across parental education categories",
        "Point = median; whiskers = Q1–Q3, not confidence intervals. Very small categories are especially uncertain.\n" + OVERLAP_NOTE))

    figure, axes = plt.subplots(1, len(subjects), figsize=(6.3 * len(subjects), 5.8), sharex=True, sharey=True, squeeze=False)
    for column, (axis, subject) in enumerate(zip(axes.flat, subjects)):
        subset = associations.loc[associations.subject == subject].set_index("factor")
        for position, factor in enumerate(ORDINAL_FACTORS):
            result = subset.loc[factor]
            if np.isfinite(result.effect_size):
                axis.scatter(result.effect_size, position, s=70, marker="o" if column % 2 == 0 else "D",
                    facecolors=colors[subject] if result.q_value < .05 else "white", edgecolors=colors[subject], linewidths=1.7, zorder=3)
                axis.annotate(f"{result.effect_size:.3f}; q={result.q_value:.3g}", (result.effect_size, position),
                    xytext=(8, 8), textcoords="offset points", fontsize=10)
            else:
                axis.text(0, position, "not testable", ha="center", fontsize=10)
        axis.axvline(0, color="#687583", linestyle="--", linewidth=1)
        axis.set_xlim(-1.02, 1.02)
        axis.set_ylim(len(ORDINAL_FACTORS) - .4, -.7)
        axis.set_yticks(range(len(ORDINAL_FACTORS)))
        axis.set_yticklabels([FACTOR_LABELS[factor] for factor in ORDINAL_FACTORS])
        axis.set_xlabel("Spearman rho (unitless, −1 to 1)")
        axis.set_title(subject)
        axis.grid(axis="y", visible=False)
    outputs.append(save_static_figure(figure, directory / "eda_rank_correlations.png",
        "Direction and size of the existing G3 rank associations",
        "Filled points: BH q < 0.05; hollow points: not below 0.05. Labels show rho and BH q from the original test family.\n" + OVERLAP_NOTE))

    category_labels = {"address": {"R": "Rural", "U": "Urban"}, "famsize": {"GT3": ">3 people", "LE3": "≤3 people"}, "Pstatus": {"A": "Apart", "T": "Together"}}
    for subject in subjects:
        figure, axes = plt.subplots(6, 2, figsize=(12.6, 19), sharey=True)
        for axis, factor in zip(axes.flat, CATEGORICAL_FACTORS):
            _boxplot(axis, subject_frames[subject], factor, colors[subject], category_labels.get(factor))
            axis.set_title(f"{fill(FACTOR_LABELS[factor], 36)}\n{_association_label(associations, subject, factor)}")
        outputs.append(save_static_figure(figure, directory / f"eda_categorical_g3_{subject.lower()}.png",
            f"Final-grade distributions by recorded categories — {subject}",
            "Box = Q1–Q3; line = median; whiskers reach observations within 1.5 × IQR of the box; circles = outliers.\n" + OVERLAP_NOTE))
    return tuple(outputs)


@static_style()
def create_model_figures(predictions: pd.DataFrame, output_directory: Path, subject: str):
    """Show every held-out prediction and residual with three clearly labeled panels."""
    required = {"subject", "model", "actual", "predicted", "residual"}
    if predictions.empty or not required.issubset(predictions.columns):
        raise ValueError("Model plots require nonempty subject/model/actual/predicted/residual columns.")
    if set(predictions.subject) != {subject} or set(predictions.model) != set(MODEL_ORDER):
        raise ValueError("Model plots require one subject and all three evaluated models.")
    numeric = predictions[["actual", "predicted", "residual"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or not np.allclose(predictions.actual - predictions.predicted, predictions.residual):
        raise ValueError("Model plot values must be finite and residual must equal actual minus predicted.")
    if not predictions.actual.between(0, 20).all():
        raise ValueError("Actual G3 must be within the recorded 0–20 grade scale.")
    groups = [predictions.loc[predictions.model == name] for name in MODEL_ORDER]
    if len({len(group) for group in groups}) != 1 or any(not np.array_equal(group.actual, groups[0].actual) for group in groups[1:]):
        raise ValueError("All models must plot the same ordered held-out actual grades.")
    n = len(groups[0])
    lower = min(0, float(np.floor(numeric[:, :2].min()))) - .6
    upper = max(20, float(np.ceil(numeric[:, :2].max()))) + .6
    residual_limit = max(5, 5 * np.ceil((np.abs(predictions.residual).max() + .5) / 5))
    colors, markers = ("#4B5563", "#0072B2", "#A64B00"), ("s", "o", "^")
    outputs = []
    for kind in ("actual_vs_predicted", "residuals"):
        figure, axes = plt.subplots(1, 3, figsize=(13.5, 5.8), sharex=True, sharey=True)
        for axis, name, group, color, marker in zip(axes, MODEL_ORDER, groups, colors, markers):
            x, y = (group.actual, group.predicted) if kind == "actual_vs_predicted" else (group.predicted, group.residual)
            axis.scatter(x, y, color=color, marker=marker, alpha=.75, s=30, linewidths=.3, edgecolors="white")
            axis.set_title(name)
            axis.set_xlim(lower, upper)
            axis.set_xlabel("Actual G3 (grade points)" if kind == "actual_vs_predicted" else "Predicted G3 (grade points)")
            axis.xaxis.set_major_locator(MultipleLocator(5))
            if kind == "actual_vs_predicted":
                axis.plot([lower, upper], [lower, upper], color="#18232F", linestyle="--", linewidth=1.2)
                axis.set_ylim(lower, upper)
                axis.yaxis.set_major_locator(MultipleLocator(5))
                axis.set_aspect("equal", adjustable="box")
            else:
                axis.axhline(0, color="#18232F", linestyle="--", linewidth=1.2)
                axis.set_ylim(-residual_limit, residual_limit)
                axis.yaxis.set_major_locator(MultipleLocator(5))
        axes[0].set_ylabel("Predicted G3 (grade points)" if kind == "actual_vs_predicted" else "Residual: actual − predicted (grade points)")
        title = f"{subject}: {'actual vs. predicted G3' if kind == 'actual_vs_predicted' else 'held-out residuals'}"
        reference = "Dashed line = perfect prediction; equal x/y scales." if kind == "actual_vs_predicted" else "Dashed line = zero error; negative residuals mean overprediction. No residuals are clipped."
        outputs.append(save_static_figure(figure, Path(output_directory) / f"model_{subject.lower()}_{kind}.png", title,
            f"Same {n} held-out records in each model panel. {reference}\nCoincident points may overlap. Subject files may share students; this is not an external validation."))
    return tuple(outputs)

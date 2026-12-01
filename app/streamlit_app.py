#!/usr/bin/env python3
"""Interactive, subject-separated Student Performance research dashboard."""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pandas.api.types import is_numeric_dtype

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

from student_performance.dashboard_logic import (  # noqa: E402
    ASSOCIATION_FACTORS,
    EDUCATION_LABELS,
    EXPECTED_ROW_COUNTS,
    FACTOR_LABELS,
    FEATURE_GROUPS,
    FEATURE_LABELS,
    GRADE_COLUMNS,
    MODEL_ORDER,
    STUDYTIME_LABELS,
    SUBJECTS,
    association_summary,
    build_prediction_frame,
    cohort_filter_defaults,
    filter_subject_data,
    grade_distribution,
    load_artifact_manifest,
    load_model_artifact,
    load_model_metrics,
    load_validated_subject_data,
    model_artifact_path,
    predict_single_grade,
    prediction_feature_columns,
)


st.set_page_config(
    page_title="Student Performance Explorer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"] { background: #f6f8fb; color: #17212f; }
    [data-testid="stSidebar"] { background: #edf2f7; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label,
    [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label span {
        color: #17212f;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #48596b; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 9px; margin: .12rem 0; padding: .4rem .55rem;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #e0e9f0;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:focus-within {
        outline: 2px solid #005a8b; outline-offset: 1px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked),
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has([aria-checked="true"]) {
        background: #d9ebf5; box-shadow: inset 4px 0 0 #0072b2;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has([aria-checked="true"]) p {
        color: #12304a; font-weight: 700;
    }
    [data-testid="stMain"] { color: #17212f; }
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p { color: #526477; }
    .block-container { max-width: 1440px; padding-top: 1.7rem; padding-bottom: 3rem; }
    html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
    .sp-hero {
        background: linear-gradient(115deg, #12304a 0%, #1c5573 66%, #287b84 100%);
        color: #ffffff; padding: 1.7rem 2rem; border-radius: 18px; margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(18, 48, 74, .14);
    }
    .sp-hero h1 { margin: 0 0 .35rem 0; font-size: clamp(1.8rem, 3vw, 2.55rem); }
    .sp-hero p { margin: .15rem 0 0 0; color: #edf7fa; font-size: 1.03rem; }
    .sp-card {
        background: #ffffff; border: 1px solid #dce5ed; border-radius: 14px;
        padding: 1rem 1.15rem; min-height: 135px;
    }
    .sp-card h3 { margin-top: .1rem; color: #12304a; font-size: 1.05rem; }
    .sp-card p { color: #425466; margin-bottom: .25rem; }
    .sp-muted { color: #526477; font-size: .92rem; }
    div[data-testid="stMetric"] { background: #ffffff; color: #17212f; border: 1px solid #dce5ed; border-radius: 12px; padding: .8rem 1rem; }
    div[data-testid="stMetricLabel"] *, div[data-testid="stMetricDelta"] { color: #48596b; }
    div[data-testid="stMetricValue"] * { color: #17212f; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background: #ffffff; border-color: #9aa9b7; color: #17212f;
    }
    [data-baseweb="select"] *, [data-baseweb="input"] input { color: #17212f; }
    @media (max-width: 640px) {
        .block-container { padding: 1rem; }
        .sp-hero { padding: 1rem; }
        .sp-card { min-height: auto; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"
METRICS_PATH = TABLE_DIR / "model_metrics.csv"
MANIFEST_PATH = PROJECT_ROOT / "models" / "artifacts" / "model_artifact_manifest.json"
ARTIFACT_DIR = MANIFEST_PATH.parent
TEXT_COLOR = "#17212f"
CHART_FONT = "Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"


def _style_chart(figure: go.Figure) -> go.Figure:
    """Apply consistent high-contrast text and grid colors to Plotly charts."""
    figure.update_layout(
        template="plotly_white",
        font={"family": CHART_FONT, "color": TEXT_COLOR, "size": 13},
        title_font={"family": CHART_FONT, "color": TEXT_COLOR, "size": 17},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        legend={"font": {"color": TEXT_COLOR}},
    )
    figure.update_xaxes(
        color=TEXT_COLOR,
        tickfont={"color": TEXT_COLOR},
        title_font={"color": TEXT_COLOR},
        gridcolor="#e1e7ed",
        zerolinecolor="#9aa9b7",
    )
    figure.update_yaxes(
        color=TEXT_COLOR,
        tickfont={"color": TEXT_COLOR},
        title_font={"color": TEXT_COLOR},
        gridcolor="#e1e7ed",
        zerolinecolor="#9aa9b7",
    )
    return figure


def _responsive_width_kwargs(function: Any) -> dict[str, Any]:
    """Use the current Streamlit width API while retaining project min-version support."""
    if "width" in inspect.signature(function).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


def _show_plotly(figure: go.Figure, *, key: str) -> None:
    st.plotly_chart(figure, key=key, **_responsive_width_kwargs(st.plotly_chart))


def _show_dataframe(dataframe: pd.DataFrame, **kwargs: Any) -> None:
    st.dataframe(dataframe, **kwargs, **_responsive_width_kwargs(st.dataframe))


def _remember_subject(key: str) -> None:
    st.session_state[f"saved_{key}"] = st.session_state[key]


def _subject_selector(label: str, key: str) -> str:
    previous = st.session_state.get(f"saved_{key}", SUBJECTS[0])
    return st.selectbox(label, SUBJECTS, index=SUBJECTS.index(previous), key=key,
                        on_change=_remember_subject, args=(key,))


def _signature(path: Path) -> tuple[str, int | None, int | None]:
    try:
        stat = path.stat()
        return str(path.resolve()), stat.st_size, stat.st_mtime_ns
    except OSError:
        return str(path.resolve()), None, None


@st.cache_data(show_spinner="Checking the official subject files…")
def _cached_subject_data(
    data_directory: str,
    file_signatures: tuple[tuple[str, int | None, int | None], ...],
) -> dict[str, pd.DataFrame]:
    del file_signatures  # Included in the cache key so edited files trigger a fresh validation.
    return load_validated_subject_data(data_directory)


@st.cache_data(show_spinner=False)
def _cached_metrics(
    metrics_path: str,
    file_signature: tuple[str, int | None, int | None],
) -> pd.DataFrame:
    del file_signature
    return load_model_metrics(metrics_path)


@st.cache_data(show_spinner=False)
def _cached_manifest(
    manifest_path: str,
    file_signature: tuple[str, int | None, int | None],
) -> dict[str, Any]:
    del file_signature
    return load_artifact_manifest(manifest_path)


@st.cache_resource(show_spinner="Loading the saved model…")
def _cached_model(
    artifact_path: str,
    file_signature: tuple[str, int | None, int | None],
) -> Any:
    del file_signature
    return load_model_artifact(artifact_path)


def _load_app_data() -> tuple[dict[str, pd.DataFrame] | None, str | None]:
    signatures = tuple(_signature(DATA_DIR / filename) for filename in (
        "student-mat.csv", "student-por.csv"
    ))
    try:
        return _cached_subject_data(str(DATA_DIR), signatures), None
    except (FileNotFoundError, ValueError, OSError) as exc:
        return None, str(exc)


def _load_app_metrics() -> tuple[pd.DataFrame | None, str | None]:
    try:
        return _cached_metrics(str(METRICS_PATH), _signature(METRICS_PATH)), None
    except (FileNotFoundError, ValueError, OSError) as exc:
        return None, str(exc)


def _load_app_manifest() -> tuple[dict[str, Any] | None, str | None]:
    try:
        return _cached_manifest(str(MANIFEST_PATH), _signature(MANIFEST_PATH)), None
    except (FileNotFoundError, ValueError, OSError) as exc:
        return None, str(exc)


def _hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="sp-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def _format_factor_value(factor: str, value: Any) -> str:
    try:
        code = int(value)
    except (TypeError, ValueError):
        return str(value)
    if factor == "studytime":
        return STUDYTIME_LABELS.get(code, str(value))
    if factor in ("Medu", "Fedu"):
        return EDUCATION_LABELS.get(code, str(value))
    return str(value)


def _grade_figure(
    distribution: pd.DataFrame, subject: str, *, cohort_label: str = "filtered cohort"
) -> go.Figure:
    colors = {"G1": "#56B4E9", "G2": "#E69F00", "G3": "#0072B2"}
    figure = go.Figure()
    for grade in GRADE_COLUMNS:
        values = distribution.loc[distribution["grade"] == grade]
        if values.empty:
            continue
        figure.add_trace(
            go.Bar(
                x=values["score"],
                y=values["percent"],
                name=grade,
                marker_color=colors[grade],
                customdata=values[["count"]],
                hovertemplate="Grade %{x}<br>Share %{y:.1f}%<br>Records %{customdata[0]}<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        title=f"{subject}: grade distributions · {cohort_label}",
        barmode="group",
        xaxis_title="Grade (0–20)",
        yaxis_title="Share of records within grade period (%)",
        xaxis={"dtick": 2, "range": [-0.7, 20.7]},
        yaxis={"rangemode": "tozero"},
        legend_title="Grade period",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 65, "b": 20},
    )
    return _style_chart(figure)


def _association_figure(summary: pd.DataFrame, subject: str, factor: str) -> go.Figure:
    figure = go.Figure()
    if summary.empty:
        figure.add_annotation(text="No observations for this factor after filtering", showarrow=False)
    else:
        upper_error = (summary["q3"] - summary["median"]).clip(lower=0)
        lower_error = (summary["median"] - summary["q1"]).clip(lower=0)
        figure.add_trace(
            go.Bar(
                x=[f"{row.category}<br>(n={int(row.n)})" for row in summary.itertuples()],
                y=summary["median"],
                marker_color="#0072B2" if subject == "Mathematics" else "#D55E00",
                error_y={"type": "data", "array": upper_error, "arrayminus": lower_error, "symmetric": False, "thickness": 1.2, "width": 4, "color": "#283747"},
                customdata=summary[["n", "q1", "q3", "mean"]].to_numpy(),
                hovertemplate=(
                    "%{x}<br>Median G3 %{y:.1f}<br>Middle 50%: %{customdata[1]:.1f}–%{customdata[2]:.1f}"
                    "<br>Mean G3 %{customdata[3]:.1f}<br>Filtered records n=%{customdata[0]}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        title=f"{subject}: G3 across {FACTOR_LABELS[factor].lower()} groups",
        xaxis_title=FACTOR_LABELS[factor],
        yaxis_title="Final grade G3 (0–20); bar = median, whiskers = IQR",
        yaxis={"range": [-0.5, 20.5], "dtick": 2},
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 65, "b": 40},
        showlegend=False,
    )
    return _style_chart(figure)


def _render_overview(
    frames: dict[str, pd.DataFrame] | None,
    data_error: str | None,
    metrics: pd.DataFrame | None,
    metrics_error: str | None,
) -> None:
    _hero(
        "Student Performance Explorer",
        "A subject-separated view of student achievement, exploratory patterns, and early grade estimates.",
    )
    st.markdown(
        "The project uses the official [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student%2Bperformance), "
        "which describes records from two Portuguese secondary schools. Mathematics and Portuguese are kept as separate datasets because some students may appear in both."
    )

    sample_columns = st.columns(2)
    for column, subject in zip(sample_columns, SUBJECTS):
        filename = "student-mat.csv" if subject == "Mathematics" else "student-por.csv"
        count = len(frames[subject]) if frames and subject in frames else EXPECTED_ROW_COUNTS[filename]
        if frames and subject in frames:
            status = "loaded and validated"
        else:
            filename_path = DATA_DIR / filename
            status = (
                "expected archive count; complete local validation unavailable"
                if filename_path.is_file()
                else "expected archive count; local file unavailable"
            )
        column.metric(f"{subject} records", f"{count:,}")
        column.caption(status)

    st.subheader("Project objectives")
    columns = st.columns(3)
    cards = [
        ("Explore", "Inspect grade distributions and selected associations with study time, absences, failures, and parental education."),
        ("Compare", "Review held-out DummyRegressor, Linear Regression, and Random Forest scores for each subject."),
        ("Demonstrate", "Use saved, evaluated subject-specific models for illustrative early prediction of G3."),
    ]
    for column, (title, body) in zip(columns, cards):
        column.markdown(f'<div class="sp-card"><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)

    st.subheader("Research boundaries")
    st.markdown(
        "- The prediction demo excludes `G1`, `G2`, and `G3` from the predictors. Cumulative `absences` is also excluded because its timing may extend past an early prediction point.\n"
        "- Associations shown here are descriptive and observational; they do not show that a factor causes a grade outcome.\n"
        "- The data cover two schools and have modest sample sizes. Results may not generalize to other schools or populations.\n"
        "- Subject datasets may overlap at the student level, so between-subject comparisons are not independent. No student-level records are displayed in the dashboard."
    )
    st.subheader("Bias, ethics, and responsible use")
    st.info(
        "Use this project for classroom exploration. Never use a prediction as the sole basis for "
        "grading, admission, or intervention decisions, or to label a student's potential."
    )
    st.markdown(
        "- **Representation:** this historical sample covers two Portuguese schools; results may not apply to today's students or other communities.\n"
        "- **Bias and fairness:** the fitted models include sex, age, address, parental education, family and school context, and wellbeing fields. Similar subgroup errors do not prove fairness, and associations do not establish causes.\n"
        "- **Privacy:** use fictional composite settings for the demo. Do not enter identifiable student information or share tiny-cohort results. Local files and aggregate charts do not guarantee anonymity; hosting requires a separate privacy review."
    )
    ethics_report = REPORT_DIR / "bias_ethics.md"
    if ethics_report.is_file():
        st.download_button(
            "Download the bias and ethics report", ethics_report.read_text(encoding="utf-8"),
            file_name="bias_ethics.md", mime="text/markdown",
        )
    with st.expander("Data and model availability"):
        if data_error:
            st.warning(f"Interactive analysis needs both locally validated files. {data_error}")
            st.code("python scripts/download_data.py", language="bash")
        else:
            st.success("Both local subject files passed the repository schema and quality checks.")
        if metrics_error:
            st.info("Model metrics are not available. Run the experiment command after downloading the data.")
            st.code("./.venv/bin/python scripts/run_model_experiments.py", language="bash")
        elif metrics is not None:
            st.success("Held-out model metrics are loaded from reports/tables/model_metrics.csv.")
        st.caption("Raw files and fitted artifacts stay local and are excluded from Git. The model artifacts are not retrained when this app starts.")


FILTER_WIDGETS = {"schools": "school", "sexes": "sex", "studytimes": "studytime",
                  "failures": "failures", "medu": "medu", "fedu": "fedu", "absences": "absences"}


def _reset_cohort_filters(subject: str, defaults: dict[str, Any]) -> None:
    st.session_state[f"applied_cohort_{subject}"] = defaults
    for field, prefix in FILTER_WIDGETS.items():
        st.session_state[f"{prefix}_{subject}"] = defaults[field]


def _render_filter_form(frame: pd.DataFrame, subject: str) -> dict[str, Any]:
    st.subheader("Choose a cohort")
    defaults = cohort_filter_defaults(frame)
    applied_key = f"applied_cohort_{subject}"
    applied_selections = st.session_state.get(applied_key, defaults)
    for field, prefix in FILTER_WIDGETS.items():
        key = f"{prefix}_{subject}"
        if key not in st.session_state:
            st.session_state[key] = applied_selections[field]
    st.caption("Open Filters, choose values, then Apply filters. Clearing a category selects no records. Reset filters restores this subject's full cohort.")
    with st.expander("Filters · apply changes or reset to all records", expanded=False):
        with st.form(f"cohort_filters_{subject}"):
            columns = st.columns(3)
            schools = sorted(frame["school"].dropna().unique().tolist())
            sexes = sorted(frame["sex"].dropna().unique().tolist())
            studytimes = sorted(frame["studytime"].dropna().unique().tolist())
            failure_values = sorted(frame["failures"].dropna().unique().tolist())
            medu_values = sorted(frame["Medu"].dropna().unique().tolist())
            fedu_values = sorted(frame["Fedu"].dropna().unique().tolist())
            with columns[0]:
                selected_schools = st.multiselect("School", schools, key=f"school_{subject}")
                selected_sexes = st.multiselect("Sex", sexes, key=f"sex_{subject}")
            with columns[1]:
                selected_studytime = st.multiselect("Study time category", studytimes, key=f"studytime_{subject}", format_func=lambda value: _input_display_value("studytime", value))
                selected_failures = st.multiselect("Past failures category", failure_values, key=f"failures_{subject}")
            with columns[2]:
                selected_medu = st.multiselect("Mother's education category", medu_values, key=f"medu_{subject}", format_func=lambda value: _input_display_value("Medu", value))
                selected_fedu = st.multiselect("Father's education category", fedu_values, key=f"fedu_{subject}", format_func=lambda value: _input_display_value("Fedu", value))
            absence_min, absence_max = int(frame["absences"].min()), int(frame["absences"].max())
            selected_absences = st.slider(
                "Cumulative absences in this exploratory view",
                min_value=absence_min,
                max_value=absence_max,
                step=1,
                key=f"absences_{subject}",
            )
            applied = st.form_submit_button("Apply filters", type="primary")
            st.form_submit_button("Reset filters", on_click=_reset_cohort_filters, args=(subject, defaults))
    selections = {
        "schools": selected_schools,
        "sexes": selected_sexes,
        "studytimes": selected_studytime,
        "failures": selected_failures,
        "medu": selected_medu,
        "fedu": selected_fedu,
        "absences": selected_absences,
    }
    if applied:
        st.session_state[applied_key] = selections
        st.toast("Cohort filters applied.")
    return st.session_state.get(applied_key, defaults)


def _render_interactive_eda(frames: dict[str, pd.DataFrame]) -> None:
    _hero(
        "Exploratory Analysis",
        "Filter one subject and review aggregate grade patterns. Very small cohorts can reveal individual values; do not share tiny-cohort views.",
    )
    subject = _subject_selector("Subject", "eda_subject")
    source = frames[subject]
    selections = _render_filter_form(source, subject)
    filtered = filter_subject_data(source, **selections)
    metric_column, info_column = st.columns([1, 3])
    metric_column.metric("Records in view", f"{len(filtered):,}")
    metric_column.caption(f"of {len(source):,} validated records")
    info_column.info(
        "Charts use the filtered subject cohort. Group counts appear in hover details; summaries are aggregated by category. "
        "The absences chart is descriptive even though absences is excluded from early-prediction models."
    )
    if filtered.empty:
        st.warning("No records match the selected filters. Broaden the filters or use Reset filters to view charts.")
        return
    if len(filtered) < 20:
        st.warning("This cohort has fewer than 20 records. Summaries are unstable and may reveal individual values; broaden or reset filters and do not publish tiny-cohort views. This is not a privacy guarantee.")

    selected_grades = st.multiselect(
        "Grade periods", GRADE_COLUMNS, default=["G3"], key=f"grades_{subject}"
    )
    if not selected_grades:
        st.warning("Select at least one grade period to display its distribution.")
    else:
        try:
            distribution = grade_distribution(filtered, selected_grades)
            _show_plotly(_grade_figure(distribution, subject, cohort_label=f"filtered cohort, n={len(filtered)}"), key=f"grade_plot_{subject}")
        except ValueError as exc:
            st.error(f"Could not summarize the selected grades: {exc}")

    st.subheader("Associations with final grade G3")
    st.caption("Bars show group medians; whiskers show the interquartile range. These associations are descriptive, not causal.")
    factor_tabs = st.tabs([FACTOR_LABELS[factor] for factor in ASSOCIATION_FACTORS])
    for tab, factor in zip(factor_tabs, ASSOCIATION_FACTORS):
        with tab:
            try:
                summary = association_summary(filtered, factor)
                _show_plotly(
                    _association_figure(summary, subject, factor),
                    key=f"factor_{subject}_{factor}",
                )
                if not summary.empty:
                    sparse_groups = int((summary["n"] < 5).sum())
                    if sparse_groups:
                        st.caption(f"{sparse_groups} displayed group(s) have fewer than five records; their summaries are especially uncertain.")
            except ValueError as exc:
                st.error(f"Could not summarize {FACTOR_LABELS[factor].lower()}: {exc}")


def _render_static_eda(subject: str, data_error: str | None) -> None:
    st.info(
        "Interactive raw-data filters are unavailable in this checkout. Showing the committed static EDA snapshot "
        "generated from the validated source files; these figures are not affected by dashboard filters."
    )
    if data_error:
        st.caption(f"Raw-data status: {data_error}")
    grade_path = TABLE_DIR / "eda_grade_distribution.csv"
    association_path = TABLE_DIR / "eda_g3_associations.csv"
    try:
        grades = pd.read_csv(grade_path)
        grades = grades.loc[grades["subject"] == subject]
        grade_series = st.multiselect(
            "Grade periods in the committed snapshot", GRADE_COLUMNS, default=["G3"], key=f"static_grades_{subject}"
        )
        grade_rows = grades.loc[grades["grade"].isin(grade_series)]
        if not grade_rows.empty:
            plot_data = grade_rows.rename(columns={"grade": "grade", "score": "score", "percent": "percent", "count": "count"})
            figure = _grade_figure(plot_data, subject, cohort_label="committed snapshot")
            _show_plotly(figure, key=f"static_grade_plot_{subject}")
        else:
            st.warning("The committed grade summary is missing or has no selected rows.")
        associations = pd.read_csv(association_path)
        associations = associations.loc[
            (associations["subject"] == subject)
            & associations["factor"].isin(ASSOCIATION_FACTORS)
        ]
        show_columns = [
            column for column in
            ("factor_label", "method", "n", "effect_size_name", "effect_size", "q_value", "status")
            if column in associations.columns
        ]
        st.subheader(f"Committed association summary · {subject}")
        st.caption("Rank-based associations are observational summaries, not causal estimates.")
        _show_dataframe(associations[show_columns], hide_index=True)
    except (FileNotFoundError, OSError, pd.errors.ParserError, KeyError, ValueError) as exc:
        st.warning(f"No complete static EDA snapshot is available: {exc}")
        st.code("./.venv/bin/python scripts/run_eda.py", language="bash")
        return

    figure = FIGURE_DIR / "eda_ordinal_g3_associations.png"
    absence_figure = FIGURE_DIR / "eda_absences_g3_associations.png"
    st.caption("The images below include both subject files. The subject selector changes the interactive snapshot chart and association table above.")
    if figure.is_file():
        st.image(str(figure), caption="Committed subject-separated ordinal association plots")
    if absence_figure.is_file():
        st.image(str(absence_figure), caption="Committed subject-separated absences association plot")


def _render_eda(frames: dict[str, pd.DataFrame] | None, data_error: str | None) -> None:
    if frames:
        _render_interactive_eda(frames)
    else:
        _hero("Exploratory Analysis", "A static offline snapshot is available when raw data files are absent.")
        subject = _subject_selector("Subject", "static_eda_subject")
        _render_static_eda(subject, data_error)


def _metric_rows(metrics: pd.DataFrame | None, subject: str) -> pd.DataFrame:
    if metrics is None:
        return pd.DataFrame()
    return metrics.loc[metrics["subject"] == subject].copy()


def _render_model_comparison(metrics: pd.DataFrame | None, metrics_error: str | None) -> None:
    _hero(
        "Model Comparison",
        "Observed held-out results from the fixed early-prediction experiments. No scores are computed when the report table is unavailable.",
    )
    if metrics is None:
        st.warning(f"Model metrics are unavailable: {metrics_error or 'no metrics file found'}")
        st.code("./.venv/bin/python scripts/run_model_experiments.py", language="bash")
        return

    subject = _subject_selector("Subject", "metrics_subject")
    rows = _metric_rows(metrics, subject)
    if rows.empty:
        st.warning(f"No saved metrics are recorded for {subject}.")
        return
    rows["model"] = pd.Categorical(rows["model"], categories=MODEL_ORDER, ordered=True)
    rows = rows.sort_values("model").copy()
    if "rf_tuning_cv_mae" in rows.columns:
        rows = rows.drop(columns="rf_tuning_cv_mae")
    baseline = rows.loc[rows["model"] == "Dummy baseline"]
    if not baseline.empty:
        baseline_mae = float(baseline.iloc[0]["mae"])
        rows["MAE difference vs Dummy"] = rows["mae"] - baseline_mae
        challengers = rows.loc[rows["model"].isin(["Linear Regression", "Random Forest"])]
        if not challengers.empty:
            best = challengers.sort_values("mae").iloc[0]
            improvement = baseline_mae - float(best["mae"])
            if improvement > 0:
                st.success(
                    f"{best['model']} has the lowest held-out MAE for {subject}: {float(best['mae']):.3f}, "
                    f"{improvement:.3f} grade points ({improvement / baseline_mae:.1%}) below DummyRegressor."
                )
            else:
                st.info(
                    f"No fitted model beats DummyRegressor on held-out MAE for {subject}. "
                    f"The best fitted model scores {float(best['mae']):.3f} vs. {baseline_mae:.3f}."
                )
    else:
        st.info("A DummyRegressor metric is absent, so baseline comparison is unavailable.")

    display = rows.copy()
    for column in ("mae", "rmse", "r2", "MAE difference vs Dummy"):
        if column in display:
            display[column] = display[column].map(lambda value: f"{float(value):.3f}")
    _show_dataframe(
        display,
        hide_index=True,
        column_config={
            "train_n": st.column_config.NumberColumn("Train n", format="%d"),
            "test_n": st.column_config.NumberColumn("Held-out n", format="%d"),
            "mae": st.column_config.TextColumn("MAE (grade points)"),
            "rmse": st.column_config.TextColumn("RMSE (grade points)"),
            "r2": st.column_config.TextColumn("R²"),
            "MAE difference vs Dummy": st.column_config.TextColumn("MAE difference vs Dummy"),
        },
    )
    st.caption("A negative MAE difference vs Dummy means lower error than the baseline. MAE/RMSE use grade points; R² is unitless and can be negative.")

    metric_name = st.selectbox(
        "Metric to chart", ["mae", "rmse", "r2"], format_func={"mae": "MAE · lower is better", "rmse": "RMSE · lower is better", "r2": "R² · higher is better"}.get,
        key="metric_chart_select",
    )
    metric_label = {"mae": "MAE", "rmse": "RMSE", "r2": "R²"}[metric_name]
    st.caption("The summary above compares MAE. This selector changes only the chart; saved scores and cohort filters do not change model evaluation.")
    chart = go.Figure(
        go.Bar(
            x=rows["model"].astype(str),
            y=rows[metric_name],
            marker_color=["#6B7280" if name == "Dummy baseline" else "#0072B2" if name == "Linear Regression" else "#D55E00" for name in rows["model"].astype(str)],
            text=[f"{float(value):.3f}" for value in rows[metric_name]],
            textposition="outside",
            hovertemplate="%{x}<br>" + metric_label + " %{y:.3f}<extra></extra>",
            cliponaxis=False,
        )
    )
    chart.update_layout(
        title=f"{subject} · held-out {metric_label} by model",
        xaxis_title="Model",
        yaxis_title={"mae": "MAE (grade points)", "rmse": "RMSE (grade points)", "r2": "R²"}[metric_name],
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 65, "b": 20},
        showlegend=False,
    )
    _style_chart(chart)
    _show_plotly(chart, key=f"metrics_chart_{subject}_{metric_name}")
    st.subheader("How to read the metrics")
    definitions = st.columns(3)
    definitions[0].markdown("**MAE**\n\nAverage absolute error in grade points. Lower is better; directly comparable to the 0–20 grading scale.")
    definitions[1].markdown("**RMSE**\n\nSquare root of mean squared error in grade points. Lower is better; large misses receive extra weight.")
    definitions[2].markdown("**R²**\n\nExplained variation relative to the held-out target mean. Higher is better; negative values indicate worse performance than that reference.")
    st.caption(
        "These are actual saved held-out scores (80/20 split, random_state=42). The subject datasets may overlap in students; "
        "subject results are separate and cross-subject comparisons are not independent."
    )


def _input_display_value(column: str, value: Any) -> str:
    if column == "studytime":
        return STUDYTIME_LABELS.get(int(value), str(value))
    if column in ("Medu", "Fedu"):
        return EDUCATION_LABELS.get(int(value), str(value))
    if column == "traveltime":
        return {1: "1 · under 15 min", 2: "2 · 15–30 min", 3: "3 · 30–60 min", 4: "4 · over 60 min"}.get(int(value), str(value))
    labels = {"address": {"R": "R · rural", "U": "U · urban"},
              "famsize": {"GT3": "GT3 · more than 3", "LE3": "LE3 · at most 3"},
              "Pstatus": {"T": "T · together", "A": "A · apart"}}
    if column in labels:
        return labels[column].get(value, str(value))
    return str(value)


def _prediction_input_form(frame: pd.DataFrame, columns: tuple[str, ...], subject: str, model_name: str) -> tuple[bool, dict[str, Any]]:
    value_map: dict[str, Any] = {}
    known_columns = set(columns)
    groups = [(name, [column for column in group if column in known_columns]) for name, group in FEATURE_GROUPS.items()]
    grouped = {column for _, group in groups for column in group}
    leftovers = [column for column in columns if column not in grouped]
    if leftovers:
        groups.append(("Other model inputs", leftovers))

    with st.form(f"prediction_form_{subject}_{model_name}"):
        input_tabs = st.tabs([name for name, _ in groups])
        for tab, (group_name, group_columns) in zip(input_tabs, groups):
            with tab:
                grid = st.columns(2)
                for index, column in enumerate(group_columns):
                    series = frame[column].dropna()
                    options = sorted(series.unique().tolist())
                    if not options:
                        continue
                    mode = series.mode(dropna=True)
                    default_value = mode.iloc[0] if not mode.empty else options[0]
                    if isinstance(default_value, np.generic):
                        default_value = default_value.item()
                    index_value = options.index(default_value) if default_value in options else 0
                    label = FEATURE_LABELS.get(column, column.replace("_", " ").capitalize())
                    with grid[index % 2]:
                        selected = st.selectbox(
                            label,
                            options=options,
                            index=index_value,
                            key=f"prediction_{subject}_{model_name}_{column}",
                            format_func=lambda value, field=column: _input_display_value(field, value),
                            help="Choices come from the validated records for this subject; the controls do not include interim or final grade fields.",
                        )
                    if isinstance(selected, np.generic):
                        selected = selected.item()
                    value_map[column] = selected
        st.caption("Defaults are per-field modes from the selected subject, not a real student's record. Choose a combination for this demonstration.")
        submitted = st.form_submit_button("Estimate final grade", type="primary")
    return submitted, value_map


def _render_prediction(
    frames: dict[str, pd.DataFrame] | None,
    data_error: str | None,
    metrics: pd.DataFrame | None,
    metrics_error: str | None,
    manifest: dict[str, Any] | None,
    manifest_error: str | None,
) -> None:
    _hero(
        "Prediction Demo",
        "A local, illustrative G3 estimate from an existing saved model. It is not a definitive student outcome.",
    )
    st.warning(
        "Do not enter names or identifying information. This demonstration is not an assessment or an educational recommendation. "
        "Never use a prediction as the sole basis for grading, admission, or intervention decisions. "
        "G1, G2, G3, and cumulative absences are excluded for the early-prediction setting; the timing of every remaining field is not independently established."
    )
    if not frames:
        st.info("Prediction inputs require the validated raw subject files. Download the official files, then run the model experiment script.")
        if data_error:
            st.caption(data_error)
        st.code("python scripts/download_data.py\n./.venv/bin/python scripts/run_model_experiments.py", language="bash")
        return
    if metrics is None:
        st.info("A saved held-out metrics table is required to label an artifact as evaluated.")
        st.caption(metrics_error or "No model metrics file is available.")
        st.code("./.venv/bin/python scripts/run_model_experiments.py", language="bash")
        return
    if manifest is None:
        st.info("The local model artifact manifest is unavailable, so the app cannot safely match artifacts to their subject features.")
        st.caption(manifest_error or "No manifest is available.")
        st.code("./.venv/bin/python scripts/run_model_experiments.py", language="bash")
        return

    subject = _subject_selector("Prediction subject", "prediction_subject")
    source = frames[subject]
    try:
        columns = prediction_feature_columns(manifest, subject, source)
    except ValueError as exc:
        st.error(str(exc))
        return

    available: list[tuple[str, Path]] = []
    subject_metrics = _metric_rows(metrics, subject)
    for model_name in MODEL_ORDER:
        if not (subject_metrics["model"] == model_name).any():
            continue
        try:
            path = model_artifact_path(ARTIFACT_DIR, manifest, subject, model_name)
        except (FileNotFoundError, ValueError):
            continue
        if path.is_file():
            available.append((model_name, path))
    if not available:
        st.warning(f"No evaluated, saved model artifact is available for {subject}.")
        st.code("./.venv/bin/python scripts/run_model_experiments.py", language="bash")
        return

    available_names = [name for name, _ in available]
    default_model = min(
        available_names,
        key=lambda name: float(subject_metrics.loc[subject_metrics["model"] == name, "mae"].iloc[0]),
    )
    selected_model = st.selectbox(
        "Saved model",
        available_names,
        index=available_names.index(default_model),
        key=f"prediction_model_{subject}",
    )
    artifact = dict(available)[selected_model]
    st.caption(f"Using the existing `{artifact.name}` artifact. The app never fits or retrains models at startup.")
    submitted, feature_values = _prediction_input_form(source, columns, subject, selected_model)
    if not submitted:
        return
    try:
        input_frame = build_prediction_frame(feature_values, columns)
        model = _cached_model(str(artifact), _signature(artifact))
        estimate = predict_single_grade(model, input_frame, columns)
    except (FileNotFoundError, ValueError, OSError, AttributeError) as exc:
        st.error(f"Could not produce an estimate from the saved model: {exc}")
        st.info("Check the trusted local model files and README setup. No replacement estimate or automatic training is performed.")
        return

    st.success(f"Illustrative estimated G3: **{estimate:.2f} / 20**")
    st.caption("This estimate belongs to the submitted values. After editing form inputs, press Estimate final grade again.")
    if estimate < 0 or estimate > 20:
        st.warning("This unmodified regression estimate falls outside the 0–20 target range; the app does not clip model outputs.")
    model_row = subject_metrics.loc[subject_metrics["model"] == selected_model].iloc[0]
    score_columns = st.columns(3)
    score_columns[0].metric("Held-out MAE", f"{float(model_row['mae']):.3f}")
    score_columns[1].metric("Held-out RMSE", f"{float(model_row['rmse']):.3f}")
    score_columns[2].metric("Held-out R²", f"{float(model_row['r2']):.3f}")
    st.caption(
        "These scores describe the saved model's original subject-specific holdout, not uncertainty for this particular estimate. "
        "Model factors are predictive associations and should not be interpreted as causes."
    )


def main() -> None:
    frames, data_error = _load_app_data()
    metrics, metrics_error = _load_app_metrics()
    manifest, manifest_error = _load_app_manifest()
    artifact_files_available = False
    if manifest is not None:
        for subject in SUBJECTS:
            for model_name in MODEL_ORDER:
                try:
                    artifact = model_artifact_path(ARTIFACT_DIR, manifest, subject, model_name)
                except (FileNotFoundError, ValueError):
                    continue
                if artifact.is_file():
                    artifact_files_available = True
                    break
            if artifact_files_available:
                break

    with st.sidebar:
        st.markdown("## Student Performance")
        st.caption("Research dashboard · Mathematics and Portuguese")
        section = st.radio(
            "Navigate",
            ["Overview", "Exploratory Analysis", "Model Comparison", "Prediction Demo"],
        )
        st.divider()
        st.caption("Data status")
        st.markdown("✅ Both datasets validated" if frames else "⚠️ Raw data missing or invalid")
        st.markdown("✅ Saved metrics loaded" if metrics is not None else "⚠️ Metrics unavailable")
        st.markdown("✅ Saved model files available" if artifact_files_available else "⚠️ Saved model files unavailable")

    if section == "Overview":
        _render_overview(frames, data_error, metrics, metrics_error)
    elif section == "Exploratory Analysis":
        _render_eda(frames, data_error)
    elif section == "Model Comparison":
        _render_model_comparison(metrics, metrics_error)
    else:
        _render_prediction(frames, data_error, metrics, metrics_error, manifest, manifest_error)

    st.divider()
    st.caption("Student Performance Visualization · UCI source · Analysis and model results are descriptive and subject to the limitations above.")


if __name__ == "__main__":
    main()

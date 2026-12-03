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
    attribute_distribution,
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
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"] { background: #faf7ef; color: #26352e; }
    [data-testid="stHeader"] { background: #faf7ef; }
    .block-container { max-width: 1440px; padding-top: 1.6rem; padding-bottom: 3rem; }
    html, body, [data-testid="stApp"] {
        font-family: "Source Sans Pro", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #526158; }
    .sp-brand { color: #526158; font-size: .9rem; font-weight: 700; letter-spacing: .1em; margin-bottom: .4rem; }
    .sp-hero {
        background: #f1eddc; border: 1px solid #dedbc9; border-left: 6px solid #43745b;
        padding: 1.35rem 1.7rem; border-radius: 18px; margin: .6rem 0 1.2rem;
    }
    .sp-hero h1 { color: #26352e; margin: 0 0 .35rem; font-size: clamp(1.8rem, 3vw, 2.55rem); font-weight: 700; }
    .sp-hero p { margin: .15rem 0 0; color: #485a4e; font-size: 1.05rem; max-width: 72ch; }
    [data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 16px; }
    [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stPlotlyChart"]) > div { background: #ffffff; }
    div[data-testid="stMetric"] {
        background: #fffdf8; color: #26352e; border: 1px solid #dedbcf;
        border-top: 4px solid #c29735; border-radius: 16px; padding: 1rem 1.15rem;
    }
    [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { border-top-color: #43745b; }
    [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { border-top-color: #b65d32; }
    div[data-testid="stMetricLabel"] *, div[data-testid="stMetricDelta"] { color: #526158; }
    div[data-testid="stMetricValue"] * { color: #26352e; }
    [data-testid="stRadio"] > div[role="radiogroup"] { gap: .45rem 1.2rem; flex-wrap: wrap; }
    [data-testid="stRadio"] label { padding: .45rem .65rem; border-radius: 10px; }
    [data-testid="stRadio"] label:hover { background: #eee8d7; }
    [data-testid="stRadio"] label:has(input:checked) { background: #e3ecdf; }
    [data-testid="stRadio"] label:focus-within, button:focus-visible {
        outline: 3px solid #34664e; outline-offset: 3px;
    }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background: #fffdf8; border-color: #87958b; color: #26352e;
    }
    [data-testid="stForm"] { background: #fffdf8; border-radius: 16px; }
    @media (max-width: 640px) {
        .block-container { padding: 1rem; }
        .sp-hero { padding: 1rem; }
        [data-testid="stRadio"] label { padding: .4rem .2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"
TABLE_DIR = REPORT_DIR / "tables"
METRICS_PATH = TABLE_DIR / "model_metrics.csv"
MANIFEST_PATH = PROJECT_ROOT / "models" / "artifacts" / "model_artifact_manifest.json"
ARTIFACT_DIR = MANIFEST_PATH.parent
TEXT_COLOR = "#26352e"
GREEN = "#43745b"
ORANGE = "#b65d32"
GOLD = "#c29735"
BLUE = "#466e91"
CHART_FONT = "Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"


def _style_chart(figure: go.Figure) -> go.Figure:
    """Apply consistent high-contrast text and grid colors to Plotly charts."""
    figure.update_layout(
        template="plotly_white",
        font={"family": CHART_FONT, "color": TEXT_COLOR, "size": 14},
        title_font={"family": CHART_FONT, "color": TEXT_COLOR, "size": 17},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        legend={"font": {"color": TEXT_COLOR}},
    )
    figure.update_xaxes(
        automargin=True,
        color=TEXT_COLOR,
        tickfont={"color": TEXT_COLOR},
        title_font={"color": TEXT_COLOR},
        gridcolor="#e8e9e2",
        zerolinecolor="#9aa9b7",
    )
    figure.update_yaxes(
        automargin=True,
        color=TEXT_COLOR,
        tickfont={"color": TEXT_COLOR},
        title_font={"color": TEXT_COLOR},
        gridcolor="#e8e9e2",
        zerolinecolor="#9aa9b7",
    )
    return figure


def _responsive_width_kwargs(function: Any) -> dict[str, Any]:
    """Use the current Streamlit width API while retaining project min-version support."""
    if "width" in inspect.signature(function).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


def _show_plotly(figure: go.Figure, *, key: str) -> None:
    st.plotly_chart(figure, key=key, config={"displaylogo": False, "responsive": True},
                    **_responsive_width_kwargs(st.plotly_chart))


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


def _grade_figure(
    distribution: pd.DataFrame, subject: str, *, cohort_label: str = "filtered cohort"
) -> go.Figure:
    colors = {"G1": BLUE, "G2": GOLD, "G3": GREEN}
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
        title=f"{subject} · grade distribution<br><sup>{cohort_label}</sup>",
        barmode="group",
        xaxis_title="Grade (0–20)",
        yaxis_title="Records within grade period (%)",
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
        spread = summary["std"].fillna(0)
        figure.add_trace(
            go.Bar(
                x=[f"{row.category}<br>(n={int(row.n)})" for row in summary.itertuples()],
                y=summary["mean"],
                name="Mean ± sample SD",
                marker_color=GREEN if subject == "Mathematics" else ORANGE,
                error_y={"type": "data", "array": spread, "thickness": 1.2, "width": 4, "color": TEXT_COLOR},
                customdata=summary[["n", "median", "std"]].to_numpy(),
                hovertemplate=(
                    "%{x}<br>Mean G3 %{y:.2f}<br>Median %{customdata[1]:.2f}"
                    "<br>Sample SD %{customdata[2]:.2f}<br>Filtered records n=%{customdata[0]}<extra></extra>"
                ),
            )
        )
        figure.add_trace(go.Scatter(
            x=[f"{row.category}<br>(n={int(row.n)})" for row in summary.itertuples()],
            y=summary["median"], name="Median", mode="markers",
            marker={"symbol": "diamond", "size": 9, "color": TEXT_COLOR},
            hovertemplate="%{x}<br>Median G3 %{y:.2f}<extra></extra>",
        ))
    figure.update_layout(
        title=f"{subject} · final grade G3",
        xaxis_title=FACTOR_LABELS[factor],
        yaxis_title="Final grade G3 (grade points)",
        yaxis={"rangemode": "tozero", "dtick": 2},
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 65, "b": 40},
        legend={"orientation": "h", "y": -0.35},
    )
    return _style_chart(figure)


def _grade_summary_cards(frame: pd.DataFrame, subject: str) -> None:
    st.caption(f"{subject} · n={len(frame):,} · final grade G3 on a 0–20 scale")
    cards = st.columns(3)
    cards[0].metric("Mean G3", f"{frame['G3'].mean():.2f} / 20")
    cards[1].metric("Median G3", f"{frame['G3'].median():.2f} / 20")
    sd = frame["G3"].std(ddof=1)
    cards[2].metric("Sample standard deviation", f"{sd:.2f} points" if pd.notna(sd) else "Not defined (n < 2)")


def _attribute_figure(frame: pd.DataFrame, subject: str, field: str) -> go.Figure:
    distribution = attribute_distribution(frame, field)
    figure = go.Figure(go.Pie(
        labels=distribution["category"], values=distribution["count"],
        hole=0.68, sort=False, direction="clockwise",
        marker={"colors": [GREEN, GOLD] if field in ("sex", "schoolsup") else [BLUE, ORANGE],
                "line": {"color": "#ffffff", "width": 3}},
        texttemplate="%{label}<br>%{value:,} · %{percent:.1%}",
        textposition="outside", textfont={"color": TEXT_COLOR, "size": 14},
        hovertemplate=subject + "<br>%{label}<br>%{value:,} records · %{percent:.1%}<extra></extra>",
    ))
    figure.update_layout(
        height=330, margin={"l": 65, "r": 65, "t": 25, "b": 25}, showlegend=False,
        annotations=[{"text": f"<b>{len(frame):,}</b><br>records", "x": 0.5, "y": 0.5,
                      "showarrow": False, "font": {"size": 20, "color": TEXT_COLOR}}],
    )
    return _style_chart(figure)


def _render_course_findings(subject: str, *, expanded: bool = False) -> None:
    """Display the original course tests verbatim in value, never rerun inference."""
    with st.expander(f"Course comparisons · {subject} · saved Welch results", expanded=expanded):
        st.caption("Full-subject research results, unaffected by cohort filters. Values below are rounded for display; original tables retain full precision.")
        try:
            tests = pd.read_csv(TABLE_DIR / "course_welch_tests.csv")
            columns = ["group_1", "group_2", "n_1", "n_2", "mean_1", "mean_2", "median_1", "median_2",
                       "std_1", "std_2", "mean_difference", "statistic", "degrees_of_freedom", "p_value", "status"]
            rows = tests.loc[tests["subject"] == subject, ["factor", *columns]]
            if len(rows) != 2 or set(rows["factor"]) != {"failures", "schoolsup"} or not rows["status"].eq("tested").all():
                raise ValueError("Expected the two saved, tested course comparisons for this subject.")
            numeric = rows[[c for c in columns if c not in ("group_1", "group_2", "status")]].apply(pd.to_numeric, errors="raise")
            if not np.isfinite(numeric.to_numpy()).all():
                raise ValueError("Saved course statistics contain missing or non-finite values.")
            rows[numeric.columns] = numeric
            for row in rows.itertuples(index=False):
                st.markdown(f"**{row.group_1} versus {row.group_2}**")
                groups = pd.DataFrame([
                    {"Group": getattr(row, f"group_{i}"), "n": int(getattr(row, f"n_{i}")),
                     "Mean G3": f"{getattr(row, f'mean_{i}'):.3f}",
                     "Median G3": f"{getattr(row, f'median_{i}'):.3f}",
                     "Sample SD": f"{getattr(row, f'std_{i}'):.3f}"} for i in (1, 2)
                ])
                _show_dataframe(groups, hide_index=True)
                st.markdown(f"Mean difference (group 1 − group 2): **{row.mean_difference:.3f} grade points** · "
                            f"t = {row.statistic:.3f} · df = {row.degrees_of_freedom:.3f} · **p = {row.p_value:.6g}**")
            st.markdown("**Welch's two-sided t-test:** H0: population mean G3 grades are equal; H1: they differ. "
                        "All four saved comparisons reject H0 at nominal, unadjusted α = 0.05. Four tests carry a multiple-comparison risk. "
                        "Independent records are assumed; school clustering is unverified. Bounded grades, confounding, and unequal groups limit interpretation. "
                        "Associations do not establish causation; lower grades in a support group do not show that support harms achievement.")
            st.caption("See reports/course_statistical_analysis.md for assumptions and full-precision findings. Earlier rank analyses remain supplementary in reports/statistical_analysis.md.")
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
            st.warning(f"Saved course comparisons are unavailable: {exc}. Restore reports/tables/course_welch_tests.csv from the repository; see README course statistics setup.")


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
        loaded = frames is not None and subject in frames
        column.metric(f"{subject} students · records", f"{len(frames[subject]):,}" if loaded else "Unavailable")
        column.caption(
            f"{len(frames[subject]):,} loaded and validated · archive expects {EXPECTED_ROW_COUNTS[filename]:,} records"
            if loaded else f"Archive expects {EXPECTED_ROW_COUNTS[filename]:,} records; no validated records loaded."
        )
    st.caption("Each count refers to one subject file. Some students appear in both; these are not additive unique-student counts.")

    if frames:
        subject = _subject_selector("Overview subject", "overview_subject")
        frame = frames[subject]
        _grade_summary_cards(frame, subject)
        with st.container(border=True):
            st.subheader(f"Final grades · {subject}")
            st.caption(f"G3 is the final grade on a 0–20 scale. Hover for counts and percentages across all {len(frame):,} validated records.")
            _show_plotly(_grade_figure(grade_distribution(frame, ["G3"]), subject,
                                     cohort_label=f"full subject, n={len(frame)}"), key=f"overview_grades_{subject}")
        st.subheader(f"Who is in this subject? · {subject}")
        st.caption("Each donut describes the full selected subject file. Labels include counts and percentages; these attributes do not explain why grades differ.")
        fields = [("sex", "Recorded sex"), ("school", "School"),
                  ("schoolsup", "Extra school support"), ("failures", "Past failures")]
        for offset in (0, 2):
            columns = st.columns(2)
            for column, (field, label) in zip(columns, fields[offset:offset + 2]):
                with column, st.container(border=True):
                    st.subheader(label)
                    _show_plotly(_attribute_figure(frame, subject, field), key=f"attribute_{subject}_{field}")
                    distribution = attribute_distribution(frame, field)
                    st.caption(" · ".join(f"{row.category}: {row.count:,} ({row.percent:.1f}%)" for row in distribution.itertuples()))
        st.caption("F/M are the dataset's recorded sex categories, not a measure of gender identity. School codes: GP and MS. Failures are grouped as zero versus one or more only in these donuts and the saved Welch comparison.")
        _render_course_findings(subject)
    else:
        st.warning(f"Overview charts require both validated UCI files. {data_error or 'Local files unavailable.'} Restore the official files with the command below.")
        st.code("python scripts/download_data.py", language="bash")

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
    with st.expander("Technical notes and setup"):
        st.caption("Validation runs before interactive charts are shown. Model scores come from reports/tables/model_metrics.csv; predictions use trusted local artifacts.")
        if data_error:
            st.warning(f"Interactive analysis needs both locally validated files. {data_error}")
            st.code("python scripts/download_data.py", language="bash")
        if metrics_error:
            st.info("Model metrics are not available. Run the experiment command after downloading the data.")
            st.code("./.venv/bin/python scripts/run_model_experiments.py", language="bash")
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

    _grade_summary_cards(filtered, subject)
    selected_grades = st.multiselect(
        "Grade periods", GRADE_COLUMNS,
        default=st.session_state.get(f"saved_grades_{subject}", ["G3"]), key=f"grades_{subject}"
    )
    st.session_state[f"saved_grades_{subject}"] = selected_grades
    if not selected_grades:
        st.warning("Select at least one grade period to display its distribution.")
    else:
        try:
            distribution = grade_distribution(filtered, selected_grades)
            with st.container(border=True):
                _show_plotly(_grade_figure(distribution, subject, cohort_label=f"filtered cohort, n={len(filtered)}"), key=f"grade_plot_{subject}")
        except ValueError as exc:
            st.error(f"Could not summarize the selected grades: {exc}")

    st.subheader("Associations with final grade G3")
    st.caption("Bars show mean G3; whiskers show ± one sample standard deviation and diamonds show medians. SD describes spread, not confidence in the mean. A single-record group has no defined sample SD. These associations are descriptive, not causal.")
    factor_tabs = st.tabs([FACTOR_LABELS[factor] for factor in ASSOCIATION_FACTORS])
    for tab, factor in zip(factor_tabs, ASSOCIATION_FACTORS):
        with tab:
            try:
                summary = association_summary(filtered, factor)
                with st.container(border=True):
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
        st.caption("This distribution is the committed full-subject snapshot; it is not a locally filtered cohort.")
        _render_course_findings(subject, expanded=True)
    except (FileNotFoundError, OSError, pd.errors.ParserError, KeyError, ValueError) as exc:
        st.warning(f"No complete static EDA snapshot is available: {exc}")
        st.code("./.venv/bin/python scripts/run_eda.py", language="bash")
        return

    st.caption("Original supplementary analyses and all eleven static research figures remain available in reports/; no snapshot is recomputed here.")
    st.code("python scripts/download_data.py", language="bash")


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
    controls = st.columns([1, 2])
    with controls[0]:
        metric_names = ["mae", "rmse", "r2"]
        metric_name = st.selectbox(
            "Metric to chart", metric_names,
            index=metric_names.index(st.session_state.get("saved_metric_chart_select", "mae")),
            format_func={"mae": "MAE · lower is better", "rmse": "RMSE · lower is better", "r2": "R² · higher is better"}.get,
            key="metric_chart_select", on_change=_remember_subject, args=("metric_chart_select",),
        )
    with controls[1]:
        available_models = rows["model"].astype(str).tolist()
        selected_models = st.multiselect(
            "Models to compare", available_models,
            default=st.session_state.get(f"saved_compare_models_{subject}", available_models),
            key=f"compare_models_{subject}",
        )
        st.session_state[f"saved_compare_models_{subject}"] = selected_models
    chart_rows = rows.loc[rows["model"].isin(selected_models)]
    metric_label = {"mae": "MAE", "rmse": "RMSE", "r2": "R²"}[metric_name]
    st.caption("The summary above compares MAE. This selector changes only the chart; saved scores and cohort filters do not change model evaluation.")
    chart = go.Figure(
        go.Bar(
            x=chart_rows["model"].astype(str),
            y=chart_rows[metric_name],
            marker_color=["#73786f" if name == "Dummy baseline" else GREEN if name == "Linear Regression" else ORANGE for name in chart_rows["model"].astype(str)],
            text=[f"{float(value):.3f}" for value in chart_rows[metric_name]],
            customdata=chart_rows[["train_n", "test_n"]],
            textposition="outside",
            hovertemplate="%{x}<br>" + metric_label + " %{y:.3f}<br>Train n=%{customdata[0]}<br>Held-out n=%{customdata[1]}<extra></extra>",
            cliponaxis=False,
        )
    )
    chart.update_layout(
        title=f"{subject} · held-out {metric_label}",
        xaxis_title="Model",
        yaxis_title={"mae": "MAE (grade points)", "rmse": "RMSE (grade points)", "r2": "R²"}[metric_name],
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 65, "b": 20},
        showlegend=False,
    )
    _style_chart(chart)
    if chart_rows.empty:
        st.info("Select at least one model in Models to compare to display saved scores.")
    else:
        with st.container(border=True):
            _show_plotly(chart, key=f"metrics_chart_{subject}_{metric_name}")
    with st.expander("All saved evaluation scores", expanded=False):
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
                    input_key = f"prediction_{subject}_{model_name}_{column}"
                    default_value = st.session_state.get(f"saved_{input_key}", default_value)
                    index_value = options.index(default_value) if default_value in options else 0
                    label = FEATURE_LABELS.get(column, column.replace("_", " ").capitalize())
                    with grid[index % 2]:
                        selected = st.selectbox(
                            label,
                            options=options,
                            index=index_value,
                            key=input_key,
                            format_func=lambda value, field=column: _input_display_value(field, value),
                            help="Choices come from the validated records for this subject; the controls do not include interim or final grade fields.",
                        )
                    if isinstance(selected, np.generic):
                        selected = selected.item()
                    value_map[column] = selected
        st.caption("Defaults are per-field modes from the selected subject, not a real student's record. Choose a combination for this demonstration.")
        submitted = st.form_submit_button("Estimate final grade", type="primary")
    if submitted:
        for column, value in value_map.items():
            st.session_state[f"saved_prediction_{subject}_{model_name}_{column}"] = value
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

    selectors = st.columns(2)
    with selectors[0]:
        subject = _subject_selector("Prediction subject", "prediction_subject")
    source = frames[subject]
    try:
        columns = prediction_feature_columns(manifest, subject, source)
    except ValueError as exc:
        st.error(str(exc))
        st.info("Restore the matching trusted manifest and model files for this checkout; see README setup.")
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
    unavailable_names = [name for name in MODEL_ORDER if name not in available_names]
    if unavailable_names:
        st.warning(f"Unavailable for {subject}: {', '.join(unavailable_names)}. Restore the matching trusted artifacts and saved metric rows using README setup to enable these choices.")
    default_model = min(
        available_names,
        key=lambda name: float(subject_metrics.loc[subject_metrics["model"] == name, "mae"].iloc[0]),
    )
    model_key = f"prediction_model_{subject}"
    previous_model = st.session_state.get(f"saved_{model_key}", default_model)
    with selectors[1]:
        selected_model = st.selectbox(
            "Saved model", available_names,
            index=available_names.index(previous_model) if previous_model in available_names else available_names.index(default_model),
            key=model_key, on_change=_remember_subject, args=(model_key,),
        )
    artifact = dict(available)[selected_model]
    with st.expander("About this saved model"):
        st.caption(f"Using the existing `{artifact.name}` artifact. The app never fits or retrains models at startup.")
        st.caption("The initial model choice uses the lowest saved subject-specific MAE among available artifacts. This does not guarantee future performance. The Dummy baseline ignores profile values.")
    st.subheader("Build a hypothetical student profile")
    st.caption("29 source fields · three input groups · no names or identifiers. Submitted profiles are retained only in this session.")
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

    st.subheader(f"Your illustrative estimate · {subject}")
    st.caption(f"{selected_model} · hypothetical profile · final grade G3")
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
    st.markdown('<div class="sp-brand">STUDENT PERFORMANCE / UCI RESEARCH</div>', unsafe_allow_html=True)
    section = st.radio(
        "Navigate",
        ["Overview", "Exploratory Analysis", "Model Comparison", "Prediction Demo"],
        horizontal=True,
        key="page_navigation",
    )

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

"""Focused tests for EDA functions; in-memory frames exercise function behavior only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from student_performance.eda import (
    CATEGORICAL_FACTORS,
    ORDINAL_FACTORS,
    SUBJECT_FILES,
    analyze_g3_associations,
    benjamini_hochberg,
    create_eda_figures,
    load_subject_datasets,
    summarize_grades,
)


def make_grade_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "G1": [10, 12, 14],
            "G2": [11, 13, 15],
            "G3": [12, 14, 16],
        }
    )


def make_association_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "G3": np.arange(10, 18),
            "studytime": [1, 2, 3, 4, 1, 2, 3, 4],
            "absences": np.arange(8),
            "failures": [0, 0, 1, 0, 2, 0, 1, 0],
            "Medu": [1, 2, 3, 4, 1, 2, 3, 4],
            "Fedu": [0, 1, 2, 3, 0, 1, 2, 3],
        }
    )
    for factor in CATEGORICAL_FACTORS:
        frame[factor] = ["no", "yes"] * 4
    return frame


def test_loader_keeps_subject_datasets_separate() -> None:
    data_directory = Path(__file__).resolve().parents[1] / "data" / "raw"
    if not all((data_directory / filename).is_file() for filename in SUBJECT_FILES.values()):
        pytest.skip("Run scripts/download_data.py to retrieve the official UCI files.")

    subjects = load_subject_datasets(data_directory)

    assert list(subjects) == ["Mathematics", "Portuguese"]
    assert [len(subjects[subject]) for subject in subjects] == [395, 649]
    assert subjects["Mathematics"] is not subjects["Portuguese"]
    assert subjects["Mathematics"].attrs["subject"] == "Mathematics"
    assert subjects["Portuguese"].attrs["subject"] == "Portuguese"


def test_loader_reports_missing_input_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="student-mat.csv"):
        load_subject_datasets(tmp_path)


def test_figure_generation_rejects_missing_analysis_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing required column"):
        create_eda_figures(
            {"Example": pd.DataFrame({"G1": [10], "G2": [11], "G3": [12]})},
            tmp_path,
        )


def test_summarize_grades_counts_missing_values_and_distribution() -> None:
    frame = make_grade_frame()
    frame.loc[0, "G1"] = np.nan

    summary, distribution = summarize_grades({"Example": frame})

    g1 = summary.loc[summary["grade"] == "G1"].iloc[0]
    g1_distribution = distribution.loc[
        (distribution["grade"] == "G1") & (distribution["count"] > 0)
    ]
    assert g1["n"] == 2
    assert g1["missing_n"] == 1
    assert g1["mean"] == 13
    assert g1_distribution["percent"].sum() == pytest.approx(100.0)


def test_summarize_grades_rejects_missing_or_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty mapping"):
        summarize_grades({})
    with pytest.raises(ValueError, match="missing required column"):
        summarize_grades({"Example": pd.DataFrame({"G1": [10]})})

    invalid = make_grade_frame()
    invalid.loc[0, "G3"] = 21
    with pytest.raises(ValueError, match="range 0–20"):
        summarize_grades({"Example": invalid})


def test_associations_use_pairwise_complete_rows_and_reject_missing_factors() -> None:
    frame = make_association_frame()
    frame.loc[0, "G3"] = np.nan
    frame.loc[1, "studytime"] = np.nan

    associations, groups = analyze_g3_associations({"Example": frame})

    studytime = associations.loc[associations["factor"] == "studytime"].iloc[0]
    absence = associations.loc[associations["factor"] == "absences"].iloc[0]
    assert studytime["n"] == 6
    assert absence["n"] == 7
    assert set(groups["factor"]) == set(CATEGORICAL_FACTORS)
    assert len(associations) == len(ORDINAL_FACTORS) + len(CATEGORICAL_FACTORS)

    with pytest.raises(ValueError, match="missing required column"):
        analyze_g3_associations({"Example": pd.DataFrame({"G3": [1, 2, 3]})})


def test_benjamini_hochberg_adjustment_preserves_order_and_missing_values() -> None:
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, np.nan])

    assert adjusted[:3] == pytest.approx([0.03, 0.04, 0.04])
    assert np.isnan(adjusted[3])

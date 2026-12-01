"""Focused tests for EDA functions; in-memory frames exercise function behavior only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from student_performance.eda import (
    CATEGORICAL_FACTORS,
    ORDINAL_FACTORS,
    analyze_g3_associations,
    association_sensitivity,
    benjamini_hochberg,
    benjamini_yekutieli,
    create_eda_figures,
    load_subject_datasets,
    render_eda_report,
    render_statistical_analysis,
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


def test_loader_keeps_subject_datasets_separate(subject_csv_directory: Path) -> None:
    subjects = load_subject_datasets(subject_csv_directory)

    assert list(subjects) == ["Mathematics", "Portuguese"]
    assert [len(subjects[subject]) for subject in subjects] == [395, 649]
    assert subjects["Mathematics"] is not subjects["Portuguese"]
    assert subjects["Mathematics"].attrs["subject"] == "Mathematics"
    assert subjects["Portuguese"].attrs["subject"] == "Portuguese"
    assert subjects["Mathematics"]["G3"].iloc[0] == 0
    assert subjects["Portuguese"]["G3"].iloc[0] == 3


def test_loader_reports_missing_input_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="student-mat.csv"):
        load_subject_datasets(tmp_path)


def test_eda_cli_accepts_report_directory_outside_checkout(subject_csv_directory, tmp_path, monkeypatch, capsys) -> None:
    import sys
    from scripts import run_eda

    output = tmp_path / "external-report"
    monkeypatch.setattr(sys, "argv", ["run_eda.py", "--data-dir", str(subject_csv_directory),
                                     "--report-dir", str(output)])
    assert run_eda.main() == 0
    assert (output / "eda_report.md").is_file()
    assert (output / "statistical_analysis.md").is_file()
    assert len(list((output / "figures").glob("*.png"))) == 7
    assert str(output / "eda_report.md") in capsys.readouterr().out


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


def test_spearman_effect_is_correlation_of_average_ranks_with_ties() -> None:
    frame = make_association_frame()
    associations, _ = analyze_g3_associations({"Example": frame})
    row = associations.loc[associations["factor"] == "studytime"].iloc[0]
    expected = np.corrcoef(frame["studytime"].rank(), frame["G3"].rank())[0, 1]

    assert row["method"] == "Spearman rank correlation"
    assert row["statistic"] == pytest.approx(expected)
    assert row["effect_size"] == pytest.approx(expected)
    assert row["n"] == len(frame)


def test_mann_whitney_signed_effect_counts_ties_and_follows_group_order() -> None:
    frame = make_association_frame()
    frame["school"] = ["A"] * 4 + ["B"] * 4
    frame["G3"] = [8, 8, 10, 10, 10, 12, 12, 14]
    associations, _ = analyze_g3_associations({"Example": frame})
    row = associations.loc[associations["factor"] == "school"].iloc[0]

    # Of 16 A/B pairs, A wins none and ties two: U_A = 0 + 0.5 * 2 = 1.
    assert row["statistic"] == 1
    assert row["effect_size"] == pytest.approx(-0.875)
    assert (row["group_1"], row["group_2"]) == ("A", "B")
    assert (row["n_1"], row["n_2"]) == (4, 4)
    assert (row["median_g3_1"], row["median_g3_2"]) == (9, 12)

    # Reversing labels reverses U/effect orientation, not the two-sided evidence.
    frame["school"] = frame["school"].map({"A": "B", "B": "A"})
    reversed_results, _ = analyze_g3_associations({"Example": frame})
    reversed_row = reversed_results.loc[reversed_results["factor"] == "school"].iloc[0]
    assert reversed_row["statistic"] == 15
    assert reversed_row["effect_size"] == pytest.approx(0.875)
    assert reversed_row["p_value"] == pytest.approx(row["p_value"])


def test_by_adjustment_has_known_values_preserves_order_and_excludes_missing() -> None:
    adjusted = benjamini_yekutieli([0.01, 0.04, 0.03, np.nan])

    # For m=3, H_m=11/6; BH results are [0.03, 0.04, 0.04].
    assert adjusted[:3] == pytest.approx([0.055, 0.07333333333333333, 0.07333333333333333])
    assert np.isnan(adjusted[3])
    assert benjamini_yekutieli([1, 0, 0.03]) == pytest.approx([1, 0, 0.0825])
    assert benjamini_yekutieli([0.04]) == pytest.approx([0.04])
    assert benjamini_yekutieli([]).size == 0
    assert np.isnan(benjamini_yekutieli([np.nan])).all()


@pytest.mark.parametrize("values", ([-0.01], [1.01], [np.inf], [[0.1, 0.2]]))
def test_by_rejects_invalid_p_values(values) -> None:
    with pytest.raises(ValueError, match="one-dimensional sequence"):
        benjamini_yekutieli(values)


def test_sensitivity_preserves_primary_results_and_does_not_flag_untestable_rows() -> None:
    frame = make_association_frame()
    frame["studytime"] = 1
    primary, _ = analyze_g3_associations({"Example": frame})
    before = primary.copy(deep=True)

    sensitivity = association_sensitivity(primary)

    pd.testing.assert_frame_equal(primary, before)
    pd.testing.assert_frame_equal(sensitivity[primary.columns], before)
    assert (sensitivity["q_value_by"].dropna() >= primary["q_value"].dropna()).all()
    assert not (sensitivity["significant_by_0_05"] & ~primary["significant_fdr_0_05"]).any()
    untestable = sensitivity.loc[sensitivity["factor"] == "studytime"].iloc[0]
    assert np.isnan(untestable["q_value_by"])
    assert not untestable["significant_by_0_05"]


def test_statistical_reports_show_all_evidence_and_do_not_invent_sample_sizes() -> None:
    frame = make_association_frame().assign(G1=10, G2=11)
    primary, _ = analyze_g3_associations({"Example": frame})
    summary, _ = summarize_grades({"Example": frame})

    report = render_statistical_analysis(primary)
    concise = render_eda_report(summary, primary)

    assert "Spearman rank correlation: 5" in report
    assert "Mann–Whitney U: 12" in report
    assert "Raw p | BH q | BY q" in report
    assert "Null hypothesis" in report
    assert "not counted as an additional executed test" in report
    for factor in primary["factor_label"]:
        assert f"| {factor} |" in report
    assert "| Example | 8 |" in concise
    assert "all 17 testable subject-by-factor comparisons" in concise
    assert "statistical_analysis.md" in concise


def test_reports_do_not_present_untestable_correlations_as_evidence() -> None:
    frame = make_association_frame()
    frame["studytime"] = 1
    primary, _ = analyze_g3_associations({"Example": frame})

    report = render_statistical_analysis(primary)

    assert "not testable: insufficient variation" in report
    assert "rho=nan" not in report
    assert "p=nan" not in report
    assert "Of 16 testable comparisons" in report

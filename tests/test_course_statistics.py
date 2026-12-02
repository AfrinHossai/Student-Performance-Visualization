"""Numerical, validation, and reproduction checks for the course analysis."""

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from scripts import run_course_statistics as command
from student_performance import course_statistics, data_sources
from student_performance.course_statistics import analyze_course_statistics


def _frames():
    math = pd.DataFrame({
        "G3": [0, 10, 20, 2, 4, 6, 8],
        "failures": [0, 0, 0, 1, 2, 3, 1],
        "schoolsup": ["no", "yes", "no", "yes", "no", "yes", "no"],
    })
    portuguese = math.copy(deep=True)
    portuguese["G3"] = [4, 8, 12, 1, 3, 5, 7]
    return {"Mathematics": math, "Portuguese": portuguese}


def test_welch_matches_independent_formula_and_preserves_subjects_and_inputs():
    frames = _frames()
    originals = {name: frame.copy(deep=True) for name, frame in frames.items()}
    descriptives, tests = analyze_course_statistics(frames)

    assert list(zip(tests.subject, tests.factor)) == [
        ("Mathematics", "failures"), ("Mathematics", "schoolsup"),
        ("Portuguese", "failures"), ("Portuguese", "schoolsup"),
    ]
    row = tests.iloc[0]
    # Independent hand calculation: a=[0,10,20], b=[2,4,6,8].
    expected_t = 5 / np.sqrt(35)
    expected_df = 33075 / 15025
    assert (row.n_1, row.n_2) == (3, 4)
    assert (row.mean_1, row.mean_2, row.median_1, row.median_2) == (10, 5, 10, 5)
    assert (row.std_1, row.std_2) == pytest.approx((10, np.sqrt(20 / 3)))
    assert row.mean_difference == 5
    assert row.statistic == pytest.approx(expected_t)
    assert row.degrees_of_freedom == pytest.approx(expected_df)
    assert row.p_value == pytest.approx(2 * t.sf(abs(expected_t), expected_df))
    assert not row.reject_h0_nominal
    assert tests.iloc[1].mean_1 == 6  # schoolsup=yes, not alphabetical no/yes.
    assert tests.iloc[2].mean_difference == 4
    overall = descriptives.query("subject == 'Mathematics' and factor == 'overall'").iloc[0]
    assert overall.n == 7
    assert overall.zero_n == 1
    assert overall["mean"] == pytest.approx(50 / 7)
    assert overall["std"] == pytest.approx(np.std([0, 10, 20, 2, 4, 6, 8], ddof=1))
    for subject in frames:
        pd.testing.assert_frame_equal(frames[subject], originals[subject])


@pytest.mark.parametrize("small_n", [0, 1])
@pytest.mark.parametrize("group", [0, 1])
def test_insufficient_groups_are_not_passed_to_scipy(monkeypatch, small_n, group):
    frames = _frames()
    for frame in frames.values():
        frame["failures"] = [group] * small_n + [1 - group] * (len(frame) - small_n)
        frame["schoolsup"] = ["yes"] * small_n + ["no"] * (len(frame) - small_n)
    monkeypatch.setattr(course_statistics, "ttest_ind", lambda *a, **k: pytest.fail("Test must be skipped"))
    descriptives, tests = analyze_course_statistics(frames)
    assert tests.status.str.contains("insufficient data").all()
    assert tests[["statistic", "degrees_of_freedom", "p_value"]].isna().all().all()
    assert not tests.reject_h0_nominal.any()
    assert (descriptives.n == small_n).any()
    report = course_statistics.render_course_report(descriptives, tests, {})
    assert "Not tested" in report
    assert "p=nan" not in report


def test_constant_groups_are_skipped_but_one_constant_group_is_supported(monkeypatch):
    frames = _frames()
    for frame in frames.values():
        frame["G3"] = [3, 3, 3, 7, 7, 7, 7]
        frame["schoolsup"] = ["yes"] * 3 + ["no"] * 4
    real_test = course_statistics.ttest_ind
    monkeypatch.setattr(course_statistics, "ttest_ind", lambda *a, **k: pytest.fail("Test must be skipped"))
    _, results = analyze_course_statistics(frames)
    assert results.status.str.contains("both groups have zero variance").all()
    assert results.p_value.isna().all()
    monkeypatch.setattr(course_statistics, "ttest_ind", real_test)
    for frame in frames.values():
        frame["G3"] = [3, 3, 3, 4, 6, 8, 10]
    with pytest.warns(RuntimeWarning, match="Precision loss"):
        _, results = analyze_course_statistics(frames)
    assert (results.status == "tested").all()
    assert np.isfinite(results.p_value).all()
    assert results.assumption_notes.str.contains("zero sample variance").all()
    assert results.iloc[0].degrees_of_freedom == pytest.approx(3)


@pytest.mark.parametrize(("column", "value"), [
    ("G3", np.nan), ("G3", np.inf), ("G3", 21), ("G3", 1.5),
    ("failures", np.nan), ("failures", -1), ("failures", 4),
    ("schoolsup", "unknown"), ("schoolsup", None),
])
def test_invalid_analysis_values_are_rejected_without_omission(column, value):
    frames = _frames()
    frames["Mathematics"][column] = frames["Mathematics"][column].astype(object if column == "schoolsup" else float)
    frames["Mathematics"].loc[0, column] = value
    with pytest.raises(ValueError, match=column):
        analyze_course_statistics(frames)


def test_subject_identity_and_required_columns_are_checked():
    with pytest.raises(ValueError, match="Mathematics and Portuguese"):
        analyze_course_statistics({"Combined": _frames()["Mathematics"]})
    frames = _frames()
    frames["Mathematics"] = frames["Mathematics"].drop(columns="failures")
    with pytest.raises(ValueError, match="G3, failures, and schoolsup"):
        analyze_course_statistics(frames)


def _fixture_hashes(directory, monkeypatch):
    for name in data_sources.OFFICIAL_CSV_SHA256:
        monkeypatch.setitem(data_sources.OFFICIAL_CSV_SHA256, name, sha256((directory / name).read_bytes()).hexdigest())


def test_cli_outputs_are_reproducible_and_retain_supplementary_files(subject_csv_directory, tmp_path, monkeypatch, capsys):
    # Only temporary fixture identities are substituted in this software test.
    for name in data_sources.OFFICIAL_CSV_SHA256:
        source = subject_csv_directory / name
        frame = pd.read_csv(source, sep=";")
        frame["failures"] = np.arange(len(frame)) % 4
        frame["schoolsup"] = np.where(np.arange(len(frame)) % 3 == 0, "yes", "no")
        frame.to_csv(source, sep=";", index=False)
    _fixture_hashes(subject_csv_directory, monkeypatch)
    before = {p.name: p.read_bytes() for p in subject_csv_directory.iterdir()}
    output = tmp_path / "reports"
    output.mkdir()
    sentinel = output / "statistical_analysis.md"
    sentinel.write_text("Existing supplementary evidence\n")
    argv = ["--data-dir", str(subject_csv_directory), "--report-dir", str(output)]
    assert command.main(argv) == 0
    snapshot = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    assert set(snapshot) == {"statistical_analysis.md", "course_statistical_analysis.md",
                             "tables/course_grade_descriptives.csv", "tables/course_welch_tests.csv"}
    report = (output / "course_statistical_analysis.md").read_text()
    for text in ["Welch", "H0:", "H1:", "p < 0.05", "multiple-comparison risk", "Associations do not establish causation", "SHA-256", "supplementary"]:
        assert text in report
    assert sentinel.read_text() == "Existing supplementary evidence\n"
    results = pd.read_csv(output / "tables/course_welch_tests.csv")
    assert len(results) == 4
    assert list(results.n_1 + results.n_2) == [395, 395, 649, 649]
    assert command.main(argv) == 0
    assert snapshot == {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    assert before == {p.name: p.read_bytes() for p in subject_csv_directory.iterdir() if p.is_file()}
    assert str(output / "course_statistical_analysis.md") in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["missing", "checksum", "schema"])
def test_invalid_original_inputs_fail_before_writing_any_output(subject_csv_directory, tmp_path, monkeypatch, capsys, problem):
    _fixture_hashes(subject_csv_directory, monkeypatch)
    source = subject_csv_directory / "student-por.csv"
    if problem == "missing":
        source.rename(source.with_suffix(".bak"))
    elif problem == "checksum":
        source.write_bytes(source.read_bytes() + b"\n")
    else:
        frame = pd.read_csv(source, sep=";").drop(columns="G3")
        frame.to_csv(source, sep=";", index=False)
        _fixture_hashes(subject_csv_directory, monkeypatch)
    output = tmp_path / "must-not-exist"
    assert command.main(["--data-dir", str(subject_csv_directory), "--report-dir", str(output)]) == 1
    assert "Course statistics failed" in capsys.readouterr().err
    assert not output.exists()


def test_nominal_threshold_is_strictly_less_than_point_zero_five(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(course_statistics, "ttest_ind", lambda *a, **k: SimpleNamespace(statistic=1.0, pvalue=0.05))
    _, tests = analyze_course_statistics(_frames())
    assert not tests.reject_h0_nominal.any()

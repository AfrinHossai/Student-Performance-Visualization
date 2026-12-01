"""Validate static chart encodings using small software fixtures, not research outputs."""

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from student_performance import static_plots
from student_performance.eda import CATEGORICAL_FACTORS, create_eda_figures
from student_performance.modeling import MODEL_ORDER


def _frame():
    frame = pd.DataFrame({
        "G1": [10, 11, 12, 13] * 2, "G2": [11] * 8, "G3": [0, 5, 10, 15, 20, 5, 10, 15],
        "studytime": [1, 2, 3, 4] * 2, "failures": [0, 0, 1, 1, 2, 2, 3, 3],
        "absences": [0, 0, 1, 1, 2, 2, 10, 10],
        "Medu": [0, 1, 2, 3, 4, 0, 1, 2], "Fedu": [4, 3, 2, 1, 0, 4, 3, 2],
    })
    for factor in CATEGORICAL_FACTORS:
        frame[factor] = ["no", "yes"] * 4
    return frame


def _capture(monkeypatch):
    captured = {}
    original = static_plots.save_static_figure

    def save(figure, path, title, note):
        captured[path.name] = [{
            "title": axis.get_title(), "xlabel": axis.get_xlabel(), "ylabel": axis.get_ylabel(),
            "xticks": [label.get_text() for label in axis.get_xticklabels()],
            "xlim": axis.get_xlim(), "ylim": axis.get_ylim(),
            "bars": [bar.get_height() for bar in axis.patches if hasattr(bar, "get_height")],
            "collections": [(np.asarray(item.get_offsets()).copy(), item.get_sizes().copy())
                            for item in axis.collections if hasattr(item, "get_sizes")],
        } for axis in figure.axes]
        return original(figure, path, title, note)

    monkeypatch.setattr(static_plots, "save_static_figure", save)
    return captured


def test_eda_outputs_labels_aggregation_metadata_and_repeatability(tmp_path, monkeypatch) -> None:
    frame = _frame()
    # Include an identical absence/grade pair to test area encoding of multiplicity.
    frame.loc[1, "G3"] = 0
    before = frame.copy(deep=True)
    frames = {"Mathematics": frame, "Portuguese": frame.copy(deep=True)}
    captured = _capture(monkeypatch)
    original_font = matplotlib.rcParams["font.size"]

    paths = create_eda_figures(frames, tmp_path / "first")

    assert len(paths) == 7
    assert matplotlib.rcParams["font.size"] == original_font
    assert {path.name for path in paths} == {
        "eda_grade_distributions.png", "eda_ordinal_g3_associations.png",
        "eda_absences_g3_associations.png", "eda_parental_education.png",
        "eda_rank_correlations.png", "eda_categorical_g3_mathematics.png",
        "eda_categorical_g3_portuguese.png",
    }
    for path in paths:
        with Image.open(path) as image:
            assert image.size[0] > 1000 and image.size[1] > 1000
            assert image.info["Software"] == "Student Performance Visualization"
            assert image.info["Title"]
            assert "share students" in image.info["Description"]
            assert image.info["dpi"][0] == pytest.approx(300, abs=.1)
    grade_axes = captured["eda_grade_distributions.png"]
    assert all(sum(axis["bars"]) == pytest.approx(100) for axis in grade_axes)
    assert all(max(axis["bars"]) < axis["ylim"][1] for axis in grade_axes)
    assert len({axis["ylim"] for axis in grade_axes}) == 1
    assert "Mathematics" in grade_axes[0]["title"] and "Portuguese" in grade_axes[-1]["title"]
    ordinal = captured["eda_ordinal_g3_associations.png"]
    assert len(ordinal) == 4
    assert "Under 2 h\n(n=2)" in ordinal[0]["xticks"]
    assert "BH q=" in ordinal[0]["title"]
    bubbles = captured["eda_absences_g3_associations.png"]
    assert bubbles[0]["xlim"] == bubbles[1]["xlim"]
    offsets, areas = bubbles[0]["collections"][0]
    counts = frame.groupby(["absences", "G3"]).size().reset_index(name="n")
    np.testing.assert_array_equal(offsets, counts[["absences", "G3"]])
    np.testing.assert_allclose(areas, 10 * counts.n)
    assert sum(areas / 10) == len(frame)
    parents = captured["eda_parental_education.png"]
    assert "None\n(n=2)" in parents[0]["xticks"]
    correlations = captured["eda_rank_correlations.png"]
    assert all(axis["xlim"][0] <= -1 and axis["xlim"][1] >= 1 for axis in correlations)
    repeated = create_eda_figures(frames, tmp_path / "second")
    assert [path.read_bytes() for path in paths] == [path.read_bytes() for path in repeated]
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("problem", ("grade_range", "infinite_absences", "empty_factor"))
def test_invalid_eda_values_fail_before_any_export(tmp_path, problem) -> None:
    frame = _frame()
    if problem == "grade_range":
        frame.loc[0, "G3"] = 21
    elif problem == "infinite_absences":
        frame["absences"] = np.inf
    else:
        frame["school"] = None
    with pytest.raises(ValueError):
        create_eda_figures({"Example": frame}, tmp_path / "invalid")
    assert not list(tmp_path.rglob("*.png"))


def _predictions():
    parts = []
    for name, predicted in zip(MODEL_ORDER, ([10, 10, 10], [30, 12, -3], [12, 11, 14])):
        actual = np.array([0, 10, 20])
        parts.append(pd.DataFrame({"subject": "Example", "model": name, "actual": actual,
                                   "predicted": predicted, "residual": actual - predicted}))
    return pd.concat(parts, ignore_index=True)


def test_model_panels_show_all_extreme_values_without_changing_predictions(tmp_path, monkeypatch) -> None:
    predictions = _predictions()
    before = predictions.copy(deep=True)
    captured = _capture(monkeypatch)

    paths = static_plots.create_model_figures(predictions, tmp_path, "Example")

    assert all(path.is_file() for path in paths)
    for kind in ("actual_vs_predicted", "residuals"):
        axes = captured[f"model_example_{kind}.png"]
        assert [axis["title"] for axis in axes] == list(MODEL_ORDER)
        assert len({axis["xlim"] for axis in axes}) == len({axis["ylim"] for axis in axes}) == 1
        for axis in axes:
            points, _ = axis["collections"][0]
            assert len(points) == 3
            assert points[:, 0].min() > axis["xlim"][0] and points[:, 0].max() < axis["xlim"][1]
            assert points[:, 1].min() > axis["ylim"][0] and points[:, 1].max() < axis["ylim"][1]
    pd.testing.assert_frame_equal(predictions, before)


@pytest.mark.parametrize("problem", ("missing_model", "wrong_subject", "infinite", "wrong_residual", "different_actual", "grade_range"))
def test_invalid_model_diagnostics_fail_before_export(tmp_path, problem) -> None:
    predictions = _predictions()
    if problem == "missing_model":
        predictions = predictions.loc[predictions.model != "Random Forest"]
    elif problem == "wrong_subject":
        predictions.loc[0, "subject"] = "Another"
    elif problem == "infinite":
        predictions["predicted"] = predictions["predicted"].astype(float)
        predictions.loc[0, "predicted"] = np.inf
    elif problem == "wrong_residual":
        predictions.loc[0, "residual"] = 0
    elif problem == "different_actual":
        predictions.loc[0, "actual"] = 1
        predictions.loc[0, "residual"] += 1
    else:
        predictions["actual"] += 1
        predictions["residual"] += 1
    with pytest.raises(ValueError):
        static_plots.create_model_figures(predictions, tmp_path, "Example")
    assert not list(tmp_path.rglob("*.png"))

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from student_performance.dashboard_logic import (
    build_prediction_frame,
    cohort_filter_defaults,
    filter_subject_data,
    grade_distribution,
    load_artifact_manifest,
    load_model_metrics,
    model_artifact_path,
    predict_single_grade,
    prediction_feature_columns,
    association_summary,
    load_validated_subject_data,
    load_model_artifact,
    attribute_distribution,
)


def _cohort() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "school": ["GP", "GP", "MS", "MS"],
            "sex": ["F", "M", "F", "M"],
            "studytime": [1, 2, 3, 4],
            "failures": [0, 1, 0, 2],
            "Medu": [1, 2, 3, 4],
            "Fedu": [2, 2, 3, 4],
            "absences": [0, 1, 4, 12],
            "G1": [8, 10, 12, 14],
            "G2": [9, 11, 13, 15],
            "G3": [9, 12, 14, 18],
        }
    )


def test_filter_subject_data_applies_all_requested_filters_and_keeps_source_unmodified() -> None:
    cohort = _cohort()
    result = filter_subject_data(
        cohort,
        schools=["GP"],
        sexes=["F", "M"],
        studytimes=[1, 2],
        failures=[0, 1],
        medu=[1, 2],
        fedu=[2],
        absences=(0, 1),
    )

    assert len(result) == 2
    assert result["school"].tolist() == ["GP", "GP"]
    assert len(cohort) == 4


def test_empty_selection_is_explicitly_empty_and_invalid_absence_range_fails() -> None:
    cohort = _cohort()
    assert filter_subject_data(cohort, schools=[]).empty
    with pytest.raises(ValueError, match="cannot exceed"):
        filter_subject_data(cohort, absences=(8, 2))


def test_missing_subject_dataset_is_reported_without_substitution(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="dataset is missing"):
        load_validated_subject_data(tmp_path)


def test_grade_distribution_counts_and_percentages_are_from_selected_rows() -> None:
    cohort = _cohort().iloc[:2]
    result = grade_distribution(cohort, ["G3"])

    assert result["count"].sum() == 2
    assert result["percent"].sum() == pytest.approx(100.0)
    assert result.loc[result["count"] > 0, "score"].tolist() == [9, 12]
    with pytest.raises(ValueError, match="at least one"):
        grade_distribution(cohort, [])
    with pytest.raises(ValueError, match="0–20"):
        grade_distribution(cohort.assign(G3=22), ["G3"])


def test_association_summary_uses_aggregated_groups_and_absence_bands() -> None:
    cohort = _cohort()
    study = association_summary(cohort, "studytime")
    absences = association_summary(cohort, "absences")

    assert study["n"].sum() == len(cohort)
    assert study.loc[0, "category"].startswith("1 ·")
    assert absences["category"].astype(str).tolist() == ["0", "1", "4–5", "11+"]
    assert absences["median"].tolist() == [9.0, 12.0, 14.0, 18.0]
    with pytest.raises(ValueError, match="Unsupported"):
        association_summary(cohort, "sex")


def test_model_metrics_loader_requires_real_complete_metrics(tmp_path) -> None:
    metrics_path = tmp_path / "model_metrics.csv"
    pd.DataFrame(
        [
            {"subject": "Mathematics", "model": "Dummy baseline", "train_n": 3, "test_n": 2, "mae": 1.0, "rmse": 1.2, "r2": -0.2},
            {"subject": "Mathematics", "model": "Linear Regression", "train_n": 3, "test_n": 2, "mae": 0.8, "rmse": 1.0, "r2": 0.1},
        ]
    ).to_csv(metrics_path, index=False)
    result = load_model_metrics(metrics_path)
    assert len(result) == 2
    assert result.loc[result["model"] == "Dummy baseline", "mae"].iloc[0] == 1.0

    pd.DataFrame([{"subject": "Mathematics", "model": "Dummy baseline"}]).to_csv(metrics_path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_model_metrics(metrics_path)
    with pytest.raises(FileNotFoundError):
        load_model_metrics(tmp_path / "missing.csv")


def test_manifest_enforces_subject_schema_and_resolves_artifact_basename(tmp_path) -> None:
    frame = pd.DataFrame(columns=["school", "studytime", "G1", "G2", "G3", "absences"])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subjects": {
                    "Mathematics": {
                        "predictor_columns": ["school", "studytime"],
                        "artifacts": {"Random Forest": "/stale/old/path/mathematics_random_forest.joblib"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    manifest = load_artifact_manifest(manifest_path)
    assert prediction_feature_columns(manifest, "Mathematics", frame) == ("school", "studytime")
    assert model_artifact_path(tmp_path, manifest, "Mathematics", "Random Forest") == (
        tmp_path / "mathematics_random_forest.joblib"
    )

    bad_manifest = {"subjects": {"Mathematics": {"predictor_columns": ["school", "G2"]}}}
    with pytest.raises(ValueError, match="excluded predictor"):
        prediction_feature_columns(bad_manifest, "Mathematics", frame)
    manifest["subjects"]["Mathematics"]["artifacts"]["Random Forest"] = "portuguese_random_forest.joblib"
    with pytest.raises(ValueError, match="does not match"):
        model_artifact_path(tmp_path, manifest, "Mathematics", "Random Forest")


def test_prediction_frame_enforces_exact_feature_order_and_rejects_leakage() -> None:
    columns = ("school", "studytime")
    result = build_prediction_frame({"studytime": 2, "school": "GP"}, columns)
    assert tuple(result.columns) == columns
    assert result.iloc[0].to_dict() == {"school": "GP", "studytime": 2}
    with pytest.raises(ValueError, match="excluded columns"):
        build_prediction_frame({"G3": 12}, ("G3",))
    with pytest.raises(ValueError, match="missing studytime"):
        build_prediction_frame({"school": "GP"}, columns)


class _ExampleModel:
    feature_names_in_ = np.asarray(["school", "studytime"])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        assert frame.iloc[0].to_dict() == {"school": "GP", "studytime": 2}
        return np.asarray([11.25])


def test_prediction_calls_loaded_estimator_only_and_returns_finite_estimate() -> None:
    frame = build_prediction_frame({"school": "GP", "studytime": 2}, ("school", "studytime"))
    assert predict_single_grade(_ExampleModel(), frame, ("school", "studytime")) == pytest.approx(11.25)


def test_prediction_rejects_artifact_with_mismatched_feature_names() -> None:
    frame = build_prediction_frame({"school": "GP", "studytime": 2}, ("school", "studytime"))
    model = _ExampleModel()
    model.feature_names_in_ = np.asarray(["studytime", "school"])
    with pytest.raises(ValueError, match="feature names"):
        predict_single_grade(model, frame, ("school", "studytime"))


@pytest.mark.parametrize("factor", ["studytime", "failures", "Medu", "Fedu", "absences"])
def test_association_groups_follow_recorded_order_not_first_row_order(factor) -> None:
    source = _cohort().iloc[[3, 1, 2, 0]]
    summary = association_summary(source, factor)
    if factor == "absences":
        assert summary.category.astype(str).tolist() == ["0", "1", "4–5", "11+"]
    else:
        assert [int(label.split(" ·")[0]) for label in summary.category] == sorted(source[factor].unique())
    assert summary.n.sum() == len(source)


def test_filter_defaults_cover_the_complete_subject_and_do_not_mutate_it() -> None:
    source = _cohort()
    before = source.copy(deep=True)
    defaults = cohort_filter_defaults(source)
    pd.testing.assert_frame_equal(filter_subject_data(source, **defaults), source)
    defaults["schools"].clear()
    assert cohort_filter_defaults(source)["schools"] == ["GP", "MS"]
    pd.testing.assert_frame_equal(source, before)
    with pytest.raises(ValueError, match="non-empty"):
        cohort_filter_defaults(source.iloc[:0])


@pytest.mark.parametrize(("field", "value"), [("school", "unknown"), ("age", 100),
    ("studytime", np.inf), ("failures", .5), ("Medu", None), ("age", True)])
def test_prediction_rejects_invalid_source_field_values(field, value) -> None:
    with pytest.raises(ValueError):
        build_prediction_frame({field: value}, (field,))


def test_corrupt_saved_artifact_has_an_actionable_error(tmp_path) -> None:
    path = tmp_path / "broken.joblib"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="trusted compatible local artifact"):
        load_model_artifact(path)


def test_attribute_distributions_count_source_rows_and_group_failures_without_mutation() -> None:
    source = _cohort().assign(schoolsup=["yes", "no", "no", "no"])
    original = source.copy(deep=True)
    for field, counts in {"sex": [2, 2], "school": [2, 2], "schoolsup": [1, 3], "failures": [2, 2]}.items():
        result = attribute_distribution(source, field)
        assert result["count"].tolist() == counts
        assert result.percent.tolist() == [value * 25 for value in counts]
        assert result.percent.sum() == 100
    assert attribute_distribution(source, "failures").category.tolist() == ["Zero", "One or more"]
    assert attribute_distribution(source.iloc[:1], "school")["count"].tolist() == [1, 0]
    pd.testing.assert_frame_equal(source, original)
    with pytest.raises(ValueError, match="Unsupported"):
        attribute_distribution(source, "race")
    with pytest.raises(ValueError, match="non-empty"):
        attribute_distribution(source.iloc[:0], "sex")


def test_association_descriptives_keep_sample_sd_mean_and_median() -> None:
    source = _cohort().assign(studytime=2)
    summary = association_summary(source, "studytime").iloc[0]
    assert summary["mean"] == pytest.approx(source.G3.mean())
    assert summary["median"] == source.G3.median()
    assert summary["std"] == pytest.approx(source.G3.std(ddof=1))
    assert pd.isna(association_summary(source.iloc[:1], "studytime").iloc[0]["std"])

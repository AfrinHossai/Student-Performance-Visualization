"""Known-value and fixture-only checks; never load or fit research model artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from student_performance import bias_audit
from student_performance.modeling import calculate_regression_metrics


def test_subgroup_errors_use_aligned_rows_and_preserve_error_sign() -> None:
    actual = pd.Series([10, 12, 14, 16], index=[8, 3, 9, 1])
    labels = pd.DataFrame({"sex": ["F", "F", "M", "M"]}, index=actual.index)
    predictions = {"Example": np.array([11, 10, 13, 18])}
    before = labels.copy(deep=True)

    result = bias_audit.summarize_subgroup_errors(
        actual, predictions, labels, subject="Test only", min_group_n=2,
    ).set_index("group")

    assert result.loc["F", "n"] == 2
    assert result.loc["F", "mae"] == pytest.approx(1.5)
    assert result.loc["F", "rmse"] == pytest.approx(np.sqrt(2.5))
    assert result.loc["F", "mean_error_pred_minus_actual"] == pytest.approx(-0.5)
    assert result.loc["M", "mean_error_pred_minus_actual"] == pytest.approx(0.5)
    assert result.loc["F", "mae_ci_low"] == 1
    assert result.loc["F", "mae_ci_high"] == 2
    pd.testing.assert_frame_equal(labels, before)


def test_small_and_complementary_groups_keep_counts_but_withhold_errors() -> None:
    actual = pd.Series([10.0] * 4)
    labels = pd.DataFrame({"sex": ["F", "F", "F", "M"]})
    result = bias_audit.summarize_subgroup_errors(
        actual, {"Example": np.array([11, 12, 13, 14])}, labels,
        subject="Test only", min_group_n=2,
    ).set_index("group")

    sparse = result.loc["M"]
    assert sparse["n"] == 1
    assert sparse["status"] == "withheld: n < 2"
    for column in ("mae", "rmse", "mean_error_pred_minus_actual", "mae_ci_low", "mae_ci_high"):
        assert pd.isna(sparse[column])
    assert result.loc["F", "status"] == "withheld: complementary suppression"
    assert pd.isna(result.loc["F", "mae"])


def test_bootstrap_is_repeatable_and_does_not_depend_on_model_iteration_order() -> None:
    actual = pd.Series([8, 10, 12, 14])
    labels = pd.DataFrame({"band": ["all"] * 4})
    predictions = {"A": np.array([9, 12, 15, 18]), "B": np.array([8, 10, 12, 14])}
    first = bias_audit.summarize_subgroup_errors(actual, predictions, labels, subject="Test", min_group_n=2)
    second = bias_audit.summarize_subgroup_errors(
        actual, dict(reversed(list(predictions.items()))), labels, subject="Test", min_group_n=2
    )
    pd.testing.assert_frame_equal(first.set_index("model").sort_index(), second.set_index("model").sort_index())
    zero_error = first.loc[first["model"] == "B"].iloc[0]
    assert (zero_error["mae"], zero_error["mae_ci_low"], zero_error["mae_ci_high"]) == (0, 0, 0)


@pytest.mark.parametrize("problem", ("alignment", "duplicate_index", "missing_group", "nan_actual", "nan_prediction", "wrong_length"))
def test_subgroup_evaluation_rejects_unusable_or_misaligned_inputs(problem) -> None:
    actual = pd.Series([10.0, 12.0])
    labels = pd.DataFrame({"sex": ["F", "M"]})
    predicted = np.array([11.0, 13.0])
    if problem == "alignment":
        labels = labels.iloc[::-1]
    elif problem == "duplicate_index":
        actual.index = labels.index = [0, 0]
    elif problem == "missing_group":
        labels.loc[0, "sex"] = None
    elif problem == "nan_actual":
        actual.iloc[0] = np.nan
    elif problem == "nan_prediction":
        predicted[0] = np.nan
    else:
        predicted = predicted[:1]
    with pytest.raises(ValueError):
        bias_audit.summarize_subgroup_errors(actual, {"Example": predicted}, labels, subject="Test")


def test_documented_age_and_parental_education_bands_use_correct_boundaries() -> None:
    frame = pd.DataFrame({
        "sex": ["F", "M", "F", "M"], "age": [15, 17, 18, 22],
        "address": ["U"] * 4, "school": ["GP"] * 4, "famsize": ["GT3"] * 4,
        "Medu": [0, 2, 3, 4], "Fedu": [4, 3, 2, 0],
    }, index=[10, 20, 30, 40])
    labels = bias_audit.subgroup_labels(frame)
    assert labels.index.equals(frame.index)
    assert labels["age_band"].tolist() == ["15–17", "15–17", "18–22", "18–22"]
    assert labels["Medu_band"].tolist() == ["0–2", "0–2", "3–4", "3–4"]
    assert labels["Fedu_band"].tolist() == ["3–4", "3–4", "0–2", "0–2"]
    with pytest.raises(ValueError, match="education codes"):
        bias_audit.subgroup_labels(frame.assign(Medu=5))
    with pytest.raises(ValueError, match="finite integer"):
        bias_audit.subgroup_labels(frame.assign(age=np.inf))


@pytest.mark.parametrize("mismatch", ("mae", "rmse", "r2", "train_n", "test_n"))
def test_replay_must_match_original_metrics_and_split_sizes(mismatch) -> None:
    actual = pd.Series([1, 2, 3])
    predicted = np.array([1, 3, 2])
    saved = pd.Series({"train_n": 12, "test_n": 3, "mae": 0.66666667, "rmse": 0.81649658, "r2": 0.0})
    measured = bias_audit.verify_holdout_metrics(actual, predicted, saved, train_n=12)
    assert measured["mae"] == pytest.approx(2 / 3)
    saved[mismatch] += 1
    with pytest.raises(ValueError, match="match"):
        bias_audit.verify_holdout_metrics(actual, predicted, saved, train_n=12)


@pytest.fixture
def saved_audit_inputs(subject_csv_directory: Path, tmp_path: Path, monkeypatch):
    """Prepare only test-owned metadata and a predictor stub whose fit must never run."""
    frames = bias_audit.load_validated_subject_data(subject_csv_directory)
    artifact_dir = tmp_path / "test_artifacts"
    artifact_dir.mkdir()
    manifest = {"target": "G3", "excluded_predictors": ["G1", "G2", "G3", "absences"],
                "random_state": 42, "test_size": 0.2, "subjects": {}}
    metrics, calls = [], []
    for subject, frame in frames.items():
        columns = [column for column in frame if column not in manifest["excluded_predictors"]]
        train, test = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=42)
        artifacts = {}
        for model in bias_audit.MODEL_ORDER:
            filename = f"{subject.lower()}_{model.lower().replace(' ', '_')}.joblib"
            path = artifact_dir / filename
            path.write_bytes(b"Test-only placeholder; loading is mocked.")
            artifacts[model] = str(path)
            metrics.append({"subject": subject, "model": model, "train_n": len(train), "test_n": len(test),
                            **calculate_regression_metrics(frame.iloc[test]["G3"], np.full(len(test), 12.0))})
        manifest["subjects"][subject] = {"rows": len(frame), "predictor_columns": columns,
                                         "train_n": len(train), "test_n": len(test), "artifacts": artifacts}
    (artifact_dir / "model_artifact_manifest.json").write_text(json.dumps(manifest))
    metric_path = tmp_path / "test_metrics.csv"
    pd.DataFrame(metrics).to_csv(metric_path, index=False, float_format="%.8g")

    class SavedEstimatorStub:
        feature_names_in_ = np.asarray(columns)

        def fit(self, *args, **kwargs):
            raise AssertionError("The bias audit must never fit a model.")

        def predict(self, frame):
            assert tuple(frame.columns) == tuple(self.feature_names_in_)
            assert not {"G1", "G2", "G3", "absences"}.intersection(frame.columns)
            calls.append(len(frame))
            return np.full(len(frame), 12.0)

    monkeypatch.setattr(bias_audit, "load_model_artifact", lambda path: SavedEstimatorStub())
    return subject_csv_directory, artifact_dir, metric_path, calls


def test_saved_model_audit_performs_inference_only_and_returns_aggregates(saved_audit_inputs) -> None:
    data, artifacts, metrics, calls = saved_audit_inputs
    before = {path: path.read_bytes() for path in [*data.glob("*.csv"), *artifacts.iterdir(), metrics]}

    audit = bias_audit.audit_saved_models(data, artifacts, metrics)

    assert calls == [79, 79, 79, 130, 130, 130]
    assert len(audit.verification) == 6
    assert len(audit.provenance) == 6
    assert all(len(columns) == 29 for columns in audit.predictor_columns.values())
    assert not {"actual", "predicted", "row_index", "student_id"}.intersection(audit.subgroup_metrics.columns)
    assert audit.provenance["source_sha256"].str.fullmatch("[0-9a-f]{64}").all()
    assert not audit.provenance["artifact_file"].str.contains("/").any()
    for path, content in before.items():
        assert path.read_bytes() == content


def test_missing_saved_model_stops_without_a_training_fallback(saved_audit_inputs, monkeypatch) -> None:
    data, artifacts, metrics, calls = saved_audit_inputs

    def missing(path):
        raise FileNotFoundError("Saved test artifact unavailable")

    monkeypatch.setattr(bias_audit, "load_model_artifact", missing)
    with pytest.raises(FileNotFoundError, match="unavailable"):
        bias_audit.audit_saved_models(data, artifacts, metrics)
    assert calls == []


def test_report_update_preserves_authored_guidance_and_shows_counts(saved_audit_inputs) -> None:
    data, artifacts, metrics, _ = saved_audit_inputs
    audit = bias_audit.audit_saved_models(data, artifacts, metrics)
    original = f"Authored ethics guidance\n{bias_audit.RESULTS_START}\nold\n{bias_audit.RESULTS_END}\nPrivacy guidance"

    updated = bias_audit.update_subgroup_section(original, audit)

    assert updated.startswith("Authored ethics guidance\n")
    assert updated.endswith("\nPrivacy guidance")
    assert "old\n" not in updated
    assert "Overall consistency check" in updated
    assert "Held-out n" in updated
    assert "pointwise 95% bootstrap" in updated
    with pytest.raises(ValueError, match="markers"):
        bias_audit.update_subgroup_section("Missing markers", audit)
    with pytest.raises(ValueError, match="start/end order"):
        bias_audit.update_subgroup_section(f"{bias_audit.RESULTS_END}\n{bias_audit.RESULTS_START}", audit)

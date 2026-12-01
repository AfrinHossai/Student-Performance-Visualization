from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from student_performance.modeling import (
    LEAKAGE_COLUMNS,
    MODEL_ORDER,
    build_preprocessor,
    calculate_regression_metrics,
    prepare_early_prediction_data,
    train_subject_models,
)


def _synthetic_subject_frame(n: int = 48, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    studytime = rng.integers(1, 5, size=n)
    failures = rng.integers(0, 3, size=n)
    school = rng.choice(["GP", "MS"], size=n)
    grade = np.clip(9 + studytime - 1.2 * failures + (school == "GP") + rng.normal(0, 2, n), 0, 20)
    return pd.DataFrame(
        {
            "studytime": studytime,
            "failures": failures,
            "school": school,
            "G1": np.clip(grade + rng.normal(0, 1, n), 0, 20),
            "G2": np.clip(grade + rng.normal(0, 1, n), 0, 20),
            "G3": np.rint(grade).astype(int),
            "absences": rng.integers(0, 15, size=n),
        }
    )


def test_early_prediction_excludes_grade_and_cumulative_absence_fields() -> None:
    frame = _synthetic_subject_frame()
    features, target = prepare_early_prediction_data(frame)

    assert features.columns.tolist() == ["studytime", "failures", "school"]
    assert not LEAKAGE_COLUMNS.intersection(features.columns)
    pd.testing.assert_series_equal(target, frame["G3"])


@pytest.mark.parametrize(
    ("mutator", "error"),
    [
        (lambda frame: frame.drop(columns="G3"), ValueError),
        (lambda frame: frame.assign(G3=np.nan), ValueError),
        (lambda frame: frame.assign(G3=21), ValueError),
        (lambda frame: frame.assign(G3="high"), TypeError),
    ],
)
def test_early_prediction_rejects_invalid_target(mutator, error) -> None:
    with pytest.raises(error):
        prepare_early_prediction_data(mutator(_synthetic_subject_frame()))


def test_preprocessor_fits_imputation_on_training_data_and_ignores_unknown_categories() -> None:
    training = pd.DataFrame(
        {"numeric": [1.0, 3.0, np.nan], "category": ["a", "b", "a"]}
    )
    holdout = pd.DataFrame({"numeric": [1000.0], "category": ["unseen"]})
    preprocessor = build_preprocessor(
        ["numeric"], ["category"], scale_numeric=False, drop_first_category=False
    )
    transformed_train = preprocessor.fit_transform(training)
    transformed_holdout = preprocessor.transform(holdout)

    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    assert isinstance(numeric_pipeline, Pipeline)
    imputer = numeric_pipeline.named_steps["imputer"]
    assert isinstance(imputer, SimpleImputer)
    assert imputer.statistics_[0] == 2.0
    assert transformed_train.shape[1] == transformed_holdout.shape[1]
    assert np.isfinite(transformed_holdout).all()


def test_scaler_and_encoder_learn_only_training_values() -> None:
    training = pd.DataFrame({"numeric": [1., 3., np.nan], "category": ["a", "a", np.nan]})
    holdout = pd.DataFrame({"numeric": [1000., np.nan], "category": ["unseen", np.nan]})
    preprocessor = build_preprocessor(["numeric"], ["category"], scale_numeric=True, drop_first_category=False)
    preprocessor.fit(training)
    numeric = preprocessor.named_transformers_["numeric"]
    categorical = preprocessor.named_transformers_["categorical"]
    assert numeric.named_steps["imputer"].statistics_[0] == 2
    assert numeric.named_steps["scaler"].mean_[0] == 2
    assert numeric.named_steps["scaler"].var_[0] == pytest.approx(2 / 3)
    assert categorical.named_steps["imputer"].statistics_.tolist() == ["a"]
    assert categorical.named_steps["onehot"].categories_[0].tolist() == ["a"]
    transformed = preprocessor.transform(holdout)
    np.testing.assert_allclose(transformed[:, 1], [0, 1])
    assert transformed[1, 0] == 0
    assert numeric.named_steps["scaler"].mean_[0] == 2


def test_regression_metrics_match_known_values_and_validate_inputs() -> None:
    metrics = calculate_regression_metrics([1, 2, 3], [1, 3, 2])
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["r2"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="equal length"):
        calculate_regression_metrics([1, 2], [1])
    with pytest.raises(ValueError, match="At least two"):
        calculate_regression_metrics([1], [1])


def test_training_uses_three_models_and_writes_loadable_preprocessing_artifacts(tmp_path, monkeypatch) -> None:
    from sklearn.model_selection import train_test_split

    frame = _synthetic_subject_frame()
    train_indices, test_indices = train_test_split(frame.index, random_state=42, test_size=.25)
    fitted_indices = []
    original_fit = SimpleImputer.fit

    def record_fit(self, values, *args, **kwargs):
        fitted_indices.append(set(values.index))
        return original_fit(self, values, *args, **kwargs)

    monkeypatch.setattr(SimpleImputer, "fit", record_fit)
    result = train_subject_models(
        frame,
        subject="Mathematics",
        artifact_directory=tmp_path,
        test_size=0.25,
        cv_splits=2,
        permutation_repeats=2,
    )

    assert result.metrics["model"].tolist() == list(MODEL_ORDER)
    assert result.train_size + result.test_size == len(frame)
    assert not LEAKAGE_COLUMNS.intersection(result.feature_columns)
    assert set(result.metrics["test_n"]) == {result.test_size}
    assert result.predictions.groupby("model").size().to_dict() == {
        model: result.test_size for model in MODEL_ORDER
    }
    assert set(result.artifact_paths) == set(MODEL_ORDER)
    assert all(path.is_file() for path in result.artifact_paths.values())
    assert fitted_indices
    assert all(indices <= set(train_indices) and not indices.intersection(test_indices)
               for indices in fitted_indices)
    assert any(indices < set(train_indices) for indices in fitted_indices)
    assert any(indices == set(train_indices) for indices in fitted_indices)

    import joblib

    loaded_forest = joblib.load(result.artifact_paths["Random Forest"])
    eligible_features = frame.drop(columns=list(LEAKAGE_COLUMNS))
    assert loaded_forest.predict(eligible_features.iloc[:2]).shape == (2,)

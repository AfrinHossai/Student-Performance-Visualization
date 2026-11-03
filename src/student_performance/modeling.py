"""Leakage-safe, subject-specific scikit-learn regression experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "G3"
LEAKAGE_COLUMNS = frozenset({"G1", "G2", "G3", "absences"})
MODEL_ORDER = ("Dummy baseline", "Linear Regression", "Random Forest")
RANDOM_FOREST_GRID = {
    "regressor__max_depth": [None, 12],
    "regressor__min_samples_leaf": [2, 5],
    "regressor__max_features": [1.0, "sqrt"],
}


@dataclass(frozen=True)
class SubjectModelResult:
    """Fitted models and held-out evaluation results for one subject."""

    subject: str
    feature_columns: tuple[str, ...]
    train_size: int
    test_size: int
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    rf_cv_results: pd.DataFrame
    permutation_importances: pd.DataFrame
    linear_coefficients: pd.DataFrame
    best_rf_params: dict[str, Any]
    best_rf_cv_mae: float
    fitted_models: dict[str, Any]
    artifact_paths: dict[str, Path]


def prepare_early_prediction_data(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return predictors and G3 after removing grade and cumulative-absence leakage.

    `G1` and `G2` are later-period grades, `G3` is the target, and `absences`
    is an aggregate whose timing cannot be guaranteed to precede prediction.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")
    if dataframe.empty:
        raise ValueError("Input data contains no rows.")
    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError("Input data must include the numeric target column G3.")

    target = dataframe[TARGET_COLUMN]
    if not pd.api.types.is_numeric_dtype(target.dtype):
        raise TypeError("Target column G3 must be numeric.")
    if target.isna().any():
        raise ValueError("Target column G3 contains missing values.")
    target_values = target.to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError("Target column G3 contains non-finite values.")
    if ((target_values < 0) | (target_values > 20)).any():
        raise ValueError("Target column G3 must remain within the 0–20 grade scale.")

    features = dataframe.drop(
        columns=[column for column in LEAKAGE_COLUMNS if column in dataframe.columns]
    ).copy()
    leaked = LEAKAGE_COLUMNS.intersection(features.columns)
    if leaked:
        raise ValueError("Leaking columns remain in predictors: " + ", ".join(sorted(leaked)))
    if features.empty or features.shape[1] == 0:
        raise ValueError("No eligible predictors remain after leakage exclusions.")
    return features, target.copy()


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    *,
    scale_numeric: bool,
    drop_first_category: bool,
) -> ColumnTransformer:
    """Create an unfitted impute/encode/scale transformer for a model pipeline."""
    if not numeric_features and not categorical_features:
        raise ValueError("At least one numeric or categorical feature is required.")
    if set(numeric_features).intersection(categorical_features):
        raise ValueError("A feature cannot be both numeric and categorical.")

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_features:
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="first" if drop_first_category else None,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def calculate_regression_metrics(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Calculate MAE, RMSE, and R² after validating paired finite inputs."""
    y_true = np.asarray(actual, dtype=float).reshape(-1)
    y_pred = np.asarray(predicted, dtype=float).reshape(-1)
    if y_true.size == 0 or y_true.size != y_pred.size:
        raise ValueError("Actual and predicted values must be non-empty and have equal length.")
    if y_true.size < 2:
        raise ValueError("At least two held-out rows are required to calculate R².")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Actual and predicted values must be finite.")
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    if not slug:
        raise ValueError("Subject/model name must contain at least one alphanumeric character.")
    return slug


def train_subject_models(
    dataframe: pd.DataFrame,
    *,
    subject: str,
    artifact_directory: str | Path | None = None,
    random_state: int = 42,
    test_size: float = 0.20,
    cv_splits: int = 5,
    permutation_repeats: int = 20,
) -> SubjectModelResult:
    """Fit baseline, linear regression, and CV-tuned random forest for one subject.

    All models share the same fixed train/test split. Preprocessing is fitted
    inside pipelines, so the RF grid search refits its imputer/encoder on each
    training fold. The held-out test partition is used only for final scores
    and post-fit permutation importance.
    """
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("Provide a non-empty subject name.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2.")
    if permutation_repeats < 1:
        raise ValueError("permutation_repeats must be at least 1.")

    features, target = prepare_early_prediction_data(dataframe)
    if len(features) < cv_splits + 2:
        raise ValueError("Too few records for the requested train/test split and CV folds.")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )
    if len(X_test) < 2:
        raise ValueError("The held-out test partition must contain at least two rows for R².")
    if len(X_train) < cv_splits:
        raise ValueError("Training partition is smaller than the number of CV folds.")

    numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [
        column for column in X_train.columns if column not in numeric_features
    ]

    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)

    linear = Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features,
                    categorical_features,
                    scale_numeric=True,
                    drop_first_category=True,
                ),
            ),
            ("regressor", LinearRegression()),
        ]
    )
    linear.fit(X_train, y_train)

    forest_pipeline = Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features,
                    categorical_features,
                    scale_numeric=False,
                    drop_first_category=False,
                ),
            ),
            (
                "regressor",
                RandomForestRegressor(random_state=random_state, n_jobs=1),
            ),
        ]
    )
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    forest_search = GridSearchCV(
        estimator=forest_pipeline,
        param_grid={
            "regressor__n_estimators": [200],
            **RANDOM_FOREST_GRID,
        },
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
    forest_search.fit(X_train, y_train)

    models: dict[str, Any] = {
        "Dummy baseline": dummy,
        "Linear Regression": linear,
        "Random Forest": forest_search.best_estimator_,
    }
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    for model_name in MODEL_ORDER:
        model = models[model_name]
        predicted = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        metrics = calculate_regression_metrics(y_test, predicted)
        metric_rows.append(
            {
                "subject": subject,
                "model": model_name,
                "train_n": len(X_train),
                "test_n": len(X_test),
                **metrics,
                "rf_tuning_cv_mae": (
                    float(-forest_search.best_score_) if model_name == "Random Forest" else np.nan
                ),
            }
        )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "subject": subject,
                    "model": model_name,
                    "actual": y_test.to_numpy(dtype=float),
                    "predicted": predicted,
                    "residual": y_test.to_numpy(dtype=float) - predicted,
                }
            )
        )

    importances: list[dict[str, Any]] = []
    for model_name in ("Linear Regression", "Random Forest"):
        result = permutation_importance(
            models[model_name],
            X_test,
            y_test,
            scoring="neg_mean_absolute_error",
            n_repeats=permutation_repeats,
            random_state=random_state,
            n_jobs=1,
        )
        for feature, mean, std in zip(features.columns, result.importances_mean, result.importances_std):
            importances.append(
                {
                    "subject": subject,
                    "model": model_name,
                    "feature": feature,
                    "importance_mean": float(mean),
                    "importance_std": float(std),
                }
            )

    linear_preprocessor = linear.named_steps["preprocessor"]
    linear_regressor = linear.named_steps["regressor"]
    encoded_names = linear_preprocessor.get_feature_names_out()
    coefficients = pd.DataFrame(
        {
            "subject": subject,
            "feature": encoded_names,
            "coefficient": np.asarray(linear_regressor.coef_, dtype=float).reshape(-1),
        }
    )
    coefficients["absolute_coefficient"] = coefficients["coefficient"].abs()

    cv_results = pd.DataFrame(forest_search.cv_results_)
    cv_rows = pd.DataFrame(
        {
            "subject": subject,
            "rank": cv_results["rank_test_score"].astype(int),
            "cv_mae_mean": -cv_results["mean_test_score"].astype(float),
            "cv_mae_std": cv_results["std_test_score"].astype(float),
            "params": cv_results["params"].map(str),
        }
    ).sort_values(["rank", "cv_mae_mean"], ignore_index=True)

    artifact_paths: dict[str, Path] = {}
    if artifact_directory is not None:
        artifacts_dir = Path(artifact_directory)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        subject_slug = _safe_slug(subject)
        for model_name, model in models.items():
            model_slug = _safe_slug(model_name)
            artifact_path = artifacts_dir / f"{subject_slug}_{model_slug}.joblib"
            joblib.dump(model, artifact_path, compress=3)
            artifact_paths[model_name] = artifact_path

    return SubjectModelResult(
        subject=subject,
        feature_columns=tuple(features.columns),
        train_size=len(X_train),
        test_size=len(X_test),
        metrics=pd.DataFrame(metric_rows),
        predictions=pd.concat(prediction_rows, ignore_index=True),
        rf_cv_results=cv_rows,
        permutation_importances=pd.DataFrame(importances),
        linear_coefficients=coefficients,
        best_rf_params=dict(forest_search.best_params_),
        best_rf_cv_mae=float(-forest_search.best_score_),
        fitted_models=models,
        artifact_paths=artifact_paths,
    )

#!/usr/bin/env python3
"""Regenerate static figures from official data and unchanged saved estimators."""

import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from student_performance.bias_audit import verify_holdout_metrics
from student_performance.dashboard_logic import (
    MODEL_ORDER, load_artifact_manifest, load_model_artifact, load_model_metrics,
    model_artifact_path, prediction_feature_columns,
)
from student_performance.eda import analyze_g3_associations, create_eda_figures, load_subject_datasets, summarize_grades
from student_performance.static_plots import create_model_figures


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "figures")
    args = parser.parse_args()
    try:
        frames = load_subject_datasets(PROJECT_ROOT / "data" / "raw")
        summary, distribution = summarize_grades(frames)
        associations, groups = analyze_g3_associations(frames)
        for filename, calculated in (
            ("eda_grade_summary.csv", summary), ("eda_grade_distribution.csv", distribution),
            ("eda_g3_associations.csv", associations), ("eda_categorical_group_summary.csv", groups),
        ):
            roundtrip = pd.read_csv(StringIO(calculated.to_csv(index=False)))
            pd.testing.assert_frame_equal(roundtrip, pd.read_csv(PROJECT_ROOT / "reports" / "tables" / filename),
                                          check_dtype=False, rtol=1e-12, atol=1e-14)
        artifacts = PROJECT_ROOT / "models" / "artifacts"
        manifest = load_artifact_manifest(artifacts / "model_artifact_manifest.json")
        metrics = load_model_metrics(PROJECT_ROOT / "reports" / "tables" / "model_metrics.csv")
        prediction_frames = {}
        for subject, frame in frames.items():
            columns = prediction_feature_columns(manifest, subject, frame)
            train, test = train_test_split(np.arange(len(frame)), random_state=manifest["random_state"], test_size=manifest["test_size"])
            holdout = frame.iloc[test]
            parts = []
            for name in MODEL_ORDER:
                estimator = load_model_artifact(model_artifact_path(artifacts, manifest, subject, name))
                if tuple(estimator.feature_names_in_) != columns:
                    raise ValueError(f"Saved model schema mismatch for {subject} / {name}")
                predicted = estimator.predict(holdout.loc[:, list(columns)])
                saved = metrics.loc[(metrics.subject == subject) & (metrics.model == name)]
                if len(saved) != 1:
                    raise ValueError(f"Expected one original metric row for {subject} / {name}")
                verify_holdout_metrics(holdout.G3, predicted, saved.iloc[0], train_n=len(train))
                parts.append(pd.DataFrame({"subject": subject, "model": name, "actual": holdout.G3.to_numpy(),
                                           "predicted": predicted, "residual": holdout.G3.to_numpy() - predicted}))
            prediction_frames[subject] = pd.concat(parts, ignore_index=True)
        # Validate every result before replacing any figure. No row-level files are written.
        paths = list(create_eda_figures(frames, args.output_dir, grade_distribution=distribution, associations=associations))
        for subject, predictions in prediction_frames.items():
            paths.extend(create_model_figures(predictions, args.output_dir, subject))
    except (AssertionError, FileNotFoundError, OSError, TypeError, ValueError) as exc:
        print(f"Figure generation stopped: {exc}")
        return 1
    print("All original EDA tables and six model evaluations verified; no models fitted or research tables changed.")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

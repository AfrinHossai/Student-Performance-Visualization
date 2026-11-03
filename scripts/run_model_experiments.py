#!/usr/bin/env python3
"""Run reproducible early-prediction experiments for each UCI subject dataset."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))


def main() -> int:
    from student_performance.model_experiments import run_model_experiments

    parser = argparse.ArgumentParser(
        description="Train and evaluate separate early G3 prediction models by subject."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing student-mat.csv and student-por.csv.",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=PROJECT_ROOT / "reports",
        help="Directory for model evaluation report, tables, and figures.",
    )
    parser.add_argument(
        "--artifact-dir", type=Path, default=PROJECT_ROOT / "models" / "artifacts",
        help="Local directory for fitted .joblib models and their manifest.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--permutation-repeats", type=int, default=20)
    args = parser.parse_args()

    command = (
        "./.venv/bin/python scripts/run_model_experiments.py"
        if not any(argument.startswith("--") for argument in sys.argv[1:])
        else "./.venv/bin/python scripts/run_model_experiments.py "
        + " ".join(sys.argv[1:])
    )
    try:
        output = run_model_experiments(
            args.data_dir,
            args.report_dir,
            args.artifact_dir,
            analysis_command=command,
            random_state=args.random_state,
            test_size=args.test_size,
            cv_splits=args.cv_splits,
            permutation_repeats=args.permutation_repeats,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"Model experiments failed: {exc}", file=sys.stderr)
        return 1

    print("Held-out model metrics:")
    print(output["metrics"].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nReport: {output['report_path']}")
    print("Figures:")
    for path in output["figures"]:
        print(f"  {path}")
    print(f"Artifacts: {args.artifact_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

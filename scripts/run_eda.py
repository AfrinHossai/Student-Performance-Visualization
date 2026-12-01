#!/usr/bin/env python3
"""Run the reproducible, subject-separated UCI Student Performance EDA."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".venv" / ".mplconfig"))

def main() -> int:
    from student_performance.eda import run_eda

    parser = argparse.ArgumentParser(
        description="Summarize and plot the UCI Student Performance datasets by subject."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing student-mat.csv and student-por.csv.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Output directory for report tables, figures, and Markdown report.",
    )
    args = parser.parse_args()

    try:
        artifacts = run_eda(
            args.data_dir,
            args.report_dir,
            analysis_command="./.venv/bin/python scripts/run_eda.py",
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"EDA failed: {exc}", file=sys.stderr)
        return 1

    print("Grade summaries:")
    print(artifacts.grade_summary.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    significant = artifacts.associations.loc[
        artifacts.associations["significant_fdr_0_05"]
    ]
    print(
        "\nAssociations with q < 0.05 after Benjamini–Hochberg correction: "
        f"{len(significant)} of {len(artifacts.associations)} tests"
    )
    print(f"Report: {artifacts.report_path.relative_to(PROJECT_ROOT)}")
    if artifacts.statistical_report_path is not None:
        print(f"Statistical analysis: {artifacts.statistical_report_path.relative_to(PROJECT_ROOT)}")
    print("Figures:")
    for path in artifacts.figures:
        print(f"  {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

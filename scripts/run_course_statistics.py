#!/usr/bin/env python3
"""Run the four predefined, subject-separated course Welch comparisons."""

import argparse
from pathlib import Path
import sys

from student_performance.course_statistics import run_course_statistics


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)
    try:
        artifacts = run_course_statistics(args.data_dir, args.report_dir)
    except (OSError, TypeError, ValueError) as exc:
        print(f"Course statistics failed: {exc}", file=sys.stderr)
        return 1
    print(artifacts.welch_tests[["subject", "factor", "mean_difference", "statistic",
                                "degrees_of_freedom", "p_value", "status"]].to_string(
        index=False, float_format=lambda value: f"{value:.17g}"))
    print(f"Report: {artifacts.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

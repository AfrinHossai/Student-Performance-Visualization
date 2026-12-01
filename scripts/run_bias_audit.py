#!/usr/bin/env python3
"""Reproduce aggregate ethics-audit results using existing local models only."""

from pathlib import Path

from student_performance.bias_audit import audit_saved_models, update_subgroup_section


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    report = PROJECT_ROOT / "reports" / "bias_ethics.md"
    try:
        authored_report = report.read_text(encoding="utf-8")
        audit = audit_saved_models(
            PROJECT_ROOT / "data" / "raw", PROJECT_ROOT / "models" / "artifacts",
            PROJECT_ROOT / "reports" / "tables" / "model_metrics.csv",
        )
        updated_report = update_subgroup_section(authored_report, audit)
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Bias audit unavailable: {exc}")
        print("Existing compatible saved models and official raw files are required; this command never retrains.")
        return 1
    table_directory = report.parent / "tables"
    audit.subgroup_metrics.to_csv(table_directory / "model_subgroup_metrics.csv", index=False)
    audit.provenance.to_csv(table_directory / "model_subgroup_provenance.csv", index=False)
    report.write_text(updated_report, encoding="utf-8")
    print("All six original model evaluations verified. Wrote aggregate subgroup tables and updated reports/bias_ethics.md.")
    print("No student-level records or predictions were written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

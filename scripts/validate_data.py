#!/usr/bin/env python3
"""Check reference CSV identity and schema without modifying research files."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from student_performance.data_sources import OFFICIAL_CSV_SHA256, verify_csv_integrity
from student_performance.validation import validate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, help="Optional aggregate JSON report; default is stdout only.")
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {
        (args.data_dir / name).resolve() for name in OFFICIAL_CSV_SHA256
    }:
        parser.error("--output must not overwrite a raw dataset file.")
    results = []
    for name in OFFICIAL_CSV_SHA256:
        path = args.data_dir / name
        record = {"dataset_name": name, "expected_sha256": OFFICIAL_CSV_SHA256[name]}
        errors = []
        try:
            record["sha256"] = verify_csv_integrity(path)
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        try:
            result = validate_dataset(path)
            record.update(asdict(result))
            record.pop("source_path")
            errors.extend(result.errors)
        except (OSError, ValueError, UnicodeError) as exc:
            errors.append(str(exc))
        record.update(errors=errors, is_valid=not errors)
        results.append(record)
    output = json.dumps({"datasets": results}, indent=2) + "\n"
    print(output, end="")
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    return 0 if all(record["is_valid"] for record in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

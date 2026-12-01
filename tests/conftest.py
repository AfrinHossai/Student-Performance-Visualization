"""Deterministic test inputs, separate from the official research datasets."""

from pathlib import Path

import pandas as pd
import pytest

from student_performance.validation import EXPECTED_COLUMNS


@pytest.fixture
def subject_csv_directory(tmp_path: Path) -> Path:
    """Write schema-valid CSV fixtures only inside pytest's temporary directory."""
    row = {
        "school": "GP", "sex": "F", "age": 15, "address": "U",
        "famsize": "GT3", "Pstatus": "T", "Medu": 2, "Fedu": 2,
        "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother",
        "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no",
        "famsup": "yes", "paid": "no", "activities": "yes", "nursery": "yes",
        "higher": "yes", "internet": "yes", "romantic": "no", "famrel": 4,
        "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 3,
        "absences": 0, "G1": 10, "G2": 11, "G3": 12,
    }
    for filename, count, offset in (
        ("student-mat.csv", 395, 0),
        ("student-por.csv", 649, 3),
    ):
        frame = pd.DataFrame([row] * count, columns=EXPECTED_COLUMNS)
        # Each (absences, G3) pair is unique, with grades spanning 0 through 20.
        frame["absences"] = [index // 21 for index in range(count)]
        frame["G3"] = [(index + offset) % 21 for index in range(count)]
        frame.to_csv(tmp_path / filename, sep=";", index=False)
    return tmp_path

"""Official source and byte-level identity of the project's research CSVs."""

from hashlib import sha256
from pathlib import Path


DATASET_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
# Project reference hashes of CSV bytes, independent of the outer ZIP packaging.
OFFICIAL_CSV_SHA256 = {
    "student-mat.csv": "e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80",
    "student-por.csv": "a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f",
}


def verify_csv_integrity(path: str | Path) -> str:
    """Reject unrecognized file names or bytes; return the matching SHA-256."""
    source = Path(path)
    expected = OFFICIAL_CSV_SHA256.get(source.name)
    if expected is None:
        raise ValueError(f"No reference checksum for {source.name}.")
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(
            f"SHA-256 mismatch for {source.name}: expected {expected}; found {digest}. "
            "Leave the file unchanged and investigate its source before analysis."
        )
    return digest

#!/usr/bin/env python3
"""Download the official UCI Student Performance CSV files."""

from __future__ import annotations

import argparse
import certifi
import io
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO

from student_performance.data_sources import DATASET_URL, verify_csv_integrity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REQUIRED_FILES = ("student-mat.csv", "student-por.csv")
MAX_ARCHIVE_BYTES = 5 * 1024 * 1024
MAX_CSV_BYTES = 5 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 30


class DatasetDownloadError(RuntimeError):
    """Raised when the UCI dataset cannot be downloaded or validated."""


class MissingRequiredFilesError(DatasetDownloadError):
    """Raised when an archive does not directly contain both CSV files."""


def _download_archive(url: str = DATASET_URL) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "student-performance-visualization/0.1"},
    )
    try:
        with urllib.request.urlopen(
            request,
            timeout=DOWNLOAD_TIMEOUT_SECONDS,
            context=ssl.create_default_context(cafile=certifi.where()),
        ) as response:
            archive_bytes = response.read(MAX_ARCHIVE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise DatasetDownloadError(
            f"UCI returned HTTP {exc.code} while downloading the dataset."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DatasetDownloadError(f"Could not download the UCI dataset: {exc}") from exc

    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise DatasetDownloadError(
            f"The downloaded archive exceeds the {MAX_ARCHIVE_BYTES:,}-byte size limit."
        )
    if not archive_bytes:
        raise DatasetDownloadError("UCI returned an empty dataset archive.")
    return archive_bytes


def _member_basename(member_name: str) -> str:
    """Return a ZIP member's basename, treating either slash as a separator."""
    return member_name.replace("\\", "/").rsplit("/", maxsplit=1)[-1]


def _copy_limited(source: BinaryIO, destination: Path) -> None:
    bytes_written = 0
    with destination.open("wb") as output:
        while chunk := source.read(64 * 1024):
            bytes_written += len(chunk)
            if bytes_written > MAX_CSV_BYTES:
                raise DatasetDownloadError(
                    f"An extracted CSV exceeds the {MAX_CSV_BYTES:,}-byte size limit."
                )
            output.write(chunk)

    if bytes_written == 0:
        raise DatasetDownloadError(f"The archive contains an empty file: {destination.name}")


def _find_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    matches: dict[str, list[zipfile.ZipInfo]] = {name: [] for name in REQUIRED_FILES}
    for member in archive.infolist():
        if member.is_dir():
            continue
        basename = _member_basename(member.filename)
        if basename in matches:
            matches[basename].append(member)

    missing = [name for name, entries in matches.items() if not entries]
    if missing:
        raise MissingRequiredFilesError(
            "The UCI archive is missing required file(s): " + ", ".join(missing)
        )

    duplicates = [name for name, entries in matches.items() if len(entries) > 1]
    if duplicates:
        raise DatasetDownloadError(
            "The UCI archive contains ambiguous duplicate file(s): "
            + ", ".join(duplicates)
        )

    selected: dict[str, zipfile.ZipInfo] = {}
    for name, entries in matches.items():
        member = entries[0]
        if member.file_size > MAX_CSV_BYTES:
            raise DatasetDownloadError(
                f"The archive member {name} exceeds the {MAX_CSV_BYTES:,}-byte size limit."
            )
        selected[name] = member
    return selected


def _read_nested_dataset_archive(archive: zipfile.ZipFile) -> bytes | None:
    nested_archives = [
        member
        for member in archive.infolist()
        if not member.is_dir() and _member_basename(member.filename) == "student.zip"
    ]
    if not nested_archives:
        return None
    if len(nested_archives) > 1:
        raise DatasetDownloadError("The UCI archive contains multiple student.zip files.")

    nested_archive = nested_archives[0]
    if nested_archive.file_size > MAX_ARCHIVE_BYTES:
        raise DatasetDownloadError(
            f"The nested archive exceeds the {MAX_ARCHIVE_BYTES:,}-byte size limit."
        )
    nested_bytes = archive.read(nested_archive)
    if len(nested_bytes) > MAX_ARCHIVE_BYTES:
        raise DatasetDownloadError(
            f"The nested archive exceeds the {MAX_ARCHIVE_BYTES:,}-byte size limit."
        )
    return nested_bytes


def _extract_members(
    archive: zipfile.ZipFile,
    selected_members: dict[str, zipfile.ZipInfo],
    destination: Path,
) -> tuple[Path, Path]:
    # Stage files under the destination and use fixed names; archive paths
    # are never used as filesystem paths, preventing path traversal.
    with tempfile.TemporaryDirectory(prefix=".uci-staging-", dir=destination) as staging:
        staging_dir = Path(staging)
        staged_files: dict[str, Path] = {}
        for filename in REQUIRED_FILES:
            staged_path = staging_dir / filename
            with archive.open(selected_members[filename]) as source:
                _copy_limited(source, staged_path)
            verify_csv_integrity(staged_path)
            staged_files[filename] = staged_path

        output_files = tuple(destination / filename for filename in REQUIRED_FILES)
        for filename, output_path in zip(REQUIRED_FILES, output_files):
            if output_path.exists():
                verify_csv_integrity(output_path)
            else:
                # Exclusive creation of a complete staged file never replaces raw data.
                output_path.hardlink_to(staged_files[filename])
    return output_files


def download_dataset(destination: Path = RAW_DATA_DIR) -> tuple[Path, Path]:
    """Retrieve verified CSV bytes without replacing existing raw files."""
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DatasetDownloadError(
            f"Could not create the raw data directory {destination}: {exc}"
        ) from exc
    try:
        outputs = tuple(destination / name for name in REQUIRED_FILES)
        for path in outputs:
            if path.exists():
                verify_csv_integrity(path)
        if all(path.is_file() for path in outputs):
            return outputs
    except (OSError, ValueError) as exc:
        raise DatasetDownloadError(str(exc)) from exc
    archive_bytes = _download_archive()

    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            try:
                selected_members = _find_members(archive)
            except MissingRequiredFilesError as outer_error:
                nested_bytes = _read_nested_dataset_archive(archive)
                if nested_bytes is None:
                    raise outer_error
                with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested_archive:
                    selected_members = _find_members(nested_archive)
                    output_files = _extract_members(
                        nested_archive, selected_members, destination
                    )
            else:
                output_files = _extract_members(archive, selected_members, destination)
    except DatasetDownloadError:
        raise
    except zipfile.BadZipFile as exc:
        raise DatasetDownloadError("The downloaded UCI file is not a valid ZIP archive.") from exc
    except (EOFError, OSError, RuntimeError, ValueError, zipfile.LargeZipFile, zlib.error) as exc:
        raise DatasetDownloadError(f"Could not extract the UCI dataset: {exc}") from exc

    try:
        missing_outputs = [
            path.name for path in output_files if not path.is_file() or path.stat().st_size == 0
        ]
    except OSError as exc:
        raise DatasetDownloadError(f"Could not verify the extracted dataset files: {exc}") from exc
    if missing_outputs:
        raise DatasetDownloadError(
            "Dataset verification failed; missing or empty file(s): "
            + ", ".join(missing_outputs)
        )
    return output_files


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the official UCI Student Performance dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR,
                        help="Destination for the two verified raw CSV files.")
    args = parser.parse_args()

    try:
        files = download_dataset(args.data_dir)
    except DatasetDownloadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Dataset files are ready:")
    for path in files:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

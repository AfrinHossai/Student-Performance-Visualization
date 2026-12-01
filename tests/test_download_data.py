"""Tests for safe extraction of the UCI Student Performance archive."""

from io import BytesIO
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import download_data
from student_performance import data_sources


FIXTURE_HASHES = {
    "student-mat.csv": sha256(b"school;G3\nGP;10\n").hexdigest(),
    "student-por.csv": sha256(b"school;G3\nMS;12\n").hexdigest(),
}


def make_archive(files: dict[str, bytes]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


class DatasetDownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        # Archive-extraction fixtures have their own hashes, never research identities.
        patcher = patch.dict(data_sources.OFFICIAL_CSV_SHA256, FIXTURE_HASHES)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_download_extracts_only_required_files_to_fixed_paths(self) -> None:
        archive_bytes = make_archive(
            {
                "../student-mat.csv": b"school;G3\nGP;10\n",
                r"..\student-por.csv": b"school;G3\nMS;12\n",
                "README.txt": b"Dataset documentation",
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            destination = temporary_path / "raw"
            with patch.object(download_data, "_download_archive", return_value=archive_bytes):
                output_files = download_data.download_dataset(destination)

            self.assertEqual(
                output_files,
                (destination / "student-mat.csv", destination / "student-por.csv"),
            )
            self.assertEqual(output_files[0].read_bytes(), b"school;G3\nGP;10\n")
            self.assertEqual(output_files[1].read_bytes(), b"school;G3\nMS;12\n")
            self.assertFalse((temporary_path / "student-mat.csv").exists())
            self.assertFalse((temporary_path / "README.txt").exists())

    def test_download_extracts_csv_files_from_nested_student_archive(self) -> None:
        nested_archive = make_archive(
            {
                "student-mat.csv": b"school;G3\nGP;10\n",
                "student-por.csv": b"school;G3\nMS;12\n",
            }
        )
        outer_archive = make_archive({"student.zip": nested_archive})
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "raw"
            with patch.object(
                download_data, "_download_archive", return_value=outer_archive
            ):
                output_files = download_data.download_dataset(destination)

            self.assertEqual(output_files[0].read_bytes(), b"school;G3\nGP;10\n")
            self.assertEqual(output_files[1].read_bytes(), b"school;G3\nMS;12\n")

    def test_download_reports_missing_required_file_without_writing_outputs(self) -> None:
        archive_bytes = make_archive({"student-mat.csv": b"school;G3\nGP;10\n"})
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "raw"
            with patch.object(download_data, "_download_archive", return_value=archive_bytes):
                with self.assertRaisesRegex(
                    download_data.DatasetDownloadError, "student-por.csv"
                ):
                    download_data.download_dataset(destination)

            self.assertFalse((destination / "student-mat.csv").exists())
            self.assertFalse((destination / "student-por.csv").exists())

    def test_changed_download_is_rejected_before_either_csv_is_published(self) -> None:
        archive_bytes = make_archive({
            "student-mat.csv": b"changed bytes", "student-por.csv": b"school;G3\nMS;12\n",
        })
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory)
            with patch.object(download_data, "_download_archive", return_value=archive_bytes):
                with self.assertRaisesRegex(download_data.DatasetDownloadError, "SHA-256 mismatch"):
                    download_data.download_dataset(destination)
            self.assertEqual(list(destination.iterdir()), [])

    def test_verified_existing_files_are_reused_without_network_or_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory)
            for name, content in [("student-mat.csv", b"school;G3\nGP;10\n"), ("student-por.csv", b"school;G3\nMS;12\n")]:
                (destination / name).write_bytes(content)
            mtimes = {p.name: p.stat().st_mtime_ns for p in destination.iterdir()}
            with patch.object(download_data, "_download_archive") as download:
                download_data.download_dataset(destination)
                download.assert_not_called()
            self.assertEqual(mtimes, {p.name: p.stat().st_mtime_ns for p in destination.iterdir()})

    def test_changed_existing_file_is_not_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory)
            path = destination / "student-mat.csv"
            path.write_bytes(b"local bytes")
            with patch.object(download_data, "_download_archive") as download:
                with self.assertRaisesRegex(download_data.DatasetDownloadError, "SHA-256 mismatch"):
                    download_data.download_dataset(destination)
                download.assert_not_called()
            self.assertEqual(path.read_bytes(), b"local bytes")
            self.assertFalse((destination / "student-por.csv").exists())


if __name__ == "__main__":
    unittest.main()

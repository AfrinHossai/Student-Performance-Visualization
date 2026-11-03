"""Tests for safe extraction of the UCI Student Performance archive."""

from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import download_data


def make_archive(files: dict[str, bytes]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


class DatasetDownloadTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

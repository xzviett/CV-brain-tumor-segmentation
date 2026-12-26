import json
import subprocess
import sys
from unittest import TestCase

import numpy as np

from audit_dataset import audit_dataset
from test_discovery import AFFINE, REPO, SHAPE, Fixture, save_volume


class IntegrityTests(TestCase):
    def setUp(self):
        self.fixture = Fixture(self)
        self.fixture.patient(suffix=".nii.gz")
        self.record = self.fixture.records()[0]

    def audit(self, *, full=False, split="training"):
        return audit_dataset(self.fixture.root, self.fixture.config, split, full=full)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(REPO / "audit_dataset.py"),
             "--root", str(self.fixture.root), "--config", str(self.fixture.config_file),
             "--split", "training", *args],
            capture_output=True, text=True, encoding="utf-8", cwd=REPO, check=False,
        )

    def test_metadata_and_full_reports(self):
        metadata = self.audit()
        self.assertIsNone(metadata["summary"]["class_counts"])
        self.assertEqual(metadata["summary"]["storage_dtypes"], {"int16": 4, "uint8": 1})
        full = self.audit(full=True)
        counts = {str(value): 6 for value in (0, 1, 2, 4)}
        self.assertEqual(full["summary"]["error_count"], 0)
        self.assertEqual(full["summary"]["class_counts"], counts)
        self.assertEqual(full["summary"]["class_fractions"], dict.fromkeys(counts, 0.25))
        self.assertEqual(full["patients"][0]["class_counts"], counts)

    def test_empty_masks_empty_and_constant_mri_are_warnings(self):
        save_volume(self.record.segmentation, np.zeros(SHAPE, dtype=np.uint8))
        save_volume(self.record.modalities["t1"], np.zeros(SHAPE, dtype=np.int16))
        save_volume(self.record.modalities["t2"], np.ones(SHAPE, dtype=np.int16))
        full = self.audit(full=True)
        warnings = " ".join(full["patients"][0]["warnings"])
        for message in ("empty tumor mask", "empty MRI volume", "constant MRI volume"):
            self.assertIn(message, warnings)
        self.assertEqual(full["summary"]["warning_count"], 3)
        self.assertEqual(full["summary"]["error_count"], 0)
        self.assertEqual(full["summary"]["class_counts"]["0"], 24)

    def test_validation_runs_without_class_statistics(self):
        self.fixture.patient(split="validation")
        full = self.audit(full=True, split="validation")
        self.assertEqual(full["summary"]["error_count"], 0)
        self.assertEqual(full["summary"]["volumes_with_readable_metadata"], 4)
        self.assertIsNone(full["summary"]["class_counts"])
        self.assertIsNone(full["patients"][0]["class_counts"])

    def test_metadata_errors_report_geometry_and_unreadable_files(self):
        save_volume(self.record.modalities["t1ce"], np.zeros((3, 3, 4), dtype=np.int16))
        save_volume(self.record.modalities["t2"], np.zeros(SHAPE, dtype=np.int16), np.eye(4))
        spaced = AFFINE.copy()
        spaced[0, 0] = -2
        save_volume(self.record.modalities["flair"], np.zeros(SHAPE, dtype=np.int16), spaced)
        self.record.segmentation.write_bytes(b"bad header")
        errors = " ".join(self.audit()["patients"][0]["errors"])
        for message in ("shape", "spacing", "orientation", "affine mismatch", "cannot read NIfTI"):
            self.assertIn(message, errors)

    def test_metadata_detects_truncated_uncompressed_volume_and_incomplete_split(self):
        patient = self.fixture.patient(2)
        modality = patient / f"{patient.name}_t1.nii"
        modality.write_bytes(modality.read_bytes()[:-1])
        report = self.audit()
        self.assertIn("found 2 patients, expected 1", report["errors"][0])
        self.assertIn("truncated voxel payload", report["patients"][1]["errors"][0])

    def test_invalid_voxels_fail_full_audit_only(self):
        save_volume(self.record.segmentation, np.full(SHAPE, 1.5, dtype=np.float32))
        save_volume(self.record.modalities["flair"], np.full(SHAPE, np.nan, dtype=np.float32))
        self.assertEqual(self.audit()["summary"]["error_count"], 0)
        full = self.audit(full=True)
        errors = " ".join(full["patients"][0]["errors"])
        self.assertIn("fractional", errors)
        self.assertIn("non-finite", errors)
        self.assertEqual(full["summary"]["masks_in_class_distribution"], 0)

    def test_cli_reports_and_exit_codes(self):
        report_path = self.fixture.root.parent / "reports" / "audit.json"
        result = self.cli("--report", str(report_path))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("training metadata audit: 1/1 patients", result.stdout)
        self.assertEqual(json.loads(report_path.read_text(encoding="utf-8"))["mode"], "metadata")
        save_volume(self.record.segmentation, np.zeros(SHAPE, dtype=np.uint8))
        result = self.cli("--mode", "full", "--report", str(report_path))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WARNING [BraTS20_Training_001]", result.stdout)
        self.assertEqual(json.loads(report_path.read_text(encoding="utf-8"))["summary"]["class_counts"]["0"], 24)
        self.record.modalities["t1"].unlink()
        result = self.cli("--mode", "full", "--report", str(report_path))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("ERROR [BraTS20_Training_001]", result.stdout)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("missing t1", report["patients"][0]["errors"][0])

    def test_cli_blocks_reports_inside_dataset(self):
        path = self.fixture.root / "report.json"
        result = self.cli("--report", str(path))
        self.assertEqual(result.returncode, 2)
        self.assertIn("outside the dataset root", result.stderr)
        self.assertFalse(path.exists())

from unittest import TestCase

import nibabel as nib
import numpy as np

from config import DatasetError
from dataset import load_patient, open_volume, read_voxels
from test_discovery import AFFINE, SHAPE, Fixture, save_volume


class NiftiTests(TestCase):
    def setUp(self):
        self.fixture = Fixture(self)
        self.fixture.patient(suffix=".nii.gz")
        self.record = self.fixture.records()[0]

    def test_single_and_stacked_mri_with_metadata_and_original_labels(self):
        path = self.record.modalities["t1"]
        image, meta = open_volume(path)
        first = read_voxels(image, path)
        self.assertEqual(first.dtype, np.float32)
        self.assertEqual(meta.storage_dtype, np.dtype("int16"))
        self.assertEqual(meta.spacing, (1, 1, 1))
        self.assertEqual(meta.shape, SHAPE)
        self.assertEqual(meta.orientation, "LPS")
        np.testing.assert_array_equal(meta.affine, AFFINE)
        volumes = load_patient(self.record, self.fixture.config)
        self.assertEqual(volumes.mri.shape, (4, *SHAPE))
        self.assertEqual(volumes.mri.dtype, np.float32)
        np.testing.assert_array_equal(volumes.mri, first + np.arange(4)[:, None, None, None] * 100)
        self.assertEqual(volumes.segmentation.shape, SHAPE)
        self.assertEqual(volumes.segmentation.dtype, np.uint8)
        np.testing.assert_array_equal(np.unique(volumes.segmentation), [0, 1, 2, 4])
        self.assertIn("segmentation", volumes.metadata)

    def test_unlabeled_patient_has_no_mask(self):
        self.fixture.patient(split="validation")
        record = self.fixture.records("validation")[0]
        self.assertIsNone(load_patient(record, self.fixture.config).segmentation)

    def test_invalid_fractional_and_nonfinite_masks(self):
        for value, message in [
            (-1, "invalid"), (3, "invalid"), (260, "invalid"), (1.25, "fractional"),
            (float("nan"), "non-finite"), (float("inf"), "non-finite"),
        ]:
            with self.subTest(value=value):
                save_volume(self.record.segmentation, np.full(SHAPE, value, dtype=np.float32))
                with self.assertRaisesRegex(DatasetError, message):
                    load_patient(self.record, self.fixture.config)

    def test_checks_scaled_mask_values_before_casting(self):
        image = nib.Nifti1Image(np.ones(SHAPE, dtype=np.uint8), AFFINE)
        image.header.set_slope_inter(0.5, 0)
        nib.save(image, self.record.segmentation)
        with self.assertRaisesRegex(DatasetError, "fractional"):
            load_patient(self.record, self.fixture.config)

    def test_nonfinite_mri(self):
        for value in (float("inf"), float("nan"), 1e50):
            with self.subTest(value=value):
                path = self.record.modalities["t1"]
                save_volume(path, np.full(SHAPE, value, dtype=np.float64))
                image, _ = open_volume(path)
                with self.assertRaisesRegex(DatasetError, "non-finite"):
                    read_voxels(image, path)

    def test_loader_rejects_spacing_that_nibabel_would_repair(self):
        path = self.fixture.root / "zero-spacing.nii"
        save_volume(path, np.ones(SHAPE, dtype=np.int16))
        with path.open("r+b") as stream:
            header = nib.Nifti1Header.from_fileobj(stream)
            header["pixdim"][1] = 0
            stream.seek(0)
            stream.write(header.binaryblock)
        with self.assertRaisesRegex(DatasetError, "invalid voxel spacing"):
            open_volume(path)

    def test_patient_rejects_geometry_mismatch(self):
        translated = AFFINE.copy()
        translated[0, 3] = 1
        for shape, affine, message in [
            ((3, 3, 4), AFFINE, "shape"),
            (SHAPE, np.diag([-2.0, -1.0, 1.0, 1.0]), "spacing"),
            (SHAPE, np.eye(4), "orientation"),
            (SHAPE, translated, "affine mismatch"),
        ]:
            with self.subTest(issue=message):
                save_volume(self.record.modalities["t2"], np.zeros(shape, dtype=np.int16), affine)
                with self.assertRaisesRegex(DatasetError, message):
                    load_patient(self.record, self.fixture.config)

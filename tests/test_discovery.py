from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import nibabel as nib
import numpy as np

from config import DatasetError, load_config
from dataset import discover_patients


REPO = Path(__file__).resolve().parents[1]
SHAPE = (2, 3, 4)
AFFINE = np.diag([-1.0, -1.0, 1.0, 1.0])


def save_volume(path, values, affine=AFFINE):
    image = nib.Nifti1Image(values, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


class Fixture:
    def __init__(self, test: TestCase):
        temp = TemporaryDirectory()
        test.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "dataset"
        self.config_file = self.root.parent / "fixture_config.py"
        self.config_file.write_text(
            "from dataclasses import replace\n"
            "from config import BRATS2020\n"
            "splits = {name: replace(split, expected_patients=1)\n"
            "          for name, split in BRATS2020.splits.items()}\n"
            f"CONFIG = replace(BRATS2020, splits=splits, shape={SHAPE!r})\n",
            encoding="utf-8",
        )
        self.config = load_config(self.config_file)

    def patient(self, number=1, split="training", suffix=".nii"):
        settings = self.config.splits[split]
        patient_id = f"{settings.patient_prefix}{number:03}"
        directory = self.root / settings.directory / patient_id
        directory.mkdir(parents=True)
        for index, modality in enumerate(self.config.modalities):
            save_volume(
                directory / f"{patient_id}_{modality}{suffix}",
                np.arange(24, dtype=np.int16).reshape(SHAPE) + index * 100,
            )
        if settings.labeled:
            mask_name = self.config.segmentation_overrides.get(patient_id, f"{patient_id}_seg{suffix}")
            labels = np.array([0, 1, 2, 4], dtype=np.uint8)
            save_volume(directory / mask_name, np.tile(labels, 6).reshape(SHAPE))
        return directory

    def records(self, split="training"):
        return discover_patients(self.root, self.config, split)


class DiscoveryTests(TestCase):
    def setUp(self):
        self.fixture = Fixture(self)

    def test_standard_compressed_and_deterministic(self):
        second = self.fixture.patient(2, suffix=".nii.gz")
        first = self.fixture.patient(1)
        (first.parent / "metadata.csv").touch()
        records = self.fixture.records()
        self.assertEqual([record.patient_id for record in records], [first.name, second.name])
        self.assertEqual(tuple(records[0].modalities), ("t1", "t1ce", "t2", "flair"))
        self.assertEqual(records[0].modalities["t1"], first / f"{first.name}_t1.nii")
        self.assertEqual(records[1].segmentation.name, f"{second.name}_seg.nii.gz")

    def test_override_requires_exact_filename_without_guessing(self):
        patient = self.fixture.patient(355)
        mask = patient / "W39_1998.09.19_Segm.nii"
        self.assertEqual(self.fixture.records()[0].segmentation, mask)
        mask.rename(patient / f"{patient.name}_seg.nii")
        with self.assertRaisesRegex(DatasetError, "missing segmentation.*W39"):
            self.fixture.records()

    def test_missing_and_duplicate_modalities(self):
        patient = self.fixture.patient()
        (patient / f"{patient.name}_t1.nii").unlink()
        (patient / f"{patient.name}_t2.nii.gz").touch()
        with self.assertRaisesRegex(DatasetError, "missing t1:.*ambiguous t2"):
            self.fixture.records()

    def test_ambiguous_segmentation_including_override(self):
        for number, name in [(1, "unknown_mask.nii.gz"), (355, "BraTS20_Training_355_seg.nii")]:
            with self.subTest(number=number):
                fixture = Fixture(self)
                (fixture.patient(number) / name).touch()
                with self.assertRaisesRegex(DatasetError, "ambiguous segmentation candidates"):
                    fixture.records()

    def test_validation_rejects_any_mask_candidate(self):
        patient = self.fixture.patient(split="validation")
        self.assertIsNone(self.fixture.records("validation")[0].segmentation)
        (patient / "unknown_mask.nii").touch()
        with self.assertRaisesRegex(DatasetError, "expected MRI only"):
            self.fixture.records("validation")

    def test_configuration_rejects_absolute_split_directory(self):
        path = self.fixture.config_file
        with path.open("a", encoding="utf-8") as file:
            file.write(
                "\nfrom pathlib import Path\n"
                f"splits['training'] = replace(splits['training'], directory=Path({str(self.fixture.root)!r}))\n"
                "CONFIG = replace(CONFIG, splits=splits)\n"
            )
        with self.assertRaisesRegex(DatasetError, "invalid settings for training"):
            load_config(path)

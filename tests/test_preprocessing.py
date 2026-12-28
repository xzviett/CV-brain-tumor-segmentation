import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from config import BRATS2020, EDA_PATIENTS, SPLIT_SEED, DatasetError
from dataset import PatientVolumes, VolumeMetadata, load_patient, split_patients
from preprocessing import (
    APPROVED_LABEL_CORRECTIONS, CropBox, foreground_crop, normalize_nonzero, preprocess_patient, restore_segmentation, summarize_training,
)
from test_discovery import AFFINE, Fixture, save_volume


TINY_SHAPE = (10, 5, 6)


def make_patient(mri, mask=None, *, affine=AFFINE, spacing=(1, 1, 1), orientation="LPS"):
    shape = mri.shape[1:]
    metadata = {
        name: VolumeMetadata(affine.copy(), spacing, orientation, shape, mri.dtype)
        for name in BRATS2020.modalities
    }
    if mask is not None:
        metadata["segmentation"] = VolumeMetadata(affine.copy(), spacing, orientation, shape, mask.dtype)
    return PatientVolumes(mri, mask, metadata)


class PreprocessingTests(TestCase):
    def test_split_is_deterministic_disjoint_and_preserves_previous_assignments(self):
        repository = Path(__file__).resolve().parents[1]
        path = repository / "results/01_dataset_exploration/brats-training-metadata.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        ids = [patient["patient_id"] for patient in report["patients"]]
        generated = split_patients(ids)
        self.assertEqual(generated, split_patients(reversed(ids)))
        self.assertEqual(SPLIT_SEED, 42)
        groups = list(map(set, generated.values()))
        self.assertEqual(list(map(len, groups)), [258, 55, 56])
        self.assertTrue(set(EDA_PATIENTS) <= groups[0])
        self.assertTrue({"BraTS20_Training_091", "BraTS20_Training_344"} <= groups[0])
        self.assertFalse((groups[0] & groups[1]) | (groups[0] & groups[2]) | (groups[1] & groups[2]))
        self.assertEqual(set.union(*groups), set(ids))
        canonical = json.dumps(generated, sort_keys=True, separators=(",", ":")).encode()
        # This fingerprint is from the verified split before the manifest was removed.
        self.assertEqual(hashlib.sha256(canonical).hexdigest(),
                         "c4fc94069a0e757a366658fab67613f29fd04ddaa245e289e9ec81453bfda470")
        cohort_90 = [*EDA_PATIENTS, *(f"BraTS20_Training_{n:03}" for n in range(2, 88))]
        self.assertEqual(tuple(map(len, split_patients(cohort_90).values())), (63, 13, 14))

    def test_split_rejects_official_validation_duplicates_and_missing_eda_patients(self):
        ids = [*EDA_PATIENTS, *(f"BraTS20_Training_{n:03}" for n in range(2, 6))]
        with self.assertRaisesRegex(DatasetError, "labeled"):
            split_patients([*ids[:-1], "BraTS20_Validation_001"])
        with self.assertRaisesRegex(DatasetError, "duplicates"):
            split_patients([*ids[:-1], ids[0]])
        with self.assertRaisesRegex(DatasetError, "Required EDA"):
            split_patients(ids[1:])
        with self.assertRaisesRegex(DatasetError, "cohort is too small"):
            split_patients(EDA_PATIENTS)

    def test_approved_training_corrections_change_only_exact_native_voxels(self):
        rows = []
        cases = (
            ("BraTS20_Training_091", (211, 184, 85), (2, 2, 1), 4, 4),
            ("BraTS20_Training_344", (238, 104, 56), (2, 3, 3), 1, 18),
        )
        for patient_id, native_start, extent, label, count in cases:
            with self.subTest(patient_id=patient_id):
                native_region = tuple(slice(i, i + size) for i, size in zip(native_start, extent))
                self.assertEqual(APPROVED_LABEL_CORRECTIONS[patient_id], (native_region, label, count))
                start, inside = (7, 2, 2), (1, 2, 2)
                region = tuple(slice(i, i + size) for i, size in zip(start, extent))
                mri = np.zeros((4, *TINY_SHAPE), dtype=np.float32)
                mri[(slice(None), *inside)] = (1, 2, 3, 4)
                mask = np.zeros(TINY_SHAPE, dtype=np.uint8)
                mask[inside] = 2
                approved = [tuple(np.add(start, offset)) for offset in np.ndindex(*extent)]
                for xyz in approved:
                    mask[xyz] = label
                patient = replace(make_patient(mri, mask), patient_id=patient_id)
                expected = np.zeros_like(mask)
                expected[inside] = 2
                mri.flags.writeable = mask.flags.writeable = False

                with patch.multiple("preprocessing", BRATS2020=replace(BRATS2020, shape=TINY_SHAPE),
                                    APPROVED_LABEL_CORRECTIONS={patient_id: (region, label, count)}):
                    result = preprocess_patient(patient_id, patient, split="training")
                rows.append(result.statistics)
                np.testing.assert_array_equal(result.corrected_segmentation, expected)
                np.testing.assert_array_equal(
                    restore_segmentation(result.volumes.segmentation, result.crop), expected,
                )
                self.assertEqual(np.count_nonzero(mask != expected), count)
                self.assertTrue(all(mask[xyz] == label for xyz in approved))
                self.assertEqual(result.statistics["segmentation_original"]["labels"][str(label)]["voxels"], count)
                self.assertEqual(result.statistics["segmentation_before"]["labels"][str(label)]["voxels"], 0)
                self.assertEqual(result.statistics["corrected_voxels_by_label"][str(label)], count)
        summary = summarize_training(rows)
        self.assertEqual(summary["cleaned_patient_ids"], [case[0] for case in cases])
        self.assertEqual(summary["corrected_voxels_by_label"], {"1": 18, "2": 0, "4": 4})
        self.assertEqual(summary["crop_discarded_by_label"], {"1": 0, "2": 0, "4": 0})

    def test_cleaning_is_training_only_and_leaves_other_patients_alone(self):
        patient_id = "BraTS20_Training_091"
        mri = np.zeros((4, *TINY_SHAPE), dtype=np.float32)
        mask = np.zeros(TINY_SHAPE, dtype=np.uint8)
        mri[:, 1, 2, 2] = 1
        mask[7:9, 2:4, 2] = 4
        patient = replace(make_patient(mri, mask), patient_id=patient_id)
        other = replace(patient, patient_id="BraTS20_Training_092")
        for record, split in ((patient, "validation"), (patient, "testing"), (patient, None), (other, "training")):
            with self.subTest(patient=record.patient_id, split=split):
                if split in ("validation", "testing"):
                    held_out = preprocess_patient(record.patient_id, record, split=split)
                    empty = replace(make_patient(mri, np.zeros_like(mask)), patient_id=record.patient_id)
                    no_tumor = preprocess_patient(record.patient_id, empty, split=split)
                    self.assertEqual(held_out.crop.shape, TINY_SHAPE)
                    self.assertEqual(held_out.crop, no_tumor.crop)
                    np.testing.assert_array_equal(held_out.volumes.mri, no_tumor.volumes.mri)
                    self.assertEqual(held_out.statistics["held_out_mri_crop_discarded_by_label"],
                                     {"1": 0, "2": 0, "4": 4})
                    self.assertEqual(no_tumor.statistics["held_out_mri_crop_discarded_by_label"],
                                     {"1": 0, "2": 0, "4": 0})
                    np.testing.assert_array_equal(held_out.volumes.segmentation, mask)
                else:
                    with self.assertRaisesRegex(DatasetError, "crop would discard tumor voxels"):
                        preprocess_patient(record.patient_id, record, split=split)
                result = preprocess_patient(record.patient_id, record, margin=7, split=split)
                self.assertIsNone(result.corrected_segmentation)
                self.assertEqual(result.statistics["corrected_voxels_by_label"], {"1": 0, "2": 0, "4": 0})
                np.testing.assert_array_equal(restore_segmentation(result.volumes.segmentation, result.crop), mask)
        self.assertEqual(np.count_nonzero(mask == 4), 4)

    @patch.multiple(
        "preprocessing", BRATS2020=replace(BRATS2020, shape=TINY_SHAPE),
        APPROVED_LABEL_CORRECTIONS={
            "BraTS20_Training_091": ((slice(7, 9), slice(2, 4), slice(2, 3)), 4, 4),
        },
    )
    def test_approved_correction_rejects_identity_geometry_margin_and_changed_evidence(self):
        patient_id = "BraTS20_Training_091"
        mri = np.zeros((4, *TINY_SHAPE), dtype=np.float32)
        mask = np.zeros(TINY_SHAPE, dtype=np.uint8)
        mri[:, 1, 2, 2] = 1
        mask[7:9, 2:4, 2] = 4
        patient = replace(make_patient(mri, mask), patient_id=patient_id)
        for record in (replace(patient, patient_id=None), replace(patient, patient_id="BraTS20_Training_092")):
            with self.assertRaisesRegex(DatasetError, "identity"):
                preprocess_patient(patient_id, record, split="training")
        wrong_shape = replace(make_patient(mri[:, :, :, :-1], mask[:, :, :-1]), patient_id=patient_id)
        with self.assertRaisesRegex(DatasetError, "original BraTS2020 geometry"):
            preprocess_patient(patient_id, wrong_shape, split="training")
        with self.assertRaisesRegex(DatasetError, "margin 5"):
            preprocess_patient(patient_id, patient, margin=6, split="training")

        mask[7, 2, 2] = 2
        with self.assertRaisesRegex(DatasetError, "original label 4"):
            preprocess_patient(patient_id, patient, split="training")
        self.assertEqual(mask[7, 2, 2], 2)
        mask[7, 2, 2] = 4
        mri[3, 7, 2, 2] = -1
        with self.assertRaisesRegex(DatasetError, "zero intensity across all four"):
            preprocess_patient(patient_id, patient, split="training")
        mri[3, 7, 2, 2] = 0
        mri[0, 2, 2, 2] = 1
        with self.assertRaisesRegex(DatasetError, "outside the MRI-derived crop"):
            preprocess_patient(patient_id, patient, split="training")
        mri[0, 2, 2, 2] = 0

        mask[9, 2, 2] = 1
        with self.assertRaisesRegex(DatasetError, "crop would discard tumor voxels.*'1': 1"):
            preprocess_patient(patient_id, patient, split="training")
        self.assertEqual(np.count_nonzero(mask == 4), 4)
        self.assertEqual(mask[9, 2, 2], 1)

    def test_foreground_union_dynamic_shapes_and_margin_clipping(self):
        for shape in ((8, 9, 10), (11, 10, 13)):
            with self.subTest(shape=shape):
                mri = np.zeros((4, *shape), np.float32)
                mri[0, 0, 2, 3] = -2
                mri[3, shape[0] - 1, 4, 6] = 7
                crop = foreground_crop(mri, margin=0)
                self.assertEqual(crop.start, (0, 2, 3))
                self.assertEqual(crop.stop, (shape[0], 5, 7))
                self.assertEqual(crop.shape, (shape[0], 3, 4))
                expanded = foreground_crop(mri, margin=3)
                self.assertEqual(expanded.start, (0, 0, 0))
                self.assertEqual(expanded.stop, (shape[0], 8, 10))
                self.assertEqual(np.count_nonzero(mri[(slice(None), *crop.slices)]), 2)
        self.assertEqual(foreground_crop(mri).stop, (shape[0], 10, 12))

    def test_invalid_and_empty_mri_inputs(self):
        empty = np.zeros((4, 3, 4, 5), np.float32)
        with self.assertRaisesRegex(DatasetError, "no foreground"):
            foreground_crop(empty)
        for invalid in (empty.astype(np.float64), empty[:3], empty[..., :0]):
            with self.assertRaisesRegex(DatasetError, "float32 MRI"):
                foreground_crop(invalid)
        for margin in (-1, 1.5, True):
            with self.assertRaisesRegex(DatasetError, "nonnegative integer"):
                foreground_crop(empty, margin=margin)
        for value in (np.nan, np.inf, -np.inf):
            invalid = empty.copy()
            invalid[2, 0, 0, 0] = value
            with self.assertRaisesRegex(DatasetError, "non-finite"):
                foreground_crop(invalid)
            with self.assertRaisesRegex(DatasetError, "non-finite"):
                normalize_nonzero(invalid[2])

    def test_z_score_uses_the_original_mask_for_post_statistics(self):
        channel = np.array([0, -0.0, 10, 12, 14, 0], np.float32).reshape(1, 2, 3)
        original = channel.copy()
        normalized, stats = normalize_nonzero(channel)
        mask = original != 0
        expected = (original[mask].astype(np.float64) - 12) / np.sqrt(8 / 3)
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_allclose(normalized[mask], expected)
        np.testing.assert_array_equal(normalized[~mask].view(np.uint32), original[~mask].view(np.uint32))
        np.testing.assert_array_equal(channel, original)
        self.assertEqual(stats["foreground_voxels"], 3)
        self.assertEqual(stats["before"]["mean"], 12)
        self.assertAlmostEqual(stats["before"]["std"], np.sqrt(8 / 3))
        self.assertAlmostEqual(stats["after"]["mean"], 0)
        self.assertAlmostEqual(stats["after"]["std"], 1)
        self.assertEqual(np.count_nonzero(normalized), 2)

    def test_empty_constant_near_constant_and_large_offset_modalities(self):
        mri = np.zeros((4, 1, 1, 4), dtype=np.float32)
        mri[0, 0, 0] = [100_000_000, 100_000_008, 100_000_016, 0]
        mri[1, 0, 0, :2] = 5
        mri[2, 0, 0, :2] = (1, 1.0000001)
        result = preprocess_patient("example", make_patient(mri), margin=0)
        stats = result.statistics["normalization"]
        self.assertEqual(stats["t1"]["before"]["mean"], 100_000_008)
        self.assertAlmostEqual(stats["t1"]["after"]["std"], 1)
        for name in ("t1ce", "t2"):
            self.assertEqual(stats[name]["status"], "near_constant")
            self.assertEqual(stats[name]["after"], {"mean": 0.0, "std": 0.0})
        self.assertEqual(stats["flair"]["status"], "empty")
        self.assertIsNone(stats["flair"]["after"]["mean"])
        self.assertEqual(len(result.statistics["warnings"]), 3)
        self.assertIsNone(result.volumes.segmentation)
        self.assertIsNone(result.statistics["segmentation_before"])
        self.assertTrue(np.isfinite(result.volumes.mri).all())
        limit = np.finfo(np.float32).max
        extreme = np.array([limit, -limit, 0], dtype=np.float32).reshape(1, 1, 3)
        normalized, stats = normalize_nonzero(extreme)
        np.testing.assert_array_equal(normalized.ravel(), [1, -1, 0])
        self.assertEqual(stats["after"]["std"], 1)

    def test_labels_alignment_affine_counts_and_restore_from_nifti(self):
        fixture = Fixture(self)
        spacing = (2, 3, 4)
        affine = np.diag([-2.0, -3.0, 4.0, 1.0])
        affine[:3, 3] = (11, 22, -33)
        shape = (10, 11, 12)
        fixture.patient(355, suffix=".nii.gz")
        record = fixture.records()[0]
        mri = np.zeros((4, *shape), np.float32)
        locations = ((2, 3, 4), (3, 4, 5), (4, 6, 5))
        mask = np.zeros(shape, np.uint8)
        for label, location in zip((1, 2, 4), locations):
            mri[(slice(None), *location)] = label
            mask[location] = label
        for name, channel in zip(fixture.config.modalities, mri):
            save_volume(record.modalities[name], channel, affine)
        save_volume(record.segmentation, mask, affine)
        patient = load_patient(record, replace(fixture.config, shape=shape, spacing=spacing))
        patient.metadata["segmentation"] = replace(
            patient.metadata["segmentation"], spacing=tuple(np.float32(spacing)),
        )
        result = preprocess_patient(record.patient_id, patient, margin=0)
        crop = result.crop
        self.assertEqual((crop.start, crop.stop, crop.shape), ((2, 3, 4), (5, 7, 6), (3, 4, 2)))
        np.testing.assert_array_equal(result.volumes.segmentation, mask[crop.slices])
        np.testing.assert_array_equal(restore_segmentation(result.volumes.segmentation, crop), mask)
        self.assertFalse(np.shares_memory(result.volumes.mri, patient.mri))
        self.assertFalse(np.shares_memory(result.volumes.segmentation, patient.segmentation))
        for label, location in zip((1, 2, 4), locations):
            local = tuple(p - offset for p, offset in zip(location, crop.start))
            self.assertEqual(result.volumes.segmentation[local], label)
            np.testing.assert_allclose(result.volumes.mri[(slice(None), *local)],
                                       (label - 7 / 3) / np.std([1, 2, 4]))
            for meta in result.volumes.metadata.values():
                np.testing.assert_allclose(meta.affine @ [*local, 1], affine @ [*location, 1])
        np.testing.assert_array_equal(patient.mri, mri)
        np.testing.assert_array_equal(patient.segmentation, mask)
        np.testing.assert_array_equal(patient.metadata["t1"].affine, affine)
        stats = result.statistics
        json.dumps(stats, allow_nan=False)
        self.assertEqual(stats["patient_id"], record.patient_id)
        self.assertEqual(stats["original_voxels"], 1320)
        self.assertEqual(stats["cropped_voxels"], 24)
        self.assertEqual(stats["original_mri_bytes"], 1320 * 16)
        self.assertEqual(stats["cropped_mri_bytes"], 24 * 16)
        self.assertAlmostEqual(stats["voxel_reduction_percent"], 100 * (1 - 24 / 1320))
        for stage, background in (("segmentation_before", 1317), ("segmentation_after", 21)):
            seg = stats[stage]
            self.assertEqual([seg["labels"][str(label)]["voxels"] for label in (0, 1, 2, 4)],
                             [background, 1, 1, 1])
            self.assertEqual(seg["background_to_tumor"], background / 3)
            self.assertEqual(seg["tumor_positive_axial_slices"], 2)
            self.assertEqual(seg["regions"]["WT"]["voxels"], 3)
            self.assertAlmostEqual(seg["regions"]["WT"]["cm3"], 0.072)
            self.assertEqual(seg["regions"]["TC"]["voxels"], 2)
            self.assertEqual(seg["regions"]["ET"]["voxels"], 1)
        aggregate = summarize_training([stats, stats], [{"patient_id": "failed"}])
        self.assertEqual((aggregate["patients_succeeded"], aggregate["patients_failed"]), (2, 1))
        self.assertEqual(aggregate["cropped_shape_frequencies"], {"3x4x2": 2})
        self.assertEqual(aggregate["original_shape_frequencies"], {"10x11x12": 2})
        normalized = aggregate["normalization"]["t1"]
        self.assertEqual(normalized["status_counts"], {"normalized": 2})
        self.assertEqual(normalized["foreground_voxels"], 6)
        self.assertAlmostEqual(normalized["median_patient_before"]["mean"], 7 / 3)
        self.assertAlmostEqual(normalized["median_patient_after"]["std"], 1)
        self.assertEqual(aggregate["segmentation_after"]["label_voxels"]["4"], 2)
        self.assertAlmostEqual(aggregate["segmentation_before"]["regions"]["WT"]["cm3"], 0.144)
        self.assertAlmostEqual(aggregate["voxel_reduction_percent"], stats["voxel_reduction_percent"])

    def test_rejects_tumor_outside_crop_invalid_labels_and_misaligned_metadata(self):
        mri = np.zeros((4, 7, 7, 7), np.float32)
        mri[:, 3, 3, 3] = 1
        mask = np.zeros(mri.shape[1:], np.uint8)
        for label in (1, 2, 4):
            with self.subTest(label=label):
                for other, x in zip((1, 2, 4), range(2, 5)):
                    mask[x, 3, 3] = other if other != label else 0
                mask[0, 3, 3] = label
                with self.assertRaisesRegex(DatasetError, rf"discard tumor voxels.*'{label}': 1"):
                    preprocess_patient("outside", make_patient(mri, mask), margin=1)
        self.assertEqual(preprocess_patient("inside", make_patient(mri, mask), margin=3).crop.start, (0, 0, 0))
        mask[0, 3, 3] = 3
        with self.assertRaisesRegex(DatasetError, "unknown BraTS labels"):
            preprocess_patient("bad-label", make_patient(mri, mask))
        with self.assertRaisesRegex(DatasetError, "spatial shape"):
            preprocess_patient("bad-shape", make_patient(mri, mask[:-1]))
        patient = make_patient(mri)
        shifted = AFFINE.copy()
        shifted[0, 3] = 1
        patient.metadata["t2"] = replace(patient.metadata["t2"], affine=shifted)
        with self.assertRaisesRegex(DatasetError, "affine differs"):
            preprocess_patient("bad-affine", patient)
        patient.metadata["t2"] = replace(patient.metadata["t2"], affine=AFFINE, spacing=(0, 1, 1))
        with self.assertRaisesRegex(DatasetError, "invalid spacing"):
            preprocess_patient("bad-spacing", patient)

    def test_restore_unlabeled_prediction_and_validate_metadata(self):
        fixture = Fixture(self)
        fixture.patient(split="validation")
        record = fixture.records("validation")[0]
        patient = load_patient(record, fixture.config)
        result = preprocess_patient(record.patient_id, patient, margin=0)
        self.assertEqual(result.crop.shape, patient.mri.shape[1:])
        self.assertIsNone(result.volumes.segmentation)
        crop = CropBox([3, 4, 5], [1, 2, 3], [2, 3, 4])
        prediction = np.full((1, 1, 1), 4, dtype=np.int32)
        restored = restore_segmentation(prediction, crop)
        self.assertEqual(restored.dtype, prediction.dtype)
        self.assertEqual(restored[1, 2, 3], 4)
        self.assertEqual(np.count_nonzero(restored), 1)
        for coordinates in ((-1, 0, 0), (1, 2), (2, 3, 4), (True, 2, 3)):
            with self.assertRaisesRegex(DatasetError, "crop box"):
                CropBox((3, 4, 5), coordinates, (2, 3, 4))
        for invalid in (prediction.astype(float), prediction[:, :, :0]):
            with self.assertRaisesRegex(DatasetError, "cropped shape"):
                restore_segmentation(invalid, crop)
        with self.assertRaisesRegex(DatasetError, "invalid BraTS labels"):
            restore_segmentation(prediction - 1, crop)

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from baseline import evaluate_best, patient_metrics, segmentation_loss, train
from config import BRATS2020, SPLIT_SEED, DatasetError
from dataloader import (
    LAYOUT, AxialSlices, LABELED_IDS, _verify_remote, export_split, pad_slices,
    prepare_kaggle_caches, sha256, validate_cache,
)
from dataset import PatientRecord
from models.unet import UNet2D
from preprocessing import DEFAULT_MARGIN, MIN_STD


class BaselineTests(TestCase):
    def test_mmap_slice_encoding_padding_and_checksum(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            patient = "BraTS20_Training_001"
            files = {}
            arrays = {
                "mri": np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2),
                "mask": np.array([[[0, 1], [2, 4]]], dtype=np.uint8),
            }
            for role, values in arrays.items():
                path = folder / f"{patient}_{role}.npy"
                np.save(path, values, allow_pickle=False)
                files[role] = {"shape": list(values.shape), "dtype": values.dtype.name,
                               "bytes": path.stat().st_size, "sha256": sha256(path)}
            manifest = {
                "schema": 1, "split": "training", "source": BRATS2020.source, "git_commit": "a" * 40,
                "preprocessing": {
                    "split_seed": SPLIT_SEED, "margin": DEFAULT_MARGIN, "min_std": MIN_STD,
                    "modalities": list(BRATS2020.modalities), "labels": list(BRATS2020.labels),
                    "native_shape": [2, 2, 1], "layout": LAYOUT,
                },
                "patients": {patient: {
                    "original_shape": [2, 2, 1], "original_affine": np.eye(4).tolist(),
                    "crop_start": [0, 0, 0], "crop_stop": [2, 2, 1],
                    "corrected_voxels_by_label": {"1": 0, "2": 0, "4": 0},
                    "held_out_mri_crop_discarded_by_label": None, "files": files,
                }},
            }
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertLess(sum(path.stat().st_size for path in folder.iterdir()), 4096)
            verified = validate_cache(folder, expected_split="training", verify_hashes=True)
            slices = AxialSlices(folder, verified)
            self.assertEqual(len(slices), 1)
            image, target = slices[0]
            self.assertEqual(image.dtype, torch.float32)
            self.assertTrue(image.is_contiguous())
            torch.testing.assert_close(image, torch.from_numpy(arrays["mri"][0]))
            torch.testing.assert_close(target, torch.tensor([[0, 1], [2, 3]], dtype=torch.int64))
            with self.assertRaisesRegex(DatasetError, "exceeds fixed input"):
                pad_slices([(image, target)], shape=(1, 1))
            padded, labels = pad_slices([(image, target)], shape=(3, 4))
            self.assertEqual(tuple(padded.shape), (1, 4, 3, 4))
            self.assertEqual(tuple(labels.shape), (1, 3, 4))
            self.assertFalse(padded[..., 2:, :].any() or padded[..., 2:].any())
            self.assertFalse(labels[..., 2:, :].any() or labels[..., 2:].any())

            with (folder / f"{patient}_mri.npy").open("r+b") as file:
                file.seek(-1, 2)
                last = file.read(1)
                file.seek(-1, 2)
                file.write(bytes([last[0] ^ 1]))
            with self.assertRaisesRegex(DatasetError, "cache validation failed"):
                validate_cache(folder, expected_split="training", verify_hashes=True)

    def test_tiny_cpu_forward_and_backward(self):
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            model = UNet2D(channels=(2, 4, 8, 16))
            images = torch.ones(2, 4, 16, 16)
            targets = torch.zeros((2, 16, 16), dtype=torch.int64)
            targets[:, 4:8, 4:8] = 3
            logits = model(images)
            self.assertEqual(tuple(logits.shape), tuple(images.shape))
            loss = segmentation_loss(logits, targets)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(model.projection.weight.grad).all())
        finally:
            torch.set_num_threads(threads)

    @patch("dataloader.sys.platform", "win32")
    def test_experiment_entry_points_reject_local_execution(self):
        with self.assertRaisesRegex(DatasetError, "on Kaggle"):
            export_split(None, [], "training", "")
        with self.assertRaisesRegex(DatasetError, "on Kaggle"):
            prepare_kaggle_caches([], "", "")
        with self.assertRaisesRegex(DatasetError, "on Kaggle"):
            train({}, {}, None, settings={}, device="cpu")
        with self.assertRaisesRegex(DatasetError, "on Kaggle"):
            evaluate_best(None, {}, {}, "testing", device="cpu")

    def test_kaggle_training_rejects_missing_cuda_before_loading_or_writing(self):
        with patch("baseline.require_kaggle"), patch("baseline.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(DatasetError, "Enable a GPU"):
                train({}, {}, None, settings={}, device="cuda")

    def test_metric_spacing_and_empty_region_policy(self):
        prediction, reference = np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8)
        prediction[1, 1, 1] = 1
        reference[2, 1, 1] = 4
        scores = patient_metrics(prediction, reference, (2, 1, 1), hd95=True)
        self.assertEqual(scores["dice_WT"], 0)
        self.assertEqual(scores["hd95_WT_mm"], 2)
        self.assertIsNone(scores["hd95_ET_mm"])
        self.assertEqual(patient_metrics(reference, reference, (2, 1, 1), hd95=True)["hd95_ET_mm"], 0)

    def test_remote_verification_pins_version_and_rejects_bad_bytes(self):
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            local = directory / "manifest.json"
            local.write_bytes(b"manifest")
            manifest = {"patients": {}}
            ref = "owner/cache"

            def cli(token, action, *arguments):
                if action == "status":
                    return '{"status":"ready","current_version_number":3}'
                self.assertEqual(arguments[:3], ("owner/cache/3", "-f", "manifest.json"))
                copyfile(local, Path(arguments[-1]) / local.name)

            with patch("dataloader._kaggle", side_effect=cli):
                _verify_remote(directory, manifest, ref, "test")

            def corrupt_cli(token, action, *arguments):
                result = cli(token, action, *arguments)
                if action == "download":
                    (Path(arguments[-1]) / local.name).write_bytes(b"corrupt")
                return result

            with patch("dataloader._kaggle", side_effect=corrupt_cli):
                with self.assertRaisesRegex(DatasetError, "mismatched remote file"):
                    _verify_remote(directory, manifest, ref, "test")
            self.assertEqual(list(directory.iterdir()), [local])

    def test_manifest_accepts_full_git_object_ids(self):
        manifest = {
            "schema": 1, "split": "training", "source": BRATS2020.source,
            "preprocessing": {
                "split_seed": SPLIT_SEED, "margin": DEFAULT_MARGIN, "min_std": MIN_STD,
                "modalities": list(BRATS2020.modalities), "labels": list(BRATS2020.labels), "layout": LAYOUT,
            },
            "patients": {"invalid-patient-id": {}},
        }
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            path = directory / "manifest.json"
            for revision, error in (
                ("a" * 40, "invalid patient ID"), ("b" * 64, "invalid patient ID"),
                ("a" * 39, "unsupported cache manifest"), ("a" * 41, "unsupported cache manifest"),
                ("a" * 63, "unsupported cache manifest"), ("a" * 65, "unsupported cache manifest"),
                ("g" * 64, "unsupported cache manifest"), ("a" * 64 + "\n", "unsupported cache manifest"),
                (None, "unsupported cache manifest"),
            ):
                with self.subTest(revision=revision):
                    manifest["git_commit"] = revision
                    path.write_text(json.dumps(manifest), encoding="utf-8")
                    with self.assertRaisesRegex(DatasetError, error):
                        validate_cache(directory, expected_split="training")

    def test_export_preflight_precedes_directory_creation_and_cleans_empty_attempts(self):
        records = [PatientRecord(pid, {}, None) for pid in sorted(LABELED_IDS)]
        with TemporaryDirectory() as scratch:
            work = Path(scratch)
            old_empty = work / "brats-export-training-stale"
            old_empty.mkdir()
            with (patch("dataloader.require_kaggle"),
                  patch("dataloader.KAGGLE_WORK", work),
                  patch("dataloader.export_split", side_effect=DatasetError("mock export failed")) as export):
                with self.assertRaisesRegex(DatasetError, "full SHA-1 or SHA-256"):
                    prepare_kaggle_caches(records, "a" * 63, "mock")
                export.assert_not_called()
                self.assertEqual(list(work.iterdir()), [old_empty])

                for revision in ("a" * 40, "b" * 64):
                    with self.subTest(revision=revision):
                        with self.assertRaisesRegex(DatasetError, "mock export failed"):
                            prepare_kaggle_caches(records, revision, "mock")
                        self.assertEqual(export.call_args.args[-1], revision)
                        self.assertEqual(list(work.iterdir()), [])
                old_empty.mkdir()
                retained = old_empty / "partial"
                retained.touch()
                with self.assertRaisesRegex(DatasetError, "previous export remains"):
                    prepare_kaggle_caches(records, "b" * 64, "mock")
                self.assertTrue(retained.is_file())
                self.assertEqual(export.call_count, 2)

    def test_private_upload_preserves_export_on_failure_and_cleans_after_verification(self):
        records = [PatientRecord(pid, {}, None) for pid in sorted(LABELED_IDS)]

        def export(directory, records, split, revision):
            (directory / "manifest.json").write_text("{}", encoding="utf-8")
            return {"patients": {}}

        for error in (DatasetError("remote checksum mismatch"), None):
            with self.subTest(error=error), TemporaryDirectory() as scratch:
                root = Path(scratch)
                unrelated = root / "unrelated"
                unrelated.mkdir()
                with (patch("dataloader.require_kaggle"),
                      patch("dataloader.KAGGLE_WORK", root),
                      patch("dataloader.export_split", side_effect=export) as exported,
                      patch("dataloader._kaggle") as cli,
                      patch("dataloader._verify_remote", side_effect=error) as verified):
                    with self.assertRaisesRegex(DatasetError, "API token"):
                        prepare_kaggle_caches(records, "a" * 40, "")
                    exported.assert_not_called()
                    cli.assert_not_called()
                    args = (records, "a" * 40, "mock")
                    if error:
                        with self.assertRaisesRegex(DatasetError, "remote checksum mismatch"):
                            prepare_kaggle_caches(*args)
                        self.assertEqual(exported.call_count, 1)
                        export_path, = root.glob("brats-export-*")
                        self.assertTrue((export_path / "manifest.json").is_file())
                    else:
                        prepare_kaggle_caches(*args)
                        self.assertEqual(exported.call_count, 3)
                        self.assertEqual(list(root.iterdir()), [unrelated])
                    self.assertEqual(cli.call_count, verified.call_count)
                    for call in cli.call_args_list:
                        self.assertEqual(call.args[1], "create")
                        self.assertNotIn("--public", call.args)

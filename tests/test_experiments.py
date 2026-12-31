from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from baseline import (configure_training_epoch, cuda_devices, evaluate, faster_parallel, global_batch_loss,
                      predict_patient, replica_statistics, segmentation_loss, write_report)
from dataloader import PATCH_SAMPLES, PatientPatches, VolumePatches
from experiments import settings_for
from models.segmentation import MODELS, build_model, padded_shape


class ExperimentTests(TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def test_global_loss_and_gradients_match_single_gpu_for_unequal_shards(self):
        logits = torch.randn(3, 4, 3, 2, requires_grad=True)
        targets = torch.tensor([0, 1, 2]).view(3, 1, 1).expand(3, 3, 2)
        expected = segmentation_loss(logits, targets)
        expected_grad, = torch.autograd.grad(expected, logits)
        statistics = torch.cat([replica_statistics(logits[:2], targets[:2]),
                                replica_statistics(logits[2:], targets[2:])])
        actual = global_batch_loss(statistics)
        actual_grad, = torch.autograd.grad(actual, logits)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-5)

    def test_device_detection_and_conservative_parallel_selection(self):
        with patch("baseline.torch.cuda.device_count", return_value=1):
            self.assertEqual(cuda_devices("cuda:0"), (0,))
        with patch("baseline.torch.cuda.device_count", return_value=2):
            self.assertEqual(cuda_devices("cuda:0"), (0, 1))
        self.assertFalse(faster_parallel([1, 1, 1], [0.98, 1, 1]))
        self.assertTrue(faster_parallel([1, 1, 1], [0.7, 0.8, 0.9]))

    def test_patch_schedule_has_eight_unique_slots_per_patient_and_keeps_tumor_free_cases(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            patients = {f"p{i}": {} for i in range(3)}
            for i, pid in enumerate(patients, 1):
                np.save(root / f"{pid}_mri.npy", np.full((2, 4, 4, 4), i, dtype=np.float32))
                labels = np.zeros((2, 4, 4), dtype=np.uint8)
                if i < 3:
                    labels[1, 2, 2] = 4
                np.save(root / f"{pid}_mask.npy", labels)
            patches = PatientPatches(root, {"patients": patients}, (1, 1, 1), 42)
            rng = torch.get_rng_state()
            self.addCleanup(torch.set_rng_state, rng)
            options = {"seed": 42, "samples_per_epoch": 24}
            first, repeated, second = [], [], []
            with patch("baseline.PATCH_SAMPLES", 24):
                for order, epoch in ((first, 1), (repeated, 1), (second, 2)):
                    configure_training_epoch(None, order, options, epoch)
            self.assertEqual(first, repeated)
            self.assertEqual(set(first), set(range(24)))
            self.assertEqual(set(second), set(range(24, 48)))
            for order in (first, second):
                count, foreground = {}, {}
                for index in order:
                    images, labels = patches[index]
                    patient = int(images[0, 0, 0, 0])
                    count[patient] = count.get(patient, 0) + 1
                    foreground[patient] = foreground.get(patient, 0) + int(labels[0, 0, 0] == 3)
                self.assertEqual(count, {1: 8, 2: 8, 3: 8})
                self.assertEqual(foreground, {1: 4, 2: 4, 3: 0})

    def test_validation_shards_odd_cohort_once_and_aggregates_in_manifest_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            patients = {}
            for i in range(5):
                patient = f"p{i}"
                np.save(root / f"{patient}_mask.npy", np.full((1, 1, 1), 4 if i % 2 else 0, dtype=np.uint8))
                patients[patient] = {"original_shape": (1, 1, 1), "crop_start": (0, 0, 0), "crop_stop": (1, 1, 1)}
            first, second = torch.nn.Identity(), torch.nn.Identity()
            with (patch("baseline.require_kaggle"),
                  patch("baseline.predict_patient", return_value=np.zeros((1, 1, 1), dtype=np.uint8)) as predict):
                report = evaluate(first, root, {"split": "validation", "patients": patients}, device="cpu",
                                  batch_size=1, shape=(1, 1), hd95=False, replica=(second, "cpu"),
                                  preview_slices={"p3": 0})
            self.assertEqual([row["patient_id"] for row in report["patients"]], list(patients))
            self.assertEqual(predict.call_count, 5)
            self.assertEqual({call.args[2] for call in predict.call_args_list if call.args[0] is second}, {"p1", "p3"})
            self.assertEqual(report["summary"]["mean_dice"]["mean"], 0.6)
            self.assertEqual(report["previews"]["p3"], {"z": 0, "shape": [1, 1], "labels": [0], "lengths": [1]})
            self.assertNotIn("preview", report["patients"][3])

    def test_seven_architecture_contracts(self):
        from monai.networks.nets import SwinUNETR

        tiny = {"channels": (2, 4, 8, 16), "width": 12, "window": 2,
                "encoder": "resnet18", "decoder_channels": 16}

        def tiny_monai(**kwargs):
            return SwinUNETR(**kwargs, depths=(1, 1, 1, 1), norm_name=("group", {"num_groups": 1}))

        self.assertEqual(len(MODELS), 7)
        with patch("monai.networks.nets.SwinUNETR", side_effect=tiny_monai):
            for mid, original in MODELS.items():
                with self.subTest(model=mid):
                    spec = {**original, **tiny}
                    shape = (32, 32) if spec["dim"] == 2 else ((32, 32, 32) if mid == "swinunetr3d" else (16, 16, 16))
                    model = build_model(mid, spec).eval()
                    with torch.inference_mode():
                        logits = model(torch.ones((1, 4, *shape)))
                    self.assertEqual(tuple(logits.shape), (1, 4, *shape))
                    self.assertTrue(torch.isfinite(logits).all())
                    del model, logits
        spec = {**MODELS["unetpp3d"], "channels": (2, 4, 8)}
        a = build_model("unetpp3d", spec)
        b = build_model("unetpp3d", spec)
        self.assertNotEqual(next(a.parameters()).data_ptr(), next(b.parameters()).data_ptr())
        self.assertIn("0_2", a.decode)

    def test_dice_keeps_2d_formula_and_backpropagates_in_3d(self):
        logits = torch.randn((2, 4, 3, 5), requires_grad=True)
        target = torch.arange(30).reshape(2, 3, 5) % 4
        p = logits.softmax(1)[:, 1:]
        y = torch.nn.functional.one_hot(target, 4).movedim(-1, 1)[:, 1:]
        dice = 1 - ((2 * (p * y).sum((0, 2, 3)) + 1e-6)
                    / (p.sum((0, 2, 3)) + y.sum((0, 2, 3)) + 1e-6)).mean()
        reference = 0.5 * (dice + torch.nn.functional.cross_entropy(logits, target))
        torch.testing.assert_close(segmentation_loss(logits, target), reference)
        actual = segmentation_loss(logits[:, :, None], target[:, None])
        torch.testing.assert_close(actual, reference)
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_reproducible_patch_and_native_sliding_prediction(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            mask = np.zeros((2, 4, 4), np.uint8)
            mask[1, 2, 3] = 4
            mri = np.ones((2, 4, 4, 4), np.float32)
            np.save(root / "p_mri.npy", mri)
            np.save(root / "p_mask.npy", mask)
            sampler = VolumePatches(root, {"patients": {"p": {}}}, (3, 5, 5), 42)
            a, b = sampler[0]
            other_a, other_b = sampler[0]
            torch.testing.assert_close(a, other_a)
            torch.testing.assert_close(b, other_b)
            self.assertEqual(tuple(a.shape), (4, 3, 5, 5))
            self.assertEqual(int(b[1, 2, 3]), 3)
            self.assertFalse(a[:, 2].any())
            self.assertEqual(tuple(sampler[1][1].shape), (3, 5, 5))

            def logits(x):
                out = torch.zeros_like(x)
                out[:, 3] = 1
                return out

            with patch("baseline.require_kaggle"):
                restored = predict_patient(logits, root, "p",
                                           {"original_shape": (5, 5, 3), "crop_start": (1, 1, 1),
                                            "crop_stop": (5, 5, 3)},
                                           device="cpu", batch_size=1, shape=(4, 4),
                                           spec={"dim": 3, "patch": (2, 3, 3)})
                restored_2d = predict_patient(logits, root, "p",
                                              {"original_shape": (5, 5, 3), "crop_start": (1, 1, 1),
                                               "crop_stop": (5, 5, 3)},
                                              device="cpu", batch_size=1, shape=(5, 6),
                                              spec={"dim": 2, "multiple": 4})
                batched_2d = predict_patient(logits, root, "p",
                                             {"original_shape": (5, 5, 3), "crop_start": (1, 1, 1),
                                              "crop_stop": (5, 5, 3)},
                                             device="cpu", batch_size=2, shape=(5, 6),
                                             spec={"dim": 2, "multiple": 4})
            self.assertEqual(restored.shape, (5, 5, 3))
            np.testing.assert_array_equal(restored_2d, restored)
            np.testing.assert_array_equal(batched_2d, restored_2d)
            self.assertTrue(np.all(restored[1:, 1:, 1:] == 4))
            self.assertFalse(restored[:, :, 0].any())


    def test_common_defaults_and_explicit_overrides(self):
        self.assertEqual(padded_shape((176, 208), 32, (176, 208)), (192, 224))
        for mid, spec in MODELS.items():
            settings = settings_for(mid)
            self.assertEqual((settings["epochs"], settings["workers"], settings["seed"]), (20, 8, 42))
            self.assertEqual(settings["batch_size"], spec["batch_size"])
            self.assertEqual(settings["samples_per_epoch"], PATCH_SAMPLES if spec["dim"] == 3 else None)
        self.assertEqual(settings_for("unet2d", override={"workers": 2})["workers"], 2)

    def test_incremental_csv_report(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_report(root, "tiny", {"epoch": 1}, [{"epoch": 1}])
            write_report(root, "tiny", {"epoch": 2}, [{"epoch": 1}, {"epoch": 2, "dice": 0.5}])
            self.assertIn("2,0.5", (root / "tiny.csv").read_text())

    def test_notebook_reports_before_propagating_failed_execution(self):
        folder = Path(__file__).resolve().parents[1] / "notebooks"
        document = json.loads((folder / "04_baseline_training.ipynb").read_text(encoding="utf8"))
        summary = next(c for c in document["cells"] if c["id"] == "summary")
        code = compile("".join(summary["source"]), "notebook 04 summary cell", "exec")
        for model_status, session_status in (("failed", "failed"), ("interrupted", "incomplete"), ("completed", "completed")):
            with self.subTest(model_status=model_status), TemporaryDirectory() as temp:
                root = Path(temp)
                scope = {
                    "rows": [{"model_id": "unet2d", "status": model_status}], "EXPERIMENT": "test",
                    "revision": "a" * 64, "HOURS": 8, "SAFETY_MINUTES": 30, "root": root,
                    "json": json, "perf_counter": perf_counter, "STARTED": perf_counter(), "print": lambda *_, **__: None,
                }
                if model_status == "failed":
                    with self.assertRaisesRegex(RuntimeError, "failed for unet2d"):
                        exec(code, scope)
                else:
                    exec(code, scope)
                report = json.loads((root / "session.json").read_text())
                self.assertEqual(report["status"], session_status)
                self.assertEqual(report["another_run_required"], model_status != "completed")

    def test_historical_results_are_preserved(self):
        root = Path(__file__).resolve().parents[1] / "results/historical_unet2d"
        report = json.loads((root / "training.json").read_text(encoding="utf8"))
        self.assertEqual((len(report["history"]), report["best_epoch"], report["settings"]["workers"]), (20, 16, 4))
        self.assertEqual(max(row["validation_mean_dice"] for row in report["history"]), 0.8365829101743841)
        self.assertEqual(sha256((root / "learning_curves.png").read_bytes()).hexdigest(),
                         "588955675175eca0ee3e35c6fa615c489750ca7979aff8f28e8547417900502f")

    def test_experiment_notebooks_compile_without_running_and_use_unified_checkpoints(self):
        folder = Path(__file__).resolve().parents[1] / "notebooks"
        for name in ("04_baseline_training", "05_model_comparison", "06_final_evaluation"):
            document = json.loads((folder / f"{name}.ipynb").read_text(encoding="utf8"))
            cells = [c for c in document["cells"] if c["cell_type"] == "code"]
            sources = ["".join(c["source"]) for c in cells]
            for cell, source in zip(cells, sources, strict=True):
                compile(source, f"{name}:{cell['id']}", "exec")
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
            joined = "\n".join(sources)
            self.assertLess(joined.index('"--ff-only"'), joined.index("from dataloader"))
            self.assertNotIn("historical", joined)
            self.assertNotIn("input(", joined)
            self.assertNotIn("GITHUB_TOKEN", joined)
            if name.startswith("04"):
                self.assertEqual([c["id"] for c in cells],
                                 ["setup", "configuration", "cache", "preflight", "train-all", "reports", "summary"])
                self.assertLess(joined.index("STARTED = perf_counter()"), joined.index("setup_source(deadline)"))
                self.assertIn("deadline = hard_deadline - SAFETY_MINUTES * 60", joined)
                self.assertIn("REMOTE_BACKUP = True", joined)
                self.assertIn("prepare_experiments(", joined)
                self.assertIn("run_experiments(", joined)
            else:
                self.assertIn("compare_models(", joined)

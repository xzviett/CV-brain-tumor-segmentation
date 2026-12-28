from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from baseline import BASELINE, predict_patient, segmentation_loss, write_report
from config import DatasetError
from dataloader import VolumePatches
from experiments import historical_report, read_checkpoint_pair, run_experiments, settings_for
from models.segmentation import MODELS, build_model, padded_shape


class ExperimentTests(TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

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
            self.assertEqual(restored.shape, (5, 5, 3))
            np.testing.assert_array_equal(restored_2d, restored)
            self.assertTrue(np.all(restored[1:, 1:, 1:] == 4))
            self.assertFalse(restored[:, :, 0].any())

    def test_padding_and_checkpoint_legacy_and_strict_provenance(self):
        self.assertEqual(padded_shape((176, 208), 32, (176, 208)), (192, 224))
        self.assertEqual(settings_for("unet2d")["workers"], 4)
        self.assertEqual(settings_for("unet3d")["workers"], 8)
        self.assertEqual(settings_for("unet3d", {"unet3d": 2})["workers"], 2)
        full = json.loads(json.dumps(BASELINE))
        history = [{"epoch": 1, "validation_mean_dice": 0.8}, {"epoch": 2, "validation_mean_dice": 0.7}]
        hashes = {"training": "a" * 64}
        old = {"settings": full, "history": history, "best_epoch": 1, "cache_manifests": hashes}
        common = {"settings": {key: val for key, val in full.items() if key != "epochs"},
                  "best_validation_mean_dice": 0.8, "cache_manifests": hashes,
                  "model": {}, "optimizer": {}, "scaler": {}}
        best, latest = ({**common, "epoch": ep, "history": history[:ep]} for ep in (1, 2))
        with patch.object(Path, "is_file", return_value=True), patch("experiments.torch.load", side_effect=[best, latest]):
            got = read_checkpoint_pair(Path("legacy"), "unet2d", hashes, 2, historical=old)
        self.assertEqual(got["epoch"], 2)
        self.assertIsNone(historical_report(old)["history"][0]["validation_dice_ET"])
        for state in (best, latest):
            state.update(model_id="unet3d", architecture=MODELS["unet3d"], source_revision="b" * 64,
                         settings=settings_for("unet3d"))
        with patch.object(Path, "is_file", return_value=True), patch("experiments.torch.load", side_effect=[best, latest]):
            self.assertEqual(read_checkpoint_pair(Path("new"), "unet3d", hashes, 20, revision="b" * 64)["epoch"], 2)
        with patch.object(Path, "is_file", return_value=True), patch("experiments.torch.load", side_effect=[best, latest]):
            with self.assertRaisesRegex(DatasetError, "revision"):
                read_checkpoint_pair(Path("new"), "unet3d", hashes, 20, revision="c" * 64)

    def test_incremental_reports_and_sequential_skip_resume_cleanup(self):
        history = [{"epoch": ep, "validation_mean_dice": 0.5, "epoch_seconds": 1, "optimization_steps": 1,
                    "peak_gpu_allocated_bytes": 4} for ep in range(1, 21)]
        historical = {"settings": BASELINE.copy(), "history": history, "best_epoch": 1, "cache_manifests": {}}
        state = {"history": history, "epoch": 20, "cache_manifests": {}, "parameters": 16,
                 "best_validation_mean_dice": 0.5, "source_revision": "a" * 64, "environment": {}, "model": {}}
        with TemporaryDirectory() as scratch:
            work = Path(scratch)
            def artifact(work, inputs, mid, hashes, **kwargs):
                if mid == "unet2d":
                    return work / "legacy", None
                if mid == "unetpp2d":
                    return work / "done", state
                if mid == "unet3d":
                    return work / "resume", {**state, "epoch": 1, "history": history[:1]}
                return None, None
            def fake_train(*args, model_id, resume, **kwargs):
                if model_id == "deeplabv3plus2d":
                    raise DatasetError("model-specific fixture")
                if model_id == "unet3d":
                    self.assertEqual(resume["epoch"], 1)
                return {"model_id": model_id, "history": history[:1], "status": "completed",
                        "completed_epochs": 20}
            def fake_preflight(mid, settings, manifests, device, row):
                row.update(epoch_estimate_seconds=1, parameter_layout=[])
            with (patch("experiments.require_kaggle"), patch("experiments.torch.cuda.is_available", return_value=True),
                  patch("experiments.cache_hashes", return_value={}), patch("experiments.artifact_directory", side_effect=artifact),
                  patch("experiments.train", side_effect=fake_train) as train,
                  patch("experiments.gpu_preflight", side_effect=fake_preflight) as preflight,
                  patch("experiments._restore_pair") as restore, patch("experiments._cleanup") as cleanup,
                  redirect_stdout(StringIO())):
                result = run_experiments(work, work, {}, {}, historical, revision="a" * 64, environment={}, device="cuda")
            self.assertEqual([r["status"] for r in result],
                             ["completed", "completed", "failed", "completed", "completed", "completed", "completed"])
            self.assertEqual(len(train.call_args_list), 5)
            self.assertEqual(preflight.call_count, 5)
            self.assertEqual(cleanup.call_count, 13)
            self.assertEqual(restore.call_count, 2)
            report = work / "results/04_baseline_training"
            self.assertEqual(json.loads((report / "deeplabv3plus2d/training.json").read_text())["status"], "failed")
            self.assertTrue((report / "comparison.csv").is_file())
            write_report(work, "tiny", {"epoch": 1}, [{"epoch": 1}])
            write_report(work, "tiny", {"epoch": 2}, [{"epoch": 1}, {"epoch": 2, "dice": 0.5}])
            self.assertIn("2,0.5", (work / "tiny.csv").read_text())

    def test_experiment_notebook_sources_compile_without_running(self):
        folder = Path(__file__).resolve().parents[1] / "notebooks"
        for name in ("04_baseline_training", "05_model_comparison", "06_final_evaluation"):
            document = json.loads((folder / f"{name}.ipynb").read_text(encoding="utf-8"))
            for cell in document["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), f"{name}:{cell['id']}", "exec")
            setup = next(cell for cell in document["cells"] if cell["id"] == "setup")
            source = "".join(setup["source"])
            self.assertLess(source.index('"--ff-only"'), source.index("from dataloader"))

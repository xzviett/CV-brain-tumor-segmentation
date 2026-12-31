from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from baseline import (batched_sliding, checked_loss, close_loader, epoch_fits, epoch_time_required,
                      epoch_workload, estimate_epoch, patient_metrics, probe_timings, select_workers,
                      sliding_logits, training_report)
from baseline import evaluate_best, validation_dice, write_report
from checkpoints import (EXPERIMENT, SCHEMA, checkpoint_paths, commit_generation, compatibility,
                         parameter_layout, patch_transition, read_generation)
from config import DatasetError
from dataloader import LEGACY_PATCH_SAMPLES, PATCH_SAMPLES
from experiments import compare_models, prepare_experiments, read_checkpoint_pair, resolve_checkpoint, run_experiments, settings_for
from kaggle_checkpoints import OWNER, KaggleCheckpoints, KaggleError, PersistenceError, _cli, run_owned
from models.segmentation import MODELS


def state(epoch, best, *, model_id="unet3d", epochs=20, duration=1, legacy=False):
    settings = settings_for(model_id, epochs=epochs)
    if legacy:
        settings["samples_per_epoch"] = LEGACY_PATCH_SAMPLES
    model = {"layer": torch.ones(2)}
    hashes = {"training": "a" * 64}
    env = {"torch": "2.10.0+cu128"}
    history = [{"epoch": ep, "validation_mean_dice": 0.5 if ep == best else 0.4,
                "epoch_seconds": duration, "training_batch_seconds": 1, "validation_seconds": 1,
                "optimization_steps": 1, "samples": settings["samples_per_epoch"] or 2, "batches": 1, "peak_gpu_allocated_bytes": 1}
               for ep in range(1, epoch + 1)]
    return {"experiment": EXPERIMENT, "model_id": model_id, "epoch": epoch, "best_epoch": best, "model": model,
            "optimizer": {}, "scaler": {}, "checkpoint_schema": SCHEMA, "architecture": MODELS[model_id],
            "settings": settings, "cache_manifests": hashes, "source_revision": "a" * 64,
            "environment": env, "history": history, "parameters": 2, "best_validation_mean_dice": 0.5,
            "compatibility": compatibility(model_id, MODELS[model_id], settings, hashes, parameter_layout(model), env)}


class ReliabilityTests(TestCase):
    def test_validation_dice_discrepancy_runs_a_reference_pass(self):
        fixture = state(16, 16, model_id="unet2d")
        model = MagicMock()
        report = {"summary": {"mean_dice": {"mean": 0.48}}, "patient_count": 2,
                  "patients": [{"device": "cpu", "inference_seconds": 2, "metric_seconds": 3},
                               {"device": "cpu", "inference_seconds": 1, "metric_seconds": 5}]}
        with (patch("baseline.require_kaggle"), patch("baseline.torch.load", return_value=fixture),
              patch("baseline.cache_hashes", return_value=fixture["cache_manifests"]),
              patch("baseline.build_model", return_value=model), patch("baseline.sha256", return_value="f" * 64),
              patch("baseline.evaluate", side_effect=[report, {"summary": {"mean_dice": {"mean": 0.499}}}]) as run):
            result = evaluate_best(Path("verified-best.pt"), {"validation": Path(".")}, {"validation": {}},
                                   "validation", device="cpu", model_id="unet2d", recorded_score=0.5)
        self.assertTrue(run.call_args_list[0].kwargs["hd95"])
        self.assertFalse(run.call_args_list[1].kwargs["hd95"])
        self.assertAlmostEqual(result["validation_agreement"]["delta"], -0.02)
        self.assertAlmostEqual(result["validation_agreement"]["reference_delta"], -0.001)
        self.assertAlmostEqual(result["performance"]["inference_patients_per_second"], 2 / 3)
        self.assertEqual(result["performance"]["metric_seconds_sum"], 8)
        for row in fixture["history"]:
            del row["training_batch_seconds"]
            del row["peak_gpu_allocated_bytes"]
        historical = training_report("unet2d", MODELS["unet2d"], fixture["settings"], fixture, status="completed")
        self.assertIsNone(historical["training_seconds"])
        self.assertIsNone(historical["peak_gpu_allocated_bytes"])

    def test_one_way_patch_migration_preserves_old_best_and_publishes_a_new_version(self):
        old = state(2, 2, legacy=True)
        upgraded = state(3, 2)
        upgraded["history"] = old["history"] + [{**upgraded["history"][-1], "execution_strategy": "data_parallel"}]
        upgraded["patch_transition"] = {**patch_transition(old, upgraded["settings"]),
                                        "global_batch_size": 2, "execution_strategy": "data_parallel"}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            marker = commit_generation(root, old, None)
            ref = KaggleCheckpoints.ref("unet3d")
            hashes = old["cache_manifests"]
            settings = upgraded["settings"]
            restored = read_checkpoint_pair(root, "unet3d", hashes, settings=settings)
            self.assertEqual(restored["epoch"], 2)
            self.assertEqual(restored["settings"]["samples_per_epoch"], LEGACY_PATCH_SAMPLES)
            self.assertEqual(restored["scaler"], old["scaler"])
            del restored
            with self.assertRaisesRegex(DatasetError, "fingerprint"):
                read_checkpoint_pair(root, "unet3d", hashes, settings={**settings, "batch_size": 4})
            next_marker = commit_generation(root, upgraded, marker)
            self.assertEqual(next_marker["files"]["best"], marker["files"]["best"])
            self.assertEqual(read_checkpoint_pair(root, "unet3d", hashes, settings=settings)["epoch"], 3)
            with self.assertRaises(DatasetError):
                read_checkpoint_pair(root, "unet3d", hashes, settings=old["settings"])
            store = KaggleCheckpoints("mock-secret")
            previous = {**marker, "remote_ref": f"{ref}/6"}
            with (patch.object(store, "status", return_value=("ready", 6)), patch.object(store, "private"),
                  patch.object(store, "remote_marker", return_value=previous), patch.object(store, "publish") as publish,
                  patch.object(store, "_verify", return_value={"status": "verified"})):
                store.backup(root, next_marker, root)
            publish.assert_called_once()
            self.assertEqual(publish.call_args.args[:2], (ref, 7))
            self.assertEqual(publish.call_args.args[-1][0], "version")

    def test_completed_legacy_3d_training_is_not_reopened(self):
        mid = "unet3d"
        fixture = state(20, 20, legacy=True)
        options = {name: settings_for(name) for name in MODELS}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            local = root / "checkpoints" / mid
            local.mkdir(parents=True)
            marker = commit_generation(local, fixture, None)
            with (patch("experiments.require_kaggle"),
                  patch("experiments.cache_hashes", return_value=fixture["cache_manifests"]),
                  patch("experiments.gpu_preflight") as gpu):
                probes, statuses = prepare_experiments(root, {}, {}, options, environment=fixture["environment"],
                                                       device="cuda", deadline=perf_counter() + 600)
            self.assertEqual(probes[mid]["status"], "COMPLETED")
            self.assertEqual(statuses[mid]["sampling_protocol"], "legacy-3d")
            self.assertNotIn(mid, [call.args[0] for call in gpu.call_args_list])
            self.assertEqual(read_generation(local), marker)

    def test_batch_accumulation_and_worker_selection(self):
        total = torch.zeros((), dtype=torch.float64)
        losses = [(torch.tensor(0.3), 2), (torch.tensor(0.6), 1)]
        for loss, size in losses:
            total.add_(loss, alpha=size)
        self.assertAlmostEqual(checked_loss(total, 3), sum(float(loss) * size for loss, size in losses) / 3)
        with self.assertRaisesRegex(DatasetError, "non-finite"):
            checked_loss(torch.tensor(float("nan")), 3)
        trials = [{"workers": count, "training_probe_seconds": timing}
                  for count, timing in ((4, [1, 1, 50]), (8, [2, 2, 2]), (8, [2, 2, 2]), (4, [1, 1, 1]))]
        rng = torch.get_rng_state().clone()
        self.assertEqual(select_workers(trials), 4)
        self.assertEqual(select_workers([trials[1]]), 8)
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_fast_validation_dice_and_batched_gaussian_sliding_match_reference(self):
        label = np.array([0, 1, 2, 4], dtype=np.uint8)
        for truth in (label[::-1], label.copy(), np.zeros_like(label)):
            self.assertEqual(validation_dice(label, truth), patient_metrics(label, truth, None, hd95=False))
        images = torch.arange(4 * 5**3, dtype=torch.float32).reshape(1, 4, 5, 5, 5)
        expected = sliding_logits(torch.clone, images, (4, 4, 4), "cpu")
        actual = sliding_logits(torch.clone, images, (4, 4, 4), "cpu", batched_sliding(2))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_visibility_retries_missing_fields_and_rejects_wrong_or_public_destination(self):
        store = KaggleCheckpoints("mock-secret")
        ref = store.ref("unet2d")
        with (patch.object(store, "pause") as pause, patch.object(store, "command", side_effect=[
                '{"isPrivate": true}', json.dumps({"ref": ref}), json.dumps({"ref": ref, "isPrivate": True}),
        ])):
            store.private(ref)
            self.assertEqual([call.args[0] for call in pause.call_args_list], [2, 4])
        with patch.object(store, "command", return_value=json.dumps({"ref": ref, "isPrivate": False})):
            with self.assertRaisesRegex(PersistenceError, "destination is public"):
                store.private(ref)

    def test_preincident_epoch_three_is_recovered_from_legacy_private_version_one(self):
        store = KaggleCheckpoints("mock-secret")
        mid = "unet2d"
        ref = store.ref(mid)
        fixture = state(3, 3, model_id=mid)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            marker = commit_generation(root, fixture, None)
            payload = {**marker, "remote_ref": f"{ref}/1", "reports": []}
            payloads = {e["name"]: (root / e["name"]).read_bytes() for e in marker["files"].values()}
            payloads["recovery.json"] = json.dumps(payload).encode()

            def api(*args):
                if args == ("config", "view"):
                    return f"- username: {OWNER}\n- auth_method: ACCESS_TOKEN"
                if args[0] == "status":
                    return '{"status": "ready", "current_version_number": 1}'
                if args[0] == "privacy":
                    return json.dumps({"ref": ref, "isPrivate": True})
                self.assertEqual(args[:2], ("download", f"{ref}/1"))
                Path(args[-1], args[3]).write_bytes(payloads[args[3]])

            def admit(directory):
                return read_checkpoint_pair(directory, mid, fixture["cache_manifests"],
                                            environment=fixture["environment"])

            destination = root / "restored"
            with patch.object(store, "command", side_effect=api):
                self.assertTrue(store.recover(mid, 1, destination, admit))
            self.assertEqual(admit(destination)["epoch"] + 1, 4)

    def test_process_timeout_reaps_owned_child(self):
        launch, children = subprocess.Popen, []

        def start(*args, **kwargs):
            child = launch(*args, **kwargs)
            children.append(child)
            return child

        with patch("kaggle_checkpoints.subprocess.Popen", side_effect=start):
            with self.assertRaises(subprocess.TimeoutExpired):
                run_owned([sys.executable, "-c", "import time; time.sleep(30)"], env=os.environ, timeout=0.15)
        self.assertIsNotNone(children[0].returncode)
        result = run_owned([sys.executable, "-c", "print('ready')"], env=os.environ, timeout=5)
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "ready"))

    def test_loader_shutdown_is_bounded_and_reaps_stragglers(self):
        worker = MagicMock()
        worker.is_alive.side_effect = [True, False]
        iterator = SimpleNamespace(_workers=[worker], _shutdown_workers=MagicMock())
        loader = SimpleNamespace(_iterator=iterator)
        self.assertGreaterEqual(close_loader(loader, "test"), 0)
        self.assertIsNone(loader._iterator)
        iterator._shutdown_workers.assert_called_once()
        worker.kill.assert_called_once()
        self.assertLessEqual(worker.join.call_args.kwargs["timeout"], 5)

    def test_epoch_three_privacy_failure_keeps_commit_cleans_and_fails_notebook(self):
        mid = "unet2d"
        fixture = state(3, 3, model_id=mid)
        options = {name: settings_for(name) for name in MODELS}
        statuses = {name: {"model_id": name, "status": "pending", "completed_epochs": 0} for name in MODELS}
        probes = {name: {"status": "PASS", "epoch_estimate_seconds": 1} for name in MODELS}
        remote = MagicMock()
        remote.backup.side_effect = PersistenceError("GetDataset did not confirm destination owner and privacy")
        notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks/04_baseline_training.ipynb").read_text(encoding="utf8"))
        summary = next(cell for cell in notebook["cells"] if cell["id"] == "summary")

        def train_three(_directories, _manifests, local, *, reports, on_epoch, **_):
            local.mkdir(parents=True)
            marker = None
            try:
                for epoch in range(1, 4):
                    checkpoint = state(epoch, epoch, model_id=mid)
                    marker = commit_generation(local, checkpoint, marker)
                    report = training_report(mid, MODELS[mid], options[mid], checkpoint, status="interrupted")
                    write_report(reports, "training", report, report["history"])
                    on_epoch(marker, report, False)
            finally:
                seconds = close_loader(SimpleNamespace(_iterator=None), mid)
                write_report(reports, "cleanup", {"status": "completed", "seconds": seconds}, [])

        with (TemporaryDirectory() as temp, patch("experiments.require_kaggle"),
              patch("experiments.cache_hashes", return_value=fixture["cache_manifests"]),
              patch("experiments.train", side_effect=train_three) as train):
            root = Path(temp)
            rows = run_experiments(root, {}, {}, options, probes, statuses, revision="a" * 64,
                                   environment=fixture["environment"], device="cuda", deadline=perf_counter() + 600,
                                   remote=remote)
            self.assertEqual(read_generation(root / "checkpoints" / mid)["epoch"], 3)
            self.assertEqual(rows[0]["failure_stage"], "remote_backup")
            self.assertEqual(rows[0]["cleanup_status"], "completed")
            self.assertTrue((root / "performance.csv").is_file())
            scope = {"root": root, "rows": rows, "EXPERIMENT": EXPERIMENT, "revision": "a" * 64, "HOURS": 8,
                     "SAFETY_MINUTES": 30, "STARTED": perf_counter(), "json": json, "perf_counter": perf_counter}
            with self.assertRaisesRegex(RuntimeError, "failed for unet2d"):
                exec(compile("".join(summary["source"]), "notebook summary", "exec"), scope)
            self.assertEqual(json.loads((root / "session.json").read_text())["status"], "failed")
        remote.backup.assert_called_once()
        train.assert_called_once()

    def test_transaction_staging_failures_preserve_previous(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            first = commit_generation(folder, state(1, 1), None)
            self.assertEqual(first["files"]["best"], first["files"]["latest"])
            replace = Path.replace
            for failure in ("latest", "archive", "marker"):
                def interrupted(path, destination):
                    if failure == "latest" and destination.name.startswith("latest-"):
                        raise OSError("simulated rename failure before latest publication")
                    if failure == "marker" and destination.name == "current.json":
                        raise OSError("simulated lost commit marker")
                    return replace(path, destination)

                with self.subTest(failure=failure), patch.object(Path, "replace", interrupted):
                    if failure == "archive":
                        with patch("checkpoints.torch.load", side_effect=OSError("interrupted after latest staging")):
                            with self.assertRaises(OSError):
                                commit_generation(folder, state(2, 2), first)
                    else:
                        with self.assertRaises(OSError):
                            commit_generation(folder, state(2, 2), first)
                    self.assertEqual(read_generation(folder), first)
            second = commit_generation(folder, state(2, 1), first)
            self.assertEqual(second["files"]["best"], first["files"]["best"])
            self.assertEqual(len(list(folder.glob("*.pt"))), 2)
            latest = checkpoint_paths(folder, second)[1]
            latest.write_bytes(b"corrupted")
            self.assertEqual(read_generation(folder), first)
            latest.unlink()
            self.assertEqual(read_generation(folder), first)

    def test_legacy_files_and_other_namespaces_are_not_checkpoint_generations(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "best.pt").write_bytes(b"old baseline")
            (folder / "latest.pt").write_bytes(b"old baseline")
            self.assertEqual(resolve_checkpoint([folder], "unet2d", {}), (None, None, None))
            fixture = state(1, 1, model_id="unet2d")
            marker = commit_generation(folder, fixture, None)
            (folder / "current.json").write_text(json.dumps({**marker, "experiment": "other-experiment"}))
            with self.assertRaisesRegex(DatasetError, "no valid"):
                resolve_checkpoint([folder], "unet2d", fixture["cache_manifests"])

    def test_fingerprint_ignores_operational_overrides_but_rejects_semantic_changes(self):
        mid = "unet3d"
        config = settings_for(mid)
        hashes = {"training": "b" * 64}
        layout = [("weight", (4, 2), "torch.float32")]
        env = {"torch": "2.10.0+cpu", "numpy": "2.4.6", "gpu": "A", "revision": "c" * 64}

        def fingerprint(options=config, spec=MODELS[mid], layout_=layout, env_=env, hashes_=hashes):
            return compatibility(mid, spec, options, hashes_, layout_, env_)

        original = fingerprint()
        self.assertEqual(original, fingerprint({**config, "workers": 2, "epochs": 23},
                                               env_={**env, "gpu": "B", "torch": "2.10.0+cu128", "revision": "d" * 64}))
        self.assertNotEqual(original, fingerprint({**config, "samples_per_epoch": 517}))
        self.assertNotEqual(original, fingerprint({**config, "weight_decay": 0.01}))
        self.assertNotEqual(original, fingerprint(spec={**MODELS[mid], "channels": (4, 8)}))
        self.assertNotEqual(original, fingerprint(layout_=[("weight", (4, 3), "torch.float32")]))
        self.assertNotEqual(original, fingerprint(hashes_={"training": "f" * 64}))
        self.assertNotEqual(original, fingerprint(env_={**env, "torch": "2.9.0"}))

    def test_probe_excludes_cold_start_and_uses_median_per_work_unit(self):
        durations = [110, 8, 0.4, 30, 0.6]
        clock = 0

        def advance(index):
            nonlocal clock
            clock += durations[index]

        sync = MagicMock()
        with patch("baseline.perf_counter", side_effect=lambda: clock):
            warmup, measured = probe_timings(advance, sync, deadline=1000)
        self.assertEqual(sync.call_count, 10)
        self.assertEqual(warmup, durations[:2])
        workload = {"training_batches": 100, "validation_windows": 480, "validation_patients": 5}
        result = estimate_epoch(workload, measured, [1, 2, 3], [0.2, 0.4, 0.9], probe_units=8)
        self.assertAlmostEqual(result["estimated_training_seconds"], 60)
        self.assertAlmostEqual(result["estimated_validation_seconds"], 122)
        self.assertAlmostEqual(result["epoch_estimate_seconds"], 182)
        self.assertIsNone(result["estimated_serialization_seconds"])
        clock = 0
        durations = [100, 100, 100, 1, 2, 3]
        with patch("baseline.perf_counter", side_effect=lambda: clock):
            warmup, measured = probe_timings(advance, sync, deadline=1000, warmed=lambda: clock >= 300)
        self.assertEqual(warmup, [100, 100, 100])
        self.assertEqual(measured, [1, 2, 3])

    def test_epoch_workload_uses_batches_and_windows_in_the_correct_units(self):
        manifests = {}
        for split, shapes in (("training", [(144, 176, 208)] * 257 + [(255, 176, 208)]),
                              ("validation", [(155, 240, 240)] * 55)):
            manifests[split] = {"patients": {str(i): {"files": {"mask": {"shape": shape}}}
                                             for i, shape in enumerate(shapes)}}
        for mid in MODELS:
            settings = settings_for(mid)
            counts = epoch_workload(MODELS[mid], settings, manifests)
            self.assertEqual(counts["validation_patients"], 55)
            if MODELS[mid]["dim"] == 3:
                self.assertEqual(counts["training_samples"], PATCH_SAMPLES)
                self.assertEqual(counts["training_batches"], PATCH_SAMPLES // settings["batch_size"])
                self.assertEqual(counts["validation_windows"], 55 * 4 * 7 * 7)
            else:
                self.assertEqual(counts["training_samples"], 37263)
                self.assertEqual(counts["training_batches"], 4658 if settings["batch_size"] == 8 else 9316)
                self.assertEqual(counts["validation_batches"], 1100 if settings["batch_size"] == 8 else 2145)

    def test_admission_uses_attempt_window_then_measured_epoch_and_serialization(self):
        self.assertFalse(epoch_fits(1000, [], now=701))
        self.assertTrue(epoch_fits(1000, [], now=699))
        history = [{"epoch_seconds": value} for value in (90, 120, 100)]
        io = [{"serialization_seconds": seconds} for seconds in (6, 10, 8)]
        self.assertEqual(epoch_time_required(history, io), 108)
        self.assertTrue(epoch_fits(1000, history, io, now=891))
        self.assertFalse(epoch_fits(1000, history, io, now=892))

    def test_kaggle_estimates_do_not_block_actual_epoch_start_and_partial_epoch_is_discarded(self):
        estimates = [53184.486894, 3955.530980, 16595.110305, 12072.933691,
                     396480.055325, 2423.254955, 2762.599246]
        settings = {mid: settings_for(mid) for mid in MODELS}
        statuses = {mid: {"model_id": mid, "status": "pending", "completed_epochs": 0} for mid in MODELS}
        model = torch.nn.Conv2d(4, 4, 1)
        probes = {mid: {"status": "PASS", "epoch_estimate_seconds": estimate,
                        "parameter_layout": parameter_layout(model.state_dict())}
                  for mid, estimate in zip(MODELS, estimates, strict=True)}
        clock = 241.6
        deadline = 8 * 3600 - 30 * 60

        class Loader:
            _iterator = None

            def __iter__(self):
                nonlocal clock
                clock = deadline + 1
                yield None, None

        logs = StringIO()
        with (TemporaryDirectory() as scratch, redirect_stdout(logs),
              patch("experiments.require_kaggle"), patch("baseline.require_kaggle"),
              patch("experiments.perf_counter", side_effect=lambda: clock),
              patch("baseline.perf_counter", side_effect=lambda: clock),
              patch("experiments.cache_hashes", return_value={}), patch("baseline.cache_hashes", return_value={}),
              patch("baseline.torch.cuda.is_available", return_value=True),
              patch("baseline.torch.cuda.reset_peak_memory_stats"), patch("baseline.torch.amp.GradScaler"),
              patch("baseline.torch.optim.Adam"),
              patch("baseline.build_model", return_value=model), patch.object(model, "to", return_value=model),
              patch("baseline.training_shape", return_value=(16, 16)), patch("baseline.configure_epoch"),
              patch("baseline.compatibility", return_value="b" * 64),
              patch("baseline.model_loader", return_value=(Loader(), [])), patch("baseline.commit_generation") as commit):
            root = Path(scratch)
            rows = run_experiments(root, {"training": root}, {"training": {}}, settings, probes, statuses,
                                   revision="a" * 64, environment={}, device="cuda", deadline=deadline)
            self.assertIn("stop_reason", rows[0], logs.getvalue())
            report = json.loads((root / "unet2d/training.json").read_text())
            self.assertEqual(report["history"], [])
            self.assertFalse((root / "checkpoints/unet2d/current.json").exists())
        commit.assert_not_called()
        self.assertEqual(rows[0]["status"], "failed")
        self.assertIn("53184.5s is advisory", logs.getvalue())
        self.assertIn("unet2d: epoch 1/20 started", logs.getvalue())
        self.assertIn("epoch 1 discarded", logs.getvalue())
        self.assertIn("No epoch has been committed", logs.getvalue())

    def test_committed_resume_accepts_new_git_sha_and_explicit_epoch_extension(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            old = state(1, 1)
            options = old["settings"]
            env = old["environment"]
            commit_generation(folder, old, None)
            resumed = read_checkpoint_pair(folder, "unet3d", old["cache_manifests"],
                                           settings={**options, "epochs": 25, "workers": 2}, environment=env)
            self.assertEqual(resumed["source_revision"], "a" * 64)
            del resumed
            with self.assertRaisesRegex(DatasetError, "cannot reduce"):
                read_checkpoint_pair(folder, "unet3d", old["cache_manifests"], settings={**options, "epochs": 19})
            with self.assertRaisesRegex(DatasetError, "fingerprint"):
                read_checkpoint_pair(folder, "unet3d", old["cache_manifests"],
                                     settings={**options, "learning_rate": 0.1})

    def test_fresh_queue_and_global_preflight_block_all_training_on_failure(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            options = {mid: settings_for(mid) for mid in MODELS}
            def check(mid, settings, directories, manifests, device, row, *, deadline):
                self.assertEqual(settings["workers"], 8)
                if mid == "swinunetr3d":
                    raise DatasetError("fixture incompatible GPU")
                row.update(epoch_estimate_seconds=1, parameter_layout=[])
            remote = KaggleCheckpoints("mock-secret")
            def fresh(*args):
                if args == ("config", "view"):
                    return f"- username: {OWNER}\n- auth_method: ACCESS_TOKEN"
                if args[0] == "status":
                    raise KaggleError("status", 403)
                if args == ("list", "--mine", "--format", "json(ref)"):
                    return "No datasets found"
                raise AssertionError(args)
            deadline = perf_counter() + 30
            logs = StringIO()
            with (patch("experiments.require_kaggle"), patch("experiments.cache_hashes", return_value={}),
                  patch.object(remote, "command", side_effect=fresh) as cli, redirect_stdout(logs),
                  patch("experiments.gpu_preflight", side_effect=check) as preflight,
                  patch("experiments.torch.cuda.empty_cache") as cleanup, patch("experiments.train") as train):
                probes, statuses = prepare_experiments(
                    root, {}, {}, options, environment={}, device="cuda", deadline=deadline, remote=remote)
                rows = run_experiments(root, {}, {}, options, probes, statuses, revision="a" * 64,
                                       environment={}, device="cuda", deadline=deadline, remote=remote)
            self.assertEqual([call.args[0] for call in preflight.call_args_list], list(MODELS))
            self.assertEqual([call.args[1] for call in cli.call_args_list if call.args[0] == "status"],
                             [remote.ref(mid) for mid in MODELS])
            self.assertEqual(cleanup.call_count, 7)
            train.assert_not_called()
            self.assertEqual(rows[-1]["status"], "failed")
            self.assertTrue((root / "comparison.csv").is_file())
            saved = json.loads((root / "preflight.json").read_text())["models"]
            self.assertEqual(saved[-1]["reason"], "fixture incompatible GPU")
            self.assertIn("swinunetr3d: GPU preflight: fixture incompatible GPU", logs.getvalue())

    def test_discovery_distinguishes_paginated_existing_dataset_and_authorization_errors(self):
        store = KaggleCheckpoints("mock-secret")
        ref = store.ref("unet2d")
        config = f"- username: {OWNER}\n- auth_method: ACCESS_TOKEN"
        with patch.object(store, "command", side_effect=[
                config, KaggleError("status", 403),
                f'Next Page Token = page-2\n[{{"ref": "{OWNER}/unrelated"}}]',
                json.dumps([{"ref": ref}]),
        ]) as command:
            with self.assertRaisesRegex(KaggleError, "owner inventory.*HTTP 403"):
                store.status(ref)
        self.assertEqual(command.call_args.args, ("list", "--mine", "--format", "json(ref)", "--page-token", "page-2"))
        for http in (401, 403):
            with patch.object(store, "command", side_effect=[KaggleError("status", 403), KaggleError("list", http)]):
                with self.assertRaisesRegex(KaggleError, rf"list --mine.*{ref}.*HTTP {http}"):
                    store.status(ref)
        for wrong_config in ("- username: someone-else\n- auth_method: ACCESS_TOKEN",
                             f"- username: {OWNER}\n- auth_method: OAUTH"):
            invalid = KaggleCheckpoints("invalid-secret")
            with patch.object(invalid, "command", return_value=wrong_config) as cli:
                with self.assertRaisesRegex(PersistenceError, f"authentication requires.*{OWNER}"):
                    invalid.status(ref)
            cli.assert_called_once_with("config", "view")

    def test_checkpoint_auth_failure_is_logged_for_each_model_before_gpu_preflight(self):
        store = KaggleCheckpoints("mock-secret")
        options = {mid: settings_for(mid) for mid in MODELS}
        logs = StringIO()
        with (TemporaryDirectory() as temp, redirect_stdout(logs),
              patch("experiments.require_kaggle"), patch("experiments.cache_hashes", return_value={}),
              patch("experiments.gpu_preflight") as gpu, patch("experiments.gc.collect"),
              patch.object(store, "command", side_effect=KaggleError("config", 401))):
            probes, statuses = prepare_experiments(Path(temp), {}, {}, options, environment={}, device="cuda",
                                                   deadline=perf_counter() + 10, remote=store)
        gpu.assert_not_called()
        self.assertNotIn("mock-secret", logs.getvalue())
        for mid in MODELS:
            self.assertIn(f"{mid}: checkpoint discovery:", logs.getvalue())
            self.assertIn(f"{store.ref(mid)} (HTTP 401)", logs.getvalue())
            self.assertEqual(probes[mid]["operation"], "checkpoint discovery")
            self.assertEqual(statuses[mid]["status"], "failed")

    def test_cli_auth_and_status_errors_never_echo_output_or_the_token(self):
        for response, code in (("403 Client Error: mock-secret", 403),
                               ("Authentication required to call the Kaggle API.\nmock-secret", 401)):
            with patch("kaggle_checkpoints.run_owned", return_value=MagicMock(
                    returncode=1, stdout=response, stderr="")) as cli:
                with self.assertRaises(KaggleError) as raised:
                    _cli("mock-secret", "status", KaggleCheckpoints.ref("unet2d"), "--format", "json")
            self.assertEqual(raised.exception.status, code)
            self.assertNotIn("mock-secret", str(raised.exception))
            self.assertNotIn("mock-secret", cli.call_args.args[0])

    def test_pinned_cli_retries_file_transfers_but_submits_the_version_once(self):
        class HTTPError(Exception):
            pass

        cli = SimpleNamespace(
            api=SimpleNamespace(
                with_retry=MagicMock(), dataset_status=MagicMock(return_value="notfound"),
                get_config_value={"username": OWNER, "auth_method": "ACCESS_TOKEN"}.get,
            ),
            main=MagicMock(),
        )
        original_retry = cli.api.with_retry
        with patch("kaggle_checkpoints.run_owned", return_value=MagicMock(returncode=0, stdout="")) as run:
            _cli("mock-secret", "create", "-q")
        argv = run.call_args.args[0]
        modules = {"kaggle.cli": cli, "requests.exceptions": SimpleNamespace(HTTPError=HTTPError)}
        with (patch.dict(sys.modules, modules), patch.object(sys, "argv", ["-c", *argv[3:]]),
              patch.dict(os.environ, {"BRATS_KAGGLE_OWNER": OWNER})):
            exec(argv[2], {})
        cli.main.assert_called_once_with()
        for name in ("create_dataset", "create_dataset_version", "upload_dataset_file"):
            method = MagicMock(__name__=name)
            cli.api.with_retry(method)
            expected = {} if name == "upload_dataset_file" else {"max_retries": 1}
            original_retry.assert_called_with(method, **expected)
        with self.assertRaises(HTTPError):
            cli.api.dataset_status("missing")

    def test_completed_skip_incomplete_resume_and_fresh_models_train_in_order(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            done = state(1, 1, model_id="unetpp2d", epochs=1)
            partial = state(1, 1, model_id="deeplabv3plus2d", epochs=2)
            for fixture in (done, partial):
                local = root / "checkpoints" / fixture["model_id"]
                local.mkdir(parents=True)
                commit_generation(local, fixture, None)
            options = {mid: settings_for(mid, epochs=2) for mid in MODELS}
            options["unetpp2d"] = done["settings"]
            deadline = perf_counter() + 600

            def probe(mid, settings, directories, manifests, device, row, *, deadline):
                row.update(epoch_estimate_seconds=1, parameter_layout=parameter_layout(partial["model"]))

            def finish(*args, model_id, resume, **kwargs):
                if model_id == "deeplabv3plus2d":
                    self.assertEqual(resume["epoch"], 1)
                else:
                    self.assertIsNone(resume)
                from baseline import training_report

                return training_report(model_id, MODELS[model_id], options[model_id],
                                       state(2, 2, model_id=model_id, epochs=2), status="completed")

            with (patch("experiments.require_kaggle"), patch("experiments.cache_hashes", return_value=done["cache_manifests"]),
                  patch("experiments.gpu_preflight", side_effect=probe), patch("experiments.train", side_effect=finish) as train):
                probes, statuses = prepare_experiments(
                    root, {}, {}, options, environment=done["environment"], device="cuda", deadline=deadline)
                rows = run_experiments(root, {}, {}, options, probes, statuses, revision="a" * 64,
                                       environment=done["environment"], device="cuda", deadline=deadline)
            self.assertEqual(probes["unetpp2d"]["status"], "COMPLETED")
            self.assertEqual([call.kwargs["model_id"] for call in train.call_args_list],
                             [mid for mid in MODELS if mid != "unetpp2d"])
            self.assertTrue(all(row["status"] == "completed" for row in rows))

    def test_planned_stop_and_backup_failure_preserve_local_and_partial_reports(self):
        for failure in (False, True):
            with self.subTest(failure=failure), TemporaryDirectory() as temp:
                root = Path(temp)
                mid = "unet2d"
                local = root / "checkpoints" / mid
                local.mkdir(parents=True)
                fixture = state(1, 1, model_id=mid, duration=10**8)
                marker = commit_generation(local, fixture, None)
                options = {name: settings_for(name) for name in MODELS}
                remote = MagicMock()
                remote.recover.return_value = False
                remote.backup.return_value = {"persistence_seconds": 0.25}
                if failure:
                    remote.backup.side_effect = PersistenceError("fixture backup failure")
                deadline = perf_counter() + 30

                def probe(mid, settings, directories, manifests, device, row, *, deadline):
                    row.update(epoch_estimate_seconds=2, parameter_layout=parameter_layout(fixture["model"]))

                with (patch("experiments.require_kaggle"), patch("experiments.cache_hashes", return_value=fixture["cache_manifests"]),
                      patch("experiments.gpu_preflight", side_effect=probe), patch("experiments.train") as train):
                    probes, statuses = prepare_experiments(
                        root, {}, {}, options, environment=fixture["environment"], device="cuda", deadline=deadline,
                        remote=remote)
                    rows = run_experiments(root, {}, {}, options, probes, statuses, revision="a" * 64,
                                           environment=fixture["environment"], device="cuda", deadline=deadline, remote=remote)
                train.assert_not_called()
                self.assertEqual(rows[0]["status"], "failed" if failure else "interrupted")
                self.assertEqual(rows[0]["completed_epochs"], 1)
                self.assertEqual(rows[1]["status"], "pending")
                remote.backup.assert_called_once()
                self.assertEqual(remote.backup.call_args.args[1], marker)
                self.assertEqual(read_generation(local), marker)
                self.assertTrue((root / mid / "training.json").is_file())
                self.assertTrue((root / "comparison.csv").is_file())

    def test_elapsed_setup_budget_prevents_preflight_and_training(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            deadline = perf_counter() - 1
            options = {mid: settings_for(mid) for mid in MODELS}
            with (patch("experiments.require_kaggle"), patch("experiments.cache_hashes", return_value={}),
                  patch("experiments.gpu_preflight") as preflight, patch("experiments.train") as train):
                probes, statuses = prepare_experiments(
                    root, {}, {}, options, environment={}, device="cuda", deadline=deadline)
                rows = run_experiments(root, {}, {}, options, probes, statuses, revision="a" * 64,
                                       environment={}, device="cuda", deadline=deadline)
            preflight.assert_not_called()
            train.assert_not_called()
            self.assertEqual(rows[0]["status"], "failed")
            self.assertIn("Runtime reserve reached", rows[0]["stop_reason"])
            self.assertTrue(all(row["status"] == "pending" for row in rows[1:]))

    def test_both_evaluations_require_complete_best_and_reuse_verified_results(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            mid = "unet2d"
            fixture = state(20, 16, model_id=mid)
            archive = root / "remote-fixture"
            archive.mkdir()
            best = state(16, 16, model_id=mid)
            first = commit_generation(archive, best, None)
            marker = commit_generation(archive, fixture, first)
            self.assertNotEqual(marker["files"]["best"], marker["files"]["latest"])
            remote = MagicMock()

            def recover(model, epoch, destination, admit, **_):
                self.assertEqual(epoch, 20)
                if model != mid:
                    return False
                shutil.copytree(archive, destination)
                (destination / "remote-backup.json").write_text(json.dumps({"remote_ref": f"{remote_ref}/3"}))
                admit(destination)
                return True

            remote_ref = KaggleCheckpoints.ref(mid)
            remote.recover.side_effect = recover
            result = {"summary": {"mean_dice": {"mean": 0.5, "std": 0.0, "defined_patients": 1},
                                  "hd95_ET_mm": {"mean": None, "std": None, "defined_patients": 0}},
                      "patients": [{"patient_id": "p"}], "previews": {},
                      "checkpoint_sha256": marker["files"]["best"]["sha256"], "checkpoint_epoch": 16,
                      "patient_count": 1, "performance": {"plan": {"devices": ["cuda:0"]},
                            "inference_patients_per_second": 1.0, "wall_seconds": 1.0, "peak_bytes_by_device": {}}}
            manifests = {split: {"patients": {"p": {}}} for split in ("validation", "testing")}
            with (patch("experiments.require_kaggle"),
                  patch("experiments.cache_hashes", return_value=fixture["cache_manifests"]),
                  patch("experiments.shared_preview_slices", return_value={}),
                  patch("experiments.evaluate_best", side_effect=lambda *a, **k: dict(result)) as evaluate):
                for split in ("validation", "testing"):
                    options = dict(split=split, device="cuda", environment=fixture["environment"],
                                   remote=remote, revision="a" * 64, deadline=perf_counter() + 300)
                    for _ in range(2):
                        rows, histories, _ = compare_models(root, root / "input", {"testing": root}, manifests, **options)
                        self.assertEqual(rows[0]["status"], "evaluated")
                        self.assertEqual(rows[0]["checkpoint_epoch"], 16)
                        self.assertEqual(rows[0]["hd95_ET_mm_undefined"], 1)
                        self.assertEqual(len(histories[mid]), 20)
                        self.assertTrue(all(row["status"] == "unavailable" for row in rows[1:]))
                    call = evaluate.call_args
                    self.assertEqual(call.args[0].name, marker["files"]["best"]["name"])
                    self.assertEqual(call.args[3], split)
                    self.assertTrue(call.kwargs["benchmark"])
                self.assertEqual(evaluate.call_count, 2)
                options["revision"] = "b" * 64
                changed, _, _ = compare_models(root, root / "input", {"testing": root}, manifests, **options)
                self.assertEqual(changed[0]["status"], "evaluated")
                self.assertEqual(evaluate.call_count, 3)
            remote.backup.assert_not_called()
            self.assertFalse(any(root.glob("brats-eval-*")))

    def test_remote_versions_are_verified_and_failures_keep_local_generation(self):
        store = KaggleCheckpoints("mock-secret")
        versions = {}
        uploads = []
        private = True
        corrupt = False
        first_polls = iter(("hidden", "listed", "ready"))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = commit_generation(root, state(1, 1, model_id="unet2d"), None)
            def fake(*args):
                nonlocal visible
                action = args[0]
                if action == "config":
                    return f"- username: {OWNER}\n- auth_method: ACCESS_TOKEN"
                if action == "list":
                    return json.dumps([{"ref": store.ref("unet2d")}]) if visible else "No datasets found"
                if action == "status":
                    ready = next(first_polls, "ready") if versions else "hidden"
                    visible = ready != "hidden"
                    if ready != "ready":
                        raise KaggleError("status", 403)
                    return json.dumps({"status": "ready", "current_version_number": len(versions)})
                if action == "privacy":
                    return json.dumps({"ref": args[1], "isPrivate": private})
                if action in ("create", "version"):
                    folder = Path(args[args.index("-p") + 1])
                    uploads.append(args)
                    self.assertNotIn("--public", args)
                    self.assertNotIn("--delete-old-versions", args)
                    self.assertFalse(any("mri" in path.name for path in folder.iterdir()))
                    versions[len(versions) + 1] = {p.name: p.read_bytes() for p in folder.iterdir()}
                    if action == "create":
                        self.assertIs(json.loads((folder / "dataset-metadata.json").read_text())["isPrivate"], True)
                        self.assertEqual({p.name for p in folder.iterdir()},
                                         {"dataset-metadata.json", "checkpoint-dataset.json"})
                        raise KaggleError("create", 503, ambiguous=True)
                if action == "download":
                    version = int(args[1].rsplit("/", 1)[1])
                    name = args[3]
                    if name not in versions[version]:
                        raise KaggleError("download", 404)
                    content = versions[version][name]
                    if corrupt and name.endswith(".pt") and version == 3:
                        content = b"damaged"
                    Path(args[-1], name).write_bytes(content)

            visible = False
            with patch.object(store, "command", side_effect=fake), patch.object(store, "pause") as poll:
                private = False
                with self.assertRaisesRegex(PersistenceError, "destination is public"):
                    store.backup(root, first, root)
                with self.assertRaisesRegex(PersistenceError, "destination is public"):
                    store.backup(root, first, root)
                self.assertEqual(len(uploads), 1)
                self.assertEqual(poll.call_count, 2)
                private = True
                verified = store.backup(root, first, root)
                self.assertEqual(verified["status"], "verified")
                self.assertEqual(verified["remote_ref"].rsplit("/", 1)[1], "2")
                self.assertGreaterEqual(verified["verification_seconds"], 0)
                self.assertEqual(len(uploads), 2)
                self.assertEqual(store.backup(root, first, root)["status"], "verified")
                self.assertEqual(len(uploads), 2)
                second = commit_generation(root, state(2, 2, model_id="unet2d"), first)
                corrupt = True
                with self.assertRaisesRegex(PersistenceError, "checksum"):
                    store.backup(root, second, root)
                self.assertEqual(read_generation(root), second)
                self.assertEqual(json.loads((root / "remote-backup.json").read_text())["status"], "upload_completed")
                recovered = root / "recovered"
                def admit(folder):
                    if not read_generation(folder):
                        raise DatasetError("download damaged")
                self.assertTrue(store.recover("unet2d", 1, recovered, admit))
                self.assertIn(EXPERIMENT, store.ref("unet2d"))
                self.assertEqual(read_generation(recovered)["epoch"], 1)
                self.assertEqual(json.loads((recovered / "remote-backup.json").read_text())["remote_ref"].split("/")[-1], "2")
            with patch.object(store, "command", side_effect=KaggleError("status", 503)) as api, patch.object(store, "pause") as pause:
                with self.assertRaises(KaggleError):
                    store.read("status", "mock")
                self.assertEqual(api.call_count, 3)
                self.assertEqual([call.args[0] for call in pause.call_args_list], [2, 4])
            def denied(*args):
                if args[0] == "create":
                    raise KaggleError("create", 403)
                raise AssertionError(args[0])
            with patch.object(store, "status", return_value=("missing", 0)), patch.object(store, "command", side_effect=denied):
                with self.assertRaisesRegex(KaggleError, "403"):
                    store.backup(root, second, root)
                self.assertEqual(read_generation(root), second)
                self.assertEqual(json.loads((root / "remote-backup.json").read_text())["status"], "upload_completed")

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from baseline import epoch_fits, estimate_epoch
from checkpoints import SCHEMA, checkpoint_paths, commit_generation, compatibility, parameter_layout, read_generation
from config import DatasetError
from experiments import read_checkpoint_pair, run_experiments, settings_for
from kaggle_checkpoints import KaggleCheckpoints, KaggleError, PersistenceError
from models.segmentation import MODELS


def state(epoch, best):
    return {"model_id": "unet3d", "epoch": epoch, "best_epoch": best, "model": {"layer": torch.ones(2)},
            "optimizer": {}, "scaler": {}, "checkpoint_schema": SCHEMA, "compatibility": "b" * 64,
            "cache_manifests": {"training": "a" * 64}, "best_validation_mean_dice": 0.5}


class ReliabilityTests(TestCase):
    def test_transaction_staging_failures_preserve_previous(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            first = commit_generation(folder, state(1, 1), None, None)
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
                                commit_generation(folder, state(2, 2), None, first)
                    else:
                        with self.assertRaises(OSError):
                            commit_generation(folder, state(2, 2), None, first)
                    self.assertEqual(read_generation(folder), first)
            second = commit_generation(folder, state(2, 1), None, first)
            self.assertEqual(second["files"]["best"], first["files"]["best"])
            self.assertEqual(len(list(folder.glob("*.pt"))), 2)
            latest = checkpoint_paths(folder, second)[1]
            latest.write_bytes(b"corrupted")
            self.assertEqual(read_generation(folder), first)
            latest.unlink()
            self.assertEqual(read_generation(folder), first)

    def test_legacy_best_migration_failure_keeps_original_pair(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            old = folder / "best.pt"
            old.write_bytes(b"original")
            (folder / "latest.pt").write_bytes(b"original latest")
            with (patch("checkpoints.os.link", side_effect=OSError("no links")),
                  patch("checkpoints.shutil.copyfile", side_effect=OSError("interrupted during best staging"))):
                with self.assertRaisesRegex(OSError, "best staging"):
                    commit_generation(folder, state(2, 1), old, None)
            self.assertIsNone(read_generation(folder))
            self.assertEqual(old.read_bytes(), b"original")
            self.assertEqual(checkpoint_paths(folder)[1].read_bytes(), b"original latest")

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

    def test_first_epoch_estimate_and_measured_boundary(self):
        estimate = estimate_epoch((100, 20, 5), 0.5, 0.25, 1_000_000)
        self.assertGreater(estimate, 125)
        self.assertFalse(epoch_fits(1000, estimate, [], now=950))
        self.assertTrue(epoch_fits(1000, estimate, [], now=700))
        self.assertFalse(epoch_fits(1000, estimate, [{"epoch_seconds": 110}], now=900))

    def test_committed_resume_accepts_new_git_sha_and_explicit_epoch_extension(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            old = state(1, 1)
            options = settings_for("unet3d")
            env = {"torch": "2.10.0+cu128"}
            old.update(settings=options, architecture=MODELS["unet3d"], source_revision="a" * 64,
                       environment=env, history=[{"epoch": 1, "validation_mean_dice": 0.5}])
            old["compatibility"] = compatibility("unet3d", MODELS["unet3d"], options,
                                                 old["cache_manifests"], parameter_layout(old["model"]), env)
            commit_generation(folder, old, None, None)
            extended = {**options, "epochs": 25, "workers": 2}
            resumed = read_checkpoint_pair(folder, "unet3d", old["cache_manifests"], 25, settings=extended,
                                           environment=env, revision="d" * 64)
            self.assertEqual(resumed["source_revision"], "a" * 64)
            del resumed
            with self.assertRaisesRegex(DatasetError, "cannot reduce"):
                read_checkpoint_pair(folder, "unet3d", old["cache_manifests"], 19,
                                     settings={**options, "epochs": 19}, environment=env)
            with self.assertRaisesRegex(DatasetError, "configuration"):
                read_checkpoint_pair(folder, "unet3d", old["cache_manifests"], 20,
                                     settings={**options, "learning_rate": 0.1}, environment=env)

    def test_failed_global_preflight_blocks_every_model_and_releases_resources(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            historical = {"settings": {"epochs": 20}, "history": [{"validation_mean_dice": 0.8}] * 20,
                          "best_epoch": 16, "cache_manifests": {}}
            def check(mid, settings, manifests, device, row):
                if mid == "swinunetr3d":
                    raise DatasetError("fixture incompatible GPU")
                row.update(epoch_estimate_seconds=1, parameter_layout=[])
            with (patch("experiments.require_kaggle"), patch("experiments.torch.cuda.is_available", return_value=True),
                  patch("experiments.cache_hashes", return_value={}), patch("experiments.artifact_directory", return_value=(None, None)),
                  patch("experiments.gpu_preflight", side_effect=check) as preflight,
                  patch("experiments._cleanup") as cleanup, patch("experiments.train") as training):
                with self.assertRaisesRegex(DatasetError, "Global preflight failed"):
                    run_experiments(work, work, {}, {}, historical, revision="a" * 64, environment={}, device="cuda")
            self.assertEqual(preflight.call_count, 6)
            self.assertEqual(cleanup.call_count, 7)
            training.assert_not_called()
            rows = json.loads((work / "results/04_baseline_training/preflight.json").read_text())["models"]
            self.assertEqual(rows[-1]["reason"], "fixture incompatible GPU")

    def test_planned_stop_backs_up_last_committed_epoch_without_training(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            mid = "unetpp2d"
            local = work / "results/checkpoints" / mid
            local.mkdir(parents=True)
            fixture = {**state(1, 1), "model_id": mid, "environment": {}, "source_revision": "a" * 64,
                       "parameters": 2, "history": [{
                           "epoch": 1, "epoch_seconds": 10**8, "validation_mean_dice": 0.5,
                           "optimization_steps": 1, "peak_gpu_allocated_bytes": 1,
                       }]}
            marker = commit_generation(local, fixture, None, None)
            memory = {"settings": {"epochs": 20}, "history": [{"validation_mean_dice": 0.8}] * 20,
                      "best_epoch": 16, "cache_manifests": {}}
            remote = MagicMock()
            remote.recover.return_value = False
            remote.backup.return_value = {"persistence_seconds": 0.25}
            def locate(work, inputs, model, *args, **kwargs):
                return (local, fixture) if model == mid else (None, None)
            def preflight(model, settings, manifests, device, row):
                row.update(epoch_estimate_seconds=2, parameter_layout=[("layer", (2,), "torch.float32")])
            with (patch("experiments.require_kaggle"), patch("experiments.torch.cuda.is_available", return_value=True),
                  patch("experiments.cache_hashes", return_value={}), patch("experiments.artifact_directory", side_effect=locate),
                  patch("experiments.gpu_preflight", side_effect=preflight), patch("experiments._cleanup"),
                  patch("experiments.train") as training):
                rows = run_experiments(work, work, {}, {}, memory, revision="a" * 64,
                                       environment={}, device="cuda", remote=remote)
            training.assert_not_called()
            self.assertEqual(rows[1]["status"], "interrupted")
            self.assertEqual(rows[1]["completed_epochs"], 1)
            self.assertEqual(rows[2]["status"], "pending")
            remote.backup.assert_called_once()
            self.assertEqual(remote.backup.call_args.args[1], marker)

    def test_remote_versions_are_verified_and_failures_keep_local_generation(self):
        store = KaggleCheckpoints("mock-secret")
        versions = {}
        uploads = []
        private = True
        corrupt = False
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = commit_generation(root, state(1, 1), None, None)
            def fake(*args):
                action = args[0]
                if action == "status":
                    return json.dumps({"status": "ready" if versions else "not_found",
                                       "current_version_number": len(versions)})
                if action == "metadata":
                    Path(args[-1], "dataset-metadata.json").write_text(json.dumps({"isPrivate": private}))
                if action in ("create", "version"):
                    folder = Path(args[args.index("-p") + 1])
                    uploads.append(args)
                    self.assertNotIn("--public", args)
                    self.assertNotIn("--delete-old-versions", args)
                    self.assertFalse(any("mri" in path.name for path in folder.iterdir()))
                    versions[len(versions) + 1] = {p.name: p.read_bytes() for p in folder.iterdir()}
                if action == "download":
                    version = int(args[1].rsplit("/", 1)[1])
                    name = args[3]
                    content = versions[version][name]
                    if corrupt and name.endswith(".pt") and version == 2:
                        content = b"damaged"
                    Path(args[-1], name).write_bytes(content)

            with patch.object(store, "command", side_effect=fake):
                private = False
                with self.assertRaisesRegex(PersistenceError, "privacy"):
                    store.backup(root, first, root)
                with self.assertRaisesRegex(PersistenceError, "privacy"):
                    store.backup(root, first, root)
                self.assertEqual(len(uploads), 1)
                private = True
                self.assertEqual(store.backup(root, first, root)["status"], "verified")
                self.assertEqual(len(uploads), 1)
                second = commit_generation(root, state(2, 2), None, first)
                corrupt = True
                with self.assertRaisesRegex(PersistenceError, "checksum"):
                    store.backup(root, second, root)
                self.assertEqual(read_generation(root), second)
                self.assertEqual(json.loads((root / "remote-backup.json").read_text())["status"], "upload_completed")
                recovered = root / "recovered"
                def admit(folder):
                    if not read_generation(folder):
                        raise DatasetError("download damaged")
                self.assertTrue(store.recover("unet3d", 1, recovered, admit))
                self.assertEqual(read_generation(recovered)["epoch"], 1)
                self.assertEqual(json.loads((recovered / "remote-backup.json").read_text())["remote_ref"].split("/")[-1], "1")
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
                self.assertEqual(json.loads((root / "remote-backup.json").read_text())["status"], "upload_requested")

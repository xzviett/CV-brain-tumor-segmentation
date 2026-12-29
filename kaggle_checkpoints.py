"""Private per-model Kaggle Dataset persistence with pinned byte verification."""

from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from checkpoints import EXPERIMENT, atomic_json, file_entry, install_generation, validate_marker, verify_file
from config import DatasetError
from dataloader import require_kaggle
from models.segmentation import MODELS


OWNER = "viettranxuan"


class PersistenceError(OSError):
    pass


class DamagedBackup(PersistenceError):
    pass


class KaggleError(PersistenceError):
    def __init__(self, action, status=None, *, ambiguous=False):
        super().__init__(f"Kaggle {action} failed" + (f" (HTTP {status})" if status else ""))
        self.status = status
        self.ambiguous = ambiguous


def _cli(token, *args, timeout=None):
    try:
        result = subprocess.run(["kaggle", "datasets", *args],
                                env={**os.environ, "KAGGLE_API_TOKEN": token},
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=timeout or (600 if args[0] in ("create", "version") else 180))
    except subprocess.TimeoutExpired:
        raise KaggleError(args[0], ambiguous=True) from None
    if result.returncode:
        message = result.stderr + "\n" + result.stdout
        status = re.search(r"\b(401|403|404|409|429|5\d\d)\b(?=\s*(?:Client Error|Server Error|:|Forbidden|Not Found|Conflict|Too Many|$))",
                           message, re.MULTILINE)
        raise KaggleError(args[0], int(status[1]) if status else None, ambiguous=not status)
    return result.stdout


def checkpoint_store(*, deadline=None):
    require_kaggle()
    from kaggle_secrets import UserSecretsClient
    from packaging.version import Version

    try:
        token = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
    except Exception:
        token = None
    if not token:
        raise PersistenceError("Grant this notebook access to Kaggle Secret KAGGLE_API_TOKEN")
    try:
        installed = Version(version("kaggle"))
    except PackageNotFoundError:
        installed = None
    if installed != Version("2.2.6"):
        remaining = deadline - perf_counter() if deadline is not None else 600
        if remaining <= 0:
            raise PersistenceError("Session budget expired before installing the Kaggle CLI")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle==2.2.6"],
                       check=True, timeout=min(remaining, 600))
    return KaggleCheckpoints(token)


class KaggleCheckpoints:
    def __init__(self, token):
        self.token = token
        self.deadline = None

    def command(self, *args):
        remaining = self.deadline - perf_counter() if self.deadline is not None else float("inf")
        if remaining <= 0:
            raise PersistenceError("Session budget expired during checkpoint persistence")
        return _cli(self.token, *args, timeout=min(remaining, 600 if args[0] in ("create", "version") else 180))

    def pause(self, seconds):
        if self.deadline is not None and perf_counter() + seconds >= self.deadline:
            raise PersistenceError("Session budget expired before the next checkpoint retry")
        sleep(seconds)

    @staticmethod
    def ref(model_id):
        if model_id not in MODELS:
            raise DatasetError(f"Unknown checkpoint model: {model_id}")
        return f"{OWNER}/{EXPERIMENT}-{model_id}"

    def read(self, *args):
        for attempt in range(3):
            try:
                return self.command(*args)
            except KaggleError as exc:
                if attempt == 2 or (exc.status not in (429, 500, 502, 503, 504) and not exc.ambiguous):
                    raise
                self.pause(2**attempt * 2)

    def status(self, ref):
        try:
            status = json.loads(self.read("status", ref, "--format", "json"))
        except KaggleError as exc:
            if exc.status == 404:
                return "missing", 0
            raise
        name, version = status["status"], int(status.get("current_version_number") or 0)
        return ("missing", 0) if name in ("not_found", "notfound") and not version else (name, version)

    def private(self, ref, directory):
        self.read("metadata", ref, "-p", str(directory))
        path = directory / "dataset-metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("isPrivate") is not True:
            raise PersistenceError(f"{ref}: destination privacy could not be confirmed")

    def download(self, immutable_ref, name, directory):
        self.read("download", immutable_ref, "-f", name, "--unzip", "--force", "-q", "-p", str(directory))
        return directory / name

    def wait(self, ref, target):
        expires = perf_counter() + 240
        while True:
            status, observed = self.status(ref)
            if status == "ready" and observed == target:
                return
            if observed > target or status not in ("ready", "pending", "processing", "creating", "missing"):
                raise PersistenceError(f"{ref}: unexpected version or dataset status ({observed}, {status})")
            if perf_counter() >= expires:
                raise PersistenceError(f"{ref}: version {target} did not become ready")
            self.pause(10)

    @staticmethod
    def record_attempt(receipt, status, ref, epoch):
        old = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
        verified_ref = old["remote_ref"] if old.get("status") == "verified" else old.get("last_verified_ref")
        verified_epoch = old["epoch"] if old.get("status") == "verified" else old.get("last_verified_epoch")
        atomic_json(receipt, {"status": status, "remote_ref": ref, "epoch": epoch,
                              "last_verified_ref": verified_ref, "last_verified_epoch": verified_epoch})

    def backup(self, directory, marker, reports):
        """Publish one generation privately and return a receipt after pinned byte verification."""
        ref = self.ref(marker["model_id"])
        started = perf_counter()
        receipt = directory / "remote-backup.json"
        status, current = self.status(ref)
        if status not in ("missing", "ready"):
            raise PersistenceError(f"{ref}: existing dataset is {status}; local checkpoint retained")
        target = current + 1
        immutable = f"{ref}/{target}"
        with TemporaryDirectory(dir=directory, prefix="upload-") as temp:
            staging = Path(temp)
            if current:
                self.private(ref, staging)
                prior = staging / "recovery.json"
                self.download(f"{ref}/{current}", prior.name, staging)
                previous = validate_marker(json.loads(prior.read_text(encoding="utf-8")))
                prior.unlink()
                if (previous.get("remote_ref") != f"{ref}/{current}"
                        or previous["model_id"] != marker["model_id"]
                        or previous["compatibility"] != marker["compatibility"]
                        or previous["cache_manifests"] != marker["cache_manifests"]):
                    raise PersistenceError(f"{ref}: existing private backup has incompatible provenance")
                if previous["epoch"] >= marker["epoch"]:
                    same = previous["files"] == marker["files"]
                    try:
                        verified = self._verify(directory, receipt if same else staging / "other-receipt.json",
                                                staging, previous, started)
                    except DamagedBackup:
                        pass  # Repair a demonstrably corrupt version without deleting the old versions.
                    else:
                        if not same:
                            raise PersistenceError(f"{ref}: an independent checkpoint already exists at this or a later epoch")
                        return verified

            entries = {entry["name"]: entry for entry in marker["files"].values()}
            if not all(verify_file(directory / name, entry) for name, entry in entries.items()):
                raise PersistenceError("Cannot upload an unverified local generation")
            for name in entries:
                try:
                    os.link(directory / name, staging / name)
                except OSError:
                    shutil.copyfile(directory / name, staging / name)
            for name in ("training.json", "training.csv"):
                if (reports / name).is_file():
                    (staging / name).write_bytes((reports / name).read_bytes())
            payload = {**marker, "remote_ref": immutable, "reports":
                       [file_entry(staging / name) for name in ("training.json", "training.csv")
                        if (staging / name).is_file()]}
            atomic_json(staging / "recovery.json", payload)
            atomic_json(staging / "dataset-metadata.json", {
                "id": ref, "title": f"BraTS2020 comparison v1 {marker['model_id']}",
                "licenses": [{"name": "other"}], "isPrivate": True,
                "description": "Private BraTS2020 model checkpoint recovery. Subject to source data-use terms.",
            })
            self.record_attempt(receipt, "upload_requested", immutable, marker["epoch"])
            print(f"{marker['model_id']}: remote upload requested for epoch {marker['epoch']}", flush=True)
            args = ["create"] if not current else ["version", "-m", f"Checkpoint epoch {marker['epoch']}"]
            for attempt in range(3):
                try:
                    self.command(*args, "-p", str(staging), "-r", "skip", "-t", "-q")
                    break
                except KaggleError as exc:
                    if exc.status != 429 or attempt == 2:
                        # An ambiguous submission may already have created a version. Reconcile, never replay it.
                        if exc.ambiguous or exc.status in (409, 500, 502, 503, 504):
                            break
                        raise
                    self.pause(2**attempt * 2)
            self.wait(ref, target)
            return self._verify(directory, receipt, staging, payload, started)

    def _verify(self, directory, receipt, staging, payload, started):
        ref, pinned = payload["remote_ref"].rsplit("/", 1)[0], payload["remote_ref"]
        self.record_attempt(receipt, "upload_completed", pinned, payload["epoch"])
        with TemporaryDirectory(dir=staging, prefix="verify-") as temp:
            folder = Path(temp)
            self.private(ref, folder)
            manifest = self.download(pinned, "recovery.json", folder)
            if json.loads(manifest.read_text(encoding="utf-8")) != payload:
                raise DamagedBackup(f"{pinned}: remote recovery manifest differs")
            entries = {e["name"]: e for e in (*payload["files"].values(), *payload.get("reports", []))}
            for name, entry in entries.items():
                if name not in {e["name"] for e in payload["files"].values()} | {"training.json", "training.csv"}:
                    raise PersistenceError(f"{pinned}: unexpected report filename")
                path = self.download(pinned, name, folder)
                if not verify_file(path, entry):
                    raise DamagedBackup(f"{pinned}: checksum or size mismatch for {name}")
                path.unlink()
        state = {**payload, "status": "verified", "persistence_seconds": perf_counter() - started}
        atomic_json(receipt, state)
        print(f"{payload['model_id']}: remote artifact verified at {pinned}", flush=True)
        return state

    def recover(self, model_id, minimum_epoch, destination, admit, reports=None):
        """Install the newest verified compatible generation from the two latest dataset versions."""
        ref = self.ref(model_id)
        status, version = self.status(ref)
        if status == "missing":
            return False
        if status != "ready":
            raise PersistenceError(f"{ref}: cannot recover while dataset is {status}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        failures = []
        for candidate in range(version, max(0, version - 2), -1):
            immutable = f"{ref}/{candidate}"
            with TemporaryDirectory(dir=destination.parent, prefix="recovery-") as temp:
                directory = Path(temp)
                self.private(ref, directory)
                try:
                    marker = validate_marker(json.loads(self.download(immutable, "recovery.json", directory).read_text(encoding="utf-8")))
                    if marker.get("remote_ref") != immutable or marker["model_id"] != model_id:
                        raise DatasetError("Recovery metadata points to a different dataset version or model")
                    if marker["epoch"] < minimum_epoch:
                        return False
                    for name in {entry["name"] for entry in marker["files"].values()}:
                        self.download(immutable, name, directory)
                    report_paths = []
                    for entry in marker.get("reports", []):
                        if entry["name"] not in ("training.json", "training.csv"):
                            raise DatasetError("Unexpected remote report filename")
                        path = self.download(immutable, entry["name"], directory)
                        if not verify_file(path, entry):
                            raise DatasetError("Remote report checksum mismatch")
                        report_paths.append(path)
                    atomic_json(directory / "current.json", marker)
                    admit(directory)
                    install_generation(directory, destination, marker)
                except (ValueError, KeyError, TypeError, RuntimeError, UnpicklingError, EOFError, KaggleError) as exc:
                    failures.append(str(exc))
                    continue
                # Prior upload timing is unknown if the recovery receipt was not retained.
                atomic_json(destination / "remote-backup.json", {**marker, "status": "verified",
                              "persistence_seconds": None})
                if reports is not None and report_paths:
                    reports.mkdir(parents=True, exist_ok=True)
                    for path in report_paths:
                        temp_report = reports / f"{path.name}.tmp"
                        shutil.copyfile(path, temp_report)
                        temp_report.replace(reports / path.name)
                    training = reports / "training.json"
                    if training.is_file():
                        io = json.loads(training.read_text(encoding="utf-8")).get("io_history", [])
                        if io:
                            atomic_json(reports / "epoch_io.json", io)
                return True
        raise PersistenceError(f"{ref}: no verified recovery among the last two versions: {failures}")

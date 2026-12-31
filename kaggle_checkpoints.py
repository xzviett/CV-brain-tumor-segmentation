"""Private per-model Kaggle Dataset persistence with pinned byte verification."""

from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import re
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter, sleep

from checkpoints import EXPERIMENT, atomic_json, file_entry, install_generation, validate_marker, verify_file
from config import DatasetError
from dataloader import LEGACY_PATCH_SAMPLES, PATCH_SAMPLES, require_kaggle
from models.segmentation import MODELS


OWNER = "viettranxuan"

# Kaggle CLI 2.2.6 retries version commit RPCs. Leave file-transfer retries enabled.
_SUBMIT_ONCE = """
import os
import sys
sys.argv[0] = "kaggle"
from kaggle.cli import api, main
from requests.exceptions import HTTPError
retry = api.with_retry
status = api.dataset_status

def create_status(ref):
    result = status(ref)
    # The CLI create guard handles a missing slug only when the status call raises.
    if result in ("not_found", "notfound"):
        raise HTTPError()
    return result

def submit_retry(func, **kwargs):
    if func.__name__ in ("create_dataset", "create_dataset_version", "create_dataset_version_by_id"):
        kwargs["max_retries"] = 1
    return retry(func, **kwargs)

if (api.get_config_value("username") != os.environ["BRATS_KAGGLE_OWNER"]
        or api.get_config_value("auth_method") != "ACCESS_TOKEN"):
    sys.exit("Authentication required to call the Kaggle API.")
api.with_retry = submit_retry
if sys.argv[3] == "create":
    api.dataset_status = create_status
if sys.argv[3] == "privacy":
    import json
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    class DatasetVisibility:
        @staticmethod
        def prepare_from(response):
            data = response.json()
            return {key: data[key] for key in ("ref", "isPrivate") if key in data}

    request = ApiGetDatasetRequest()
    request.owner_slug, request.dataset_slug = sys.argv[4].split("/")
    try:
        with api.build_kaggle_client() as client:
            data = client.http_client().call("datasets.DatasetApiService", "GetDataset", request, DatasetVisibility)
        print(json.dumps(data))
    except HTTPError as exc:
        if exc.response is not None:
            print(f"HTTP {exc.response.status_code}", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
main()
"""


class PersistenceError(OSError):
    pass


class PersistenceBudgetStop(PersistenceError):
    pass


class SubprocessCleanupError(PersistenceError):
    pass


class DamagedBackup(PersistenceError):
    pass


class KaggleError(PersistenceError):
    def __init__(self, action, status=None, *, ambiguous=False, ref=None):
        subject = f" for {ref}" if ref else ""
        http = f" (HTTP {status})" if status else ""
        hint = {
            401: "Check that KAGGLE_API_TOKEN is valid and granted to this notebook.",
            403: f"Check that KAGGLE_API_TOKEN belongs to {OWNER} and permits private dataset access.",
            404: "Check that the dataset version or file exists.",
        }.get(status, "Check Kaggle API availability and retry the notebook." if ambiguous or status else "")
        super().__init__(f"Kaggle {action} failed{subject}{http}." + (f" {hint}" if hint else ""))
        self.action = action
        self.status = status
        self.ambiguous = ambiguous


def run_owned(args, *, env, timeout):
    """Bound the command and reap its own process group without draining subprocess pipes."""
    linux = sys.platform == "linux"
    with TemporaryFile() as out, TemporaryFile() as err:
        process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                   start_new_session=linux)
        try:
            process.wait(timeout=timeout)
        finally:
            if linux:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif process.poll() is None:
                process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                raise SubprocessCleanupError("Could not reap the owned Kaggle command after termination") from None
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(args, process.returncode, out.read().decode("utf-8", "replace"),
                                           err.read().decode("utf-8", "replace"))


def _cli(token, *args, timeout=None):
    command = args if args[0] == "config" else ("datasets", *args)
    submit = args[0] in ("create", "version")
    launcher = [sys.executable, "-c", _SUBMIT_ONCE] if submit or args[0] == "privacy" else ["kaggle"]
    try:
        result = run_owned([*launcher, "-W", *command],
                           env={**os.environ, "KAGGLE_API_TOKEN": token, "BRATS_KAGGLE_OWNER": OWNER},
                           timeout=timeout or (600 if submit else 180))
    except subprocess.TimeoutExpired:
        raise KaggleError(args[0], ambiguous=True) from None
    if result.returncode:
        message = result.stderr + "\n" + result.stdout
        status = re.search(r"(?im)(?:^\s*(?:\(|HTTP\s+)?|\bHTTP\s+)(401|403|404|409|429|5\d\d)\b",
                           message)
        # CLI 2.2.6 prints authentication help instead of the HTTP 401 response.
        code = int(status[1]) if status else None
        if code is None and "Authentication required to call the Kaggle API." in message:
            code = 401
        raise KaggleError(args[0], code, ambiguous=code is None)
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
            raise PersistenceBudgetStop("Session budget expired before installing the Kaggle CLI")
        try:
            result = run_owned([sys.executable, "-m", "pip", "install", "-q", "kaggle==2.2.6"],
                               env=os.environ, timeout=min(remaining, 600))
            if result.returncode:
                raise PersistenceError("Kaggle CLI installation failed")
        except SubprocessCleanupError:
            raise
        except (OSError, subprocess.SubprocessError):
            if deadline is not None and perf_counter() >= deadline:
                raise PersistenceBudgetStop("Session budget expired installing the Kaggle CLI") from None
            raise PersistenceError("Could not install Kaggle CLI 2.2.6. Check Kaggle Internet access.") from None
    return KaggleCheckpoints(token)


class KaggleCheckpoints:
    def __init__(self, token):
        self.token = token
        self.deadline = None
        self.owner_verified = False

    def command(self, *args):
        remaining = self.deadline - perf_counter() if self.deadline is not None else float("inf")
        if remaining <= 0:
            raise PersistenceBudgetStop("Session budget expired during checkpoint persistence")
        return _cli(self.token, *args, timeout=min(remaining, 600 if args[0] in ("create", "version") else 180))

    def pause(self, seconds):
        if self.deadline is not None and perf_counter() + seconds >= self.deadline:
            raise PersistenceBudgetStop("Session budget expired before the next checkpoint retry")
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

    def owner_has_dataset(self, ref):
        """Look for an exact ref in all pages of the authenticated owner's private inventory."""
        seen = set()
        page = None
        while True:
            args = ("list", "--mine", "--format", "json(ref)")
            if page is not None:
                args += ("--page-token", page)
            try:
                output = self.read(*args).strip()
            except KaggleError as exc:
                raise KaggleError("list --mine", exc.status, ambiguous=exc.ambiguous, ref=ref) from None
            page = None
            if output.startswith("Next Page Token = "):
                header, _, output = output.partition("\n")
                page = header.removeprefix("Next Page Token = ").strip()
                if not page or page in seen:
                    raise PersistenceError(f"{ref}: Kaggle owner listing returned an invalid page token")
                seen.add(page)
            if output.strip() == "No datasets found":
                entries = []
            else:
                try:
                    entries = json.loads(output)
                    if not isinstance(entries, list) or any(not isinstance(item.get("ref"), str) for item in entries):
                        raise ValueError
                except (ValueError, AttributeError):
                    raise PersistenceError(f"{ref}: Kaggle owner listing returned an invalid response") from None
            if any(item["ref"] == ref for item in entries):
                return True
            if page is None:
                return False

    def status(self, ref):
        if not self.owner_verified:
            try:
                config = self.read("config", "view")
            except KaggleError as exc:
                raise KaggleError("authentication (config view)", exc.status, ambiguous=exc.ambiguous, ref=ref) from None
            if not (re.search(rf"(?m)^- username: {OWNER}\s*$", config)
                    and re.search(r"(?m)^- auth_method: ACCESS_TOKEN\s*$", config)):
                raise PersistenceError(f"{ref}: authentication requires KAGGLE_API_TOKEN from Kaggle owner {OWNER}")
            self.owner_verified = True

        denied = None
        try:
            data = json.loads(self.read("status", ref, "--format", "json"))
            name, version = data["status"], data["current_version_number"]
        except KaggleError as exc:
            if exc.status not in (403, 404):
                raise KaggleError("status", exc.status, ambiguous=exc.ambiguous, ref=ref) from None
            denied = exc.status
        except (ValueError, KeyError, TypeError):
            raise PersistenceError(f"{ref}: Kaggle status returned an invalid response") from None
        else:
            if not isinstance(name, str) or (version is not None and (type(version) is not int or version < 0)):
                raise PersistenceError(f"{ref}: Kaggle status returned invalid version metadata")
            if name == "ready" and not version:
                raise PersistenceError(f"{ref}: Kaggle reported ready without a current version")
            if name not in ("not_found", "notfound") or version:
                return name, version or 0

        # An absent slug can return 403. Only an authenticated owner listing can confirm absence.
        if not self.owner_has_dataset(ref):
            return "missing", 0
        if denied:
            raise KaggleError("status for dataset present in owner inventory", denied, ref=ref)
        raise PersistenceError(f"{ref}: Kaggle status disagrees with the owner inventory. Retry the notebook.")

    def private(self, ref):
        """Check the exact owned dataset using GetDataset's explicit visibility field."""
        for attempt in range(3):
            try:
                data = json.loads(self.command("privacy", ref))
                if isinstance(data, dict) and data.get("ref") == ref:
                    if data.get("isPrivate") is True:
                        return
                    if data.get("isPrivate") is False:
                        raise PersistenceError(f"{ref}: destination is public; private backup refused")
            except KaggleError as exc:
                if exc.status in (401, 403) or attempt == 2:
                    raise KaggleError("GetDataset (privacy check)", exc.status, ambiguous=exc.ambiguous, ref=ref) from None
            except ValueError:
                pass
            if attempt < 2:
                self.pause(2 ** (attempt + 1))
        raise PersistenceError(f"{ref}: GetDataset did not confirm destination owner and privacy")

    def download(self, immutable_ref, name, directory):
        try:
            self.read("download", immutable_ref, "-f", name, "--unzip", "--force", "-q", "-p", str(directory))
        except KaggleError as exc:
            raise KaggleError("download (verification)", exc.status, ambiguous=exc.ambiguous, ref=immutable_ref) from None
        return directory / name

    def wait(self, ref, target):
        previous_deadline = self.deadline
        expires = perf_counter() + 240
        self.deadline = min(expires, previous_deadline) if previous_deadline is not None else expires
        denied = None
        try:
            while True:
                try:
                    status, observed = self.status(ref)
                    denied = None
                except KaggleError as exc:
                    if target != 1 or exc.status not in (403, 404) or not exc.action.startswith("status"):
                        raise
                    # The first version can become listable before its status endpoint is readable.
                    denied = exc
                else:
                    if status == "ready" and observed == target:
                        return
                    if observed > target or status not in ("ready", "pending", "processing", "creating", "missing"):
                        raise PersistenceError(f"{ref}: unexpected version or dataset status ({observed}, {status})")
                self.pause(10)
        except PersistenceBudgetStop:
            reason = f" Last status check: {denied}" if denied else ""
            raise PersistenceError(f"{ref}: could not verify readiness of version {target} before the deadline."
                                   f"{reason} Check Kaggle and rerun to recover.") from None
        finally:
            self.deadline = previous_deadline

    @staticmethod
    def record_attempt(receipt, status, ref, epoch):
        old = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
        verified_ref = old["remote_ref"] if old.get("status") == "verified" else old.get("last_verified_ref")
        verified_epoch = old["epoch"] if old.get("status") == "verified" else old.get("last_verified_epoch")
        atomic_json(receipt, {"status": status, "remote_ref": ref, "epoch": epoch,
                              "last_verified_ref": verified_ref, "last_verified_epoch": verified_epoch})

    def publish(self, ref, target, staging, args):
        """Submit once and reconcile only the expected immutable version."""
        immutable = f"{ref}/{target}"
        submission_error = None
        try:
            self.command(*args, "-p", str(staging), "-r", "skip", "-t", "-q")
        except KaggleError as exc:
            submission_error = KaggleError(args[0], exc.status, ambiguous=exc.ambiguous, ref=immutable)
            if not exc.ambiguous and exc.status not in (409, 429, 500, 502, 503, 504):
                raise submission_error from None
        try:
            self.wait(ref, target)
        except SubprocessCleanupError:
            raise
        except PersistenceError as exc:
            if submission_error:
                raise PersistenceError(f"{submission_error} Reconciliation failed. {exc}") from None
            raise

    def remote_marker(self, immutable, folder):
        try:
            path = self.download(immutable, "recovery.json", folder)
        except KaggleError as exc:
            if exc.status not in (403, 404) or not immutable.endswith("/1"):
                raise
            try:
                stub = self.download(immutable, "checkpoint-dataset.json", folder)
            except KaggleError:
                raise exc from None
            if json.loads(stub.read_text(encoding="utf-8")) != {"dataset": immutable.rsplit("/", 1)[0]}:
                raise PersistenceError(f"{immutable}: unexpected checkpoint dataset placeholder")
            stub.unlink()
            return None
        marker = validate_marker(json.loads(path.read_text(encoding="utf-8")))
        path.unlink()
        return marker

    def backup(self, directory, marker, reports):
        """Create a harmless private placeholder before publishing any checkpoint bytes."""
        ref = self.ref(marker["model_id"])
        started = perf_counter()
        receipt = directory / "remote-backup.json"
        status, current = self.status(ref)
        if status not in ("missing", "ready"):
            raise PersistenceError(f"{ref}: existing dataset is {status}; local checkpoint retained")
        with TemporaryDirectory(dir=directory, prefix="upload-") as temp:
            staging = Path(temp)
            atomic_json(staging / "dataset-metadata.json", {
                "id": ref, "title": f"BraTS2020 comparison v1 {marker['model_id']}",
                "licenses": [{"name": "other"}], "isPrivate": True,
                "description": "Private BraTS2020 model checkpoint recovery. Subject to source data-use terms.",
            })
            if status == "missing":
                stub = staging / "checkpoint-dataset.json"
                atomic_json(stub, {"dataset": ref})
                self.publish(ref, 1, staging, ["create"])
                stub.unlink()
                current = 1
            self.private(ref)
            previous = self.remote_marker(f"{ref}/{current}", staging)
            if previous is not None:
                transition = marker.get("patch_transition")
                migrated = (transition is not None and MODELS[marker["model_id"]]["dim"] == 3
                            and transition["previous_samples_per_epoch"] == LEGACY_PATCH_SAMPLES
                            and transition["new_samples_per_epoch"] == PATCH_SAMPLES
                            and transition["previous_compatibility"] == previous["compatibility"]
                            and previous["epoch"] < transition["first_new_epoch"] <= marker["epoch"])
                if (previous.get("remote_ref") != f"{ref}/{current}"
                        or previous["model_id"] != marker["model_id"]
                        or (previous["compatibility"] != marker["compatibility"] and not migrated)
                        or previous["cache_manifests"] != marker["cache_manifests"]):
                    raise PersistenceError(f"{ref}: existing private backup has incompatible provenance")
                if previous["epoch"] >= marker["epoch"]:
                    same = previous["files"] == marker["files"]
                    try:
                        verified = self._verify(receipt if same else staging / "other-receipt.json",
                                                staging, previous, started, manifest_checked=True)
                    except DamagedBackup:
                        pass
                    else:
                        if not same:
                            raise PersistenceError(f"{ref}: an independent checkpoint already exists at this or a later epoch")
                        return verified

            target = current + 1
            immutable = f"{ref}/{target}"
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
            self.record_attempt(receipt, "upload_requested", immutable, marker["epoch"])
            print(f"{marker['model_id']}: remote upload requested for epoch {marker['epoch']}", flush=True)
            upload_started = perf_counter()
            self.publish(ref, target, staging, ["version", "-m", f"Checkpoint epoch {marker['epoch']}"])
            return self._verify(receipt, staging, payload, started, upload_seconds=perf_counter() - upload_started)

    def _verify(self, receipt, staging, payload, started, *, upload_seconds=None, manifest_checked=False):
        verify_started = perf_counter()
        ref, pinned = payload["remote_ref"].rsplit("/", 1)[0], payload["remote_ref"]
        self.record_attempt(receipt, "upload_completed", pinned, payload["epoch"])
        with TemporaryDirectory(dir=staging, prefix="verify-") as temp:
            folder = Path(temp)
            if not manifest_checked:
                self.private(ref)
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
        state = {**payload, "status": "verified", "persistence_seconds": perf_counter() - started,
                 "upload_seconds": upload_seconds, "verification_seconds": perf_counter() - verify_started}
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
        self.private(ref)
        failures = []
        for candidate in range(version, max(0, version - 2), -1):
            immutable = f"{ref}/{candidate}"
            with TemporaryDirectory(dir=destination.parent, prefix="recovery-") as temp:
                directory = Path(temp)
                try:
                    marker = self.remote_marker(immutable, directory)
                    if marker is None:
                        if version == 1:
                            return False
                        continue
                    if marker.get("remote_ref") != immutable or marker["model_id"] != model_id:
                        raise DatasetError("Recovery metadata points to a different dataset version or model")
                    if marker["epoch"] < minimum_epoch:
                        continue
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
                except KaggleError as exc:
                    if exc.status != 404:
                        raise
                    failures.append(str(exc))
                    continue
                except (ValueError, KeyError, TypeError, RuntimeError, UnpicklingError, EOFError) as exc:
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
        if failures:
            raise PersistenceError(f"{ref}: no verified recovery among the last two versions: {failures}")
        return False

"""Run and evaluate the fixed seven-model Kaggle comparison."""

import gc
import json
from math import isfinite
from pickle import UnpicklingError
from time import perf_counter

import torch

from baseline import (
    BASELINE, BudgetStop, CleanupError, cache_hashes, current_epoch_timings, epoch_fits, epoch_time_required,
    evaluate_best, gpu_preflight, train, training_report, write_report,
)
from checkpoints import (EXPERIMENT, SCHEMA, checkpoint_paths, compatibility, parameter_layout, read_generation,
                         patch_transition, relevant_versions, semantic_settings)
from config import DatasetError
from dataloader import LEGACY_PATCH_SAMPLES, PATCH_SAMPLES, require_kaggle
from kaggle_checkpoints import KaggleCheckpoints, PersistenceBudgetStop, SubprocessCleanupError
from models.segmentation import MODELS


RUN_ERRORS = (ValueError, KeyError, TypeError, OSError, RuntimeError, EOFError, UnpicklingError, ImportError, StopIteration)


def settings_for(model_id, *, epochs=BASELINE["epochs"], workers=BASELINE["workers"], override=None):
    """Combine common defaults with the model's geometry and explicit hardware overrides."""
    spec = MODELS[model_id]
    override = override or {}
    if override.keys() - {"workers", "batch_size"}:
        raise DatasetError(f"{model_id}: only workers and batch_size may be overridden")
    options = {**BASELINE, "epochs": epochs, "workers": workers, "batch_size": spec["batch_size"], **override}
    for key, minimum in (("epochs", 1), ("workers", 0), ("batch_size", 1)):
        if type(options[key]) is not int or options[key] < minimum:
            raise DatasetError(f"{model_id}: {key} must be an integer >= {minimum}")
    workers = options["workers"]
    return {**options, "patch_size": spec.get("patch"), "samples_per_epoch": PATCH_SAMPLES if spec["dim"] == 3 else None,
            "prefetch_factor": 2 if workers else None, "persistent_workers": workers > 0,
            "pin_memory": True, "optimizer": "Adam", "weight_decay": 0, "betas": (0.9, 0.999), "amp": True}


def read_checkpoint_pair(directory, model_id, hashes, *, settings=None, environment=None, marker=None):
    """Check both archives against the generation, epoch history and current training semantics."""
    marker = marker or read_generation(directory)
    best_path, latest_path = checkpoint_paths(directory, marker)
    latest = torch.load(latest_path, map_location="cpu", weights_only=True, mmap=True)
    best = latest if best_path == latest_path else torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
    history = latest["history"]
    limit = latest["settings"]["epochs"]
    if (not history or latest["epoch"] != len(history) or latest["epoch"] > limit
            or [row["epoch"] for row in history] != list(range(1, len(history) + 1))
            or not all(isfinite(row["validation_mean_dice"]) and 0 <= row["validation_mean_dice"] <= 1
                       for row in history)):
        raise DatasetError(f"{directory}: invalid epoch history")
    if settings is not None and settings["epochs"] < limit:
        raise DatasetError(f"{directory}: cannot reduce a previously requested epoch limit")
    best_row = max(history, key=lambda row: row["validation_mean_dice"])
    best_epoch, score = best_row["epoch"], best_row["validation_mean_dice"]
    spec = MODELS[model_id]
    layout = parameter_layout(latest["model"])
    requested = settings or latest["settings"]
    runtime = environment if environment is not None else latest["environment"]
    candidates = {requested["samples_per_epoch"]: requested}
    if spec["dim"] == 3 and requested["samples_per_epoch"] == PATCH_SAMPLES:
        candidates[LEGACY_PATCH_SAMPLES] = {**requested, "samples_per_epoch": LEGACY_PATCH_SAMPLES}
    fingerprints = {count: compatibility(model_id, spec, options, hashes, layout, runtime)
                    for count, options in candidates.items()}
    latest_count = latest["settings"]["samples_per_epoch"]
    transition = latest.get("patch_transition")
    if transition is not None:
        boundary = transition["first_new_epoch"] - 1
        if (spec["dim"] != 3 or latest_count != PATCH_SAMPLES or not 1 <= boundary < latest["epoch"]
                or transition["previous_samples_per_epoch"] != LEGACY_PATCH_SAMPLES
                or transition["new_samples_per_epoch"] != PATCH_SAMPLES
                or transition["previous_compatibility"] != fingerprints.get(LEGACY_PATCH_SAMPLES)
                or transition["global_batch_size"] != latest["settings"]["batch_size"]
                or transition["execution_strategy"] != history[boundary].get("execution_strategy")
                or transition["execution_strategy"] not in ("single_gpu", "data_parallel")
                or transition["optimizer_steps_before_transition"] !=
                sum(row["optimization_steps"] for row in history[:boundary])):
            raise DatasetError(f"{directory}: invalid patch sampling transition")
    if marker.get("patch_transition") != transition:
        raise DatasetError(f"{directory}: patch sampling transition differs from commit marker")
    if spec["dim"] == 3 and any(
        row["samples"] != (LEGACY_PATCH_SAMPLES if transition and row["epoch"] <= boundary else latest_count)
        for row in history
    ):
        raise DatasetError(f"{directory}: epoch sample counts disagree with the checkpoint protocol")
    for state in (best, latest):
        if (state.get("experiment") != EXPERIMENT or state.get("checkpoint_schema") != SCHEMA
                or state.get("model_id") != model_id or state.get("architecture") != spec
                or state["cache_manifests"] != hashes or state["best_epoch"] != best_epoch
                or state["best_validation_mean_dice"] != score
                or not all(key in state for key in ("optimizer", "scaler"))):
            raise DatasetError(f"{directory}: incompatible experiment, model or cache manifests")
        count = state["settings"]["samples_per_epoch"]
        # A retained best archive can predate the one-way sampling transition.
        expected_count = LEGACY_PATCH_SAMPLES if transition and state["epoch"] <= boundary else latest_count
        if (count != expected_count or count not in candidates or parameter_layout(state["model"]) != layout
                or state["compatibility"] != fingerprints[count]
                or semantic_settings(state["settings"]) != semantic_settings(candidates[count])
                or relevant_versions(model_id, state["environment"]) != relevant_versions(model_id, runtime)):
            raise DatasetError(f"{directory}: training compatibility fingerprint differs")
    if best["epoch"] != best_epoch or best["history"] != history[:best_epoch]:
        raise DatasetError(f"{directory}: best checkpoint does not match the latest history")
    if (marker["model_id"] != model_id or marker["epoch"] != latest["epoch"] or marker["best_epoch"] != best_epoch
            or marker["best_validation_mean_dice"] != score or marker["cache_manifests"] != hashes
            or marker["compatibility"] != latest["compatibility"]):
        raise DatasetError(f"{directory}: commit marker disagrees with checkpoint state")
    return latest


def resolve_checkpoint(paths, model_id, hashes, *, settings=None, environment=None):
    """Select the newest verified generation among namespaced locations."""
    candidate = None
    failures = []
    for path in paths:
        if not any((path / name).is_file() for name in ("current.json", "previous.json", "recovery.json")):
            continue
        try:
            marker = read_generation(path)
            state = read_checkpoint_pair(path, model_id, hashes, settings=settings, environment=environment, marker=marker)
            if candidate is None or state["epoch"] > candidate[2]["epoch"]:
                candidate = path, marker, state
        except RUN_ERRORS as exc:
            failures.append(str(exc))
    if candidate is None and failures:
        raise DatasetError(failures[0])
    return candidate or (None, None, None)


def record_training(status, report, local, marker):
    """Summarize an epoch report and mark remote persistence only for the exact committed files."""
    excluded = {"history", "io_history", "environment", "architecture", "settings", "cache_manifests", "experiment"}
    status.update({key: value for key, value in report.items() if key not in excluded})
    status["checkpoint_status"] = "session_local" if report["completed_epochs"] else "unavailable"
    path = local / "remote-backup.json"
    if path.is_file():
        receipt = json.loads(path.read_text(encoding="utf-8"))
        verified = receipt["status"] == "verified"
        if verified and marker and receipt.get("files") == marker["files"]:
            status["checkpoint_status"] = "remote_verified"
        status.update(remote_status=receipt["status"],
                      verified_remote_ref=receipt["remote_ref"] if verified else receipt.get("last_verified_ref"))
        if verified:
            status.update(upload_seconds=receipt.get("upload_seconds"), verification_seconds=receipt.get("verification_seconds"))


def prepare_experiments(root, directories, manifests, settings, *, environment, device, deadline, remote=None,
                        remote_error=None):
    """Recover the unified run and probe real loader batches and GPU execution for pending models."""
    require_kaggle()
    hashes = cache_hashes(directories)
    statuses = {mid: {"model_id": mid, "status": "pending", "completed_epochs": 0,
                      "checkpoint_status": "unavailable"} for mid in MODELS}
    preflights = {}
    calibrated = {}
    for mid in MODELS:
        options = settings[mid]
        local, reports = root / "checkpoints" / mid, root / mid
        row = preflights[mid] = {"model_id": mid, "workers": options["workers"], "batch_size": options["batch_size"]}
        if perf_counter() >= deadline:
            row.update(status="NOT_RUN", reason="Runtime reserve reached")
            continue
        print(f"{mid}: checking checkpoint and preflight", flush=True)
        marker, state = None, None
        operation = "checkpoint discovery"
        try:
            if remote_error:
                raise remote_error
            admission = dict(settings=options, environment=environment)

            def admit(path):
                read_checkpoint_pair(path, mid, hashes, **admission)

            error = None
            try:
                _, marker, state = resolve_checkpoint([local], mid, hashes, **admission)
            except DatasetError as exc:
                state, error = None, exc
            if remote and remote.recover(mid, state["epoch"] + 1 if state else 1, local, admit, reports=reports):
                _, marker, state = resolve_checkpoint([local], mid, hashes, **admission)
                error = None
            if error:
                raise error
            if state is not None:
                completed = state["epoch"] == options["epochs"]
                report = training_report(mid, MODELS[mid], state["settings"], state,
                                         status="completed" if completed else "interrupted")
                record_training(statuses[mid], report, local, marker)
                path = reports / "training.json"
                if not path.is_file() or json.loads(path.read_text(encoding="utf-8"))["history"] != report["history"]:
                    write_report(reports, "training", report, report["history"])
                if completed:
                    row["status"] = "COMPLETED"
                    continue
            if perf_counter() >= deadline:
                raise BudgetStop
            operation = "GPU preflight"
            dimension = MODELS[mid]["dim"]
            if options["workers"] in (4, 8):
                if dimension in calibrated:
                    options["workers"], row["worker_calibration_model"] = calibrated[dimension]
                else:
                    row["calibrate_workers"] = True
            gpu_preflight(mid, options, directories, manifests, device, row, deadline=deadline)
            if row.get("calibrate_workers"):
                calibrated[dimension] = options["workers"], mid
                row["worker_calibration_model"] = mid
                print(f"{mid}: selected {options['workers']} DataLoader workers.", flush=True)
            if state is not None and parameter_layout(state["model"]) != row["parameter_layout"]:
                raise DatasetError("Resumable model layout differs from the preflight model")
            row["status"] = "PASS"
        except (BudgetStop, PersistenceBudgetStop):
            row.update(status="NOT_RUN", reason="Runtime reserve reached")
        except RUN_ERRORS as exc:
            ref = KaggleCheckpoints.ref(mid) if operation == "checkpoint discovery" and (remote or remote_error) else None
            subject = f" ({ref})" if ref and ref not in str(exc) else ""
            error = f"{operation}{subject}: {exc}"
            print(f"{mid}: {error}", flush=True)
            row.update(status="FAIL", reason=str(exc), operation=operation)
            statuses[mid].update(status="failed", error=error)
            if isinstance(exc, (CleanupError, SubprocessCleanupError)):
                statuses[mid]["failure_stage"] = "cleanup"
                break
        finally:
            state = None
            gc.collect()
            torch.cuda.empty_cache()
    rows = [{key: value for key, value in row.items() if key != "parameter_layout"} for row in preflights.values()]
    write_report(root, "preflight", {"experiment": EXPERIMENT, "models": rows, "epoch_times_are_estimates": True}, rows)
    result = ", ".join(f"{row['model_id']}={row['status']}" for row in rows)
    print(f"Global preflight: {result}. {max(0, deadline - perf_counter()):.1f}s until shutdown reserve.", flush=True)
    for row in rows:
        if "estimated_training_seconds" in row:
            print(f"{row['model_id']}: advisory epoch estimate: training {row['estimated_training_seconds']:.1f}s, "
                  f"validation {row['estimated_validation_seconds']:.1f}s.", flush=True)
    return preflights, statuses


def run_experiments(root, directories, manifests, settings, preflights, statuses, *, revision, environment,
                    device, deadline, remote=None, backup_every=3):
    """Train sequentially while time allows and save available reports after a safe stop."""
    require_kaggle()
    hashes = cache_hashes(directories)

    def persist():
        rows = list(statuses.values())
        write_report(root, "comparison", {
            "experiment": EXPERIMENT, "source_revision": revision, "environment": environment,
            "settings": settings, "cache_manifests": hashes, "backup_every_epochs": backup_every,
            "persistence": "private Kaggle Dataset" if remote else "session-local only", "models": rows,
        }, rows)
        timings = [{"model_id": mid, "workers": settings[mid]["workers"], **status}
                   for mid, status in statuses.items()]
        write_report(root, "performance", {"environment": environment, "models": timings}, timings)

    persist()
    if any(row["status"] == "FAIL" for row in preflights.values()):
        print("Global preflight failed. Review preflight.json. Training blocked.", flush=True)
        return list(statuses.values())

    for mid in MODELS:
        options = settings[mid]
        local, reports = root / "checkpoints" / mid, root / mid
        status, probe = statuses[mid], preflights[mid]
        if status["status"] == "completed" and (not remote or status["checkpoint_status"] == "remote_verified"):
            continue
        resume = None
        try:
            _, marker, resume = resolve_checkpoint([local], mid, hashes, settings=options, environment=environment)

            def backup(generation, report, force):
                record_training(status, report, local, generation)
                persist()
                if not remote or not (force or generation["epoch"] % backup_every == 0):
                    return None
                path = local / "remote-backup.json"
                receipt = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                if receipt.get("status") == "verified" and receipt.get("files") == generation["files"]:
                    return None
                try:
                    return remote.backup(local, generation, reports)["persistence_seconds"]
                except Exception as exc:
                    status["failure_stage"] = "cleanup" if isinstance(exc, SubprocessCleanupError) else "remote_backup"
                    print(f"{mid}: remote backup failed after epoch {generation['epoch']}. "
                          f"Local checkpoint preserved. {exc}", flush=True)
                    raise
                finally:
                    record_training(status, report, local, generation)
                    persist()

            if status["status"] == "completed":
                report = training_report(mid, MODELS[mid], resume["settings"], resume, status="completed")
                write_report(reports, "training", report, report["history"])
                backup(marker, report, True)
                continue
            history = resume["history"] if resume is not None else []
            io_path = reports / "epoch_io.json"
            io_history = ([row for row in json.loads(io_path.read_text(encoding="utf-8"))
                           if row["epoch"] <= len(history)] if io_path.is_file() else [])
            now = perf_counter()
            remaining = deadline - now
            transition = patch_transition(resume, options)
            measured, measured_io = current_epoch_timings(history, io_history, transition)
            required = epoch_time_required(measured, measured_io)
            if probe["status"] != "PASS":
                stop_reason = f"preflight {probe['status']}: {probe.get('reason', 'required probe unavailable')}"
            elif not epoch_fits(deadline, measured, measured_io, now=now):
                basis = "measured epoch and checkpoint time" if measured else "minimum first-epoch attempt window"
                stop_reason = f"{basis} needs {required:.1f}s before reserve; {remaining:.1f}s remain"
            else:
                stop_reason = None
            if stop_reason is None:
                if not measured:
                    print(f"{mid}: first epoch under the active protocol admitted with {remaining:.1f}s until reserve "
                          f"(minimum {required:.0f}s; preflight estimate {probe['epoch_estimate_seconds']:.1f}s "
                          "is advisory).", flush=True)
                status["status"] = "running"
                persist()
                report = train(directories, manifests, local, settings=options, device=device, resume=resume,
                               model_id=mid, revision=revision, environment=environment, deadline=deadline,
                               reports=reports, preflight=probe, previous=marker, on_epoch=backup,
                               io_history=io_history)
                write_report(reports, "training", report, report["history"])
                marker = read_generation(local)
                record_training(status, report, local, marker)
                if report["status"] == "completed":
                    continue
                stop_reason = report.get("stop_reason", "training paused before the next epoch")
            elif resume is not None:
                report = training_report(mid, MODELS[mid], resume["settings"], resume, status="interrupted")
            if marker:
                backup(marker, report, True)
            status["stop_reason"] = stop_reason
            print(f"{mid}: run stopped. {stop_reason}.", flush=True)
            if not any(item["completed_epochs"] for item in statuses.values()):
                error = ("No epoch has been committed. Review the timing above and Kaggle's available session "
                         "time before rerunning.")
                status.update(status="failed", error=error)
                status["failure_stage"] = "scheduling"
                print(f"{mid}: {error}", flush=True)
            break
        except RUN_ERRORS as exc:
            status.update(status="failed", error=str(exc))
            if isinstance(exc, (CleanupError, SubprocessCleanupError)):
                status["failure_stage"] = "cleanup"
            status.setdefault("failure_stage", "training")
            print(f"{mid}: stopped. Committed local checkpoints retained. {exc}", flush=True)
            break
        finally:
            resume = None
            cleanup_path = reports / "cleanup.json"
            if cleanup_path.is_file():
                cleanup = json.loads(cleanup_path.read_text(encoding="utf-8"))
                status.update(cleanup_seconds=cleanup["seconds"], cleanup_status=cleanup["status"])
            gc.collect()
            torch.cuda.empty_cache()
            persist()
    return list(statuses.values())


def compare_models(work, inputs, directories, manifests, *, split, device, environment):
    """Evaluate each validation-selected best checkpoint on the requested cohort."""
    require_kaggle()
    from tqdm.auto import tqdm

    hashes = cache_hashes(directories)
    name = "05_model_comparison" if split == "validation" else "06_final_evaluation"
    root = work / "results" / name / EXPERIMENT
    rows, histories, checkpoints = [], {}, {}
    for mid in tqdm(MODELS, desc=split, unit="model"):
        row = {"model_id": mid, "status": "unavailable"}
        state = None
        try:
            local = work / "results" / EXPERIMENT / "checkpoints" / mid
            slug = KaggleCheckpoints.ref(mid).split("/")[1]
            paths = [local, *sorted(inputs.rglob(slug))]
            path, marker, state = resolve_checkpoint(paths, mid, hashes, environment=environment)
            if state is None:
                continue
            completed = state["epoch"] == state["settings"]["epochs"]
            if split == "testing" and not completed:
                row.update(status="incomplete", completed_epochs=state["epoch"])
                continue
            best, _ = checkpoint_paths(path, marker)
            result = evaluate_best(best, directories, manifests, split, device=device, model_id=mid)
            write_report(root / mid, "evaluation", result, result["patients"])
            checkpoints[mid], histories[mid] = best, state["history"]
            report = training_report(mid, MODELS[mid], state["settings"], state,
                                     status="completed" if completed else "incomplete")
            row.update({key: value["mean"] for key, value in result["summary"].items()})
            row.update({key: report[key] for key in ("completed_epochs", "parameters", "training_seconds",
                       "validation_seconds", "samples", "batches", "optimization_steps", "peak_gpu_allocated_bytes")})
            row.update(status="evaluated", training_status=report["status"], patients=result["patient_count"],
                       checkpoint_epoch=result["checkpoint_epoch"])
        except RUN_ERRORS as exc:
            row.update(status="failed", error=str(exc))
        finally:
            state = None
            rows.append(row)
            gc.collect()
            torch.cuda.empty_cache()
            write_report(root, "comparison", {"experiment": EXPERIMENT, "split": split, "models": rows}, rows)
    return rows, histories, checkpoints

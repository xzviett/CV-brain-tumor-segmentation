"""Sequential Kaggle experiments and validation of attached Notebook Outputs."""

import gc
import json
from pathlib import Path
from pickle import UnpicklingError
import shutil
from math import isfinite
from time import perf_counter

import torch

from baseline import BASELINE, cache_hashes, epoch_fits, evaluate_best, gpu_preflight, train, training_report, write_report
from checkpoints import (
    REVIEWED, SCHEMA, atomic_json, checkpoint_paths, commit_generation, compatibility, install_generation,
    parameter_layout, read_generation, relevant_versions, semantic_settings,
)
from config import DatasetError
from dataloader import require_kaggle
from kaggle_checkpoints import PersistenceError
from models.segmentation import MODELS


def settings_for(model_id, overrides=None):
    spec = MODELS[model_id]
    workers = (overrides or {}).get(model_id, 8)
    if type(workers) is not int or workers < 0:
        raise DatasetError(f"{model_id}: workers must be a nonnegative integer")
    if model_id == "unet2d":
        return BASELINE.copy()
    return {**BASELINE, "batch_size": spec["batch_size"], "workers": workers,
            "patch_size": spec.get("patch"), "samples_per_epoch": 516 if spec["dim"] == 3 else None,
            "prefetch_factor": 2 if workers else None, "persistent_workers": workers > 0,
            "pin_memory": True, "optimizer": "Adam", "weight_decay": 0, "betas": (0.9, 0.999), "amp": True}


def read_checkpoint_pair(directory, model_id, hashes, epoch_limit, *, historical=None, settings=None, revision=None,
                         environment=None, marker=None):
    """Read the latest state and check that the best checkpoint is its true best epoch."""
    marker = marker or read_generation(directory)
    best_path, latest_path = checkpoint_paths(directory, marker)
    if not (best_path.is_file() and latest_path.is_file()):
        raise DatasetError(f"{directory}: expected both best.pt and latest.pt")
    best, latest = (torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                    for path in (best_path, latest_path))
    if latest.get("checkpoint_schema") == SCHEMA and marker is None:
        raise DatasetError(f"{directory}: transactional checkpoints require a valid commit marker")
    history = latest["history"]
    limit = epoch_limit if epoch_limit is not None else latest["settings"].get("epochs", BASELINE["epochs"])
    if not history or not 1 <= latest["epoch"] == len(history) <= limit:
        raise DatasetError(f"{directory}: invalid completed epoch count")
    if [row["epoch"] for row in history] != list(range(1, len(history) + 1)):
        raise DatasetError(f"{directory}: invalid epoch history")
    best_row = max(history, key=lambda row: row["validation_mean_dice"])
    best_epoch, score = best_row["epoch"], best_row["validation_mean_dice"]
    for state in (best, latest):
        if state["cache_manifests"] != hashes or state["best_validation_mean_dice"] != score:
            raise DatasetError(f"{directory}: cache manifests or best Dice do not match")
        if not all(key in state for key in ("model", "optimizer", "scaler")):
            raise DatasetError(f"{directory}: incomplete checkpoint state")
        if model_id == "unet2d":
            options = json.loads(json.dumps(state["settings"]))
            if state.get("model_id", "unet2d") != "unet2d" or options != {
                key: value for key, value in historical["settings"].items() if key != "epochs"
            }:
                raise DatasetError(f"{directory}: incompatible legacy U-Net 2D settings")
        elif (state.get("model_id") != model_id or state.get("architecture") != MODELS[model_id]
              or semantic_settings(state["settings"]) != semantic_settings(settings or latest["settings"])):
            raise DatasetError(f"{directory}: incompatible model, configuration or source revision")
        elif state.get("checkpoint_schema") == SCHEMA:
            expected = compatibility(model_id, MODELS[model_id], settings or latest["settings"], hashes,
                                     parameter_layout(state["model"]), environment or latest["environment"])
            if state["compatibility"] != expected:
                raise DatasetError(f"{directory}: training compatibility fingerprint differs")
        elif state.get("source_revision") != (revision or REVIEWED) or (
            environment is not None and any(
                relevant_versions(model_id, environment).get(key) != val
                for key, val in relevant_versions(model_id, state.get("environment")).items()
            )
        ):
            raise DatasetError(f"{directory}: older checkpoint source revision or dependencies are incompatible")
    if best["epoch"] != best_epoch or best["history"] != history[:best_epoch]:
        raise DatasetError(f"{directory}: best.pt does not match latest.pt")
    if model_id == "unet2d" and (history != historical["history"] or best_epoch != historical["best_epoch"]):
        raise DatasetError(f"{directory}: legacy history does not match the recorded Kaggle experiment")
    if marker and (marker["model_id"] != model_id or marker["epoch"] != latest["epoch"]
                   or marker["best_epoch"] != best_epoch or marker["best_validation_mean_dice"] != score
                   or marker["cache_manifests"] != hashes or marker["compatibility"] != latest["compatibility"]):
        raise DatasetError(f"{directory}: commit marker disagrees with checkpoint state")
    if settings is not None and settings["epochs"] < latest["settings"].get("epochs", limit):
        raise DatasetError(f"{directory}: cannot reduce a previously requested epoch limit")
    return latest


def artifact_directory(work, inputs, model_id, hashes, *, historical=None, settings=None, revision=None, environment=None):
    """Prefer local output, otherwise select the most advanced compatible attached pair."""
    local = work / "results/checkpoints" / model_id
    epoch_limit = settings["epochs"] if settings else None
    kwargs = dict(historical=historical, settings=settings, revision=revision, environment=environment)
    roots = sorted(set(inputs.glob("notebooks/*/*")) | set(inputs.iterdir()))
    attached = list(inputs.glob(f"datasets/*/brats-checkpoint-{model_id}"))
    candidates = [local, *(root / "results/checkpoints" / model_id for root in roots),
                  *attached, inputs / f"brats-checkpoint-{model_id}"]
    candidate = None
    failures = []
    for path in candidates:
        if not path.is_dir() or not any(path.glob("*.pt")):
            continue
        try:
            state = read_checkpoint_pair(path, model_id, hashes, epoch_limit, **kwargs)
        except (DatasetError, KeyError, TypeError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
            failures.append(f"{path}: {exc}")
            continue
        if candidate is None or state["epoch"] > candidate[1]["epoch"]:
            candidate = path, state
    if candidate is None and failures:
        raise DatasetError(failures[0])
    return candidate if candidate is not None else (None, None)


def historical_report(historical, *, checkpoint=None):
    unavailable = dict.fromkeys(("validation_dice_WT", "validation_dice_TC", "validation_dice_ET",
                                  "epoch_seconds", "optimization_steps", "peak_gpu_allocated_bytes", "samples"))
    return {
        **historical, "model_id": "unet2d", "architecture": MODELS["unet2d"],
        "status": "completed", "completed_epochs": len(historical["history"]),
        "checkpoint_status": "validated_attached" if checkpoint else "not_attached",
        "best_validation_mean_dice": max(row["validation_mean_dice"] for row in historical["history"]),
        "parameters": None, "training_seconds": None, "optimization_steps": None,
        "peak_gpu_allocated_bytes": None, "source_revision": None, "environment": None,
        "history": [{**unavailable, **row} for row in historical["history"]],
    }


def _restore_pair(source, destination):
    marker = read_generation(source)
    if marker:
        install_generation(source, destination, marker)
        return
    if (source / "recovery.json").is_file():
        marker = json.loads((source / "recovery.json").read_text(encoding="utf-8"))
        install_generation(source, destination, marker)
        return
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "latest.pt"):
        temp = destination / "checkpoint.import.tmp"
        shutil.copyfile(source / name, temp)
        temp.replace(destination / name)


def _cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def run_experiments(work, inputs, directories, manifests, historical, *, revision, environment,
                    device, hours=8, worker_overrides=None, remote=None, backup_every=3,
                    safety_minutes=30, extend_epochs=None, require_all=True):
    """Recover and preflight globally before admitting any training epoch."""
    require_kaggle()
    if not torch.cuda.is_available() or torch.device(device).type != "cuda":
        raise DatasetError("Enable a GPU accelerator before running experiments")
    if (not isfinite(hours) or not isfinite(safety_minutes) or not 0 < safety_minutes < hours * 60
            or type(backup_every) is not int or backup_every < 1
            or set(worker_overrides or {}) - (set(MODELS) - {"unet2d"})
            or (extend_epochs is not None and (type(extend_epochs) is not int or extend_epochs <= BASELINE["epochs"]))):
        raise DatasetError("Check HOURS, safety margin, backup interval, epoch extension and worker overrides")
    from tqdm.auto import tqdm

    hard_deadline = perf_counter() + hours * 3600
    deadline = hard_deadline - safety_minutes * 60
    if remote:
        remote.deadline = hard_deadline - min(60, safety_minutes * 15)
    settings = {mid: settings_for(mid, worker_overrides) for mid in MODELS}
    if extend_epochs:
        for mid in list(MODELS)[1:]:
            settings[mid]["epochs"] = extend_epochs
    hashes = cache_hashes(directories)
    if historical["cache_manifests"] != hashes or len(historical["history"]) != BASELINE["epochs"]:
        raise DatasetError("Attached caches do not match the completed historical U-Net 2D experiment")
    results = work / "results/04_baseline_training"
    statuses = {mid: {"model_id": mid, "status": "pending", "completed_epochs": 0} for mid in MODELS}

    def persist():
        write_report(results, "comparison", {
            "persistence": "private Kaggle Dataset" if remote else "session-local only",
            "backup_every_epochs": backup_every, "safety_minutes": safety_minutes,
            "models": statuses, "source_revision": revision, "time_budget_hours": hours,
        }, list(statuses.values()))

    def locate(mid):
        return artifact_directory(work, inputs, mid, hashes, historical=historical,
                                  settings=None if mid == "unet2d" else settings[mid],
                                  environment=None if mid == "unet2d" else environment)

    def receipt(mid, local):
        path = local / "remote-backup.json"
        if path.is_file():
            metadata = json.loads(path.read_text(encoding="utf-8"))
            statuses[mid].update(remote_status=metadata["status"], remote_ref=metadata["remote_ref"],
                                 remote_epoch=metadata["epoch"],
                                 verified_remote_ref=metadata["remote_ref"] if metadata["status"] == "verified"
                                 else metadata.get("last_verified_ref"))

    persist()
    preflights = {}
    for mid in MODELS:
        local = work / "results/checkpoints" / mid
        folder = results / mid
        state, error = None, None
        try:
            try:
                checkpoint, state = locate(mid)
            except (ValueError, TypeError, KeyError, RuntimeError, EOFError, UnpicklingError) as exc:
                checkpoint, error = None, exc
            if mid == "unet2d":
                report = historical_report(historical, checkpoint=checkpoint)
                if error:
                    report.update(checkpoint_status="incompatible", error=str(error))
                write_report(folder, "training", report, report["history"])
                statuses[mid].update(status="completed", completed_epochs=report["completed_epochs"],
                                     checkpoint_status=report["checkpoint_status"], best_epoch=report["best_epoch"],
                                     best_validation_mean_dice=report["best_validation_mean_dice"])
                print("unet2d: historical baseline complete; skipped training.", flush=True)
                continue
            if remote:
                def admit(path):
                    marker = read_generation(path)
                    if not marker:
                        raise DatasetError("Remote generation is incomplete or corrupted")
                    read_checkpoint_pair(path, mid, hashes, settings[mid]["epochs"], settings=settings[mid],
                                         environment=environment, marker=marker)

                if remote.recover(mid, state["epoch"] + 1 if state else 1, local, admit, reports=folder):
                    checkpoint, state = locate(mid)
                    error = None
            if error:
                raise error
            if state is not None:
                statuses[mid].update(status="completed" if state["epoch"] == settings[mid]["epochs"] else "interrupted",
                                     completed_epochs=state["epoch"], checkpoint_status="available")
                receipt(mid, local)
                if state["epoch"] == settings[mid]["epochs"]:
                    continue
            row = preflights[mid] = {"model_id": mid, "input_shape": None, "batch_size": settings[mid]["batch_size"],
                                     "workers": settings[mid]["workers"], "parameters": None,
                                     "peak_gpu_allocated_bytes": None, "shared_memory_bytes": None,
                                     "epoch_estimate_seconds": None, "status": "FAIL", "reason": None}
            if perf_counter() >= deadline:
                row.update(status="NOT_RUN", reason="No time remains before the shutdown reserve")
                continue
            gpu_preflight(mid, settings[mid], manifests, device, row)
            if state is not None and parameter_layout(state["model"]) != row["parameter_layout"]:
                raise DatasetError("Resumable model layout differs from the preflight model")
            row["status"] = "PASS"
        except (OSError, KeyboardInterrupt) as exc:
            statuses[mid].update(status="interrupted", error=str(exc))
            raise
        except (ValueError, TypeError, KeyError, RuntimeError, EOFError, UnpicklingError, ImportError) as exc:
            row = preflights.setdefault(mid, {"model_id": mid, "status": "FAIL"})
            row["reason"] = str(exc)
            statuses[mid].update(status="failed", error=str(exc))
            if isinstance(exc, RuntimeError) and not isinstance(exc, torch.cuda.OutOfMemoryError) and "CUDA error" in str(exc):
                raise
        finally:
            del state
            _cleanup()
            persist()

    rows = [{key: value for key, value in row.items() if key != "parameter_layout"} for row in preflights.values()]
    write_report(results, "preflight", {"models": rows, "epoch_times_are_estimates": True}, rows)
    print("Global preflight | model | status | input | workers | parameters | peak bytes | shm bytes | estimated epoch s", flush=True)
    for row in rows:
        values = [row.get(key) for key in ("model_id", "status", "input_shape", "workers", "parameters",
                                           "peak_gpu_allocated_bytes", "shared_memory_bytes", "epoch_estimate_seconds")]
        print(" | ".join(map(str, values)), row.get("reason") or "", flush=True)
    if require_all and any(row["status"] == "FAIL" for row in rows):
        raise DatasetError("Global preflight failed. Review preflight.json before training.")

    stop_new_runs = False
    with tqdm(list(MODELS)[1:], desc="Architectures", unit="model") as progress:
        for mid in progress:
            progress.set_postfix(model=mid)
            if statuses[mid]["status"] == "failed":
                continue
            folder = results / mid
            local = work / "results/checkpoints" / mid
            resume = None
            try:
                checkpoint, resume = locate(mid)
                if resume is not None and checkpoint != local:
                    _restore_pair(checkpoint, local)
                marker = read_generation(local)
                best_path, _ = checkpoint_paths(local, marker)
                if resume is not None and not marker and remote:
                    # Adopt a verified flat predecessor without modifying its source files.
                    resume.update(checkpoint_schema=SCHEMA, best_epoch=max(
                        resume["history"], key=lambda row: row["validation_mean_dice"])["epoch"])
                    resume["compatibility"] = compatibility(mid, MODELS[mid], settings[mid], hashes,
                                                           parameter_layout(resume["model"]), environment)
                    resume["environment"] = environment
                    marker = commit_generation(local, resume, best_path, None)
                    best_path, _ = checkpoint_paths(local, marker)

                def backup(generation, force=False):
                    statuses[mid].update(completed_epochs=generation["epoch"], checkpoint_status="session_local")
                    receipt(mid, local)
                    persist()
                    if remote and (force or generation["epoch"] % backup_every == 0):
                        before = local / "remote-backup.json"
                        state = json.loads(before.read_text(encoding="utf-8")) if before.is_file() else {}
                        if state.get("status") == "verified" and state.get("files") == generation["files"]:
                            return None
                        try:
                            return remote.backup(local, generation, folder)["persistence_seconds"]
                        except Exception as exc:
                            statuses[mid].update(remote_error=str(exc))
                            raise PersistenceError(f"{mid}: backup failed; committed local generation retained") from exc
                        finally:
                            receipt(mid, local)
                            persist()
                    return None

                completed = resume is not None and resume["epoch"] == settings[mid]["epochs"]
                if completed:
                    report = training_report(mid, MODELS[mid], settings[mid], resume, status="completed")
                elif stop_new_runs or perf_counter() >= deadline or not epoch_fits(deadline, preflights[mid]["epoch_estimate_seconds"],
                                                     resume["history"] if resume else []):
                    stop_new_runs = True
                    if resume is None:
                        continue
                    report = training_report(mid, MODELS[mid], settings[mid], resume, status="interrupted")
                else:
                    statuses[mid].update(status="running")
                    persist()
                    report = train(directories, manifests, local, settings=settings[mid], device=device,
                                   resume=resume, model_id=mid, revision=revision, environment=environment,
                                   deadline=deadline, reports=folder, preflight=preflights[mid],
                                   previous=marker, best_path=best_path, on_epoch=backup)
                write_report(folder, "training", report, report["history"])
                marker = read_generation(local)
                if marker:
                    elapsed = backup(marker, True)
                    if elapsed is not None:
                        path = folder / "epoch_io.json"
                        io = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
                        if not io or io[-1]["epoch"] != marker["epoch"]:
                            io.append({"epoch": marker["epoch"], "serialization_seconds": None})
                        io[-1]["persistence_seconds"] = elapsed
                        atomic_json(path, io)
                    io_path = folder / "epoch_io.json"
                    if io_path.is_file():
                        report["io_history"] = json.loads(io_path.read_text(encoding="utf-8"))
                        measured = [row["persistence_seconds"] for row in report["io_history"]
                                    if row.get("persistence_seconds") is not None]
                        report["persistence_seconds"] = sum(measured) if measured else None
                        write_report(folder, "training", report, report["history"])
                statuses[mid].update({key: report.get(key) for key in (
                    "status", "completed_epochs", "best_epoch", "best_validation_mean_dice", "parameters",
                    "training_seconds", "validation_seconds", "optimization_steps", "peak_gpu_allocated_bytes",
                    "persistence_seconds",
                )})
                if report["status"] == "interrupted":
                    stop_new_runs = True
            except (OSError, KeyboardInterrupt) as exc:
                generation = read_generation(local)
                completed = generation is not None and generation["epoch"] == settings[mid]["epochs"]
                statuses[mid].update(status="completed" if completed else "interrupted", error=str(exc))
                receipt(mid, local)
                raise
            except (ValueError, TypeError, RuntimeError, ImportError, KeyError, EOFError, UnpicklingError) as exc:
                statuses[mid].update(status="failed", error=str(exc))
                path = folder / "training.json"
                report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
                    "model_id": mid, "architecture": MODELS[mid], "settings": settings[mid], "history": []}
                report.update(status="failed", error=str(exc))
                write_report(folder, "training", report, report["history"])
                print(f"{mid}: {exc}", flush=True)
                if isinstance(exc, RuntimeError) and not isinstance(exc, torch.cuda.OutOfMemoryError) and (
                    "CUDA error" in str(exc) or "DataLoader worker" in str(exc)
                ):
                    raise
            finally:
                del resume
                _cleanup()
                persist()
    return list(statuses.values())


def compare_models(work, inputs, directories, manifests, historical, *, split, device, environment=None):
    """Evaluate available best pairs without using test metrics for selection."""
    require_kaggle()
    from tqdm.auto import tqdm

    hashes = cache_hashes(directories)
    root = work / "results" / ("05_model_comparison" if split == "validation" else "06_final_evaluation")
    rows, histories, checkpoints = [], {}, {}
    for model_id in tqdm(MODELS, desc=split, unit="model"):
        row = {"model_id": model_id, "status": "unavailable"}
        state = None
        try:
            path, state = artifact_directory(work, inputs, model_id, hashes, historical=historical,
                                             environment=environment)
            if state is None:
                continue
            best, _ = checkpoint_paths(path)
            result = evaluate_best(best, directories, manifests, split, device=device, model_id=model_id)
            write_report(root / model_id, "evaluation", result, result["patients"])
            checkpoints[model_id] = best
            histories[model_id] = state["history"]
            row.update({key: value["mean"] for key, value in result["summary"].items()})
            row.update(status="evaluated", training_status="completed" if state["epoch"] == state["settings"].get(
                "epochs", BASELINE["epochs"]) else "incomplete",
                       patients=result["patient_count"], checkpoint_epoch=result["checkpoint_epoch"],
                       parameters=state.get("parameters"),
                       training_seconds=sum(item["epoch_seconds"] for item in state["history"])
                       if "epoch_seconds" in state["history"][0] else None)
        except (DatasetError, KeyError, TypeError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
            row.update(status="failed", error=str(exc))
            if isinstance(exc, RuntimeError) and not isinstance(exc, torch.cuda.OutOfMemoryError) and "CUDA error" in str(exc):
                raise
        finally:
            del state
            rows.append(row)
            _cleanup()
            write_report(root, "comparison", {"split": split, "models": rows}, rows)
    return rows, histories, checkpoints

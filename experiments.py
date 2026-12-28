"""Sequential Kaggle experiments and validation of attached Notebook Outputs."""

import gc
import json
from pathlib import Path
from pickle import UnpicklingError
import shutil
from math import isfinite
from time import perf_counter

import torch

from baseline import BASELINE, cache_hashes, evaluate_best, train, training_report, write_report
from config import DatasetError
from dataloader import require_kaggle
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


def read_checkpoint_pair(directory, model_id, hashes, epoch_limit, *, historical=None, settings=None, revision=None):
    """Read the latest state and check that the best checkpoint is its true best epoch."""
    best_path, latest_path = directory / "best.pt", directory / "latest.pt"
    if not (best_path.is_file() and latest_path.is_file()):
        raise DatasetError(f"{directory}: expected both best.pt and latest.pt")
    best, latest = (torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                    for path in (best_path, latest_path))
    history = latest["history"]
    if not history or not 1 <= latest["epoch"] == len(history) <= epoch_limit:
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
              or (settings is not None and state["settings"] != settings)
              or (revision is not None and state.get("source_revision") != revision)
              or state["settings"] != latest["settings"] or state["source_revision"] != latest["source_revision"]):
            raise DatasetError(f"{directory}: incompatible model, configuration or source revision")
    if best["epoch"] != best_epoch or best["history"] != history[:best_epoch]:
        raise DatasetError(f"{directory}: best.pt does not match latest.pt")
    if model_id == "unet2d" and (history != historical["history"] or best_epoch != historical["best_epoch"]):
        raise DatasetError(f"{directory}: legacy history does not match the recorded Kaggle experiment")
    return latest


def artifact_directory(work, inputs, model_id, hashes, *, historical=None, settings=None, revision=None):
    """Prefer local output, otherwise select the most advanced compatible attached pair."""
    local = work / "results/checkpoints" / model_id
    epoch_limit = (settings or BASELINE)["epochs"]
    kwargs = dict(historical=historical, settings=settings, revision=revision)
    if local.is_dir() and any(local.glob("*.pt")):
        return local, read_checkpoint_pair(local, model_id, hashes, epoch_limit, **kwargs)
    roots = sorted(set(inputs.glob("notebooks/*/*")) | set(inputs.iterdir()))
    candidate = None
    failures = []
    for root in roots:
        path = root / "results/checkpoints" / model_id
        if not path.is_dir():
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
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "latest.pt"):
        temp = destination / "checkpoint.import.tmp"
        shutil.copyfile(source / name, temp)
        temp.replace(destination / name)


def _cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def run_experiments(work, inputs, directories, manifests, historical, *, revision, environment,
                    device, hours=8, worker_overrides=None):
    """Run the remaining models under an epoch-boundary budget."""
    require_kaggle()
    if not torch.cuda.is_available() or torch.device(device).type != "cuda":
        raise DatasetError("Enable a GPU accelerator before running experiments")
    if not isfinite(hours) or hours <= 0 or set(worker_overrides or {}) - (set(MODELS) - {"unet2d"}):
        raise DatasetError("Use a positive time budget and worker overrides for new model IDs")
    from tqdm.auto import tqdm

    settings = {mid: settings_for(mid, worker_overrides) for mid in MODELS}
    hashes = cache_hashes(directories)
    if historical["cache_manifests"] != hashes or len(historical["history"]) != BASELINE["epochs"]:
        raise DatasetError("Attached caches do not match the completed historical U-Net 2D experiment")
    deadline = perf_counter() + hours * 3600
    results = work / "results/04_baseline_training"
    statuses = {mid: {"model_id": mid, "status": "pending", "completed_epochs": None} for mid in MODELS}

    def persist():
        write_report(results, "comparison", {
            "persistence": "Session-local until a private Kaggle Notebook Output version saves the files.",
            "models": statuses, "source_revision": revision, "time_budget_hours": hours,
        }, list(statuses.values()))

    persist()
    stop_new_runs = False
    with tqdm(MODELS, desc="Architectures", unit="model") as progress:
        for model_id in progress:
            progress.set_postfix(model=model_id)
            folder = results / model_id
            local = work / "results/checkpoints" / model_id
            resume = None
            report = None
            try:
                if model_id == "unet2d":
                    checkpoint, _ = artifact_directory(work, inputs, model_id, hashes, historical=historical)
                    report = historical_report(historical, checkpoint=checkpoint)
                    print("unet2d: historical baseline complete; skipped training.", flush=True)
                else:
                    checkpoint, resume = artifact_directory(work, inputs, model_id, hashes,
                                                            settings=settings[model_id], revision=revision)
                    if resume is not None and checkpoint != local:
                        _restore_pair(checkpoint, local)
                    if resume is not None and resume["epoch"] == settings[model_id]["epochs"]:
                        report = training_report(model_id, MODELS[model_id], settings[model_id], resume,
                                                 status="completed")
                        report["checkpoint_status"] = "carried_forward" if checkpoint != local else "session_local"
                    elif stop_new_runs or perf_counter() >= deadline:
                        statuses[model_id].update(status="interrupted" if resume else "pending",
                                                  completed_epochs=resume["epoch"] if resume else 0)
                        continue
                    else:
                        statuses[model_id].update(status="running", completed_epochs=resume["epoch"] if resume else 0)
                        persist()
                        report = train(directories, manifests, local, settings=settings[model_id], device=device,
                                       resume=resume, model_id=model_id, revision=revision, environment=environment,
                                       deadline=deadline, reports=folder)
                        report["checkpoint_status"] = "session_local" if report["completed_epochs"] else "missing"
                write_report(folder, "training", report, report["history"])
                statuses[model_id] = {key: report.get(key) for key in (
                    "model_id", "status", "completed_epochs", "checkpoint_status", "best_epoch",
                    "best_validation_mean_dice", "parameters", "training_seconds", "optimization_steps",
                    "peak_gpu_allocated_bytes",
                )}
                if report["status"] == "interrupted":
                    stop_new_runs = True
            except (OSError, KeyboardInterrupt) as exc:
                statuses[model_id].update(status="interrupted", error=str(exc))
                raise
            except (ValueError, TypeError, DatasetError, RuntimeError, ImportError, KeyError, EOFError, UnpicklingError) as exc:
                statuses[model_id].update(status="failed", error=str(exc))
                if model_id == "unet2d":
                    statuses[model_id].update(status="completed", completed_epochs=len(historical["history"]),
                                              checkpoint_status="incompatible", best_epoch=historical["best_epoch"],
                                              best_validation_mean_dice=max(row["validation_mean_dice"]
                                                                           for row in historical["history"]))
                    report = historical_report(historical)
                    report.update(checkpoint_status="incompatible", error=str(exc))
                    write_report(folder, "training", report, report["history"])
                else:
                    path = folder / "training.json"
                    if path.is_file():
                        report = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        report = {"model_id": model_id, "architecture": MODELS[model_id],
                                  "settings": settings[model_id], "completed_epochs": 0, "history": []}
                    report.update(status="failed", error=str(exc))
                    statuses[model_id].update({key: report.get(key) for key in (
                        "completed_epochs", "best_epoch", "best_validation_mean_dice", "parameters",
                        "training_seconds", "optimization_steps", "peak_gpu_allocated_bytes",
                    )})
                    write_report(folder, "training", report, report["history"])
                print(f"{model_id}: {exc}", flush=True)
                if isinstance(exc, RuntimeError) and not isinstance(exc, torch.cuda.OutOfMemoryError) and (
                    "CUDA error" in str(exc) or "DataLoader worker" in str(exc)
                ):
                    raise
            finally:
                del resume
                _cleanup()
                persist()
    return list(statuses.values())


def compare_models(work, inputs, directories, manifests, historical, *, split, device):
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
            path, state = artifact_directory(work, inputs, model_id, hashes, historical=historical)
            if state is None:
                continue
            result = evaluate_best(path / "best.pt", directories, manifests, split, device=device, model_id=model_id)
            write_report(root / model_id, "evaluation", result, result["patients"])
            checkpoints[model_id] = path / "best.pt"
            histories[model_id] = state["history"]
            row.update({key: value["mean"] for key, value in result["summary"].items()})
            row.update(status="evaluated", training_status="completed" if state["epoch"] == BASELINE["epochs"] else "incomplete",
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

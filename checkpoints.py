"""Checkpoint compatibility and two-generation recovery."""

import ast
from hashlib import sha256 as digest
import inspect
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from textwrap import dedent
from uuid import uuid4

import torch

from config import BRATS2020, DatasetError
from dataloader import LEGACY_PATCH_SAMPLES, PATCH_SAMPLES, sha256


SCHEMA = 3
EXPERIMENT = "brats2020-comparison-v1"
OPERATIONAL = {"epochs", "workers", "prefetch_factor", "persistent_workers", "pin_memory"}


def semantic_settings(settings):
    return {key: value for key, value in settings.items() if key not in OPERATIONAL}


def relevant_versions(model_id, environment):
    libraries = ["torch", "numpy"] + {
        "deeplabv3plus2d": ["torchvision", "segmentation_models_pytorch", "timm"],
        "swinunet2d": ["torchvision"], "swinunetr3d": ["monai", "einops"],
    }.get(model_id, [])
    environment = environment or {}
    return {name: version.split("+")[0] for name in libraries
            if (version := environment.get(name, environment.get(name.replace("_", "-")))) is not None}


def compatibility(model_id, spec, settings, hashes, layout, environment):
    from baseline import optimizer_for, segmentation_loss, epoch_seed, configure_epoch, patient_metrics
    from baseline import predict_patient, sliding_logits
    from dataloader import AxialSlices, VolumePatches, pad_slices
    from models.segmentation import build_model, ConvUNet, padded_shape, SwinUNet2D
    from models.unet import UNet2D, double_conv

    code = [build_model, segmentation_loss, optimizer_for, epoch_seed, configure_epoch, padded_shape,
            patient_metrics, predict_patient]
    code += [VolumePatches] if spec["dim"] == 3 else [AxialSlices, pad_slices]
    if spec["dim"] == 3:
        code.append(sliding_logits)
        if settings["samples_per_epoch"] == PATCH_SAMPLES:
            from baseline import configure_training_epoch
            from dataloader import PatientPatches

            code.extend((PatientPatches, configure_training_epoch))
    code += {
        "unet2d": [UNet2D, double_conv], "unetpp2d": [ConvUNet], "unet3d": [ConvUNet],
        "unetpp3d": [ConvUNet], "swinunet2d": [SwinUNet2D],
    }.get(model_id, [])
    payload = {
        "schema": SCHEMA, "experiment": EXPERIMENT, "model_id": model_id,
        "architecture": spec, "training": semantic_settings(settings),
        "layout": layout, "modalities": BRATS2020.modalities, "encoding": {0: 0, 1: 1, 2: 2, 4: 3},
        "cache_manifests": hashes, "libraries": relevant_versions(model_id, environment),
        "amp_policy": "cuda-float16-gradscaler",
        "code": [ast.dump(ast.parse(dedent(inspect.getsource(item)))) for item in code],
    }
    return digest(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def patch_transition(state, settings):
    """Describe the single approved sampling change without rewriting the old checkpoint."""
    if state is None:
        return None
    if state.get("patch_transition") is not None:
        return state["patch_transition"]
    if state["settings"]["samples_per_epoch"] == LEGACY_PATCH_SAMPLES and settings["samples_per_epoch"] == PATCH_SAMPLES:
        return {"first_new_epoch": state["epoch"] + 1, "previous_samples_per_epoch": LEGACY_PATCH_SAMPLES,
                "new_samples_per_epoch": PATCH_SAMPLES, "previous_compatibility": state["compatibility"],
                "optimizer_steps_before_transition": sum(row["optimization_steps"] for row in state["history"])}
    return None


def parameter_layout(state_dict):
    return [(name, tuple(value.shape), str(value.dtype)) for name, value in state_dict.items()]


def atomic_json(path, document):
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            json.dump(document, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def file_entry(path):
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}


def verify_file(path, entry):
    return (path.is_file() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"])


def validate_marker(marker):
    if (marker.get("schema") != SCHEMA or marker.get("experiment") != EXPERIMENT
            or type(marker.get("epoch")) is not int
            or type(marker.get("best_epoch")) is not int or not 1 <= marker["best_epoch"] <= marker["epoch"]
            or set(marker["files"]) != {"latest", "best"}):
        raise DatasetError("Invalid checkpoint generation marker")
    for entry in marker["files"].values():
        if (not re.fullmatch(r"(?:latest|best)-[0-9a-f]{32}\.pt", entry["name"])
                or type(entry["bytes"]) is not int or entry["bytes"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
            raise DatasetError("Invalid checkpoint file metadata")
    return marker


def read_generation(directory):
    """Choose the newest committed marker with both files intact."""
    for name in ("current.json", "previous.json", "recovery.json"):
        try:
            marker = validate_marker(json.loads((directory / name).read_text(encoding="utf-8")))
            entries = {entry["name"]: entry for entry in marker["files"].values()}
            if all(verify_file(directory / entry["name"], entry) for entry in entries.values()):
                return marker
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def checkpoint_paths(directory, marker=None):
    marker = marker or read_generation(directory)
    if marker is None:
        raise DatasetError(f"{directory}: no valid {EXPERIMENT} checkpoint generation")
    return tuple(directory / marker["files"][role]["name"] for role in ("best", "latest"))


def _publish(directory, marker, previous):
    if previous:
        atomic_json(directory / "previous.json", previous)
    atomic_json(directory / "current.json", marker)
    retained = {item["name"] for generation in (marker, previous) if generation
                for item in generation["files"].values()}
    for path in directory.glob("*.pt"):
        if re.fullmatch(r"(?:latest|best)-[0-9a-f]{32}\.pt", path.name) and path.name not in retained:
            path.unlink()


def commit_generation(directory, state, previous):
    """Publish immutable data first. An improved best shares the latest bytes."""
    name = uuid4().hex
    temp, latest = directory / f"{name}.tmp", directory / f"latest-{name}.pt"
    try:
        torch.save(state, temp)
        with temp.open("rb+") as handle:
            os.fsync(handle.fileno())
        temp.replace(latest)
    finally:
        temp.unlink(missing_ok=True)
    # Confirm the archive metadata before exposing it through a commit marker.
    saved = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
    if saved["epoch"] != state["epoch"] or saved["compatibility"] != state["compatibility"]:
        raise DatasetError("Staged checkpoint metadata does not match the completed epoch")
    del saved
    entry = file_entry(latest)
    if state["best_epoch"] == state["epoch"]:
        best = entry
    else:
        best = previous["files"]["best"]
    if best != entry and not verify_file(directory / best["name"], best):
        raise DatasetError("Cannot commit a generation with a damaged best checkpoint")
    marker = {"schema": SCHEMA, "experiment": EXPERIMENT, "model_id": state["model_id"], "epoch": state["epoch"],
              "best_epoch": state["best_epoch"], "best_validation_mean_dice": state["best_validation_mean_dice"],
              "compatibility": state["compatibility"], "cache_manifests": state["cache_manifests"],
              "files": {"best": best, "latest": entry}}
    if state.get("patch_transition") is not None:
        marker["patch_transition"] = state["patch_transition"]
    _publish(directory, validate_marker(marker), previous)
    return marker


def install_generation(source, destination, marker):
    destination.mkdir(parents=True, exist_ok=True)
    previous = read_generation(destination)
    for entry in {e["name"]: e for e in marker["files"].values()}.values():
        path = destination / entry["name"]
        if not verify_file(path, entry):
            temp = path.with_suffix(".tmp")
            try:
                try:
                    os.link(source / entry["name"], temp)
                except OSError:
                    shutil.copyfile(source / entry["name"], temp)
                if not verify_file(temp, entry):
                    raise DatasetError("Recovered checkpoint checksum mismatch")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    _publish(destination, validate_marker(marker), previous)

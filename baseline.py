"""Train and evaluate the U-Net 2D baseline on patient-isolated caches."""

import csv
import json
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch
from torch.nn import functional as F

from config import BRATS2020, REGION_LABELS, DatasetError
from dataloader import AxialSlices, VolumePatches, patch_loader, require_kaggle, sha256, training_loader
from models.segmentation import MODELS, build_model, padded_shape
from preprocessing import CropBox, restore_segmentation


BASELINE = {
    "epochs": 20, "batch_size": 8, "workers": 4, "shape": (176, 208),
    "learning_rate": 1e-4, "seed": 42,
}


def segmentation_loss(logits, targets):
    probabilities = logits.float().softmax(dim=1)[:, 1:]
    foreground = F.one_hot(targets, num_classes=4).movedim(-1, 1)[:, 1:]
    axes = (0, *range(2, logits.ndim))
    intersection = (probabilities * foreground).sum(dim=axes)
    denominator = probabilities.sum(dim=axes) + foreground.sum(dim=axes)
    dice_loss = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return 0.5 * dice_loss + 0.5 * F.cross_entropy(logits.float(), targets)


@torch.inference_mode()
def predict_patient(model, directory, patient_id, metadata, *, device, batch_size, shape,
                    spec=None, sliding=None):
    """Predict every cached axial slice and restore the raw labels on the native grid."""
    require_kaggle()
    if spec and spec["dim"] == 3 and sliding is None:
        from monai.inferers import sliding_window_inference

        sliding = sliding_window_inference
    volume = np.load(directory / f"{patient_id}_mri.npy", mmap_mode="r", allow_pickle=False)
    z, _, x, y = volume.shape
    raw_labels = np.asarray(BRATS2020.labels, dtype=np.uint8)
    crop = CropBox(metadata["original_shape"], metadata["crop_start"], metadata["crop_stop"])
    if spec and spec["dim"] == 3:
        images = torch.from_numpy(np.moveaxis(volume, 1, 0).copy(order="C"))[None]
        del volume
        logits = sliding(images, roi_size=spec["patch"], sw_batch_size=1, predictor=model,
                         overlap=0.5, mode="gaussian", sw_device=device, device="cpu")
        prediction = raw_labels[logits.argmax(dim=1)[0].numpy()]
        return restore_segmentation(np.moveaxis(prediction, 0, -1), crop)
    h, w = padded_shape((x, y), spec["multiple"] if spec else 16, shape)
    prediction = np.empty((z, x, y), dtype=np.uint8)
    for start in range(0, z, batch_size):
        images = torch.from_numpy(volume[start:start + batch_size].copy()).to(device)
        images = F.pad(images, (0, w - y, 0, h - x))
        logits = model(images)
        classes = logits[:, :, :x, :y].argmax(dim=1).cpu().numpy()
        prediction[start:start + len(classes)] = raw_labels[classes]
    del volume
    return restore_segmentation(np.moveaxis(prediction, 0, -1), crop)


def patient_metrics(prediction, reference, spacing, *, hd95):
    """Use BraTS regions and symmetric 95th-percentile surface distances in millimeters."""
    scores = {}
    for region, labels in REGION_LABELS.items():
        predicted, actual = np.isin(prediction, labels), np.isin(reference, labels)
        a, b = np.count_nonzero(predicted), np.count_nonzero(actual)
        scores[f"dice_{region}"] = 2 * np.count_nonzero(predicted & actual) / (a + b) if a + b else 1.0
        if hd95:
            distance = None
            if not (a or b):
                distance = 0.0
            elif a and b:
                surface_a = predicted & ~binary_erosion(predicted)
                surface_b = actual & ~binary_erosion(actual)
                distances_ab = distance_transform_edt(~surface_b, sampling=spacing)[surface_a]
                distances_ba = distance_transform_edt(~surface_a, sampling=spacing)[surface_b]
                distance = float(np.percentile(np.concatenate((distances_ab, distances_ba)), 95))
            scores[f"hd95_{region}_mm"] = distance
    return scores


def evaluate(model, directory, manifest, *, device, batch_size, shape, hd95, predictions=None, spec=None):
    """Evaluate one held-out patient at a time and aggregate patient-level scores."""
    require_kaggle()
    if manifest["split"] not in ("validation", "testing"):
        raise DatasetError("Evaluation requires a held-out cache")
    model.eval()
    rows = []
    from tqdm.auto import tqdm

    for patient_id, item in tqdm(manifest["patients"].items(), desc=manifest["split"], unit="patient", leave=False):
        started = perf_counter()
        prediction = predict_patient(model, directory, patient_id, item, device=device,
                                     batch_size=batch_size, shape=shape, spec=spec)
        inference_seconds = perf_counter() - started
        mask = np.load(directory / f"{patient_id}_mask.npy", mmap_mode="r", allow_pickle=False)
        crop = CropBox(item["original_shape"], item["crop_start"], item["crop_stop"])
        reference = restore_segmentation(np.moveaxis(mask, 0, -1), crop)
        axes = np.asarray(item["original_affine"])[:3, :3]
        spacing = np.linalg.norm(axes, axis=0)
        if hd95 and not np.allclose(axes.T @ axes, np.diag(spacing**2), atol=1e-5):
            raise DatasetError(f"{patient_id}: HD95 requires orthogonal native voxel axes")
        scores = patient_metrics(prediction, reference, spacing, hd95=hd95)
        scores["mean_dice"] = float(np.mean([scores[f"dice_{region}"] for region in REGION_LABELS]))
        rows.append({"patient_id": patient_id, **scores, "inference_seconds": inference_seconds})
        if predictions is not None:
            np.save(predictions / f"{patient_id}.npy", prediction, allow_pickle=False)
        del prediction, reference, mask
    summary = {}
    for key in rows[0]:
        if key == "patient_id":
            continue
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = {"mean": float(np.mean(values)) if values else None,
                        "std": float(np.std(values)) if values else None, "defined_patients": len(values)}
    return {"split": manifest["split"], "patient_count": len(rows), "summary": summary, "patients": rows}


def write_report(directory, name, report, rows):
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / f"{name}.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(directory / f"{name}.json")
    if rows:
        with temp.open("w", newline="", encoding="utf-8") as file:
            fields = dict.fromkeys(key for row in rows for key in row)
            writer = csv.DictWriter(file, fieldnames=tuple(fields))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(directory / f"{name}.csv")


def cache_hashes(directories):
    return {split: sha256(path / "manifest.json") for split, path in directories.items()}


def training_report(model_id, spec, settings, state, *, status):
    history = state["history"]
    return {
        "model_id": model_id, "architecture": spec, "settings": settings,
        "status": status, "completed_epochs": len(history),
        "cache_manifests": state["cache_manifests"], "source_revision": state["source_revision"],
        "environment": state["environment"], "parameters": state["parameters"],
        "best_epoch": max(history, key=lambda row: row["validation_mean_dice"])["epoch"] if history else None,
        "best_validation_mean_dice": state["best_validation_mean_dice"] if history else None,
        "training_seconds": sum(row["epoch_seconds"] for row in history),
        "optimization_steps": sum(row["optimization_steps"] for row in history),
        "peak_gpu_allocated_bytes": max((row["peak_gpu_allocated_bytes"] for row in history), default=None),
        "history": history,
    }


def gpu_preflight(model, settings, shape, device):
    import os

    workers = settings["workers"]
    # Float32 four-channel image and int64 target; the worker queue holds up to two batches per worker.
    batch_bytes = int(np.prod(shape)) * (4 * 4 + 8) * settings["batch_size"]
    queued = batch_bytes * 2 * workers
    if workers and shutil.disk_usage("/dev/shm").free < queued:
        raise DatasetError(f"Need {queued / 2**20:.0f} MiB of shared memory; lower workers or batch size")
    free_ram = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if free_ram < queued + 4 * batch_bytes:
        raise DatasetError("Insufficient available host RAM for the worker queue and pinned batches")
    previous = [buf.clone() for buf in model.buffers()]
    images = torch.ones((settings["batch_size"], 4, *shape), device=device)
    targets = torch.ones((settings["batch_size"], *shape), dtype=torch.int64, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast(device_type="cuda"):
        logits = model(images)
        if logits.shape != images.shape:
            raise DatasetError(f"Expected logits {tuple(images.shape)}, got {tuple(logits.shape)}")
        loss = segmentation_loss(logits, targets)
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise DatasetError("GPU preflight detected non-finite loss or gradients")
    with torch.no_grad():
        for buf, prior in zip(model.buffers(), previous, strict=True):
            buf.copy_(prior)
    model.zero_grad(set_to_none=True)
    free, total = torch.cuda.mem_get_info(device)
    adam_bytes = sum(p.numel() * p.element_size() * 2 for p in model.parameters())
    if free + torch.cuda.memory_reserved(device) - torch.cuda.max_memory_allocated(device) < adam_bytes:
        raise DatasetError(f"Insufficient GPU memory for Adam on this {total / 2**30:.1f} GiB device")
    print(f"GPU preflight: peak {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB, "
          f"worker queue ? {queued / 2**20:.0f} MiB", flush=True)


def train(directories, manifests, output, *, settings, device, resume=None, model_id="unet2d",
          revision=None, environment=None, deadline=None, reports=None):
    """Train one independent model; the runner supplies a validated resume state."""
    require_kaggle()
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise DatasetError("CUDA is required for training. Enable a GPU in Kaggle Settings > Accelerator.")
    from tqdm.auto import tqdm

    spec = MODELS[model_id]
    patch = spec.get("patch")
    shape = patch or padded_shape(settings["shape"], spec["multiple"], settings["shape"])
    if any(size <= 0 or size % spec["multiple"] for size in shape):
        raise DatasetError(f"{model_id}: incompatible training shape {shape}")
    if settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["workers"] < 0:
        raise DatasetError("Invalid epoch, batch or worker count")
    if not patch:
        for patient_id, item in manifests["training"]["patients"].items():
            if any(size > limit for size, limit in zip(item["files"]["mask"]["shape"][1:], shape, strict=True)):
                raise DatasetError(f"{patient_id}: cached slice exceeds fixed training shape {shape}")

    torch.manual_seed(settings["seed"])
    model = build_model(model_id, spec).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], betas=(0.9, 0.999), weight_decay=0)
    scaler = torch.amp.GradScaler("cuda")
    hashes = cache_hashes(directories)
    history, best_score = [], -1.0
    if resume is not None:
        model.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        history, best_score = list(resume["history"]), resume["best_validation_mean_dice"]
        del resume
    gpu_preflight(model, settings, shape, device)

    order = []
    if patch:
        dataset = VolumePatches(directories["training"], manifests["training"], patch, settings["seed"])
        loader = patch_loader(dataset, order=order, batch_size=settings["batch_size"], workers=settings["workers"])
    else:
        dataset = AxialSlices(directories["training"], manifests["training"])
        loader = training_loader(dataset, shape=shape, batch_size=settings["batch_size"], workers=settings["workers"],
                                 pin_memory=True, seed=settings["seed"])
    output.mkdir(parents=True, exist_ok=True)
    state = {"model_id": model_id, "architecture": spec, "settings": settings, "source_revision": revision,
             "environment": environment, "parameters": parameters, "history": history,
             "best_validation_mean_dice": best_score, "cache_manifests": hashes}
    try:
        for epoch in range(len(history) + 1, settings["epochs"] + 1):
            started = perf_counter()
            if deadline is not None and started + (history[-1]["epoch_seconds"] if history else 0) >= deadline:
                break
            torch.manual_seed(settings["seed"] + epoch - 1)
            if patch:
                samples = settings["samples_per_epoch"]
                order[:] = range((epoch - 1) * samples, epoch * samples)
            else:
                loader.sampler.generator = torch.Generator().manual_seed(settings["seed"] + epoch - 1)
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            total, seen, steps = 0.0, 0, 0
            with tqdm(loader, desc=f"{model_id} epoch {epoch}/{settings['epochs']}", unit="batch", leave=False) as batches:
                for images, targets in batches:
                    images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda"):
                        loss = segmentation_loss(model(images), targets)
                    if not torch.isfinite(loss):
                        raise DatasetError("Training loss is non-finite")
                    scale = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    steps += int(scaler.get_scale() >= scale)
                    total += float(loss.detach()) * len(images)
                    seen += len(images)
                    batches.set_postfix(loss=f"{total / seen:.4f}", slices_or_patches_s=f"{seen / (perf_counter() - started):.1f}")
                    del images, targets, loss
            validation = evaluate(model, directories["validation"], manifests["validation"], device=device,
                                  batch_size=settings["batch_size"], shape=tuple(settings["shape"]), hd95=False, spec=spec)
            scores = {key: validation["summary"][key]["mean"] for key in ("dice_WT", "dice_TC", "dice_ET", "mean_dice")}
            row = {"epoch": epoch, "training_loss": total / seen, "validation_mean_dice": scores["mean_dice"],
                   **{f"validation_dice_{region}": scores[f"dice_{region}"] for region in REGION_LABELS},
                   "epoch_seconds": perf_counter() - started, "optimization_steps": steps, "samples": seen,
                   "gpu": environment.get("gpu") if environment else None,
                   "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device)}
            history.append(row)
            improved = scores["mean_dice"] > best_score
            best_score = max(best_score, scores["mean_dice"])
            state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scaler=scaler.state_dict(), best_validation_mean_dice=best_score)
            temp = output / "checkpoint.tmp.pt"
            for name in (("best.pt", "latest.pt") if improved else ("latest.pt",)):
                torch.save(state, temp)
                temp.replace(output / name)
            if reports is not None:
                status = "completed" if epoch == settings["epochs"] else "interrupted"
                report = training_report(model_id, spec, settings, state, status=status)
                write_report(reports, "training", report, history)
            print(f"{model_id} epoch {epoch}: loss {row['training_loss']:.4f} | "
                  f"WT {scores['dice_WT']:.4f} TC {scores['dice_TC']:.4f} ET {scores['dice_ET']:.4f} "
                  f"mean {scores['mean_dice']:.4f} | {row['epoch_seconds']:.0f}s | "
                  f"peak {row['peak_gpu_allocated_bytes'] / 2**20:.0f} MiB", flush=True)
    finally:
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()
    return training_report(model_id, spec, settings, state,
                           status="completed" if len(history) == settings["epochs"] else "interrupted")


def evaluate_best(checkpoint, directories, manifests, split, *, device, predictions=None, model_id="unet2d"):
    require_kaggle()
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if (checkpoint.name != "best.pt" or state.get("model_id", "unet2d") != model_id
            or state["cache_manifests"] != cache_hashes(directories)
            or state["history"][-1]["validation_mean_dice"] != state["best_validation_mean_dice"]):
        raise DatasetError("Evaluation requires best.pt from the same model and cache manifests")
    legacy = model_id == "unet2d" and "model_id" not in state
    if not legacy and state.get("architecture") != MODELS[model_id]:
        raise DatasetError("Checkpoint architecture does not match the current configuration")
    spec = MODELS[model_id]
    model = build_model(model_id, spec).to(device)
    model.load_state_dict(state["model"], strict=True)
    if predictions is not None:
        predictions.mkdir(parents=True, exist_ok=True)
    settings = state["settings"]
    result = evaluate(model, directories[split], manifests[split], device=device, batch_size=settings["batch_size"],
                      shape=settings["shape"], hd95=True, predictions=predictions, spec=spec)
    result.update({"model_id": model_id, "checkpoint_sha256": sha256(checkpoint), "checkpoint_epoch": state["epoch"],
                   "cache_manifests": state["cache_manifests"],
                   "metrics": {"dice_empty_both": 1, "hd95_empty_both_mm": 0,
                               "hd95_empty_one": None, "hd95_percentile": 95}})
    return result

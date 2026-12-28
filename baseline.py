"""Train and evaluate the U-Net 2D baseline on patient-isolated caches."""

import csv
import json
from pathlib import Path
import random
from shutil import copyfile

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch
from torch.nn import functional as F

from config import BRATS2020, REGION_LABELS, DatasetError
from dataloader import AxialSlices, require_kaggle, sha256, training_loader
from models.unet import UNet2D
from preprocessing import CropBox, restore_segmentation


BASELINE = {
    "epochs": 20, "batch_size": 8, "workers": 4, "shape": (176, 208),
    "learning_rate": 1e-4, "seed": 42,
}


def segmentation_loss(logits, targets):
    probabilities = logits.float().softmax(dim=1)[:, 1:]
    foreground = F.one_hot(targets, num_classes=4).movedim(-1, 1)[:, 1:]
    axes = (0, 2, 3)
    intersection = (probabilities * foreground).sum(dim=axes)
    denominator = probabilities.sum(dim=axes) + foreground.sum(dim=axes)
    dice_loss = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return 0.5 * dice_loss + 0.5 * F.cross_entropy(logits.float(), targets)


@torch.inference_mode()
def predict_patient(model, directory, patient_id, metadata, *, device, batch_size, shape):
    """Predict every cached axial slice and restore the raw labels on the native grid."""
    require_kaggle()
    volume = np.load(directory / f"{patient_id}_mri.npy", mmap_mode="r", allow_pickle=False)
    z, _, x, y = volume.shape
    h, w = (16 * ((max(size, minimum) + 15) // 16) for size, minimum in zip((x, y), shape))
    raw_labels = np.asarray(BRATS2020.labels, dtype=np.uint8)
    prediction = np.empty((z, x, y), dtype=np.uint8)
    for start in range(0, z, batch_size):
        images = torch.from_numpy(volume[start:start + batch_size].copy()).to(device)
        images = F.pad(images, (0, w - y, 0, h - x))
        logits = model(images)
        classes = logits[:, :, :x, :y].argmax(dim=1).cpu().numpy()
        prediction[start:start + len(classes)] = raw_labels[classes]
    crop = CropBox(metadata["original_shape"], metadata["crop_start"], metadata["crop_stop"])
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


def evaluate(model, directory, manifest, *, device, batch_size, shape, hd95, predictions=None):
    """Evaluate one held-out patient at a time and aggregate patient-level scores."""
    require_kaggle()
    if manifest["split"] not in ("validation", "testing"):
        raise DatasetError("Evaluation requires a held-out cache")
    model.eval()
    rows = []
    patient_count = len(manifest["patients"])
    for index, (patient_id, item) in enumerate(manifest["patients"].items(), 1):
        prediction = predict_patient(model, directory, patient_id, item, device=device,
                                     batch_size=batch_size, shape=shape)
        mask = np.load(directory / f"{patient_id}_mask.npy", mmap_mode="r", allow_pickle=False)
        crop = CropBox(item["original_shape"], item["crop_start"], item["crop_stop"])
        reference = restore_segmentation(np.moveaxis(mask, 0, -1), crop)
        axes = np.asarray(item["original_affine"])[:3, :3]
        spacing = np.linalg.norm(axes, axis=0)
        if hd95 and not np.allclose(axes.T @ axes, np.diag(spacing**2), atol=1e-5):
            raise DatasetError(f"{patient_id}: HD95 requires orthogonal native voxel axes")
        scores = patient_metrics(prediction, reference, spacing, hd95=hd95)
        scores["mean_dice"] = float(np.mean([scores[f"dice_{region}"] for region in REGION_LABELS]))
        rows.append({"patient_id": patient_id, **scores})
        if predictions is not None:
            np.save(predictions / f"{patient_id}.npy", prediction, allow_pickle=False)
        if index % 10 == 0 or index == patient_count:
            print(f"{manifest['split']}: evaluated {index}/{patient_count} patients", flush=True)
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
    (directory / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cache_hashes(directories):
    return {split: sha256(path / "manifest.json") for split, path in directories.items()}


def train(directories, manifests, output, *, settings, device, resume=None):
    """Train with the approved optimizer and objective; checkpoint after each full validation."""
    require_kaggle()
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise DatasetError("CUDA is required for training. Enable a GPU in Kaggle Settings > Accelerator.")
    output.mkdir(parents=True, exist_ok=True)
    if resume is None and any(output.glob("*.pt")):
        raise DatasetError("Checkpoint directory is occupied; choose a fresh directory or resume explicitly")
    shape = tuple(settings["shape"])
    if len(shape) != 2 or any(size < 16 or size % 16 for size in shape):
        raise DatasetError("Training shape must contain two positive multiples of 16")
    for patient_id, item in manifests["training"]["patients"].items():
        if any(size > limit for size, limit in zip(item["files"]["mask"]["shape"][1:], shape)):
            raise DatasetError(f"{patient_id}: cached slice exceeds fixed training shape {shape}")
    if settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["workers"] < 0:
        raise DatasetError("Invalid epoch, batch or worker count")
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    amp = device.type == "cuda"
    model = UNet2D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], betas=(0.9, 0.999), weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    hashes = cache_hashes(directories)
    options = {key: value for key, value in settings.items() if key != "epochs"}
    history = []
    best_score = -1.0
    if resume is not None:
        state = torch.load(resume, weights_only=True, map_location="cpu")
        if state["cache_manifests"] != hashes or state["settings"] != options or resume.name != "latest.pt":
            raise DatasetError("Resume requires latest.pt from the same caches and training settings")
        best_path = resume.with_name("best.pt")
        if not best_path.is_file():
            raise DatasetError("Resume also requires the matching best.pt beside latest.pt")
        if output.resolve() != resume.parent.resolve():
            if any(output.glob("*.pt")):
                raise DatasetError("Resume destination already contains checkpoints")
            copyfile(best_path, output / "best.pt")
            copyfile(resume, output / "latest.pt")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        history, best_score = state["history"], state["best_validation_mean_dice"]

    dataset = AxialSlices(directories["training"], manifests["training"])
    loader = training_loader(dataset, shape=shape, batch_size=settings["batch_size"], workers=settings["workers"],
                             pin_memory=amp, seed=seed)
    for epoch in range(len(history) + 1, settings["epochs"] + 1):
        # Seed the sampler, independent of persistent workers and iterator initialization.
        loader.sampler.generator = torch.Generator().manual_seed(seed + epoch - 1)
        model.train()
        total = 0.0
        for batch, (images, targets) in enumerate(loader, 1):
            images, targets = images.to(device, non_blocking=amp), targets.to(device, non_blocking=amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = segmentation_loss(model(images), targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Training loss is non-finite")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(images)
            if batch % 100 == 0:
                print(f"Epoch {epoch}: batch {batch}/{len(loader)}", flush=True)
        validation = evaluate(model, directories["validation"], manifests["validation"], device=device,
                              batch_size=settings["batch_size"], shape=shape, hd95=False)
        score = validation["summary"]["mean_dice"]["mean"]
        history.append({"epoch": epoch, "training_loss": total / len(dataset), "validation_mean_dice": score})
        improved = score > best_score
        best_score = max(score, best_score)
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "settings": options, "history": history,
                 "best_validation_mean_dice": best_score, "cache_manifests": hashes}
        temp = output / "checkpoint.tmp.pt"
        for name in (("best.pt", "latest.pt") if improved else ("latest.pt",)):
            torch.save(state, temp)
            temp.replace(output / name)
        print(f"Epoch {epoch}: loss {history[-1]['training_loss']:.4f}, validation mean Dice {score:.4f}", flush=True)
    best_epoch = max(history, key=lambda row: row["validation_mean_dice"])["epoch"]
    return {"settings": settings, "cache_manifests": hashes, "best_epoch": best_epoch, "history": history}


def evaluate_best(checkpoint, directories, manifests, split, *, device, predictions=None):
    require_kaggle()
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (checkpoint.name != "best.pt" or state["cache_manifests"] != cache_hashes(directories)
            or state["history"][-1]["validation_mean_dice"] != state["best_validation_mean_dice"]):
        raise DatasetError("Evaluation requires best.pt from the same cache manifests")
    model = UNet2D().to(device)
    model.load_state_dict(state["model"])
    if predictions is not None:
        predictions.mkdir(parents=True, exist_ok=True)
    settings = state["settings"]
    result = evaluate(model, directories[split], manifests[split], device=device, batch_size=settings["batch_size"],
                      shape=settings["shape"], hd95=True, predictions=predictions)
    result.update({"checkpoint_sha256": sha256(checkpoint), "checkpoint_epoch": state["epoch"],
                   "cache_manifests": state["cache_manifests"],
                   "metrics": {"dice_empty_both": 1, "hd95_empty_both_mm": 0,
                               "hd95_empty_one": None, "hd95_percentile": 95}})
    return result

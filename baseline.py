"""Train and evaluate segmentation models on patient-isolated caches."""

import csv
import json
from math import ceil, isfinite
from pathlib import Path
import shutil
import subprocess
from statistics import median
from threading import Thread
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch
from torch.nn import functional as F

from config import BRATS2020, REGION_LABELS, DatasetError
from checkpoints import EXPERIMENT, SCHEMA, atomic_json, commit_generation, compatibility, parameter_layout
from dataloader import AxialSlices, VolumePatches, patch_loader, require_kaggle, sha256, training_loader
from models.segmentation import MODELS, build_model, padded_shape
from preprocessing import CropBox, restore_segmentation


BASELINE = {
    "epochs": 20, "batch_size": 8, "workers": 8, "shape": (176, 208),
    "learning_rate": 1e-4, "seed": 42,
}


class BudgetStop(Exception):
    pass


class CleanupError(RuntimeError):
    pass


def close_loader(loader, model_id):
    """Bound PyTorch shutdown and reap only the workers owned by this iterator."""
    started = perf_counter()
    print(f"{model_id}: DataLoader cleanup started.", flush=True)
    iterator = loader._iterator
    if iterator is not None:
        workers = tuple(iterator._workers)
        errors = []

        def shutdown():
            try:
                iterator._shutdown_workers()
            except Exception as exc:
                errors.append(exc)

        cleanup = Thread(target=shutdown, daemon=True, name=f"{model_id}-loader-shutdown")
        cleanup.start()
        cleanup.join(timeout=10)
        # PyTorch can block joining the pin-memory thread and only terminate stragglers.
        for worker in workers:
            if worker.is_alive():
                worker.kill()
        expires = perf_counter() + 5
        for worker in workers:
            worker.join(timeout=max(0, expires - perf_counter()))
        cleanup.join(timeout=max(0, expires - perf_counter()))
        pin = getattr(iterator, "_pin_memory_thread", None)
        if cleanup.is_alive() or any(worker.is_alive() for worker in workers) or (pin and pin.is_alive()) or errors:
            raise CleanupError(f"{model_id}: DataLoader cleanup failed or exceeded its deadline")
        loader._iterator = None
    elapsed = perf_counter() - started
    print(f"{model_id}: DataLoader cleanup completed in {elapsed:.2f}s.", flush=True)
    return elapsed


def optimizer_for(model, settings):
    return torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                            betas=tuple(settings["betas"]), weight_decay=settings["weight_decay"])


def epoch_seed(settings, epoch):
    return settings["seed"] + epoch - 1


def configure_epoch(loader, order, settings, epoch):
    torch.manual_seed(epoch_seed(settings, epoch))
    if settings["samples_per_epoch"] is not None:
        samples = settings["samples_per_epoch"]
        order[:] = range((epoch - 1) * samples, epoch * samples)
    else:
        loader.sampler.generator = torch.Generator().manual_seed(epoch_seed(settings, epoch))


def sliding_logits(model, images, patch, device, sliding=None):
    if sliding is None:
        from monai.inferers import sliding_window_inference

        sliding = sliding_window_inference
    return sliding(images, roi_size=patch, sw_batch_size=1, predictor=model,
                   overlap=0.5, mode="gaussian", sw_device=device, device="cpu")


def segmentation_loss(logits, targets):
    """Mix foreground soft Dice from probabilities with cross entropy on raw logits."""
    probabilities = logits.float().softmax(dim=1)[:, 1:]
    foreground = F.one_hot(targets, num_classes=4).movedim(-1, 1)[:, 1:]
    axes = (0, *range(2, logits.ndim))
    intersection = (probabilities * foreground).sum(dim=axes)
    denominator = probabilities.sum(dim=axes) + foreground.sum(dim=axes)
    dice_loss = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return 0.5 * dice_loss + 0.5 * F.cross_entropy(logits.float(), targets)


def checked_loss(total, samples):
    if not samples:
        raise DatasetError("Training loader produced no samples")
    average = float(total) / samples
    if not isfinite(average):
        raise DatasetError("Training loss is non-finite; the epoch was discarded")
    return average


@torch.inference_mode()
def predict_patient(model, directory, patient_id, metadata, *, device, batch_size, shape,
                    spec=None, sliding=None):
    """Predict every cached axial slice and restore the raw labels on the native grid."""
    require_kaggle()
    volume = np.load(directory / f"{patient_id}_mri.npy", mmap_mode="r", allow_pickle=False)
    z, _, x, y = volume.shape
    raw_labels = np.asarray(BRATS2020.labels, dtype=np.uint8)
    crop = CropBox(metadata["original_shape"], metadata["crop_start"], metadata["crop_stop"])
    if spec and spec["dim"] == 3:
        images = torch.from_numpy(np.moveaxis(volume, 1, 0).copy(order="C"))[None]
        del volume
        logits = sliding_logits(model, images, spec["patch"], device, sliding)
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


def validation_dice(prediction, reference):
    """Use direct comparisons on validated BraTS labels for the epoch Dice calculation."""
    scores = {}
    for region in REGION_LABELS:
        if region == "WT":
            predicted, actual = prediction != 0, reference != 0
        elif region == "TC":
            predicted, actual = (prediction == 1) | (prediction == 4), (reference == 1) | (reference == 4)
        else:
            predicted, actual = prediction == 4, reference == 4
        total = np.count_nonzero(predicted) + np.count_nonzero(actual)
        scores[f"dice_{region}"] = 2 * np.count_nonzero(predicted & actual) / total if total else 1.0
    return scores


def batched_sliding(batch):
    from monai.inferers import sliding_window_inference

    def infer(images, **options):
        return sliding_window_inference(images, **{**options, "sw_batch_size": batch})

    return infer


def evaluate(model, directory, manifest, *, device, batch_size, shape, hd95, predictions=None, spec=None,
             deadline=None, window_batch=1):
    """Evaluate one held-out patient at a time and aggregate patient-level scores."""
    require_kaggle()
    if manifest["split"] not in ("validation", "testing"):
        raise DatasetError("Evaluation requires a held-out cache")
    model.eval()
    rows = []
    sliding = batched_sliding(window_batch) if window_batch > 1 else None
    for index, (patient_id, item) in enumerate(manifest["patients"].items(), 1):
        if deadline is not None and perf_counter() >= deadline:
            raise BudgetStop("training deadline reached during full-volume validation")
        started = perf_counter()
        prediction = predict_patient(model, directory, patient_id, item, device=device,
                                     batch_size=batch_size, shape=shape, spec=spec, sliding=sliding)
        inference_seconds = perf_counter() - started
        mask = np.load(directory / f"{patient_id}_mask.npy", mmap_mode="r", allow_pickle=False)
        crop = CropBox(item["original_shape"], item["crop_start"], item["crop_stop"])
        reference = np.moveaxis(mask, 0, -1)
        if crop.shape != crop.original_shape:
            reference = restore_segmentation(reference, crop)
        if hd95:
            axes = np.asarray(item["original_affine"])[:3, :3]
            spacing = np.linalg.norm(axes, axis=0)
            if not np.allclose(axes.T @ axes, np.diag(spacing**2), atol=1e-5):
                raise DatasetError(f"{patient_id}: HD95 requires orthogonal native voxel axes")
            scores = patient_metrics(prediction, reference, spacing, hd95=True)
        else:
            scores = validation_dice(prediction, reference)
        scores["mean_dice"] = float(np.mean([scores[f"dice_{region}"] for region in REGION_LABELS]))
        rows.append({"patient_id": patient_id, **scores, "inference_seconds": inference_seconds})
        if predictions is not None:
            np.save(predictions / f"{patient_id}.npy", prediction, allow_pickle=False)
        if index % 10 == 0 or index == len(manifest["patients"]):
            print(f"{manifest['split']}: evaluated {index}/{len(manifest['patients'])} patients", flush=True)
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
    """Summarize committed epoch metrics and use the selected validation epoch for regional Dice."""
    history = state["history"]
    best = max(history, key=lambda row: row["validation_mean_dice"]) if history else {}
    return {
        "experiment": EXPERIMENT, "model_id": model_id, "architecture": spec, "settings": settings,
        "status": status, "completed_epochs": len(history),
        "cache_manifests": state["cache_manifests"], "source_revision": state["source_revision"],
        "environment": state["environment"], "parameters": state["parameters"],
        "best_epoch": best.get("epoch"),
        "best_validation_mean_dice": state["best_validation_mean_dice"] if history else None,
        **{f"validation_dice_{region}": best.get(f"validation_dice_{region}") for region in REGION_LABELS},
        "training_seconds": sum(row["training_batch_seconds"] for row in history),
        "validation_seconds": sum(row["validation_seconds"] for row in history),
        **{key: sum(row[key] for row in history) for key in ("optimization_steps", "samples", "batches")},
        "peak_gpu_allocated_bytes": max((row["peak_gpu_allocated_bytes"] for row in history), default=None),
        "history": history,
    }


def training_shape(spec, settings, manifests):
    patch = spec.get("patch")
    shape = patch or padded_shape(settings["shape"], spec["multiple"], settings["shape"])
    if any(size <= 0 or size % spec["multiple"] for size in shape):
        raise DatasetError(f"Incompatible training shape {shape}")
    if not patch and any(any(size > limit for size, limit in zip(item["files"]["mask"]["shape"][1:], shape, strict=True))
                         for item in manifests["training"]["patients"].values()):
        raise DatasetError("Cached slice exceeds the fixed training canvas")
    return shape


def sliding_windows(shape, patch):
    """Count MONAI windows at 50% overlap, including the final boundary window."""
    return int(np.prod([1 + ceil(max(n - p, 0) / max(p // 2, 1))
                        for n, p in zip(shape, patch, strict=True)]))


def epoch_workload(spec, settings, manifests, *, validation_batch=None):
    train = [item["files"]["mask"]["shape"] for item in manifests["training"]["patients"].values()]
    val = [item["files"]["mask"]["shape"] for item in manifests["validation"]["patients"].values()]
    samples = settings["samples_per_epoch"] or sum(shape[0] for shape in train)
    if spec["dim"] == 3:
        patch = spec["patch"]
        units = {"validation_windows": sum(sliding_windows(shape, patch) for shape in val)}
    else:
        units = {"validation_batches": sum(ceil(shape[0] / (validation_batch or settings["batch_size"])) for shape in val)}
    return {"training_samples": samples, "training_batches": ceil(samples / settings["batch_size"]),
            "validation_patients": len(val), **units}


def estimate_epoch(workload, training, inference, scoring, probe_units):
    """Extrapolate steady-state batch, inference-unit and patient scoring timings."""
    train_seconds = workload["training_batches"] * median(training)
    units = workload.get("validation_windows", workload.get("validation_batches"))
    inference_seconds = units * median(inference) / probe_units
    scoring_seconds = workload["validation_patients"] * median(scoring)
    return {"epoch_estimate_seconds": train_seconds + inference_seconds + scoring_seconds,
            "estimated_training_seconds": train_seconds, "estimated_validation_seconds": inference_seconds + scoring_seconds,
            "estimated_inference_seconds": inference_seconds, "estimated_scoring_seconds": scoring_seconds,
            "estimated_serialization_seconds": None}


def epoch_time_required(history, io_history):
    """Give the first unmeasured epoch a five-minute attempt window before the shutdown reserve."""
    if not history:
        return 300
    serialization = [row["serialization_seconds"] for row in io_history[-3:]
                     if row.get("serialization_seconds") is not None]
    return median(row["epoch_seconds"] for row in history[-3:]) + (median(serialization) if serialization else 0)


def epoch_fits(deadline, history, io_history=(), *, now=None):
    return deadline is None or (perf_counter() if now is None else now) + epoch_time_required(history, io_history) < deadline


def probe_timings(operation, synchronize, deadline, *, warmed=None):
    """Keep the two warm-up durations separate from the synchronized steady-state samples."""
    warmup, measured = [], []
    for index in range(8):
        if perf_counter() >= deadline:
            raise BudgetStop
        samples = warmup if index < 2 or (warmed is not None and not warmed()) else measured
        synchronize()
        started = perf_counter()
        operation(index)
        synchronize()
        samples.append(perf_counter() - started)
        if len(measured) == 3:
            return warmup, measured
    raise DatasetError("Preflight could not collect three measurements after AMP/Adam warm-up")


def model_loader(directory, manifest, spec, settings, shape, *, dataset=None):
    """Build the same mmap loader for preflight and training, with a mutable patch order for 3D."""
    order = []
    if spec["dim"] == 3:
        dataset = dataset if dataset is not None else VolumePatches(directory, manifest, shape, settings["seed"])
        loader = patch_loader(dataset, order=order, batch_size=settings["batch_size"], workers=settings["workers"])
    else:
        dataset = dataset if dataset is not None else AxialSlices(directory, manifest)
        loader = training_loader(dataset, shape=shape, batch_size=settings["batch_size"], workers=settings["workers"],
                                 pin_memory=True, seed=settings["seed"])
    return loader, order


def select_workers(trials):
    """Compare matched real-batch medians, using eight only when at least as fast."""
    medians = {count: median(t for trial in trials if trial["workers"] == count
                              for t in trial["training_probe_seconds"])
               for count in {trial["workers"] for trial in trials}}
    return min(medians, key=lambda count: (medians[count], -count))


def gpu_preflight(model_id, settings, directories, manifests, device, row, *, deadline):
    """Fill the probe row with real loader geometry, CUDA step measurements and an epoch estimate."""
    import os

    spec = MODELS[model_id]
    shape = training_shape(spec, settings, manifests)
    workers = settings["workers"]
    batch = settings["batch_size"]
    batch_bytes = int(np.prod(shape)) * 24 * batch
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    cgroup = [Path("/sys/fs/cgroup") / name for name in ("memory.max", "memory.current")]
    if all(path.is_file() for path in cgroup):
        limit = cgroup[0].read_text().strip()
        if limit.isdecimal():
            available = min(available, int(limit) - int(cgroup[1].read_text()))
    val_shapes = [item["files"]["mask"]["shape"] for item in manifests["validation"]["patients"].values()]
    host_inference = max(int(np.prod(s)) for s in val_shapes) * 48
    available_queue = min(shutil.disk_usage("/dev/shm").free, available - 4 * batch_bytes - host_inference)
    candidates = (4, 8, 8, 4) if row.get("calibrate_workers") else (workers, 4) if workers == 8 else (workers,)
    candidates = [count for count in candidates if batch_bytes * 2 * count <= available_queue]
    if not candidates:
        raise DatasetError("Insufficient RAM or shared memory for the DataLoader and validation volume")
    if not row.get("calibrate_workers") or len(set(candidates)) == 1:
        candidates = candidates[:1]
    row.update(input_shape=(batch, 4, *shape), batch_size=batch)
    started = perf_counter()
    row["gpu_available_bytes"] = torch.cuda.mem_get_info(device)[0]

    def sync():
        torch.cuda.synchronize(device)

    sync()
    row["cuda_setup_seconds"] = perf_counter() - started
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        def train_probe(count, dataset):
            started = perf_counter()
            torch.manual_seed(settings["seed"])
            torch.cuda.reset_peak_memory_stats(device)
            model = build_model(model_id, spec).to(device)
            row["parameters"] = sum(p.numel() for p in model.parameters())
            row["parameter_layout"] = parameter_layout(model.state_dict())
            optimizer = optimizer_for(model, settings)
            scaler = torch.amp.GradScaler("cuda")
            sync()
            row["model_setup_seconds"] = perf_counter() - started

            started = perf_counter()
            loader, order = model_loader(directories["training"], manifests["training"], spec,
                                         {**settings, "workers": count}, shape, dataset=dataset)
            dataset = loader.dataset
            configure_epoch(loader, order, settings, 1)
            iterator = None
            load_times = []
            transfers = []
            row["loader_setup_seconds"] = perf_counter() - started

            def train_step(index):
                load_started = perf_counter()
                images, targets = next(iterator)
                load_times.append(perf_counter() - load_started)
                if index < 2:
                    if (images.shape != (batch, 4, *shape) or targets.shape != (batch, *shape)
                            or images.dtype != torch.float32 or targets.dtype != torch.int64
                            or not torch.isfinite(images).all() or targets.min() < 0 or targets.max() > 3):
                        raise DatasetError("Cached batch has invalid shape, MRI values or class indices")
                    row.update(target_shape=tuple(targets.shape), encoded_labels=targets.unique().tolist())
                transfer_start = torch.cuda.Event(enable_timing=True)
                transfer_end = torch.cuda.Event(enable_timing=True)
                transfer_start.record()
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                transfer_end.record()
                transfers.append((transfer_start, transfer_end))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    if logits.shape != images.shape:
                        raise DatasetError(f"Expected logits {tuple(images.shape)}, got {tuple(logits.shape)}")
                    loss = segmentation_loss(logits, targets)
                if not torch.isfinite(loss):
                    raise DatasetError("Non-finite preflight loss")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            try:
                iterator = iter(loader)
                row["loader_setup_seconds"] = perf_counter() - started
                train_warmup, train_times = probe_timings(train_step, sync, deadline, warmed=lambda: bool(optimizer.state))
                row["loader_batches"] = len(train_warmup) + len(train_times)
            finally:
                cleanup_seconds = close_loader(loader, model_id)
                del iterator, loader
            del optimizer, scaler
            return model, dataset, {"workers": count, "training_warmup_seconds": train_warmup,
                                    "training_probe_seconds": train_times, "loader_wait_probe_seconds": load_times[-3:],
                                    "h2d_probe_ms": [start.elapsed_time(end) for start, end in transfers[-3:]],
                                    "training_batches_per_second": 1 / median(train_times),
                                    "loader_wait_batches_per_second": 1 / median(load_times[-3:]),
                                    "loader_setup_seconds": row["loader_setup_seconds"],
                                    "cleanup_seconds": cleanup_seconds}

        dataset, model = None, None
        trials = []
        for count in candidates:
            del model
            model, dataset, trial = train_probe(count, dataset)
            trials.append(trial)
        if row.get("calibrate_workers"):
            try:
                snapshot = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    timeout=3, capture_output=True, text=True, check=True,
                ).stdout.splitlines()
                row["gpu_utilization_snapshot"] = [dict(zip(("index", "utilization_percent", "memory_MiB"),
                                                           line.strip().split(", "))) for line in snapshot]
            except (OSError, subprocess.SubprocessError):
                row["gpu_utilization_snapshot"] = None
        workers = select_workers(trials)
        settings["workers"] = workers
        chosen = [trial for trial in trials if trial["workers"] == workers]
        train_times = [seconds for trial in chosen for seconds in trial["training_probe_seconds"]]
        row.update(chosen[-1], training_probe_seconds=train_times, training_batches_per_second=1 / median(train_times),
                   training_samples_per_second=batch / median(train_times),
                   shared_memory_bytes=batch_bytes * 2 * workers,
                   worker_trials=trials if row.get("calibrate_workers") else [],
                   loader_cleanup_seconds=sum(trial["cleanup_seconds"] for trial in trials))
        del dataset
        model.zero_grad(set_to_none=True)
        model.eval()

        started = perf_counter()
        items = manifests["validation"]["patients"]
        patient_id = max(items, key=lambda pid: np.prod(items[pid]["files"]["mask"]["shape"]))
        volume = np.load(directories["validation"] / f"{patient_id}_mri.npy", mmap_mode="r", allow_pickle=False)
        middle = np.asarray((volume.shape[0], *volume.shape[2:])) // 2
        if spec["dim"] == 3:
            patch = spec["patch"]
            start = np.maximum(middle - np.asarray(patch) // 2, 0)
            z, x, y = (slice(a, a + n + 1) for a, n in zip(start, patch, strict=True))
            block = volume[z, :, x, y]
            example = torch.from_numpy(np.moveaxis(block, 1, 0).copy(order="C"))[None]
            base_batch, probe_units = 1, sliding_windows(example.shape[2:], patch)
        else:
            height, width = padded_shape(volume.shape[2:], spec["multiple"], settings["shape"])
            start = max(0, int(middle[0]) - batch)
            example = torch.from_numpy(volume[start:start + 2 * batch].copy())
            example = F.pad(example, (0, width - volume.shape[-1], 0, height - volume.shape[-2]))
            base_batch, probe_units = batch, len(example)
        del volume
        row["validation_setup_seconds"] = perf_counter() - started

        def validation_probe(size):
            sliding = batched_sliding(size) if spec["dim"] == 3 else None
            labels = None

            def infer_step(index):
                nonlocal labels
                with torch.inference_mode():
                    logits = ([sliding_logits(model, example, patch, device, sliding)] if sliding
                              else [model(batch.to(device)) for batch in example.split(size)])
                    prediction = torch.cat([output.argmax(dim=1).cpu() for output in logits])
                    if index == 0:
                        if not all(torch.isfinite(output).all() for output in logits):
                            raise DatasetError("Representative validation inference has non-finite logits")
                        expected = (example.shape[0], *example.shape[2:])
                        if prediction.shape != expected:
                            raise DatasetError("Representative validation inference has invalid geometry")
                        labels = prediction

            warmup, times = probe_timings(infer_step, sync, deadline)
            return labels, warmup, times

        expected, infer_warmup, infer_times = validation_probe(base_batch)
        selected = base_batch
        row["validation_batch_probe"] = {"reference_seconds": median(infer_times)}
        try:
            candidate, candidate_warmup, candidate_times = validation_probe(base_batch * 2)
        except (torch.cuda.OutOfMemoryError, IndexError) as exc:
            row["validation_batch_probe"]["reason"] = type(exc).__name__
        else:
            equal = torch.equal(candidate, expected)
            row["validation_batch_probe"].update(candidate_seconds=median(candidate_times), labels_equal=equal)
            if equal and median(candidate_times) < median(infer_times):
                selected = base_batch * 2
                infer_warmup, infer_times = candidate_warmup, candidate_times
        row.update(validation_batch_size=selected if spec["dim"] == 2 else batch,
                   validation_window_batch=selected if spec["dim"] == 3 else 1)
        if spec["dim"] == 2:
            probe_units = ceil(probe_units / selected)
        item = items[patient_id]
        crop = CropBox(item["original_shape"], item["crop_start"], item["crop_stop"])
        mask = np.load(directories["validation"] / f"{patient_id}_mask.npy", mmap_mode="r", allow_pickle=False)
        prediction = np.zeros(crop.original_shape, dtype=np.uint8)

        def score_patient(_):
            reference = np.moveaxis(mask, 0, -1)
            if crop.shape != crop.original_shape:
                reference = restore_segmentation(reference, crop)
            validation_dice(prediction, reference)

        _, score_times = probe_timings(score_patient, sync, deadline)
        workload = epoch_workload(spec, settings, manifests, validation_batch=row["validation_batch_size"])
        row.update(workload,
                   inference_warmup_seconds=infer_warmup, inference_probe_seconds=infer_times,
                   inference_units_per_probe=probe_units, scoring_probe_seconds=score_times,
                   peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device))
        row.update(estimate_epoch(workload, train_times, infer_times, score_times, probe_units))


def train(directories, manifests, output, *, settings, device, resume=None, model_id="unet2d",
          revision=None, environment=None, deadline=None, reports=None, preflight=None, previous=None,
          on_epoch=None, io_history=()):
    """Train one independent model; the runner supplies a validated resume state."""
    require_kaggle()
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise DatasetError("CUDA is required for training. Enable a GPU in Kaggle Settings > Accelerator.")
    spec = MODELS[model_id]
    shape = training_shape(spec, settings, manifests)
    if preflight is None or preflight.get("status") != "PASS":
        raise DatasetError("A successful global GPU preflight is required")
    torch.manual_seed(settings["seed"])
    model = build_model(model_id, spec).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = optimizer_for(model, settings)
    scaler = torch.amp.GradScaler("cuda")
    hashes = cache_hashes(directories)
    history, best_score = [], -1.0
    if resume is not None:
        model.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        history, best_score = list(resume["history"]), resume["best_validation_mean_dice"]
        del resume

    layout = parameter_layout(model.state_dict())
    if layout != preflight["parameter_layout"]:
        raise DatasetError("Training model layout differs from GPU preflight")
    fingerprint = compatibility(model_id, spec, settings, hashes, layout, environment)
    loader, order = model_loader(directories["training"], manifests["training"], spec, settings, shape)
    output.mkdir(parents=True, exist_ok=True)
    state = {"experiment": EXPERIMENT, "model_id": model_id, "architecture": spec, "settings": settings,
             "source_revision": revision,
             "environment": environment, "parameters": parameters, "history": history,
             "best_validation_mean_dice": best_score, "cache_manifests": hashes,
             "checkpoint_schema": SCHEMA, "compatibility": fingerprint}
    best_epoch = max(history, key=lambda row: row["validation_mean_dice"])["epoch"] if history else None
    io_history = list(io_history)
    stop_reason = None
    steps = 0

    def count_step(*_):
        nonlocal steps
        steps += 1

    step_hook = optimizer.register_step_post_hook(count_step)
    try:
        for epoch in range(len(history) + 1, settings["epochs"] + 1):
            started = perf_counter()
            remaining = deadline - started if deadline is not None else float("inf")
            if not epoch_fits(deadline, history, io_history, now=started):
                required = epoch_time_required(history, io_history)
                stop_reason = f"epoch {epoch} needs {required:.1f}s before reserve; {remaining:.1f}s remain after setup"
                print(f"{model_id}: training paused. {stop_reason}.", flush=True)
                break
            print(f"{model_id}: epoch {epoch}/{settings['epochs']} started; "
                  f"{remaining:.1f}s until shutdown reserve.", flush=True)
            configure_epoch(loader, order, settings, epoch)
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            total = next(model.parameters()).new_zeros((), dtype=torch.float64)
            seen = steps = 0
            for batches_seen, (images, targets) in enumerate(loader, 1):
                if deadline is not None and perf_counter() >= deadline:
                    raise BudgetStop("training deadline reached during batch processing")
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = segmentation_loss(model(images), targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total.add_(loss.detach(), alpha=len(images))
                seen += len(images)
                if batches_seen % 100 == 0:
                    average = checked_loss(total, seen)
                    elapsed = perf_counter() - started
                    print(f"{model_id} epoch {epoch}: batch {batches_seen}/{len(loader)} | loss {average:.4f} | "
                          f"{batches_seen / elapsed:.2f} batches/s | {seen / elapsed:.1f} samples/s", flush=True)
                del images, targets, loss
            average = checked_loss(total, seen)
            validation_started = perf_counter()
            validation = evaluate(model, directories["validation"], manifests["validation"], device=device,
                                  batch_size=preflight.get("validation_batch_size", settings["batch_size"]),
                                  shape=tuple(settings["shape"]), hd95=False, spec=spec,
                                  window_batch=preflight.get("validation_window_batch", 1),
                                  deadline=deadline)
            finished = perf_counter()
            if deadline is not None and finished >= deadline:
                raise BudgetStop("training deadline reached at the end of validation")
            scores = {key: validation["summary"][key]["mean"] for key in ("dice_WT", "dice_TC", "dice_ET", "mean_dice")}
            row = {"epoch": epoch, "training_loss": average, "validation_mean_dice": scores["mean_dice"],
                   **{f"validation_dice_{region}": scores[f"dice_{region}"] for region in REGION_LABELS},
                   "epoch_seconds": finished - started, "optimization_steps": steps, "samples": seen,
                   "batches": batches_seen, "training_batch_seconds": validation_started - started,
                   "batches_per_second": batches_seen / (validation_started - started),
                   "samples_per_second": seen / (validation_started - started),
                   "validation_seconds": finished - validation_started, "workers": settings["workers"],
                   "gpu": environment.get("gpu") if environment else None,
                   "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
                   "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device)}
            history.append(row)
            improved = scores["mean_dice"] > best_score
            best_score = max(best_score, scores["mean_dice"])
            if improved:
                best_epoch = epoch
            state.update(epoch=epoch, best_epoch=best_epoch, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), best_validation_mean_dice=best_score)
            save_started = perf_counter()
            previous = commit_generation(output, state, previous)
            io_row = {"epoch": epoch, "serialization_seconds": perf_counter() - save_started,
                      "persistence_seconds": None}
            io_history.append(io_row)
            status = "completed" if epoch == settings["epochs"] else "interrupted"
            report = training_report(model_id, spec, settings, state, status=status)
            report["io_history"] = io_history
            if reports is not None:
                write_report(reports, "training", report, history)
            print(f"{model_id} epoch {epoch}: loss {row['training_loss']:.4f} | "
                  f"WT {scores['dice_WT']:.4f} TC {scores['dice_TC']:.4f} ET {scores['dice_ET']:.4f} "
                  f"mean {scores['mean_dice']:.4f} | train {row['training_batch_seconds']:.1f}s "
                  f"({row['batches_per_second']:.2f} batches/s) | validation {row['validation_seconds']:.1f}s | "
                  f"epoch {row['epoch_seconds']:.1f}s | checkpoint {io_row['serialization_seconds']:.1f}s | "
                  f"measured next-epoch requirement {epoch_time_required(history, io_history):.1f}s | "
                  f"peak {row['peak_gpu_allocated_bytes'] / 2**20:.0f} MiB", flush=True)
            try:
                if on_epoch:
                    io_row["persistence_seconds"] = on_epoch(previous, report, epoch == settings["epochs"])
            finally:
                if reports is not None:
                    atomic_json(reports / "epoch_io.json", io_history)
    except BudgetStop as exc:
        stop_reason = f"epoch {epoch} discarded: {exc}"
        print(f"{model_id}: {stop_reason}.", flush=True)
    finally:
        step_hook.remove()
        cleanup_started = perf_counter()
        cleanup_status = "failed"
        try:
            cleanup_seconds = close_loader(loader, model_id)
            cleanup_status = "completed"
        finally:
            if reports is not None:
                write_report(reports, "cleanup", {"status": cleanup_status,
                             "seconds": perf_counter() - cleanup_started}, [])
    report = training_report(model_id, spec, settings, state,
                             status="completed" if len(history) == settings["epochs"] else "interrupted")
    report["io_history"] = io_history
    report["cleanup_seconds"] = cleanup_seconds
    report["estimated_remaining_seconds"] = max(0, settings["epochs"] - len(history)) * epoch_time_required(
        history, io_history) if history else None
    if stop_reason:
        report["stop_reason"] = stop_reason
    return report


def evaluate_best(checkpoint, directories, manifests, split, *, device, predictions=None, model_id="unet2d"):
    require_kaggle()
    checkpoint = Path(checkpoint)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if (state.get("experiment") != EXPERIMENT or state.get("checkpoint_schema") != SCHEMA
            or state.get("model_id") != model_id
            or state["cache_manifests"] != cache_hashes(directories)
            or state["history"][-1]["validation_mean_dice"] != state["best_validation_mean_dice"]):
        raise DatasetError("Evaluation requires best.pt from the same model and cache manifests")
    if state.get("architecture") != MODELS[model_id]:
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

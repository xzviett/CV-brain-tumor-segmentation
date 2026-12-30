"""Export and read one float32 BraTS2020 cache per labeled split."""

from bisect import bisect_right
from collections.abc import Iterable
from contextlib import suppress
from functools import partial
from hashlib import file_digest
from itertools import accumulate
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic, sleep

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import BRATS2020, REGION_LABELS, SPLIT_SEED, DatasetError
from dataset import load_patient, split_patients
from preprocessing import (
    APPROVED_LABEL_CORRECTIONS, DEFAULT_MARGIN, MIN_STD, CropBox, preprocess_patient, restore_segmentation,
)


KAGGLE_CACHES = {
    "training": "viettranxuan/brats2020-preprocessed-train",
    "validation": "viettranxuan/brats2020-preprocessed-val",
    "testing": "viettranxuan/brats2020-preprocessed-test",
}
KAGGLE_WORK = Path("/kaggle/working")
SPLIT_COUNTS = {"training": 258, "validation": 55, "testing": 56}
LAYOUT = {"mri": "ZCXY", "mask": "ZXY"}
LABELED_IDS = {f"BraTS20_Training_{i:03d}" for i in range(1, 370)}


def require_kaggle():
    if sys.platform != "linux" or not Path("/kaggle/input").is_dir() or not KAGGLE_WORK.is_dir():
        raise DatasetError("Run dataset export, training and full-volume evaluation on Kaggle")


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _valid_git_revision(revision):
    return isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", revision) is not None


def export_split(directory, records, split, revision, *, config=BRATS2020):
    """Export one split to an empty directory; leave partial files on failure."""
    require_kaggle()
    directory = Path(directory)
    if not _valid_git_revision(revision):
        raise DatasetError("Expected a full SHA-1 or SHA-256 Git commit hash")
    if split not in KAGGLE_CACHES or any(directory.iterdir()):
        raise DatasetError("Expected an empty cache directory and labeled split")
    records = {record.patient_id: record for record in records}
    if len(records) != config.splits["training"].expected_patients:
        raise DatasetError("Raw labeled cohort count does not match the source configuration")
    ids = split_patients(records)[split]
    manifest = {
        "schema": 1, "split": split, "source": config.source, "git_commit": revision,
        "preprocessing": {
            "split_seed": SPLIT_SEED, "margin": DEFAULT_MARGIN, "min_std": MIN_STD,
            "modalities": list(config.modalities), "labels": list(config.labels),
            "native_shape": list(config.shape), "layout": LAYOUT,
        },
        "patients": {},
    }
    print(f"{split}: free disk {shutil.disk_usage(directory).free / 2**30:.2f} GiB", flush=True)
    written = largest = 0
    for i, patient_id in enumerate(ids, 1):
        raw = load_patient(records[patient_id], config)
        result = preprocess_patient(patient_id, raw, split=split)
        mask = result.volumes.segmentation
        if mask is None:
            raise DatasetError(f"{patient_id}: labeled cache requires a segmentation")
        reference = result.corrected_segmentation
        if reference is None:
            reference = raw.segmentation
        if not np.array_equal(restore_segmentation(mask, result.crop), reference):
            raise DatasetError(f"{patient_id}: cached crop would change its reference mask")
        stats = result.statistics
        item = {
            "original_shape": stats["original_shape"], "original_affine": stats["original_affine"],
            "crop_start": stats["crop_start"], "crop_stop": stats["crop_stop"],
            "corrected_voxels_by_label": stats["corrected_voxels_by_label"],
            "held_out_mri_crop_discarded_by_label": stats["held_out_mri_crop_discarded_by_label"],
            "files": {},
        }
        crop_loss = item["held_out_mri_crop_discarded_by_label"]
        if crop_loss and any(crop_loss.values()):
            print(f"{patient_id}: MRI-only box would discard labels {crop_loss}; using the held-out native grid",
                  flush=True)
        # Reserve space for the largest single-file download plus its possible server ZIP wrapper.
        largest = max(largest, result.volumes.mri.nbytes + 4096)
        required = result.volumes.mri.nbytes + mask.nbytes + 2 * largest + 2**20
        free = shutil.disk_usage(directory).free
        if free < required:
            raise DatasetError(f"{split}: stopped at {i - 1}/{len(ids)} patients, {written / 2**30:.2f} GiB written; "
                               f"need {required / 2**30:.2f} GiB free for the next patient and verification, "
                               f"have {free / 2**30:.2f} GiB")
        for role, array in (("mri", np.moveaxis(result.volumes.mri, -1, 0)),
                            ("mask", np.moveaxis(mask, -1, 0))):
            path = directory / f"{patient_id}_{role}.npy"
            np.save(path, np.ascontiguousarray(array), allow_pickle=False)
            size = path.stat().st_size
            item["files"][role] = {"shape": list(array.shape), "dtype": array.dtype.name,
                                   "bytes": size, "sha256": sha256(path)}
            written += size
        manifest["patients"][patient_id] = item
        del raw, result, mask, reference, array
        if i % 25 == 0 or i == len(ids):
            print(f"{split}: {i}/{len(ids)} patients, {written / 2**30:.2f} GiB", flush=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verified = validate_cache(directory, expected_split=split, verify_hashes=True)
    if list(verified["patients"]) != ids:
        raise DatasetError(f"{split}: exported patients differ from the requested split")
    return verified


def validate_cache(directory, *, expected_split, verify_hashes=False):
    """Check file coverage, array headers and restoration geometry; optionally hash all payloads."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    settings = manifest["preprocessing"]
    if (manifest["schema"] != 1 or manifest["split"] != expected_split or not manifest["source"]
            or not _valid_git_revision(manifest.get("git_commit"))
            or settings["layout"] != LAYOUT or tuple(settings["modalities"]) != BRATS2020.modalities
            or tuple(settings["labels"]) != BRATS2020.labels or settings["split_seed"] != SPLIT_SEED
            or settings["margin"] != DEFAULT_MARGIN or settings["min_std"] != MIN_STD
            or not manifest["patients"]):
        raise DatasetError(f"{directory}: unsupported cache manifest")
    expected = {"manifest.json"}
    for patient_id, item in manifest["patients"].items():
        if not re.fullmatch(r"BraTS20_Training_[0-9]{3}", patient_id):
            raise DatasetError(f"{directory}: invalid patient ID")
        crop = CropBox(item["original_shape"], item["crop_start"], item["crop_stop"])
        affine = np.asarray(item["original_affine"], dtype=float)
        if (list(crop.original_shape) != settings["native_shape"] or affine.shape != (4, 4)
                or not np.isfinite(affine).all() or not np.array_equal(affine[3], (0, 0, 0, 1))
                or np.linalg.matrix_rank(affine[:3, :3]) != 3):
            raise DatasetError(f"{patient_id}: invalid native geometry")
        expected_corrections = dict.fromkeys(map(str, REGION_LABELS["WT"]), 0)
        if expected_split == "training" and patient_id in APPROVED_LABEL_CORRECTIONS:
            _, label, count = APPROVED_LABEL_CORRECTIONS[patient_id]
            expected_corrections[str(label)] = count
        crop_loss = item["held_out_mri_crop_discarded_by_label"]
        if item["corrected_voxels_by_label"] != expected_corrections or set(item["files"]) != {"mri", "mask"}:
            raise DatasetError(f"{patient_id}: invalid cleaning or file metadata")
        if expected_split == "training":
            if crop_loss is not None:
                raise DatasetError(f"{patient_id}: unexpected held-out crop diagnostics")
        elif (crop.shape != crop.original_shape or not isinstance(crop_loss, dict)
              or set(crop_loss) != set(expected_corrections)
              or any(type(count) is not int or count < 0 for count in crop_loss.values())):
            raise DatasetError(f"{patient_id}: held-out cache requires the full native grid and crop diagnostics")
        x, y, z = crop.shape
        for role, shape, dtype in (("mri", (z, 4, x, y), "float32"), ("mask", (z, x, y), "uint8")):
            name = f"{patient_id}_{role}.npy"
            expected.add(name)
            path = directory / name
            entry = item["files"][role]
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            size = path.stat().st_size
            if (array.shape != shape or list(shape) != entry["shape"]
                    or array.dtype != np.dtype(dtype) or entry["dtype"] != dtype
                    or not array.flags.c_contiguous or size != entry["bytes"]
                    or size != array.offset + array.nbytes or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
                    or (verify_hashes and sha256(path) != entry["sha256"])):
                raise DatasetError(f"{path}: cache validation failed")
            del array
    present = {path.name for path in directory.iterdir()} - {"dataset-metadata.json"}
    if present != expected:
        raise DatasetError(f"{directory}: cache file set differs from manifest")
    return manifest


def open_attached_caches(input_root="/kaggle/input"):
    """Discover all three attached caches and verify exact production membership."""
    directories = {}
    for split, ref in KAGGLE_CACHES.items():
        slug = ref.split("/")[1]
        candidates = [p for p in Path(input_root).rglob(slug) if (p / "manifest.json").is_file()]
        if len(candidates) != 1:
            raise DatasetError(f"Expected exactly one attached dataset {ref}, found {len(candidates)}")
        directories[split] = candidates[0]
    manifests = {split: validate_cache(path, expected_split=split) for split, path in directories.items()}
    validate_cohort(manifests, expected_counts=SPLIT_COUNTS)
    if set().union(*(manifest["patients"] for manifest in manifests.values())) != LABELED_IDS:
        raise DatasetError("Attached caches do not contain the canonical 369 labeled IDs")
    for manifest in manifests.values():
        if manifest["source"] != BRATS2020.source or tuple(manifest["preprocessing"]["native_shape"]) != BRATS2020.shape:
            raise DatasetError("Attached cache does not match the BraTS2020 source and native shape")
    return directories, manifests


def validate_cohort(manifests, *, expected_counts):
    ids = {split: list(manifests[split]["patients"]) for split in KAGGLE_CACHES}
    if {split: len(patients) for split, patients in ids.items()} != expected_counts:
        raise DatasetError("Cache patient counts do not match the expected splits")
    train = manifests["training"]
    for key in ("source", "preprocessing", "git_commit"):
        if any(manifest[key] != train[key] for manifest in manifests.values()):
            raise DatasetError(f"Cache manifests disagree on {key}")
    if split_patients(patient_id for patients in ids.values() for patient_id in patients) != {
        split: sorted(patients) for split, patients in ids.items()
    }:
        raise DatasetError("Cached membership differs from the deterministic patient split")


def _kaggle(token, *args):
    process = subprocess.run(
        ["kaggle", "datasets", *args], env={**os.environ, "KAGGLE_API_TOKEN": token},
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=12 * 3600,
    )
    if process.returncode:
        detail = (process.stderr or process.stdout).replace(token, "[redacted]").strip()
        detail = re.sub(r"https?://\S+", "[URL redacted]", detail)
        raise RuntimeError(f"Kaggle {args[0]} failed ({process.returncode}): {detail[-1000:]}")
    return process.stdout


def _verify_remote(directory, manifest, ref, token):
    deadline = monotonic() + 30 * 60
    while True:
        state = json.loads(_kaggle(token, "status", ref, "--format", "json"))
        if state["status"] == "ready":
            break
        if state["status"] not in ("pending", "processing", "creating") or monotonic() >= deadline:
            raise RuntimeError(f"{ref}: creation status {state['status']}; local export retained")
        sleep(30)
    # Pin downloads to the version whose status was verified.
    version = f"{ref}/{int(state['current_version_number'])}"
    expected = {"manifest.json": sha256(directory / "manifest.json")}
    expected.update({f"{patient_id}_{role}.npy": entry["sha256"]
                     for patient_id, patient in manifest["patients"].items() for role, entry in patient["files"].items()})
    with TemporaryDirectory(prefix="brats-verify-", dir=directory.parent) as temp:
        for i, (name, checksum) in enumerate(expected.items(), 1):
            received = Path(temp) / name
            needed = 2 * (directory / name).stat().st_size + 2**20
            if shutil.disk_usage(temp).free < needed:
                raise DatasetError(f"{ref}: need {needed} bytes free to verify {name}")
            _kaggle(token, "download", version, "-f", name, "--unzip", "-q", "-p", temp)
            if not received.is_file() or sha256(received) != checksum:
                raise DatasetError(f"{ref}: missing or mismatched remote file {name}")
            received.unlink()
            if i % 25 == 0 or i == len(expected):
                print(f"{ref}: verified {i}/{len(expected)} files", flush=True)


def prepare_kaggle_caches(records: Iterable, revision, token, *, splits=tuple(KAGGLE_CACHES)):
    """Export, upload and verify one private Kaggle dataset at a time."""
    require_kaggle()
    work = KAGGLE_WORK.resolve()
    if not token:
        raise DatasetError("A Kaggle API token is required")
    if not _valid_git_revision(revision):
        raise DatasetError("Expected a full SHA-1 or SHA-256 Git commit hash")
    records = list(records)
    ids = split_patients(record.patient_id for record in records)
    if (set().union(*ids.values()) != LABELED_IDS
            or {split: len(patients) for split, patients in ids.items()} != SPLIT_COUNTS):
        raise DatasetError("Raw data does not produce the approved 258/55/56 split")
    if not splits or len(set(splits)) != len(splits) or any(split not in KAGGLE_CACHES for split in splits):
        raise DatasetError("Select one or more distinct labeled splits")
    for previous in work.glob("brats-export-*"):
        if not previous.is_symlink() and previous.is_dir():
            with suppress(OSError):
                previous.rmdir()
    if any(work.glob("brats-export-*")):
        raise DatasetError("A previous export remains in /kaggle/working; inspect it before starting another")
    for split in splits:
        ref = KAGGLE_CACHES[split]
        if shutil.disk_usage(work).free < 2**20:
            raise DatasetError(f"{split}: less than 1 MiB free in /kaggle/working")
        directory = Path(mkdtemp(prefix=f"brats-export-{split}-", dir=work))
        print(f"Export directory: {directory}", flush=True)
        try:
            manifest = export_split(directory, records, split, revision)
        except BaseException:
            with suppress(OSError):
                directory.rmdir()
            raise
        (directory / "dataset-metadata.json").write_text(json.dumps({
            "id": ref, "title": f"BraTS2020 preprocessed {split}", "licenses": [{"name": "other"}],
            "description": f"Derived from {BRATS2020.source}. Subject to the original BraTS2020 data-use terms.",
        }, indent=2) + "\n", encoding="utf-8")
        files = list(directory.iterdir())
        size_gib = sum(path.stat().st_size for path in files) / 2**30
        print(f"{ref}: {len(files) - 1} data files, {size_gib:.2f} GiB; creating private dataset", flush=True)
        _kaggle(token, "create", "-p", str(directory), "-r", "skip", "-t", "-q")
        _verify_remote(directory, manifest, ref, token)
        shutil.rmtree(directory)
        print(f"{ref}: remote verification passed and temporary export removed", flush=True)


class AxialSlices:
    """Index every native axial slice without materializing cached volumes."""

    def __init__(self, directory, manifest):
        self.directory = Path(directory)
        self.ids = tuple(manifest["patients"])
        self.ends = tuple(accumulate(p["files"]["mask"]["shape"][0] for p in manifest["patients"].values()))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        patient = bisect_right(self.ends, index)
        z = index - (self.ends[patient - 1] if patient else 0)
        stem = self.directory / self.ids[patient]
        mri = np.load(f"{stem}_mri.npy", mmap_mode="r", allow_pickle=False)[z]
        mask = np.load(f"{stem}_mask.npy", mmap_mode="r", allow_pickle=False)[z]
        if not np.isin(mask, BRATS2020.labels).all():
            raise DatasetError(f"{stem.name}: invalid raw target labels")
        target = mask.astype(np.int64)
        target[target == 4] = 3
        return torch.from_numpy(mri.copy()), torch.from_numpy(target)


def pad_slices(samples, *, shape):
    """Right/bottom pad training tensors to the fixed model input shape."""
    x, y = shape
    inputs = torch.zeros((len(samples), 4, x, y), dtype=torch.float32)
    targets = torch.zeros((len(samples), x, y), dtype=torch.int64)
    for index, (image, mask) in enumerate(samples):
        h, w = mask.shape
        if h > x or w > y:
            raise DatasetError(f"Training slice {(h, w)} exceeds fixed input {shape}")
        inputs[index, :, :h, :w] = image
        targets[index, :h, :w] = mask
    return inputs, targets


def training_loader(dataset, *, shape, batch_size, workers, pin_memory, seed):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                      pin_memory=pin_memory, persistent_workers=workers > 0,
                      timeout=120 if workers else 0,
                      prefetch_factor=2 if workers else None,
                      collate_fn=partial(pad_slices, shape=shape),
                      generator=torch.Generator().manual_seed(seed))


class VolumePatches:
    """Index reproducible patches without retaining full volumes between samples."""

    def __init__(self, directory, manifest, patch, seed):
        self.patch = np.asarray(patch)
        self.seed = seed
        self.stems = [Path(directory) / pid for pid in manifest["patients"]]
        self.positive = []
        for stem in self.stems:
            mask = np.load(f"{stem}_mask.npy", mmap_mode="r", allow_pickle=False)
            slices = np.flatnonzero(mask.any(axis=(1, 2)))
            if slices.size:
                self.positive.append((stem, slices))
            del mask

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, index]))
        foreground = index % 2 == 0 and self.positive
        if foreground:
            stem, slices = self.positive[rng.integers(len(self.positive))]
        else:
            stem = self.stems[rng.integers(len(self.stems))]
        mask = np.load(f"{stem}_mask.npy", mmap_mode="r", allow_pickle=False)
        image = np.load(f"{stem}_mri.npy", mmap_mode="r", allow_pickle=False)
        if foreground:
            z = int(rng.choice(slices))
            coords = np.argwhere(mask[z] != 0)
            center = np.array([z, *coords[rng.integers(len(coords))]])
        else:
            center = rng.integers(mask.shape)
            if mask[tuple(center)] != 0:
                for z in rng.permutation(mask.shape[0]):
                    background = np.argwhere(mask[z] == 0)
                    if background.size:
                        center = np.array([z, *background[rng.integers(len(background))]])
                        break
        # Keep the sampled center in the window, padding only when needed at the boundary.
        start = np.maximum(center - self.patch // 2, 0)
        start = np.minimum(start, np.maximum(np.asarray(mask.shape) - self.patch, 0))
        stop = np.minimum(start + self.patch, mask.shape)
        source = tuple(slice(a, b) for a, b in zip(start, stop))
        dest = tuple(slice(int(width)) for width in stop - start)
        images = np.zeros((4, *self.patch), dtype=np.float32)
        targets = np.zeros(tuple(self.patch), dtype=np.int64)
        labels = mask[source]
        if not np.isin(labels, BRATS2020.labels).all():
            raise DatasetError(f"{stem.name}: invalid raw target labels")
        images[(slice(None), *dest)] = np.moveaxis(image[source[0], :, source[1], source[2]], 1, 0)
        targets[dest] = labels
        targets[targets == 4] = 3
        return torch.from_numpy(images), torch.from_numpy(targets)


def patch_loader(dataset, *, order, batch_size, workers):
    return DataLoader(dataset, sampler=order, batch_size=batch_size, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0, prefetch_factor=2 if workers else None,
                      timeout=120 if workers else 0)


PATCHES_PER_PATIENT = 8
LEGACY_PATCH_SAMPLES = 2 * SPLIT_COUNTS["training"]
PATCH_SAMPLES = PATCHES_PER_PATIENT * SPLIT_COUNTS["training"]


class PatientPatches(VolumePatches):
    """Give every patient four foreground and four background attempts per epoch."""

    def __init__(self, directory, manifest, patch, seed):
        super().__init__(directory, manifest, patch, seed)
        positive = dict(self.positive)
        self.patients = []
        for stem in self.stems:
            sampler = VolumePatches.__new__(VolumePatches)
            sampler.patch, sampler.seed = self.patch, self.seed
            sampler.stems = [stem]
            sampler.positive = [(stem, positive[stem])] if stem in positive else []
            self.patients.append(sampler)

    def __getitem__(self, index):
        patient = self.patients[(index // 2) % len(self.patients)]
        return VolumePatches.__getitem__(patient, index)

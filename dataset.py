"""Discover BraTS2020 patients and load their NIfTI volumes."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from math import prod
from pathlib import Path
from random import Random
from zlib import error as ZlibError

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

from config import (
    BRATS2020, EDA_PATIENTS, NIFTI_SUFFIXES, REGION_LABELS, SPLIT_RATIOS, SPLIT_SEED,
    DatasetConfig, DatasetError, DatasetSplit,
)


# Patient discovery

@dataclass(frozen=True)
class PatientRecord:
    patient_id: str
    modalities: dict[str, Path]
    segmentation: Path | None


def patient_directories(directory: Path, split: DatasetSplit) -> list[Path]:
    """List patient directories in a stable order."""
    try:
        return sorted(
            path for path in directory.iterdir()
            if path.name.startswith(split.patient_prefix) and path.is_dir()
        )
    except OSError as exc:
        raise DatasetError(f"{directory}: cannot list patient directories: {exc}") from exc


def discover_patient(directory: Path, config: DatasetConfig, *, labeled: bool) -> PatientRecord:
    """Resolve exactly one file per modality and enforce the mask policy."""
    patient_id = directory.name
    try:
        files = sorted(
            path for path in directory.iterdir()
            if path.name.lower().endswith(NIFTI_SUFFIXES)
        )
    except OSError as exc:
        raise DatasetError(f"{directory}: cannot list patient files: {exc}") from exc

    errors = []
    modalities = {}
    for name in config.modalities:
        expected = {f"{patient_id}_{name}{suffix}".lower() for suffix in NIFTI_SUFFIXES}
        matches = [path for path in files if path.name.lower() in expected]
        for path in matches:
            files.remove(path)
        if len(matches) == 1:
            modalities[name] = matches[0]
        elif matches:
            errors.append(f"ambiguous {name} files: {', '.join(path.name for path in matches)}")
        else:
            errors.append(f"missing {name}: expected {patient_id}_{name}.nii or .nii.gz")

    override = config.segmentation_overrides.get(patient_id)
    expected_masks = (
        {override.lower()} if override else
        {f"{patient_id}_seg{suffix}".lower() for suffix in NIFTI_SUFFIXES}
    )
    segmentation = None
    if not labeled and files:
        errors.append(f"expected MRI only, found extra NIfTI files: {', '.join(p.name for p in files)}")
    elif labeled:
        if len(files) > 1:
            errors.append(f"ambiguous segmentation candidates: {', '.join(p.name for p in files)}")
        elif files and files[0].name.lower() in expected_masks:
            segmentation = files[0]
        else:
            expected_text = override or f"{patient_id}_seg.nii or .nii.gz"
            found = f", found {files[0].name}" if files else ""
            errors.append(f"missing segmentation: expected {expected_text}{found}")

    for path in (*modalities.values(), segmentation):
        if path is not None and not path.is_file():
            errors.append(f"{path.name}: expected a readable file")
    if errors:
        raise DatasetError(f"{directory}: " + "; ".join(errors))
    return PatientRecord(patient_id, modalities, segmentation)


def discover_patients(root: Path, config: DatasetConfig, split_name: str) -> list[PatientRecord]:
    """Discover patients for the requested split, raising on malformed records."""
    split = config.splits[split_name]
    directory = root / split.directory
    paths = patient_directories(directory, split)
    if not paths:
        raise DatasetError(f"{directory}: no patient directories starting with {split.patient_prefix}")
    return [discover_patient(path, config, labeled=split.labeled) for path in paths]


def split_patients(patient_ids: Iterable[str]) -> dict[str, list[str]]:
    """Partition labeled IDs after pinning the EDA cases. Testing absorbs rounding."""
    ids = list(patient_ids)
    if any(not isinstance(pid, str) or not re.fullmatch(r"BraTS20_Training_[0-9]{3}", pid) for pid in ids):
        raise DatasetError("Splits require labeled BraTS20_Training patient IDs")
    unique = set(ids)
    if len(unique) != len(ids):
        raise DatasetError("Patient IDs contain duplicates")
    total_ratio = sum(SPLIT_RATIOS)
    counts = [len(ids) * ratio // total_ratio for ratio in SPLIT_RATIOS]
    counts[-1] += len(ids) - sum(counts)
    required = set(EDA_PATIENTS)
    if not required <= unique:
        raise DatasetError("Required EDA training patients are missing")
    if counts[0] < len(required) or min(counts) < 1:
        raise DatasetError("The cohort is too small for the split ratios and required training patients")

    remaining = sorted(unique - required)
    Random(SPLIT_SEED).shuffle(remaining)
    train_end = counts[0] - len(required)
    val_end = train_end + counts[1]
    return {
        "training": sorted(required | set(remaining[:train_end])),
        "validation": sorted(remaining[train_end:val_end]),
        "testing": sorted(remaining[val_end:]),
    }


# NIfTI metadata and voxel loading

@dataclass(frozen=True)
class VolumeMetadata:
    affine: NDArray[np.float64]
    spacing: tuple[float, ...]
    orientation: str
    shape: tuple[int, ...]
    storage_dtype: np.dtype


@dataclass(frozen=True)
class PatientVolumes:
    mri: NDArray[np.float32]
    segmentation: NDArray[np.uint8] | None
    metadata: dict[str, VolumeMetadata]
    patient_id: str | None = None


def open_volume(path: Path) -> tuple[nib.Nifti1Image, VolumeMetadata]:
    """Read the header and verify the geometry before accessing voxels."""
    try:
        image = nib.load(path)
        if not isinstance(image, nib.Nifti1Image):
            raise DatasetError(f"{path}: expected a single-file NIfTI image")
        if len(image.shape) != 3 or any(size < 1 for size in image.shape):
            raise DatasetError(f"{path}: expected a nonempty 3D volume, got {image.shape}")
        dtype = image.get_data_dtype()
        if dtype.kind not in "iuf":
            raise DatasetError(f"{path}: unsupported storage dtype {dtype}")
        # NiBabel may repair spacing and transform codes when loading a header.
        header_type = type(image.header)
        with nib.openers.ImageOpener(path) as stream:
            raw_header = header_type(stream.read(header_type.sizeof_hdr), check=False)
        spacing = tuple(float(step) for step in raw_header.get_zooms())
        if not np.isfinite(spacing).all() or min(spacing) <= 0:
            raise DatasetError(f"{path}: invalid voxel spacing {spacing}")
        for key in ("sizeof_hdr", "bitpix", "qform_code", "sform_code"):
            if raw_header[key] != image.header[key]:
                raise DatasetError(f"{path}: invalid NIfTI header field {key}")
        if raw_header["magic"] != header_type.single_magic or raw_header["pixdim"][0] not in (-1, 0, 1):
            raise DatasetError(f"{path}: invalid NIfTI magic or qfac")
        offset = float(raw_header["vox_offset"])
        if not offset.is_integer() or offset < header_type.single_vox_offset:
            raise DatasetError(f"{path}: invalid voxel offset {offset}")
        if np.isinf(raw_header["scl_slope"]):
            raise DatasetError(f"{path}: infinite NIfTI scaling slope")
        units, _ = image.header.get_xyzt_units()
        if units not in ("mm", "unknown"):
            raise DatasetError(f"{path}: expected millimeter spacing, got {units}")
        affine = image.affine
        if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) != 3:
            raise DatasetError(f"{path}: non-finite or singular affine")
        orientation = "".join(nib.aff2axcodes(affine))
        if path.name.lower().endswith(".nii"):
            end = image.dataobj.offset + dtype.itemsize * prod(image.shape)
            if path.stat().st_size < end:
                raise DatasetError(f"{path}: truncated voxel payload")
    except DatasetError:
        raise
    except (OSError, EOFError, ValueError, KeyError, OverflowError, nib.filebasedimages.ImageFileError,
            nib.spatialimages.HeaderDataError, ZlibError, np.linalg.LinAlgError) as exc:
        raise DatasetError(f"{path}: cannot read NIfTI metadata: {exc}") from exc
    return image, VolumeMetadata(affine, spacing, orientation, image.shape, dtype)


def read_voxels(
    image: nib.Nifti1Image, path: Path, *, labels: tuple[int, ...] | None = None,
) -> NDArray[np.float32] | NDArray[np.uint8]:
    """Read MRI as float32 or validate scaled mask values before casting."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            values = (
                image.get_fdata(dtype=np.float32, caching="unchanged")
                if labels is None else np.asanyarray(image.dataobj)
            )
    except (OSError, EOFError, ValueError, ZlibError) as exc:
        raise DatasetError(f"{path}: cannot read voxel data: {exc}") from exc
    if not np.isfinite(values).all():
        raise DatasetError(f"{path}: non-finite voxel values")
    if labels is None:
        return values
    if not np.isin(values, labels).all():
        raise DatasetError(f"{path}: invalid or fractional segmentation labels; expected {labels}")
    return values.astype(np.uint8, copy=False)


def geometry_errors(
    meta: VolumeMetadata, config: DatasetConfig, reference: VolumeMetadata | None,
) -> list[str]:
    """Compare the volume grid to the configuration and the patient reference."""
    errors = []
    if meta.shape != config.shape:
        errors.append(f"shape {meta.shape}, expected {config.shape}")
    if not np.allclose(meta.spacing, config.spacing, rtol=0, atol=1e-5):
        errors.append(f"spacing {meta.spacing}, expected {config.spacing}")
    if meta.orientation != config.orientation:
        errors.append(f"orientation {meta.orientation}, expected {config.orientation}")
    if reference is not None and not np.allclose(meta.affine, reference.affine, rtol=0, atol=1e-5):
        errors.append("affine mismatch with the first readable volume")
    return errors


def load_patient(record: PatientRecord, config: DatasetConfig) -> PatientVolumes:
    """Load MRI as (C, X, Y, Z) and the optional mask as (X, Y, Z)."""
    metadata = {}
    reference = None
    segmentation = None
    mri = np.empty((len(config.modalities), *config.shape), dtype=np.float32)
    files = [(name, record.modalities[name]) for name in config.modalities]
    if record.segmentation is not None:
        files.append(("segmentation", record.segmentation))
    for index, (name, path) in enumerate(files):
        image, meta = open_volume(path)
        errors = geometry_errors(meta, config, reference)
        if errors:
            raise DatasetError(f"{path}: " + "; ".join(errors))
        if reference is None:
            reference = meta
        metadata[name] = meta
        if name == "segmentation":
            segmentation = read_voxels(image, path, labels=config.labels)
        else:
            mri[index] = read_voxels(image, path)
    return PatientVolumes(mri, segmentation, metadata, patient_id=record.patient_id)


def segmentation_summary(segmentation, spacing):
    """Summarize disjoint labels and overlapping regions using spacing in mm."""
    if segmentation is None:
        return None
    counts = {label: int(np.count_nonzero(segmentation == label)) for label in BRATS2020.labels}
    if sum(counts.values()) != segmentation.size:
        raise DatasetError("The segmentation contains unknown BraTS labels")
    volume = segmentation.size
    tumor = volume - counts[0]
    cm3_per_voxel = prod(spacing) / 1000
    regions = {region: sum(counts[label] for label in labels) for region, labels in REGION_LABELS.items()}
    return {
        "labels": {
            str(label): {
                "voxels": count, "volume_percent": 100 * count / volume if volume else None,
                "tumor_percent": 100 * count / tumor if label and tumor else None,
            }
            for label, count in counts.items()
        },
        "regions": {
            region: {"voxels": count, "cm3": count * cm3_per_voxel}
            for region, count in regions.items()
        },
    }

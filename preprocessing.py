"""Model-agnostic BraTS2020 cropping, normalization, and restoration."""

from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite, prod
from numbers import Integral
from time import perf_counter

import numpy as np
from nibabel.orientations import aff2axcodes

from config import BRATS2020, REGION_LABELS, DatasetError
from dataset import PatientVolumes, segmentation_summary


DEFAULT_MARGIN = 5
MIN_STD = 1e-6

# Zero-based native XYZ slices (stop exclusive), original label, expected count.
APPROVED_LABEL_CORRECTIONS = {
    "BraTS20_Training_091": ((slice(211, 213), slice(184, 186), slice(85, 86)), 4, 4),
    "BraTS20_Training_344": ((slice(238, 240), slice(104, 107), slice(56, 59)), 1, 18),
}


@dataclass(frozen=True)
class CropBox:
    """Native voxel coordinates with inclusive start and exclusive stop."""

    original_shape: tuple[int, int, int]
    start: tuple[int, int, int]
    stop: tuple[int, int, int]

    def __post_init__(self):
        try:
            axes = tuple(tuple(axis) for axis in (self.original_shape, self.start, self.stop))
        except TypeError as exc:
            raise DatasetError("Crop shape and coordinates must be three integers each") from exc
        if any(len(axis) != 3 for axis in axes) or any(
            not isinstance(value, Integral) or isinstance(value, bool) for axis in axes for value in axis
        ) or any(not 0 <= start < stop <= size for size, start, stop in zip(*axes)):
            raise DatasetError("Invalid crop box: expected 0 <= start < stop <= original shape on all three axes")
        for name, axis in zip(("original_shape", "start", "stop"), axes):
            object.__setattr__(self, name, tuple(map(int, axis)))

    @property
    def shape(self):
        return tuple(stop - start for start, stop in zip(self.start, self.stop))

    @property
    def slices(self):
        return tuple(slice(start, stop) for start, stop in zip(self.start, self.stop))


@dataclass(frozen=True)
class PreprocessedPatient:
    volumes: PatientVolumes
    crop: CropBox
    statistics: dict
    corrected_segmentation: np.ndarray | None = None


def foreground_crop(mri, *, margin=DEFAULT_MARGIN):
    """Find a clipped box around the union of the four raw nonzero MRI masks."""
    if mri.ndim != 4 or mri.shape[0] != 4 or mri.dtype != np.float32 or not all(mri.shape[1:]):
        raise DatasetError("Expected nonempty float32 MRI with shape (4, X, Y, Z)")
    if not isinstance(margin, Integral) or isinstance(margin, bool) or margin < 0:
        raise DatasetError("Crop margin must be a nonnegative integer")

    foreground = np.zeros(mri.shape[1:], dtype=bool)
    for index, channel in enumerate(mri):
        if not np.isfinite(channel).all():
            raise DatasetError(f"MRI channel {index} contains non-finite voxels")
        foreground |= channel != 0
    foreground_count = np.count_nonzero(foreground)
    if not foreground_count:
        raise DatasetError("All MRI modalities are zero; no foreground is available for cropping")
    start, stop = [], []
    for axis, size in enumerate(foreground.shape):
        occupied = np.flatnonzero(foreground.any(axis=tuple(i for i in range(3) if i != axis)))
        start.append(max(0, int(occupied[0]) - int(margin)))
        stop.append(min(size, int(occupied[-1]) + 1 + int(margin)))
    crop = CropBox(foreground.shape, tuple(start), tuple(stop))
    if np.count_nonzero(foreground[crop.slices]) != foreground_count:
        raise DatasetError("Computed crop would discard MRI foreground voxels")
    return crop


def normalize_nonzero(channel, *, min_std=MIN_STD):
    """Normalize a float32 volume and measure both stages on its original nonzero mask."""
    if channel.ndim != 3 or channel.dtype != np.float32 or not all(channel.shape):
        raise DatasetError("Expected a nonempty float32 modality volume")
    if not isfinite(min_std) or min_std <= 0:
        raise DatasetError("Minimum standard deviation must be positive and finite")
    if not np.isfinite(channel).all():
        raise DatasetError("MRI modality contains non-finite voxels")
    normalized = channel.copy()
    foreground = channel != 0
    values = channel[foreground].astype(np.float64)
    if not values.size:
        empty = {"mean": None, "std": None}
        return normalized, {"foreground_voxels": 0, "status": "empty", "before": empty, "after": empty.copy()}

    mean, std = float(values.mean()), float(values.std())
    status = "normalized" if std > min_std else "near_constant"
    if status == "normalized":
        values -= mean
        values /= std
        normalized[foreground] = values
    else:
        normalized[foreground] = 0
    observed = normalized[foreground]
    if not np.isfinite(observed).all():
        raise DatasetError("Z-score normalization produced non-finite voxels")
    return normalized, {
        "foreground_voxels": int(values.size), "status": status,
        "before": {"mean": mean, "std": std},
        "after": {"mean": float(observed.mean(dtype=np.float64)), "std": float(observed.std(dtype=np.float64))},
    }


def _crop_metadata(patient, crop):
    roles = set(BRATS2020.modalities)
    if patient.segmentation is not None:
        roles.add("segmentation")
    if set(patient.metadata) != roles:
        raise DatasetError("Spatial metadata must describe all four MRI modalities and any supplied mask")
    cropped = {}
    for role, meta in patient.metadata.items():
        affine = np.asarray(meta.affine, dtype=np.float64)
        spacing = np.asarray(meta.spacing, dtype=np.float64)
        if (meta.shape != crop.original_shape or affine.shape != (4, 4) or not np.isfinite(affine).all()
                or not np.array_equal(affine[3], (0, 0, 0, 1))
                or np.linalg.matrix_rank(affine[:3, :3]) != 3):
            raise DatasetError(f"{role}: invalid spatial shape or affine")
        if (spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any()
                or not np.allclose(spacing, np.linalg.norm(affine[:3, :3], axis=0), atol=1e-5)
                or meta.orientation != "".join(aff2axcodes(affine))):
            raise DatasetError(f"{role}: invalid spacing or orientation for the affine")
        cropped_affine = affine.copy()
        cropped_affine[:3, 3] += affine[:3, :3] @ crop.start
        cropped[role] = replace(meta, affine=cropped_affine, shape=crop.shape)
    for role, meta in patient.metadata.items():
        if not np.allclose(meta.affine, patient.metadata["t1"].affine, rtol=0, atol=1e-5):
            raise DatasetError(f"{role}: affine differs from T1")
    return cropped


def _mask_statistics(mask, metadata):
    summary = segmentation_summary(mask, tuple(map(float, metadata.spacing)))
    tumor = summary["regions"]["WT"]["voxels"]
    background = summary["labels"]["0"]["voxels"]
    axial_axis = next(i for i, direction in enumerate(metadata.orientation) if direction in "IS")
    summary["background_to_tumor"] = background / tumor if tumor else None
    summary["tumor_positive_axial_slices"] = int(np.count_nonzero(
        mask.any(axis=tuple(i for i in range(3) if i != axial_axis))
    ))
    return summary


def preprocess_patient(patient_id, patient: PatientVolumes, *, margin=DEFAULT_MARGIN, min_std=MIN_STD, split=None):
    """Crop and normalize one patient; apply approved corrections only for explicit training calls."""
    started = perf_counter()
    if patient.patient_id is not None and patient.patient_id != patient_id:
        raise DatasetError(f"{patient_id}: loaded patient identity is {patient.patient_id}")
    mri_crop = foreground_crop(patient.mri, margin=margin)
    held_out = split in ("validation", "testing")
    crop = CropBox(mri_crop.original_shape, (0, 0, 0), mri_crop.original_shape) if held_out else mri_crop
    metadata = _crop_metadata(patient, crop)
    mask = patient.segmentation
    cropped_mask = corrected_mask = original_mask_stats = before = after = None
    corrections = dict.fromkeys(("1", "2", "4"), 0)
    lost = corrections.copy()
    held_out_crop_loss = None
    warnings = []
    reference = patient.metadata["t1"]
    if mask is not None and (mask.shape != crop.original_shape or mask.dtype != np.uint8):
        raise DatasetError("Expected uint8 segmentation with the original MRI spatial shape")
    if split == "training" and patient_id in APPROVED_LABEL_CORRECTIONS:
        prefix = f"{patient_id}: approved label correction"
        if patient.patient_id != patient_id:
            raise DatasetError(f"{prefix} requires verified loaded patient identity")
        if (mask is None or crop.original_shape != BRATS2020.shape
                or reference.orientation != BRATS2020.orientation
                or not np.allclose(reference.spacing, BRATS2020.spacing, rtol=0, atol=1e-5)):
            raise DatasetError(f"{prefix} requires a mask on the original BraTS2020 geometry")
        if margin != 5:
            raise DatasetError(f"{prefix} requires crop margin 5")
        region, label, count = APPROVED_LABEL_CORRECTIONS[patient_id]
        original_region = mask[region]
        if original_region.size != count or not np.all(original_region == label):
            raise DatasetError(f"{prefix} requires {count} voxels of original label {label} at the approved coordinates")
        if np.any(patient.mri[(slice(None), *region)] != 0):
            raise DatasetError(f"{prefix} requires zero intensity across all four raw MRI modalities")
        if all(max(axis.start, start) < min(axis.stop, stop)
               for axis, start, stop in zip(region, crop.start, crop.stop)):
            raise DatasetError(f"{prefix} requires all approved coordinates outside the MRI-derived crop")
        corrected_mask = mask.copy()
        corrected_mask[region] = 0
        corrections[str(label)] = count

    if mask is not None:
        native_metadata = patient.metadata["segmentation"]
        original_mask_stats = _mask_statistics(mask, native_metadata)
        before = original_mask_stats
        if corrected_mask is not None:
            mask = corrected_mask
            before = _mask_statistics(mask, native_metadata)
        cropped_mask = mask[crop.slices].copy()
        if held_out:
            after = before
            candidate_counts = np.bincount(mask[mri_crop.slices].ravel(), minlength=5)
            held_out_crop_loss = {
                label: int(before["labels"][label]["voxels"] - candidate_counts[int(label)])
                for label in lost
            }
            if any(held_out_crop_loss.values()):
                warnings.append(f"MRI-derived crop would discard held-out labels: {held_out_crop_loss}")
        else:
            after = _mask_statistics(cropped_mask, metadata["segmentation"])
            lost = {label: before["labels"][label]["voxels"] - after["labels"][label]["voxels"] for label in lost}
            if any(lost.values()):
                raise DatasetError(f"{patient_id}: MRI-derived crop would discard tumor voxels (by label: {lost})")
        if not before["regions"]["WT"]["voxels"]:
            warnings.append("Segmentation contains no tumor voxels")

    mri = np.empty((4, *crop.shape), dtype=np.float32)
    normalization = {}
    modalities = (name for name in patient.metadata if name != "segmentation")
    for index, name in enumerate(modalities):
        normalized, stats = normalize_nonzero(patient.mri[(index, *crop.slices)], min_std=min_std)
        mri[index] = normalized
        normalization[name] = stats
        if stats["status"] == "empty":
            warnings.append(f"{name}: empty modality; retained zero background")
        elif stats["status"] == "near_constant":
            warnings.append(f"{name}: near-zero foreground standard deviation; mapped foreground to zero")

    original, cropped = prod(crop.original_shape), prod(crop.shape)
    statistics = {
        "patient_id": patient_id,
        "original_shape": crop.original_shape, "cropped_shape": crop.shape,
        "crop_start": crop.start, "crop_stop": crop.stop,
        "original_affine": np.asarray(reference.affine).tolist(),
        "cropped_affine": metadata["t1"].affine.tolist(),
        "orientation": reference.orientation,
        "voxel_spacing_mm": tuple(float(step) for step in reference.spacing),
        "original_voxels": original, "cropped_voxels": cropped,
        "voxel_reduction_percent": 100 * (original - cropped) / original,
        "original_mri_bytes": int(patient.mri.nbytes), "cropped_mri_bytes": int(mri.nbytes),
        "segmentation_original": original_mask_stats, "segmentation_before": before, "segmentation_after": after,
        "corrected_voxels_by_label": corrections, "crop_discarded_by_label": lost,
        "held_out_mri_crop_discarded_by_label": held_out_crop_loss,
        "normalization": normalization, "warnings": warnings,
        "preprocessing_seconds": perf_counter() - started,
    }
    return PreprocessedPatient(
        PatientVolumes(mri, cropped_mask, metadata, patient_id=patient.patient_id), crop, statistics, corrected_mask,
    )


def restore_segmentation(prediction, crop: CropBox):
    """Restore one integer label map to native coordinates, filling the exterior with 0."""
    if not isinstance(crop, CropBox):
        raise DatasetError("Expected validated CropBox metadata")
    if prediction.shape != crop.shape or not np.issubdtype(prediction.dtype, np.integer):
        raise DatasetError(f"Expected an integer label map with cropped shape {crop.shape}")
    if not np.isin(prediction, BRATS2020.labels).all():
        raise DatasetError("Prediction contains invalid BraTS labels")
    restored = np.zeros(crop.original_shape, dtype=prediction.dtype)
    restored[crop.slices] = prediction
    return restored


def summarize_training(patients, errors=()):
    """Aggregate training patient statistics without retaining any MRI or mask arrays."""
    original = sum(row["original_voxels"] for row in patients)
    cropped = sum(row["cropped_voxels"] for row in patients)
    summary = {
        "patients_succeeded": len(patients), "patients_failed": len(errors),
        "patients_with_warnings": sum(bool(row["warnings"]) for row in patients),
        "warning_count": sum(len(row["warnings"]) for row in patients),
        "original_voxels": original, "cropped_voxels": cropped,
        "voxel_reduction_percent": 100 * (original - cropped) / original if original else None,
        "original_mri_bytes": sum(row["original_mri_bytes"] for row in patients),
        "cropped_mri_bytes": sum(row["cropped_mri_bytes"] for row in patients),
        "preprocessing_seconds": sum(row["preprocessing_seconds"] for row in patients),
        "loading_seconds": sum(row.get("loading_seconds", 0.0) for row in patients),
        "failed_elapsed_seconds": sum(error.get("elapsed_seconds", 0.0) for error in errors),
        "normalization": {},
    }
    for stage in ("original", "cropped"):
        shapes = Counter("x".join(map(str, row[f"{stage}_shape"])) for row in patients)
        summary[f"{stage}_shape_frequencies"] = dict(sorted(shapes.items()))
    for name in BRATS2020.modalities:
        modalities = [row["normalization"][name] for row in patients]
        nonempty = [item for item in modalities if item["foreground_voxels"]]
        summary["normalization"][name] = {
            "status_counts": dict(Counter(item["status"] for item in modalities)),
            "foreground_voxels": sum(item["foreground_voxels"] for item in modalities),
            **{
                f"median_patient_{stage}": {
                    stat: float(np.median([item[stage][stat] for item in nonempty])) if nonempty else None
                    for stat in ("mean", "std")
                } for stage in ("before", "after")
            },
        }
    summary["cleaned_patient_ids"] = sorted(
        row["patient_id"] for row in patients if any(row["corrected_voxels_by_label"].values())
    )
    for key in ("corrected_voxels_by_label", "crop_discarded_by_label"):
        summary[key] = {str(label): sum(row[key][str(label)] for row in patients)
                        for label in REGION_LABELS["WT"]}
    for stage in ("segmentation_original", "segmentation_before", "segmentation_after"):
        masks = [row[stage] for row in patients if row[stage] is not None]
        counts = {str(label): sum(mask["labels"][str(label)]["voxels"] for mask in masks)
                  for label in BRATS2020.labels}
        tumor = sum(counts.values()) - counts["0"]
        summary[stage] = {
            "label_voxels": counts,
            "background_to_tumor": counts["0"] / tumor if tumor else None,
            "regions": {region: {unit: sum(mask["regions"][region][unit] for mask in masks)
                                 for unit in ("voxels", "cm3")} for region in REGION_LABELS},
            "tumor_positive_axial_slices": sum(mask["tumor_positive_axial_slices"] for mask in masks),
        }
    return summary

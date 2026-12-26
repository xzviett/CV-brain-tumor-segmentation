"""Explore BraTS2020 slices and quantify raw MRI and segmentation volumes."""

from math import prod
from numbers import Integral
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from nibabel.orientations import apply_orientation, axcodes2ornt

from config import BRATS2020
from dataset import PatientVolumes


PLANES = ("sagittal", "coronal", "axial")
MODALITY_TITLES = {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR"}
LABEL_COLORS = {0: "#000000", 1: "#E5484D", 2: "#30A46C", 4: "#EAB308"}
LABEL_NAMES = {0: "Background", 1: "Necrotic / non-enhancing core", 2: "Edema", 4: "Enhancing tumor"}
REGION_LABELS = {"WT": (1, 2, 4), "TC": (1, 4), "ET": (4,)}
REGION_COLORS = {"WT": "#3978B4", "TC": LABEL_COLORS[1], "ET": LABEL_COLORS[4]}
LABEL_CMAP = ListedColormap(list(LABEL_COLORS.values())).with_extremes(bad=(0, 0, 0, 0))
LABEL_NORM = BoundaryNorm((-0.5, 0.5, 1.5, 2.5, 4.5), LABEL_CMAP.N)


def _plane_axes(plane, orientation):
    if plane not in PLANES:
        raise ValueError(f"Unknown plane {plane!r}; choose from {PLANES}")
    transform = axcodes2ornt(tuple(orientation))
    ras_axis = PLANES.index(plane)
    native_axis = int(np.flatnonzero(transform[:, 0] == ras_axis)[0])
    return transform, ras_axis, native_axis


def select_slice(volume, plane, selection="center", *, orientation="LPS", segmentation=None):
    """Return a native voxel index; an empty mask falls back to the center."""
    _, _, axis = _plane_axes(plane, orientation)
    if volume.ndim != 3 or not all(volume.shape):
        raise ValueError("Expected a nonempty three-dimensional volume")
    size = volume.shape[axis]
    if isinstance(selection, Integral) and not isinstance(selection, bool):
        if 0 <= selection < size:
            return int(selection)
        raise IndexError(f"{plane.title()} slice {selection} is outside [0, {size - 1}]")
    if selection == "center":
        return size // 2
    if selection == "max_tumor":
        if segmentation is None or segmentation.shape != volume.shape:
            raise ValueError("Maximum tumor area requires a mask on the same voxel grid")
        areas = np.count_nonzero(segmentation, axis=tuple(i for i in range(3) if i != axis))
        return int(areas.argmax()) if areas.any() else size // 2
    raise ValueError("Slice must be an integer, 'center', or 'max_tumor'")


def extract_slice(volume, plane, index, *, orientation="LPS"):
    """Return a 2D view for origin='lower', retaining the native slice index."""
    index = select_slice(volume, plane, index, orientation=orientation)
    transform, ras_axis, native_axis = _plane_axes(plane, orientation)
    if transform[native_axis, 1] < 0:
        index = volume.shape[native_axis] - 1 - index
    slices = [slice(None)] * 3
    slices[ras_axis] = index
    return apply_orientation(volume, transform)[tuple(slices)].T


def _slice_geometry(patient, plane, selection):
    reference = patient.metadata[BRATS2020.modalities[0]]
    orientation = reference.orientation
    index = select_slice(
        patient.mri[0], plane, selection, orientation=orientation, segmentation=patient.segmentation,
    )
    transform, ras_axis, _ = _plane_axes(plane, orientation)
    native_axes = np.argsort(transform[:, 0])
    x_axis, y_axis = (axis for axis in range(3) if axis != ras_axis)
    x, y = native_axes[x_axis], native_axes[y_axis]
    extent = (0, reference.shape[x] * reference.spacing[x], 0, reference.shape[y] * reference.spacing[y])
    directions = ("L → R", "P → A", "I → S")
    return index, orientation, extent, (directions[x_axis], directions[y_axis])


def _show_slice(ax, pixels, extent, directions, **kwargs):
    im = ax.imshow(pixels, origin="lower", extent=extent, aspect="equal", interpolation="nearest", **kwargs)
    ax.set(xticks=[], yticks=[], xlabel=directions[0], ylabel=directions[1])
    return im


def _mask(patient, plane, index, orientation):
    if patient.segmentation is None:
        raise ValueError("This visualization requires a labeled patient")
    mask = extract_slice(patient.segmentation, plane, index, orientation=orientation)
    if not np.isin(mask, tuple(LABEL_COLORS)).all():
        raise ValueError("The segmentation slice contains unknown BraTS labels")
    return mask


def _legend(ax, labels):
    handles = [Patch(facecolor=LABEL_COLORS[label], label=f"{label} · {LABEL_NAMES[label]}") for label in labels]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)


def plot_modalities(
    patient: PatientVolumes, patient_id: str, *, plane="axial", selection="center", overlay=False,
    opacity=0.45, figsize=None, dpi=110,
):
    """Plot the four MRI channels on the same slice, with optional tumor overlay."""
    if not 0 <= opacity <= 1:
        raise ValueError("Overlay opacity must be between 0 and 1")
    channel_order = (modality for modality in patient.metadata if modality in MODALITY_TITLES)
    volumes = dict(zip(channel_order, patient.mri, strict=True))
    index, orientation, extent, directions = _slice_geometry(patient, plane, selection)
    mask = None
    if overlay:
        mask = np.ma.masked_equal(_mask(patient, plane, index, orientation), 0)
    if figsize is None:
        figsize = (14, 3.6) if overlay else (11, 3.6)
    fig, axes = plt.subplots(1, 4, figsize=figsize, dpi=dpi, layout="constrained")
    fig.suptitle(f"{patient_id} · {plane.title()} slice {index}" + (" · Tumor overlay" if overlay else ""))
    for ax, (modality, title) in zip(axes, MODALITY_TITLES.items(), strict=True):
        pixels = extract_slice(volumes[modality], plane, index, orientation=orientation)
        foreground = pixels[pixels != 0]
        # Limits affect only rendering and are estimated from foreground in this slice.
        limits = np.percentile(foreground, (1, 99)) if foreground.size else (0, 1)
        low, high = limits if limits[0] < limits[1] else (min(0, float(limits[0])), max(0, float(limits[1])))
        _show_slice(ax, pixels, extent, directions, cmap="gray", vmin=low, vmax=high)
        ax.set_title(title)
        if mask is not None:
            ax.imshow(mask, origin="lower", extent=extent, aspect="equal", interpolation="nearest",
                      cmap=LABEL_CMAP, norm=LABEL_NORM, alpha=opacity)
    if mask is not None:
        _legend(axes[-1], (1, 2, 4))
    return fig


def plot_segmentation(
    patient: PatientVolumes, patient_id: str, *, plane="axial", selection="center", figsize=(7.5, 4), dpi=110,
):
    """Plot the original four-label segmentation and its legend."""
    index, orientation, extent, directions = _slice_geometry(patient, plane, selection)
    mask = _mask(patient, plane, index, orientation)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, layout="constrained")
    fig.suptitle(f"{patient_id} · {plane.title()} slice {index} · Segmentation")
    _show_slice(ax, mask, extent, directions, cmap=LABEL_CMAP, norm=LABEL_NORM)
    _legend(ax, LABEL_COLORS)
    return fig


def region_masks(segmentation):
    """Return overlapping boolean WT, TC, and ET arrays."""
    return {region: np.isin(segmentation, labels) for region, labels in REGION_LABELS.items()}


def plot_regions(
    patient: PatientVolumes, patient_id: str, *, plane="axial", selection="center", figsize=(9, 3.6), dpi=110,
):
    """Display separate binary masks for the three overlapping tumor regions."""
    index, orientation, extent, directions = _slice_geometry(patient, plane, selection)
    mask = _mask(patient, plane, index, orientation)
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi, layout="constrained")
    fig.suptitle(f"{patient_id} · {plane.title()} slice {index} · Overlapping regions")
    for ax, (region, pixels) in zip(axes, region_masks(mask).items()):
        cmap = ListedColormap([LABEL_COLORS[0], REGION_COLORS[region]])
        _show_slice(ax, pixels, extent, directions, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(f"{region} · labels {', '.join(map(str, REGION_LABELS[region]))}")
    return fig


def _intensity_distribution(values, bins):
    if not values.size:
        return dict(count=0, minimum=None, maximum=None, mean=None, std=None,
                    percentiles=dict.fromkeys(("1", "25", "50", "75", "99")), counts=[], edges=[])
    minimum, maximum = float(values.min()), float(values.max())
    low, high = minimum, maximum
    if minimum == maximum:
        margin = max(abs(minimum) * 1e-6, 0.5)
        low, high = minimum - margin, maximum + margin
    edges = np.linspace(low, high, bins + 1)
    counts, _ = np.histogram(values, bins=edges)
    percentiles = (1, 25, 50, 75, 99)
    return {
        "count": int(values.size), "minimum": minimum, "maximum": maximum,
        "mean": float(values.mean(dtype=np.float64)), "std": float(values.std(dtype=np.float64)),
        "percentiles": dict(zip(map(str, percentiles), np.percentile(values, percentiles).tolist())),
        "counts": counts.tolist(), "edges": edges.tolist(),
    }


def intensity_summary(mri, *, modalities=BRATS2020.modalities, bins=80):
    """Summarize all and nonzero voxels using the supplied MRI channel order."""
    if not isinstance(bins, Integral) or bins < 1:
        raise ValueError("Histogram bins must be a positive integer")
    summary = {}
    for modality, volume in zip(modalities, mri, strict=True):
        values = volume.ravel(order="K")
        foreground = values[values != 0]
        zero_count = int(values.size - foreground.size)
        summary[modality] = {
            "zero_count": zero_count, "nonzero_count": int(foreground.size),
            "zero_fraction": zero_count / values.size if values.size else None,
            "nonzero_fraction": foreground.size / values.size if values.size else None,
            "all": _intensity_distribution(values, bins),
            "nonzero": _intensity_distribution(foreground, bins),
        }
    return summary


def plot_intensity_histograms(summaries, *, figsize=(13, 6), dpi=110):
    """Compare raw intensity densities from one or more patient summaries."""
    fig, axes = plt.subplots(2, 4, figsize=figsize, dpi=dpi, layout="constrained")
    fig.suptitle("Raw MRI intensity distributions")
    for col, modality in enumerate(BRATS2020.modalities):
        for row, population in enumerate(("all", "nonzero")):
            ax = axes[row, col]
            present = False
            for index, (patient_id, summary) in enumerate(summaries.items()):
                stats = summary[modality][population]
                if stats["count"]:
                    density = np.asarray(stats["counts"]) / (stats["count"] * np.diff(stats["edges"]))
                    ax.stairs(density, stats["edges"], label=patient_id, color=f"C{index % 10}")
                    present = True
            if not present:
                ax.text(0.5, 0.5, "No voxels in this population", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{MODALITY_TITLES[modality]} · {'All voxels' if row == 0 else 'Nonzero voxels'}")
            ax.set_xlabel("Raw intensity")
            if col == 0:
                ax.set_ylabel("Probability density")
            if col == 3 and present:
                ax.legend(fontsize="small", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    return fig


def segmentation_summary(segmentation, spacing):
    """Summarize disjoint labels and overlapping regions using spacing in mm."""
    if segmentation is None:
        return None
    counts = {label: int(np.count_nonzero(segmentation == label)) for label in LABEL_COLORS}
    if sum(counts.values()) != segmentation.size:
        raise ValueError("The segmentation contains unknown BraTS labels")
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


def plot_class_distribution(summary, patient_id, *, figsize=(9, 4), dpi=110):
    """Show percentages by original label with separate volume and tumor denominators."""
    if summary is None:
        raise ValueError("Class distribution requires a labeled patient")
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi, layout="constrained")
    fig.suptitle(f"{patient_id} · Class distribution")
    for ax, field, labels, title in (
        (axes[0], "volume_percent", LABEL_COLORS, "Entire volume"),
        (axes[1], "tumor_percent", (1, 2, 4), "Tumor voxels only"),
    ):
        percentages = [summary["labels"][str(label)][field] for label in labels]
        if any(value is None for value in percentages):
            ax.text(0.5, 0.5, "No voxels in this population", ha="center", va="center", transform=ax.transAxes)
        else:
            bars = ax.bar(list(map(str, labels)), percentages, color=[LABEL_COLORS[label] for label in labels])
            ax.bar_label(bars, [f"{value:.3g}%" for value in percentages], padding=3)
        ax.set(title=title, xlabel="Original BraTS label", ylabel="Voxel percentage", ylim=(0, 112))
    return fig


def plot_region_volumes(summaries, *, figsize=(9, 4), dpi=110):
    """Compare physical volumes of overlapping regions in labeled patients."""
    labeled = {patient_id: summary for patient_id, summary in summaries.items() if summary is not None}
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, layout="constrained")
    ax.set(title="Tumor region volumes · regions overlap", ylabel="Volume (cm³)")
    if not labeled:
        ax.text(0.5, 0.5, "No labeled patients", ha="center", va="center", transform=ax.transAxes)
        return fig
    x = np.arange(len(labeled))
    width = 0.24
    for index, (region, color) in enumerate(REGION_COLORS.items()):
        volumes = [summary["regions"][region]["cm3"] for summary in labeled.values()]
        ax.bar(x + (index - 1) * width, volumes, width, color=color, label=region)
    ax.set_xticks(x, list(labeled), rotation=20, ha="right")
    ax.legend(frameon=False)
    return fig


def save_figure(figure, path: Path, *, dpi=300):
    """Save a report-ready PNG, including the exterior labels and legends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")

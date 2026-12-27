"""BraTS2020 layout and validation settings."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from runpy import run_path


NIFTI_SUFFIXES = (".nii", ".nii.gz")
REGION_LABELS = {"WT": (1, 2, 4), "TC": (1, 4), "ET": (4,)}
SPLIT_SEED = 42
SPLIT_RATIOS = (70, 15, 15)  # Training, internal validation, testing.
EDA_PATIENTS = tuple(f"BraTS20_Training_{number:03d}" for number in (1, 89, 128, 355))


class DatasetError(ValueError):
    """Invalid dataset configuration, layout, or image data."""


@dataclass(frozen=True)
class DatasetSplit:
    directory: Path
    patient_prefix: str
    expected_patients: int
    labeled: bool


@dataclass(frozen=True)
class DatasetConfig:
    source: str
    splits: dict[str, DatasetSplit]
    modalities: tuple[str, ...]
    shape: tuple[int, ...]
    spacing: tuple[float, ...]
    orientation: str
    labels: tuple[int, ...]
    segmentation_overrides: dict[str, str]

    def __post_init__(self) -> None:
        for name in ("training", "validation"):
            split = self.splits[name]
            if (
                not isinstance(split.directory, Path)
                or split.directory.anchor or ".." in split.directory.parts
                or not isinstance(split.patient_prefix, str) or not split.patient_prefix
                or type(split.expected_patients) is not int or split.expected_patients < 1
                or type(split.labeled) is not bool
            ):
                raise DatasetError(f"invalid settings for {name}")
        if len(self.modalities) != 4 or set(self.modalities) != {"t1", "t1ce", "t2", "flair"}:
            raise DatasetError("modalities must contain t1, t1ce, t2, and flair once each")
        if len(self.shape) != 3 or any(type(size) is not int or size < 1 for size in self.shape):
            raise DatasetError("shape must contain three positive integers")
        if len(self.spacing) != 3 or any(
            type(step) not in (float, int) or not isfinite(step) or step <= 0
            for step in self.spacing
        ):
            raise DatasetError("spacing must contain three positive finite numbers")
        if not isinstance(self.orientation, str) or len(self.orientation) != 3 or any(
            sum(axis in pair for axis in self.orientation) != 1 for pair in ("LR", "AP", "SI")
        ):
            raise DatasetError("orientation must use one code per anatomical axis")
        if any(type(label) is not int for label in self.labels) or sorted(self.labels) != [0, 1, 2, 4]:
            raise DatasetError("labels must contain 0, 1, 2, and 4 once each")
        if not isinstance(self.segmentation_overrides, dict) or any(
            not isinstance(filename, str) or "/" in filename or "\\" in filename
            or Path(filename).name != filename or not filename.lower().endswith(NIFTI_SUFFIXES)
            for filename in self.segmentation_overrides.values()
        ):
            raise DatasetError("segmentation overrides must map patient IDs to NIfTI filenames")
        if not isinstance(self.source, str) or not self.source:
            raise DatasetError("source must be a nonempty string")


BRATS2020 = DatasetConfig(
    source="https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation",
    splits={
        "training": DatasetSplit(
            Path("BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"),
            "BraTS20_Training_", 369, True,
        ),
        "validation": DatasetSplit(
            Path("BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData"),
            "BraTS20_Validation_", 125, False,
        ),
    },
    modalities=("t1", "t1ce", "t2", "flair"),
    shape=(240, 240, 155),
    spacing=(1.0, 1.0, 1.0),
    orientation="LPS",
    labels=(0, 1, 2, 4),
    segmentation_overrides={"BraTS20_Training_355": "W39_1998.09.19_Segm.nii"},
)


def load_config(path: Path) -> DatasetConfig:
    """Load an explicit override from a trusted Python file."""
    try:
        if path.suffix.lower() != ".py":
            raise DatasetError("expected a Python (.py) configuration file")
        config = run_path(str(path)).get("CONFIG")
        if not isinstance(config, DatasetConfig):
            raise DatasetError("the file must define CONFIG as a DatasetConfig")
        return config
    except Exception as exc:
        raise DatasetError(f"{path}: invalid dataset configuration: {exc}") from exc

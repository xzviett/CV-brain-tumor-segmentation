"""Audit a local or Kaggle BraTS2020 dataset."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from config import BRATS2020, DatasetConfig, DatasetError, load_config
from dataset import discover_patient, geometry_errors, open_volume, patient_directories, read_voxels


def audit_dataset(root: Path, config: DatasetConfig, split_name: str, *, full: bool = False) -> dict:
    """Return dataset and patient findings for metadata or full voxel checks."""
    split = config.splits[split_name]
    directory = root / split.directory
    errors = []
    try:
        paths = patient_directories(directory, split)
    except DatasetError as exc:
        paths = []
        errors.append(str(exc))
    if len(paths) != split.expected_patients:
        errors.append(f"{directory}: found {len(paths)} patients, expected {split.expected_patients}")

    patients = []
    storage_dtypes = Counter()
    class_counts = Counter({str(label): 0 for label in config.labels})
    for path in paths:
        result = {
            "patient_id": path.name,
            "errors": [],
            "warnings": [],
            "storage_dtypes": {},
            "class_counts": None,
        }
        patients.append(result)
        try:
            record = discover_patient(path, config, labeled=split.labeled)
        except DatasetError as exc:
            result["errors"].append(str(exc))
            continue

        files = list(record.modalities.items())
        if record.segmentation is not None:
            files.append(("segmentation", record.segmentation))
        reference = None
        for role, file in files:
            try:
                image, metadata = open_volume(file)
                dtype = metadata.storage_dtype.name
                result["storage_dtypes"][role] = dtype
                storage_dtypes[dtype] += 1
                result["errors"].extend(
                    f"{file.name}: {issue}" for issue in geometry_errors(metadata, config, reference)
                )
                if reference is None:
                    reference = metadata
                if full:
                    _audit_voxels(image, file, config.labels if role == "segmentation" else None, result)
            except DatasetError as exc:
                result["errors"].append(str(exc))
        if result["class_counts"] is not None and not result["errors"]:
            class_counts.update(result["class_counts"])

    total = sum(class_counts.values())
    summary = {
        "patients_found": len(paths),
        "patients_expected": split.expected_patients,
        "patients_with_errors": sum(bool(patient["errors"]) for patient in patients),
        "patients_with_warnings": sum(bool(patient["warnings"]) for patient in patients),
        "error_count": len(errors) + sum(len(patient["errors"]) for patient in patients),
        "warning_count": sum(len(patient["warnings"]) for patient in patients),
        "volumes_with_readable_metadata": sum(storage_dtypes.values()),
        "storage_dtypes": dict(storage_dtypes),
        "masks_in_class_distribution": sum(
            patient["class_counts"] is not None and not patient["errors"] for patient in patients
        ),
        "class_counts": dict(class_counts) if full and split.labeled else None,
        "class_fractions": {label: count / total for label, count in class_counts.items()} if total else None,
    }
    return {
        "source": config.source,
        "split": split_name,
        "directory": str(directory),
        "mode": "full" if full else "metadata",
        "errors": errors,
        "patients": patients,
        "summary": summary,
    }


def _audit_voxels(image, file: Path, labels: tuple[int, ...] | None, result: dict) -> None:
    values = read_voxels(image, file, labels=labels)
    if labels is not None:
        result["class_counts"] = {str(label): int(np.count_nonzero(values == label)) for label in labels}
        if result["class_counts"]["0"] == values.size:
            result["warnings"].append(f"{file.name}: empty tumor mask (all background)")
    elif not np.any(values):
        result["warnings"].append(f"{file.name}: empty MRI volume (all zero)")
    elif values.min() == values.max():
        result["warnings"].append(f"{file.name}: constant MRI volume")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Root containing the dataset splits")
    parser.add_argument("--split", required=True, choices=("training", "validation"))
    parser.add_argument("--mode", choices=("metadata", "full"), default="metadata")
    parser.add_argument(
        "--config", type=Path,
        help="Trusted Python file defining CONFIG (defaults to the BraTS2020 settings)",
    )
    parser.add_argument("--report", type=Path, help="Write a JSON report outside the dataset root")
    args = parser.parse_args()

    try:
        root = args.root.resolve()
        report_path = args.report.resolve() if args.report else None
        if report_path is not None and report_path.is_relative_to(root):
            raise DatasetError("The report must be outside the dataset root")
        config = load_config(args.config) if args.config is not None else BRATS2020
        report = audit_dataset(root, config, args.split, full=args.mode == "full")
    except (DatasetError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    summary = report["summary"]
    print(f"{args.split} {args.mode} audit: {summary['patients_found']}/{summary['patients_expected']} patients")
    print(f"Volumes with readable metadata: {summary['volumes_with_readable_metadata']}")
    print(f"Storage dtypes: {summary['storage_dtypes']}")
    print(f"Errors: {summary['error_count']}, warnings: {summary['warning_count']}")
    if summary["class_counts"] is not None:
        print(f"Class voxel counts ({summary['masks_in_class_distribution']} masks): {summary['class_counts']}")
    for error in report["errors"]:
        print(f"ERROR: {error}")
    for patient in report["patients"]:
        for level in ("errors", "warnings"):
            for issue in patient[level]:
                print(f"{level[:-1].upper()} [{patient['patient_id']}]: {issue}")

    if report_path is not None:
        temporary = None
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=report_path.parent, delete=False,
            ) as output:
                temporary = Path(output.name)
                json.dump(report, output, indent=2)
                output.write("\n")
            temporary.replace(report_path)
            print(f"JSON report: {report_path}")
        except OSError as exc:
            print(f"ERROR: Cannot write JSON report: {exc}", file=sys.stderr)
            return 2
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return int(summary["error_count"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())

from dataclasses import replace
from unittest import TestCase

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex
from PIL import Image

from dataset import load_patient
from test_discovery import SHAPE, Fixture, save_volume
from visualization import (
    LABEL_COLORS, extract_slice, intensity_summary, plot_class_distribution, plot_intensity_histograms,
    plot_modalities, plot_region_volumes, plot_regions, plot_segmentation, region_masks,
    segmentation_summary, select_slice,
)


class VisualizationTests(TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_plane_extraction_and_display_direction(self):
        volume = np.arange(24).reshape(2, 3, 4)
        for plane, expected in {
            "axial": volume[::-1, ::-1, 1].T,
            "coronal": volume[::-1, 1, :].T,
            "sagittal": volume[1, ::-1, :].T,
        }.items():
            with self.subTest(plane=plane):
                np.testing.assert_array_equal(extract_slice(volume, plane, 1), expected)
        permuted = volume.transpose(2, 0, 1)
        np.testing.assert_array_equal(
            extract_slice(permuted, "axial", 1, orientation="SLP"), volume[::-1, ::-1, 1].T,
        )
        np.testing.assert_array_equal(
            extract_slice(volume, "axial", 1, orientation="RAI"), volume[:, :, 1].T,
        )

    def test_slice_validation_and_maximum_tumor_area(self):
        mask = np.zeros((3, 4, 5), dtype=np.uint8)
        mask[1:, 3, 4] = (1, 4)
        self.assertEqual(select_slice(mask, "axial"), 2)
        self.assertEqual(select_slice(mask, "axial", "max_tumor", segmentation=mask), 4)
        self.assertEqual(select_slice(mask, "coronal", "max_tumor", segmentation=mask), 3)
        self.assertEqual(select_slice(mask, "sagittal", "max_tumor", segmentation=mask), 1)
        self.assertEqual(select_slice(mask, "axial", "max_tumor", segmentation=np.zeros_like(mask)), 2)
        for index in (-1, 5):
            with self.assertRaises(IndexError):
                extract_slice(mask, "axial", index)
        with self.assertRaisesRegex(ValueError, "Unknown plane"):
            extract_slice(mask, "diagonal", 0)
        with self.assertRaisesRegex(ValueError, "requires a mask"):
            select_slice(mask, "axial", "max_tumor")

    def test_regions_and_physical_class_statistics(self):
        mask = np.array([0, 0, 1, 1, 2, 4, 4, 4], dtype=np.uint8).reshape(2, 2, 2)
        regions = region_masks(mask)
        np.testing.assert_array_equal(regions["WT"], mask != 0)
        np.testing.assert_array_equal(regions["TC"], (mask == 1) | (mask == 4))
        np.testing.assert_array_equal(regions["ET"], mask == 4)
        summary = segmentation_summary(mask, (2, 3, 4))
        self.assertEqual([label["voxels"] for label in summary["labels"].values()], [2, 2, 1, 3])
        self.assertEqual(summary["labels"]["2"]["volume_percent"], 12.5)
        self.assertAlmostEqual(summary["labels"]["2"]["tumor_percent"], 100 / 6)
        self.assertIsNone(summary["labels"]["0"]["tumor_percent"])
        for region, voxels in (("WT", 6), ("TC", 5), ("ET", 3)):
            self.assertEqual(summary["regions"][region]["voxels"], voxels)
            self.assertAlmostEqual(summary["regions"][region]["cm3"], voxels * 0.024)
        empty = segmentation_summary(np.zeros_like(mask), (2, 3, 4))
        self.assertIsNone(empty["labels"]["1"]["tumor_percent"])
        self.assertEqual(empty["regions"]["WT"]["cm3"], 0)
        self.assertEqual(len(plot_class_distribution(empty, "empty").axes), 2)

    def test_intensity_statistics_and_constant_or_empty_foreground(self):
        volume = np.array([0, -2, 0, 2, 4, 8, 10, 12], dtype=np.float32).reshape(2, 2, 2)
        bright = np.full_like(volume, 1e20)
        mri = np.stack((volume, bright, np.zeros_like(volume), volume))
        original = mri.copy()
        summary = intensity_summary(mri, bins=8)
        t1 = summary["t1"]
        self.assertEqual((t1["zero_count"], t1["nonzero_count"]), (2, 6))
        self.assertEqual((t1["zero_fraction"], t1["nonzero_fraction"]), (0.25, 0.75))
        for name, values in (("all", volume.ravel()), ("nonzero", volume[volume != 0])):
            stats = t1[name]
            self.assertEqual((stats["minimum"], stats["maximum"]), (float(values.min()), float(values.max())))
            self.assertAlmostEqual(stats["mean"], values.mean(dtype=np.float64))
            self.assertAlmostEqual(stats["std"], values.std(dtype=np.float64))
            np.testing.assert_allclose(list(stats["percentiles"].values()), np.percentile(values, (1, 25, 50, 75, 99)))
            self.assertEqual(sum(stats["counts"]), values.size)
        self.assertEqual(summary["t1ce"]["nonzero"]["std"], 0)
        self.assertEqual(sum(summary["t1ce"]["nonzero"]["counts"]), 8)
        self.assertIsNone(summary["t2"]["nonzero"]["mean"])
        self.assertEqual(summary["t2"]["nonzero"]["count"], 0)
        self.assertEqual(
            intensity_summary(mri[::-1], modalities=("flair", "t2", "t1ce", "t1"), bins=8), summary,
        )
        np.testing.assert_array_equal(mri, original)
        hist = plot_intensity_histograms({"first": summary, "second": summary})
        self.assertEqual(len(hist.axes), 8)
        self.assertEqual(len(hist.axes[0].patches), 2)

    def test_nifti_figures_keep_labels_transparency_and_aspect(self):
        fixture = Fixture(self)
        folder = fixture.patient(355, suffix=".nii.gz")
        record = fixture.records()[0]
        affine = np.diag([-2.0, -3.0, 4.0, 1.0])
        affine[:3, 3] = (11, 22, 33)
        voxel_ids = np.arange(24, dtype=np.int16).reshape(SHAPE)
        for channel, modality in enumerate(fixture.config.modalities):
            save_volume(record.modalities[modality], voxel_ids + 100 * channel, affine)
        labels = np.zeros(SHAPE, dtype=np.uint8)
        labels[1, 0, 1], labels[1, 2, 1], labels[0, 0, 1], labels[1, 0, 3] = 1, 2, 4, 4
        save_volume(record.segmentation, labels, affine)
        config = replace(fixture.config, modalities=fixture.config.modalities[::-1], spacing=(2, 3, 4))
        patient = load_patient(record, config)
        mri_before, seg_before = patient.mri.copy(), patient.segmentation.copy()
        for metadata in patient.metadata.values():
            self.assertEqual(metadata.orientation, "LPS")
            np.testing.assert_array_equal(metadata.affine, affine)

        output = fixture.root.parent / f"{folder.name}_axial_overlay.png"
        reverse = slice(None, None, -1)
        cases = (
            ("axial", 1, (reverse, reverse, 1), (0, 4, 0, 9), ("L → R", "P → A")),
            ("coronal", 0, (reverse, 0, slice(None)), (0, 4, 0, 16), ("L → R", "I → S")),
            ("sagittal", 1, (1, reverse, slice(None)), (0, 9, 0, 16), ("P → A", "I → S")),
        )
        for plane, index, slices, extent, directions in cases:
            with self.subTest(plane=plane):
                expected = labels[slices].T
                fig = plot_modalities(patient, folder.name, plane=plane, selection=index, overlay=True, opacity=0.3)
                self.assertEqual([ax.get_title() for ax in fig.axes], ["T1", "T1ce", "T2", "FLAIR"])
                self.assertTrue((expected == 0).any() and (expected != 0).any())
                for channel, ax in enumerate(fig.axes):
                    base, overlay = ax.images
                    np.testing.assert_array_equal(base.get_array(), (voxel_ids[slices] + 100 * channel).T)
                    np.testing.assert_array_equal(base.get_extent(), extent)
                    np.testing.assert_array_equal(overlay.get_extent(), extent)
                    self.assertEqual((base.origin, overlay.origin), ("lower", "lower"))
                    self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), directions)
                    self.assertEqual(ax.get_aspect(), 1)
                    self.assertEqual(overlay.get_alpha(), 0.3)
                    np.testing.assert_array_equal(np.ma.getmaskarray(overlay.get_array()), expected == 0)
                    np.testing.assert_array_equal(overlay.get_array().compressed(), expected[expected != 0])
                    rgba = overlay.to_rgba(overlay.get_array(), alpha=0.3)
                    np.testing.assert_allclose(rgba[..., 3], np.where(expected == 0, 0, 0.3))
                if plane == "axial":
                    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")

        expected_axial = labels[::-1, ::-1, 1].T
        mask_ax = plot_segmentation(patient, folder.name, selection=1).axes[0]
        image = mask_ax.images[0]
        self.assertEqual(
            [to_hex(image.cmap(image.norm(label))) for label in (0, 1, 2, 4)],
            ["#000000", "#e5484d", "#30a46c", "#eab308"],
        )
        self.assertEqual(LABEL_COLORS[4], "#EAB308")
        region_fig = plot_regions(patient, folder.name, selection=1)
        for ax, pixels in zip(region_fig.axes, region_masks(expected_axial).values()):
            np.testing.assert_array_equal(ax.images[0].get_array(), pixels)
        with Image.open(output) as png:
            self.assertEqual(png.format, "PNG")
            self.assertAlmostEqual(png.info["dpi"][0], 300, places=1)
        np.testing.assert_array_equal(patient.mri, mri_before)
        np.testing.assert_array_equal(patient.segmentation, seg_before)

    def test_unlabeled_validation_patient(self):
        fixture = Fixture(self)
        folder = fixture.patient(split="validation")
        patient = load_patient(fixture.records("validation")[0], fixture.config)
        fig = plot_modalities(patient, folder.name)
        self.assertEqual(len(fig.axes), 4)
        self.assertTrue(all(len(ax.images) == 1 for ax in fig.axes))
        self.assertIsNone(segmentation_summary(patient.segmentation, None))
        self.assertEqual(len(plot_region_volumes({folder.name: None}).axes[0].patches), 0)
        with self.assertRaisesRegex(ValueError, "requires a labeled patient"):
            plot_modalities(patient, folder.name, overlay=True)

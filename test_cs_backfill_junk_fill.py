"""Offline regression tests for the CryoSPARC carbon/gold mask repair."""

import contextlib
import csv
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy import ndimage as ndi

import cs_backfill_junk_fill as repair

LABEL_NAMES = "no_label,carbon_gold,intrinsic_ice,extrinsic_ice"


def bowed_band(start=115, drift=55, bow=36, width=5, shape=(241, 347), gap=0):
    y, x = np.ogrid[: shape[0], : shape[1]]
    t = y / (shape[0] - 1)
    distance = x - (start + drift * t + bow * 4 * t * (1 - t))
    band = (np.abs(distance) <= width) & (y >= gap) & (y < shape[0] - gap)
    return band, distance > width + 5, distance < -width - 5


def orientation(array, rotation, reflection):
    result = np.rot90(array, rotation)
    return np.fliplr(result) if reflection else result


class GeometryTests(unittest.TestCase):
    def assert_convex_only(self, band, support, ice):
        proposed, reason = repair.find_carbon_fill(band)
        self.assertEqual(reason, "filled")
        self.assertFalse(np.any(proposed & ice))
        self.assertFalse(np.any(proposed & band))
        self.assertTrue(np.all(proposed[support]))
        repeat, _ = repair.find_carbon_fill(band | proposed)
        self.assertFalse(np.any(repeat))

    def test_seeded_orientations_and_edge_gaps(self):
        rng = np.random.default_rng(20261213)
        for index in range(64):
            with self.subTest(index=index):
                shape = int(rng.integers(200, 340)), int(rng.integers(355, 475))
                case = bowed_band(
                    start=rng.integers(100, 170),
                    drift=rng.integers(-45, 70),
                    bow=rng.integers(25, 55),
                    width=rng.integers(3, 9),
                    shape=shape,
                    gap=index % 6,
                )
                self.assert_convex_only(
                    *(orientation(a, index % 4, index % 8 >= 4) for a in case)
                )

    def test_adjacent_edges(self):
        y, x = np.ogrid[:215, :215]
        for center, radius in ((220, 230), (0, 155)):
            distance = np.hypot(y - center, x - center) - radius
            case = np.abs(distance) <= 6, distance > 11, distance < -11
            for index in range(8):
                with self.subTest(center=center, orientation=index):
                    self.assert_convex_only(
                        *(orientation(a, index % 4, index >= 4) for a in case)
                    )

    def test_skip_ambiguous_and_already_filled(self):
        y, x = np.ogrid[:241, :347]
        t = y / (y.size - 1)
        bowed, _, _ = bowed_band()
        fill, _ = repair.find_carbon_fill(bowed)
        cases = {
            "straight": bowed_band(bow=0)[0],
            "S bend": np.abs(x - 100 - 60 * t - 28 * np.sin(2 * np.pi * t)) <= 6,
            "closed ring": np.abs(np.hypot(y - 103, x - 170) - 53) <= 5,
            "one edge": bowed & (y < 180),
            "long gaps": bowed_band(gap=28)[0],
            "filled": bowed | fill,
            "two competing arcs": bowed
            | np.fliplr(bowed_band(start=32, drift=-3, bow=30)[0]),
        }
        for name, mask in cases.items():
            with self.subTest(name=name):
                proposed, reason = repair.find_carbon_fill(mask)
                self.assertFalse(np.any(proposed))
                self.assertNotEqual(reason, "filled")
        self.assertEqual(
            repair.find_carbon_fill(cases["two competing arcs"])[1],
            "multiple_crescents",
        )

    def test_skip_small_concave_corners(self):
        y, x = np.ogrid[:215, :215]
        for radius in (40, 55, 70, 80):
            band = np.abs(np.hypot(y, x) - radius) <= 5
            for index in range(8):
                with self.subTest(radius=radius, orientation=index):
                    proposal, reason = repair.find_carbon_fill(
                        orientation(band, index % 4, index >= 4)
                    )
                    self.assertFalse(np.any(proposal))
                    self.assertEqual(reason, "small_concave_corner")


def foil_rim(shape, center, major, *, ratio=1, angle=0, gap=0, half_width=5):
    """Return a projected rim and independent geometric interior/exterior references."""
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    yy, xx = rows - center[0], cols - center[1]
    cosine = np.cos(np.deg2rad(angle))
    sine = np.sin(np.deg2rad(angle))
    across = xx * cosine + yy * sine
    along = -xx * sine + yy * cosine
    minor = major * ratio
    displacement = (np.hypot(across / major, along / minor) - 1) * minor
    rim = np.abs(displacement) <= half_width
    if gap:
        rim[:gap] = False
        rim[-gap:] = False
        rim[:, :gap] = False
        rim[:, -gap:] = False
    return rim, displacement > half_width + 5, displacement < -half_width - 1.5


class MultiCrescentTests(unittest.TestCase):
    def assert_safe_fill(self, rim, gold, ice):
        proposed, reason = repair.find_carbon_fill(rim)
        self.assertEqual(reason, "filled")
        self.assertFalse(np.any(proposed & rim))
        self.assertFalse(np.any(proposed & ice))
        self.assertGreaterEqual(np.mean(proposed[gold]), 0.98)
        repeat, _ = repair.find_carbon_fill(rim | proposed)
        self.assertFalse(np.any(repeat))

    def test_automatic_four_corners_for_one_hole(self):
        for gap in (0, 3):
            with self.subTest(gap=gap):
                rim, gold, ice = foil_rim((321, 321), (160, 160), 190, gap=gap)
                self.assertEqual(ndi.label(rim, np.ones((3, 3)))[1], 4)
                rim[130:132, 93:96] = True  # An unrelated interior speck.
                self.assert_safe_fill(rim, gold, ice)

    def test_asymmetric_and_opposite_edge_fragments(self):
        layouts = (
            ((321, 391), (100, 195), 230, 2),
            ((321, 391), (125, 175), 225, 3),
            ((301, 201), (150, 100), 123, 2),
        )
        for shape, center, radius, count in layouts:
            for rotations in (0, 1):
                with self.subTest(center=center, rotations=rotations):
                    truth = foil_rim(shape, center, radius, gap=3)
                    self.assertEqual(ndi.label(truth[0], np.ones((3, 3)))[1], count)
                    self.assert_safe_fill(*(np.rot90(a, rotations) for a in truth))

    def test_rotated_elliptical_projection(self):
        layouts = (
            ((281, 401), (140, 200), 220, 0.65, 12, 0, 4),
            ((301, 371), (150, 185), 195, 0.80, 17, 0, 4),
            ((281, 401), (127, 187), 230, 0.75, 27, 3, 3),
            ((241, 347), (120, 30), 230, 0.72, 20, 0, 1),
        )
        for shape, center, major, ratio, angle, gap, count in layouts:
            with self.subTest(ratio=ratio, angle=angle, gap=gap):
                truth = foil_rim(
                    shape, center, major, ratio=ratio, angle=angle, gap=gap
                )
                self.assertEqual(ndi.label(truth[0], np.ones((3, 3)))[1], count)
                self.assert_safe_fill(*truth)

    def test_four_independent_corner_holes_do_not_merge(self):
        shape = (321, 321)
        yy, xx = np.ogrid[: shape[0], : shape[1]]
        rim = np.zeros(shape, dtype=bool)
        for center, radius in zip(
            ((0, 0), (0, 320), (320, 0), (320, 320)), (70, 86, 76, 68), strict=True
        ):
            distance = np.hypot(yy - center[0], xx - center[1])
            rim |= np.abs(distance - radius) <= 5
        proposed, reason = repair.find_carbon_fill(rim)
        self.assertFalse(np.any(proposed))
        self.assertNotEqual(reason, "filled")

    def test_two_opposite_crescents_from_distinct_holes_are_not_grouped(self):
        yy, xx = np.ogrid[:321, :401]
        left = np.hypot(yy - 160, xx + 65)
        right = np.hypot(yy - 160, xx - 465)
        rim = (np.abs(left - 178) <= 5) | (np.abs(right - 178) <= 5)
        self.assertEqual(ndi.label(rim, np.ones((3, 3)))[1], 2)
        proposed, reason = repair.find_carbon_fill(rim)
        self.assertFalse(np.any(proposed))
        self.assertNotEqual(reason, "filled")

    def test_second_hole_inside_a_single_crescents_convex_region_is_protected(self):
        shape = (241, 347)
        rim, gold, _ = foil_rim(shape, (120, 30), 230, ratio=0.72, angle=20)
        yy, xx = np.ogrid[: shape[0], : shape[1]]
        distance = np.hypot(yy - 122, xx - 300)
        rim |= np.abs(distance - 22) <= 4
        proposed, reason = repair.find_carbon_fill(rim)
        self.assertEqual(reason, "filled")
        self.assertFalse(np.any(proposed[distance < 17]))
        self.assertTrue(np.all(proposed[gold & (distance > 26)]))

    def test_other_rim_touching_three_edges_blocks_overlapping_fill(self):
        rim, _, _ = bowed_band()
        y, x = np.ogrid[: rim.shape[0], : rim.shape[1]]
        t = y / (rim.shape[0] - 1)
        other = np.abs(x - (rim.shape[1] - 30 + 28 * 4 * t * (1 - t))) <= 4
        proposed, reason = repair.find_carbon_fill(rim | other)
        self.assertEqual(reason, "ambiguous_multi_edge_rim")
        self.assertFalse(proposed.any())

        shape = (301, 201)
        rim, _, _ = foil_rim(shape, (150, 100), 123)
        y, x = np.ogrid[: shape[0], : shape[1]]
        t = x / (shape[1] - 1)
        other = np.abs(y - (8 - 7 * 4 * t * (1 - t))) <= 2
        proposed, reason = repair.find_carbon_fill(rim | other)
        self.assertEqual(reason, "ambiguous_multi_edge_rim")
        self.assertFalse(proposed.any())


class NativeAnnotationTests(unittest.TestCase):
    def test_native_area_skip_avoids_reads_and_keeps_extrinsic_override(self):
        from cryosparc.dataset import Dataset

        band, _, _ = bowed_band()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "extrinsic.npy", band.astype(np.uint8) * 3)
            exposures = Dataset(
                {
                    "uid": np.array([1, 2, 3], dtype=np.uint64),
                    "annotation_blob/path": ["zero.npy", "low.npy", "extrinsic.npy"],
                    "annotation_blob/shape": np.array(
                        [band.shape] * 3, dtype=np.uint32
                    ),
                    "annotation_blob/label_names": [LABEL_NAMES] * 3,
                    "junk_stats/num_labels": np.array([4] * 3, dtype=np.uint32),
                    "junk_stats/label_names": [LABEL_NAMES] * 3,
                    "junk_stats/junk_area": np.array(
                        [
                            [1, 0, 0, 0],
                            [0.998, 0.002, 0, 0],
                            [1 - band.mean(), 0, 0, band.mean()],
                        ],
                        dtype=np.float32,
                    ),
                }
            )
            args = repair.parse_args(["P1", "W1", "J1"])
            self.assertEqual(args.min_carbon_gold_percent, 2.0)
            areas = repair.native_junk_areas(
                SimpleNamespace(type="junk_detector_v1"), exposures
            )
            with patch.object(
                repair, "load_label_grid", wraps=repair.load_label_grid
            ) as load:
                _, records = repair.scan(
                    root,
                    exposures,
                    range(3),
                    args,
                    extrinsic_rows={2},
                    junk_areas=areas,
                )
            self.assertEqual(
                [call.args[1] for call in load.call_args_list], ["extrinsic.npy"]
            )
            self.assertEqual(
                [record["status"] for record in records],
                [
                    "no_carbon_gold_pixels",
                    "below_min_carbon_gold_percent",
                    "filled",
                ],
            )
            self.assertEqual(
                [record["carbon_gold_percent_source"] for record in records],
                [
                    "junk_stats",
                    "junk_stats",
                    "label_grid",
                ],
            )
            self.assertEqual(records[2]["carbon_gold_percent"], 0)

    def test_cutoff_is_exact_on_grid_and_stale_statistics_are_ignored(self):
        from cryosparc.dataset import Dataset

        grid = np.zeros((100, 100), dtype=np.uint8)
        grid[49, :] = 1
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "mask.npy", grid)
            exposures = Dataset(
                {
                    "uid": np.array([1, 2], dtype=np.uint64),
                    "annotation_blob/path": ["mask.npy"] * 2,
                    "annotation_blob/shape": np.array(
                        [grid.shape] * 2, dtype=np.uint32
                    ),
                    "annotation_blob/label_names": [LABEL_NAMES] * 2,
                    "junk_stats/num_labels": np.array([4] * 2, dtype=np.uint32),
                    "junk_stats/label_names": [
                        LABEL_NAMES,
                        "no_label,intrinsic_ice,carbon_gold,extrinsic_ice",
                    ],
                    "junk_stats/junk_area": np.array(
                        [[0.99, 0.01, 0, 0], [1, 0, 0, 0]], dtype=np.float32
                    ),
                }
            )
            areas = repair.native_junk_areas(
                SimpleNamespace(type="junk_detector_v1"), exposures
            )
            self.assertIsNone(
                repair.native_junk_areas(SimpleNamespace(type="external"), exposures)
            )
            for cutoff, expected_status in [
                ("1", "below_min_carbon_gold_percent"),
                ("0.999999999", "no_clear_convex_bow"),
            ]:
                with self.subTest(cutoff=cutoff):
                    args = repair.parse_args(
                        ["P1", "W1", "J1", "--min-carbon-gold-percent", cutoff]
                    )
                    _, records = repair.scan(
                        root, exposures, range(2), args, junk_areas=areas
                    )
                    self.assertEqual(
                        [record["status"] for record in records], [expected_status] * 2
                    )
                    self.assertEqual(
                        [record["carbon_gold_percent_source"] for record in records],
                        ["label_grid"] * 2,
                    )
                    self.assertEqual(
                        [record["carbon_gold_percent"] for record in records], [1.0] * 2
                    )

    def test_external_job_with_stacked_masks_and_explicit_extrinsic_edge(self):
        from cryosparc.dataset import Dataset

        band, support, ice = bowed_band()
        default_labels = band.astype(np.uint8)
        default_labels[24:35, 255:270] = 2
        default_labels[91:110, 34:45] = 3
        override_labels = np.fliplr(default_labels).copy()
        override_labels[override_labels == 1] = 3
        override_labels[170:174, 58:61] = 1
        straight_labels = bowed_band(bow=0)[0].astype(np.uint8)
        raw_full = np.stack([straight_labels, default_labels, override_labels])
        raw_small = raw_full[:, ::2, ::2]
        uids = np.array([2**64 - 3, 2**64 - 2, 2**63 + 7], dtype=np.uint64)
        source = Dataset(
            {
                "uid": uids,
                "micrograph_blob/path": [
                    "source/first.mrc",
                    "source/second.mrc",
                    "source/control.mrc",
                ],
                "annotation_blob/path": ["full.npy"] * 3,
                "annotation_blob/path_small": ["small.npy"] * 3,
                "annotation_blob/idx": np.array([1, 2, 0], dtype=np.uint32),
                "annotation_blob/is_annotated": np.ones(3, dtype=np.uint32),
                "annotation_blob/label_names": [LABEL_NAMES] * 3,
                "annotation_blob/num_labels": np.full(3, 4, dtype=np.uint32),
                "annotation_blob/shape": np.array(
                    [raw_full.shape[1:]] * 3, dtype=np.uint32
                ),
                "annotation_blob/shape_small": np.array(
                    [raw_small.shape[1:]] * 3, dtype=np.uint32
                ),
                "annotation_blob/psize_A": [8.1] * 3,
                "annotation_blob/psize_A_small": [16.2] * 3,
                "ctf/df1_A": [23012.0, np.nan, 20324.0],
                "junk_mask_params/label_is_junk": np.array(
                    [[0, 1, 0, 1], [0, 1, 1, 1], [0, 1, 0, 0]],
                    dtype=np.uint8,
                ),
                "junk_mask_params/dilation_radius_A": [20.0, 10.0, 0.0],
                "junk_mask_params/soft_pad_width_A": [50.0, 35.0, 50.0],
                "junk_stats/total_junk_area": [0.04, 0.05, 0.028],
            }
        )
        source_fields = {key: np.array(source[key]) for key in source.fields()}
        slots = [SimpleNamespace(name=name, dtype=name) for name in source.prefixes()]
        upstream = SimpleNamespace(
            uid="J1",
            load_output=Mock(return_value=source),
            outputs={
                "exposures": SimpleNamespace(
                    type="exposure", slots=slots, results=[], num_items=3
                ),
            },
        )
        output = Mock(uid="J2")
        output.run.side_effect = contextlib.nullcontext

        def save_output(name, annotations):
            selected = {
                slot["name"] for slot in output.add_input.call_args.kwargs["slots"]
            }
            columns = {
                field: source[field]
                for field in source.fields()
                if field.split("/", 1)[0] in selected
                and not field.startswith("annotation_blob/")
            }
            columns.update(
                (field, annotations[field]) for field in annotations.fields()
            )
            self.assertEqual(name, "micrographs")
            output.load_output.return_value = Dataset(columns)

        output.save_output.side_effect = save_output
        with TemporaryDirectory() as directory:
            project_dir = Path(directory)
            (project_dir / output.uid).mkdir()
            np.save(project_dir / "full.npy", raw_full)
            np.save(project_dir / "small.npy", raw_small)
            original_files = {
                path: path.read_bytes() for path in project_dir.glob("*.npy")
            }
            project = Mock(uid="P1", dir=project_dir)
            project.find_job.side_effect = {
                upstream.uid: upstream,
                output.uid: output,
            }.__getitem__
            project.create_external_job.return_value = output
            client = Mock()
            client.find_project.return_value = project
            prefix = ["P1", "W1", "J1"]
            selected = [
                "--micrograph",
                str(uids[0]),
                "--extrinsic-ice-edge",
                "second.mrc",
            ]
            default_csv = project_dir / "default.csv"
            zero_csv = project_dir / "zero.csv"
            selected_csv = project_dir / "selected.csv"
            with (
                patch.object(repair, "connect", return_value=client),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                repair.run(
                    repair.parse_args(
                        [*prefix, "--dry-run", "--report", str(default_csv)]
                    )
                )
                repair.run(
                    repair.parse_args(
                        [
                            *prefix,
                            "--min-carbon-gold-percent",
                            "0",
                            "--dry-run",
                            "--report",
                            str(zero_csv),
                        ]
                    )
                )
                repair.run(
                    repair.parse_args(
                        [*prefix, *selected, "--dry-run", "--report", str(selected_csv)]
                    )
                )
                project.create_external_job.assert_not_called()
                self.assertEqual(
                    repair.run(repair.parse_args([*prefix, *selected])), "J2"
                )

            with default_csv.open(newline="") as handle:
                baseline = list(csv.DictReader(handle))
            self.assertEqual(
                [item["status"] for item in baseline],
                ["filled", "below_min_carbon_gold_percent", "no_clear_convex_bow"],
            )
            with zero_csv.open(newline="") as handle:
                unrestricted = list(csv.DictReader(handle))
            self.assertEqual(unrestricted[1]["status"], "no_two_edge_crescent")
            report = project_dir / output.uid / "carbon_gold_backfill.csv"
            self.assertEqual(report.read_bytes(), selected_csv.read_bytes())
            with report.open(newline="") as handle:
                records = list(csv.DictReader(handle))
            self.assertEqual(
                [item["edge_label"] for item in records],
                ["carbon_gold", "extrinsic_ice"],
            )

            published = output.load_output("micrographs")
            np.testing.assert_array_equal(published["uid"], uids)
            self.assertEqual(
                output.connect.call_args.kwargs["source_output"], "exposures"
            )
            self.assertEqual(
                output.add_output.call_args.kwargs["passthrough"], "exposures"
            )
            np.testing.assert_array_equal(published["annotation_blob/idx"], [0, 0, 0])
            for field, original in source_fields.items():
                np.testing.assert_array_equal(source[field], original)
                if field.startswith("junk_stats/"):
                    self.assertNotIn(field, published.fields())
                elif field in {
                    "annotation_blob/path",
                    "annotation_blob/path_small",
                    "annotation_blob/idx",
                }:
                    self.assertEqual(published[field][2], original[2])
                else:
                    np.testing.assert_array_equal(published[field], original)
            for row, side in enumerate(
                ((support, ice), (np.fliplr(support), np.fliplr(ice)))
            ):
                outside, inside = side
                for suffix, step, stack, count in (
                    ("", 1, raw_full, "pixels_added"),
                    ("_small", 2, raw_small, "small_pixels_added"),
                ):
                    with self.subTest(row=row, grid=suffix):
                        original = stack[row + 1]
                        path = (
                            project_dir
                            / published[f"annotation_blob/path{suffix}"][row]
                        )
                        fixed = np.load(path, allow_pickle=False)
                        self.assertEqual(fixed.shape, original.shape)
                        np.testing.assert_array_equal(
                            fixed[original != 0], original[original != 0]
                        )
                        self.assertTrue(
                            np.all(fixed[(original == 0) & inside[::step, ::step]] == 0)
                        )
                        self.assertTrue(
                            np.all(
                                fixed[(original == 0) & outside[::step, ::step]] == 1
                            )
                        )
                        self.assertEqual(
                            np.count_nonzero(fixed != original),
                            int(records[row][count]),
                        )
            for path, contents in original_files.items():
                self.assertEqual(path.read_bytes(), contents)

    def test_preview_only_annotation_uses_label_names(self):
        band, support, ice = bowed_band()
        labels = np.where(band, 3, 2).astype(np.uint8)
        labels[29:40, 279:285] = 0
        labels[140:150, 51:57] = 1
        annotation = {
            "annotation_blob/path_small": ["preview.npy"],
            "annotation_blob/shape_small": [labels.shape],
            "annotation_blob/label_names": [
                "intrinsic_ice,extrinsic_ice,unlabeled,Gold/Carbon"
            ],
        }
        args = repair.parse_args(["P1", "W1", "J1"])
        record = {"uid": 17, "pixels_added": 0, "small_pixels_added": 0}
        with TemporaryDirectory() as directory:
            project_dir = Path(directory)
            output = project_dir / "J2"
            output.mkdir()
            np.save(project_dir / "preview.npy", labels)
            reason, updates = repair.repair_row(
                project_dir, annotation, 0, args, output, record
            )
            self.assertEqual(reason, "filled")
            self.assertEqual(list(updates), ["annotation_blob/path_small"])
            fixed = np.load(
                project_dir / updates["annotation_blob/path_small"], allow_pickle=False
            )
            self.assertTrue(np.all(fixed[(labels == 2) & support] == 3))
            self.assertTrue(np.all(fixed[(labels == 2) & ice] == 2))
            np.testing.assert_array_equal(fixed[labels != 2], labels[labels != 2])

    def test_binary_seed_grid_can_store_a_higher_carbon_label(self):
        band, support, ice = bowed_band()
        annotation = {
            "annotation_blob/path": ["binary.npy"],
            "annotation_blob/label_names": [
                "no_label,extrinsic_ice,intrinsic_ice,carbon_gold"
            ],
        }
        args = repair.parse_args(["P1", "W1", "J1"])
        record = {"uid": 17, "pixels_added": 0, "small_pixels_added": 0}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "J2"
            output.mkdir()
            np.save(root / "binary.npy", band)
            reason, updates = repair.repair_row(
                root, annotation, 0, args, output, record, use_extrinsic=True
            )
            self.assertEqual(reason, "filled")
            fixed = np.load(root / updates["annotation_blob/path"], allow_pickle=False)
            self.assertTrue(np.all(fixed[support] == 3))
            self.assertTrue(np.all(fixed[band] == 1))
            self.assertTrue(np.all(fixed[ice] == 0))

    def test_invalid_grid_is_rejected(self):
        with TemporaryDirectory() as directory:
            project_dir = Path(directory)
            file_path = project_dir / "invalid.npy"
            np.save(file_path, np.array([[2, 4], [0, 1]], dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "integer labels"):
                repair.load_label_grid(project_dir, file_path.name, 0, (2, 2), 4)
            with self.assertRaisesRegex(ValueError, "Invalid label index"):
                repair.load_label_grid(project_dir, file_path.name, 1, (2, 2), 4)
            with self.assertRaisesRegex(ValueError, "expected"):
                repair.load_label_grid(project_dir, file_path.name, 0, (3, 2), 4)
            np.savez(project_dir / "invalid.npz", mask=np.zeros((2, 2), dtype=np.uint8))
            with self.assertRaisesRegex(TypeError, "single NumPy"):
                repair.load_label_grid(project_dir, "invalid.npz", 0, (2, 2), 4)

    def test_select_rows_by_uid_and_filename_in_input_order(self):
        uids = np.array([2**64 - 3, 2**64 - 2, 2**64 - 1], dtype=np.uint64)
        columns = {
            "uid": uids,
            "micrograph_blob/path": [
                ">single.mrc",
                "J1/repeated.mrc",
                "J2/repeated.mrc",
            ],
        }
        self.assertEqual(
            repair.select_rows(uids, columns, [str(int(uids[2])), "single.mrc"], 1), [0]
        )
        self.assertEqual(
            repair.select_rows(uids, columns, [str(int(uids[2])), "single.mrc"], None),
            [0, 2],
        )
        with self.assertRaisesRegex(ValueError, "found 2"):
            repair.select_rows(uids, columns, ["repeated.mrc"], None)


if __name__ == "__main__":
    unittest.main()

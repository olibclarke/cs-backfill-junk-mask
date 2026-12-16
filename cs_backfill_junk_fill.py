#!/usr/bin/env python3
r"""Backfill CryoSPARC junk masks outside partially visible foil holes.

Give an exposure output carrying native junk annotations. The script pools all
junk classes and fills background on the convex side of a rim spanning two
detector edges. Several bands that trace the same hole are handled automatically. The
script publishes a new External job with the original exposures and repaired labels.

Requires CryoSPARC 5.1+, Python 3.10+, NumPy, SciPy, cryosparc-tools matching
the server, and access to the CryoSPARC project directory. This tool runs on
the CPU. Inspect proposed changes with a dry run.

    python cs_backfill_junk_fill.py P1 W1 j123 \
        --max-exposures 100 --dry-run --report backfill.csv

Specify the project, destination workspace, and source job. In a terminal,
give a bare job ID to choose the output (if needed), mask categories and
minimum region area. Press Enter at both filter prompts to keep all masks.
Use JOB:OUTPUT for unattended runs. Either filter flag sets filters directly.
Omit --dry-run to publish. Connect the new micrographs output to a junk-aware
job and enable Use junk mask. Use --min-rim-percent to override the minimum
matched rim area of 2% of the label grid.
Direct Junk Detector outputs can screen exposures using their stored label areas.
To filter annotations after backfill, use --keep-categories extrinsic-ice and
--min-component-area-a2 250000. The filter also runs on exposures without a fill.
After filtering, a second pass repairs gaps left within mixed-category masks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from itertools import combinations, islice
from pathlib import Path

ANNOTATION = "annotation_blob"
JUNK_PARAMS = "junk_mask_params"
STALE_SLOTS = {"junk_stats"}
REPORT_FIELDS = (
    "uid",
    "micrograph",
    "status",
    "mask_path",
    "rows",
    "cols",
    "junk_percent",
    "junk_percent_source",
    "rim_pixels",
    "rim_percent",
    "pixels_added",
    "small_pixels_added",
)
FILTER_REPORT_FIELDS = (
    "filter_removed_pixels",
    "patches_repaired",
    "patch_pixels_restored",
    "second_rim_pixels_added",
    "filter_remaining_pixels",
    "filter_remaining_components",
    "filter_changed",
)
STDOUT_AVAILABLE = True


_DETECTOR_EDGES = ((0, False), (0, True), (1, False), (1, True))


def _carbon_edge_contacts(component, bounds, shape, gap):
    import numpy as np

    contacts = []
    for axis, far_side in _DETECTOR_EDGES:
        limit = bounds[axis].stop - 1 if far_side else bounds[axis].start
        wall = shape[axis] - 1 if far_side else 0
        if abs(limit - wall) > gap:
            continue

        line = component.take(-1 if far_side else 0, axis=axis)
        positions = np.flatnonzero(line) + bounds[1 - axis].start
        along = positions[len(positions) // 2]
        point = (limit, along) if axis == 0 else (along, limit)
        contacts.append((axis, wall, point, int(positions[-1] - positions[0] + 1)))
    return contacts


def _carbon_bow_direction(component, bounds, origin, tangent, normal, span, minimum):
    """Require both band flanks to bow toward the same side of their secants."""

    import numpy as np
    from scipy import ndimage as ndi

    yy, xx = np.nonzero(component)
    dy = yy.astype(np.float32) + (bounds[0].start - origin[0])
    dx = xx.astype(np.float32) + (bounds[1].start - origin[1])
    along = (dy * tangent[0] + dx * tangent[1]) / span
    use = (along >= 0.025) & (along < 0.975)
    across = dy[use] * normal[0] + dx[use] * normal[1]

    count = min(27, max(7, int(span / 2)))
    bins = ((along[use] - 0.025) * (count / 0.95)).astype(np.intp)
    bins = np.minimum(bins, count - 1)
    lower, upper = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(lower, bins, across)
    np.maximum.at(upper, bins, across)
    if not np.isfinite(lower).all():
        return 0

    times = 0.025 + (np.arange(count) + 0.5) * 0.95 / count
    middle = np.abs(times - 0.5) <= 0.15
    body = np.abs(times - 0.5) <= 0.32
    flanks = ndi.median_filter(np.stack((lower, upper)), size=(1, 3), mode="nearest")
    rim_count = max(1, count // 10)
    start, end = times[:rim_count].mean(), times[-rim_count:].mean()
    first = np.median(flanks[:, :rim_count], axis=1, keepdims=True)
    last = np.median(flanks[:, -rim_count:], axis=1, keepdims=True)
    baseline = first + (last - first) * (times - start) / (end - start)
    residuals = flanks - baseline

    bow = np.median(flanks[:, middle].mean(axis=0))
    direction = 1 if bow > 0 else -1
    if abs(bow) < minimum:
        return 0
    if np.median(direction * residuals[:, middle], axis=1).min() < 0.25 * minimum:
        return 0
    if np.quantile(direction * residuals[:, body], 0.1) < -0.35 * minimum:
        return 0
    return direction


def _carbon_exterior_region(regions, exterior, origin, chord, normal, direction):
    """Vote along transects through the middle of the arc, starting on its convex side."""

    import numpy as np

    reach = int(np.ceil(np.hypot(*regions.shape)))
    distances = np.arange(reach, -reach - 1, -0.75)
    yy = distances * direction * normal[0]
    xx = distances * direction * normal[1]
    votes = []
    for fraction in np.linspace(0.32, 0.68, 5):
        y, x = origin + fraction * chord
        rows, cols = np.rint(y + yy).astype(np.intp), np.rint(x + xx).astype(np.intp)
        inside = (
            (rows >= 0)
            & (rows < regions.shape[0])
            & (cols >= 0)
            & (cols < regions.shape[1])
        )
        path = regions[rows[inside], cols[inside]]
        path = path[(path == exterior[0]) | (path == exterior[1])]
        changes = np.flatnonzero(path[1:] != path[:-1])
        if len(changes) == 1:
            votes.append(path[0])
        elif len(changes) > 1:
            return None
    return votes[0] if len(votes) >= 3 and len(set(votes)) == 1 else None


def _carbon_gap_bridge(component, bounds, shape, axis, wall, point, signed_normal):
    """Project the convex flank across a near-contact gap with an outward margin."""

    import numpy as np

    depth = abs(point[axis] - wall)
    other_axis = 1 - axis
    normal_along_edge = signed_normal[other_axis]
    if abs(normal_along_edge) < 0.15:
        return None
    outward = 1 if normal_along_edge > 0 else -1
    rows = component if axis == 0 else component.T
    if wall != 0:
        rows = rows[::-1]

    sample_depth = min(rows.shape[0], max(6, 2 * depth + 1))
    steps = np.unique(np.rint(np.linspace(0, sample_depth - 1, 12)).astype(np.intp))
    row, col = np.nonzero(rows[steps])
    flank = np.full(len(steps), -np.inf)
    np.maximum.at(flank, row, outward * (col + bounds[other_axis].start))
    if len(steps) < 3 or not np.isfinite(flank).all():
        return None

    high, low = np.tril_indices(len(steps), k=-1)
    slope = np.median((flank[high] - flank[low]) / (steps[high] - steps[low]))
    offsets = flank - slope * steps
    target = max(flank[0], np.quantile(offsets, 0.9)) - depth * slope + 1.0
    start, end = int(outward * flank[0]), int(outward * np.ceil(target))
    if end < 0 or end >= shape[other_axis]:
        return None

    samples = max(depth, abs(end - start)) + 1
    across = np.rint(np.linspace(start, end, samples)).astype(np.intp)
    inward = np.rint(np.linspace(point[axis], wall, samples)).astype(np.intp)
    return (inward, across) if axis == 0 else (across, inward)


def _carbon_component_fill(component, bounds, shape, contacts, min_bow_fraction):
    import numpy as np
    from scipy import ndimage as ndi

    if any(width > 0.25 * shape[1 - axis] for axis, _, _, width in contacts):
        return None, "wide_edge_contact"

    origin, endpoint = (np.asarray(point, dtype=float) for _, _, point, _ in contacts)
    chord = endpoint - origin
    span = np.hypot(*chord)
    max_gap = max(abs(point[axis] - wall) for axis, wall, point, _ in contacts)
    if span < max(12, 5 * max_gap, 0.10 * min(shape)):
        return None, "short_crescent"
    tangent = chord / span
    normal = np.array([-tangent[1], tangent[0]])
    direction = _carbon_bow_direction(
        component,
        bounds,
        origin,
        tangent,
        normal,
        span,
        max(1.0, min_bow_fraction * span),
    )
    if direction == 0:
        return None, "no_clear_convex_bow"

    barrier = np.zeros(shape, dtype=bool)
    barrier[bounds] = component
    bridges = []
    for axis, wall, point, _ in contacts:
        if point[axis] != wall:
            bridge = _carbon_gap_bridge(
                component, bounds, shape, axis, wall, point, direction * normal
            )
            if bridge is None:
                return None, "ambiguous_near_edge_contact"
            barrier[bridge] = True
            bridges.append(bridge)

    # Use dual connectivity so an 8-connected diagonal band separates the 4-connected background.
    regions, _ = ndi.label(~barrier)
    exterior = np.unique(
        np.concatenate((regions[0], regions[-1], regions[:, 0], regions[:, -1]))
    )
    exterior = exterior[exterior != 0]
    if len(exterior) != 2:
        return None, "does_not_split_detector"

    selected = _carbon_exterior_region(
        regions, exterior, origin, chord, normal, direction
    )
    if selected is None:
        return None, "ambiguous_convex_side"
    # A rough fragment clipping a corner can bow into the ice and otherwise
    # assign almost the whole detector to gold. Require substantial room on
    # the concave side before accepting that outcome for adjacent edges.
    if contacts[0][0] != contacts[1][0]:
        concave = exterior[exterior != selected][0]
        if np.count_nonzero(regions == concave) < 0.15 * regions.size:
            return None, "small_concave_corner"
    addition = regions == selected
    if np.count_nonzero(addition) < max(4, 0.0005 * addition.size):
        return None, "small_exterior_region"
    for bridge in bridges:
        addition[bridge] = True
    return addition, "filled"


def _foil_arc_samples(component, bounds, contacts):
    """Estimate the observed band midline using perpendicular cross-sections."""
    import numpy as np

    start, stop = (np.asarray(point, dtype=float) for _, _, point, _ in contacts)
    chord = stop - start
    span = np.linalg.norm(chord)
    tangent = chord / span
    normal = np.array([-tangent[1], tangent[0]])
    points = np.column_stack(np.nonzero(component)) + [b.start for b in bounds]
    along = ((points - start) @ tangent) / span
    across = (points - start) @ normal
    count = min(24, max(8, int(span / 3)))
    indices = np.floor((along - 0.05) * count / 0.90).astype(np.intp)
    positions = []
    half_widths = []
    for index in range(count):
        inside = indices == index
        if not np.any(inside):
            continue
        low, high = np.quantile(across[inside], [0.1, 0.9])
        along_bin = np.median(along[inside])
        across_bin = np.median(across[inside])
        positions.append(start + along_bin * chord + across_bin * normal)
        half_widths.append((high - low) / 2)
    if len(positions) < 7:
        return None
    return np.asarray(positions), float(np.median(half_widths))


def _foil_models(points, shape):
    """Yield a circle and a conditioned ellipse in physical label-grid coordinates."""
    import numpy as np

    origin = np.asarray(shape, dtype=float) / 2
    scale = max(shape)
    centered = (points - origin) / scale
    y, x = centered.T
    circle_design = np.column_stack((2 * y, 2 * x, np.ones(len(points))))
    circle, _, rank, singular = np.linalg.lstsq(
        circle_design, y * y + x * x, rcond=None
    )
    if rank == 3 and singular[-1] >= 0.02 * singular[0]:
        center = origin + scale * circle[:2]
        radius = np.median(np.linalg.norm(points - center, axis=1))
        if 0 < radius <= 2 * np.hypot(*shape):
            yield center, np.eye(2) / radius**2

    # Fit the quadratic in scaled coordinates. Reject ill-conditioned, open, and highly
    # elongated conics before using any extrapolated model normals.
    design = np.column_stack((y * y, 2 * y * x, x * x, y, x))
    conic, _, rank, singular = np.linalg.lstsq(design, np.ones(len(points)), rcond=None)
    if rank != 5 or singular[-1] < 0.004 * singular[0]:
        return
    quadratic = np.array([[conic[0], conic[1]], [conic[1], conic[2]]])
    center = (
        -0.5 * np.linalg.solve(quadratic, conic[3:])
        if np.linalg.det(quadratic) > 0
        else None
    )
    if center is None:
        return
    level = 1 + center @ quadratic @ center
    if abs(level) < 1e-6:
        return
    quadratic /= level
    eigen = np.linalg.eigvalsh(quadratic)
    if eigen[0] <= 0 or np.sqrt(eigen[0] / eigen[1]) < 0.55:
        return
    if scale / np.sqrt(eigen[0]) > 2 * np.hypot(*shape):
        return
    yield origin + scale * center, quadratic / scale**2


def _foil_arc_bow(points, center):
    import numpy as np

    chord = points[-1] - points[0]
    span = np.linalg.norm(chord)
    if span <= np.finfo(float).eps:
        return 0.0
    normal = np.array([-chord[1], chord[0]])
    normal /= span
    if (0.5 * (points[0] + points[-1]) - center) @ normal < 0:
        normal = -normal
    i, j = len(points) // 3, (2 * len(points)) // 3 + 1
    return float(np.median((points[i:j] - points[0]) @ normal))


def _foil_model_matches(arcs, center, quadratic):
    import numpy as np

    observed_bows = []
    for _, _, _, points, half_width in arcs:
        offset = points - center
        gradient = offset @ quadratic
        rho = np.sqrt(np.einsum("ij,ij->i", gradient, offset))
        if np.any(rho < 0.5):
            return False
        distance = np.abs(rho - 1) * rho / np.linalg.norm(gradient, axis=1)
        tolerance = max(1.25, min(5.0, 0.35 * half_width + 0.5))
        if np.quantile(distance, 0.9) > tolerance:
            return False
        predicted = center + offset / rho[:, None]
        measured_bow = _foil_arc_bow(points, center)
        expected_bow = _foil_arc_bow(predicted, center)
        if measured_bow < -0.55 or (
            expected_bow > 1.0 and measured_bow < 0.25 * expected_bow
        ):
            return False
        observed_bows.append(measured_bow)
    return np.count_nonzero(np.asarray(observed_bows) >= 0.40) >= 2


def _foil_adjacent_regions(regions, points, half_width, center, quadratic):
    """Sample both sides of each observed rim, starting within the band."""
    import numpy as np

    n = len(points)
    indices = np.unique(
        np.rint(np.linspace(0.15 * (n - 1), 0.85 * (n - 1), 7)).astype(np.intp)
    )
    forward = points[indices]
    normal = (forward - center) @ quadratic
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    steps = np.arange(0.0, max(7, 4 * half_width + 5), 0.75)
    sided_regions = []
    for sign in (-1, 1):
        samples = np.rint(
            forward[:, None, :] + sign * steps[None, :, None] * normal[:, None, :]
        ).astype(np.intp)
        within = np.all((samples >= 0) & (samples < regions.shape), axis=-1)
        rows, cols = np.moveaxis(samples.clip(0, np.asarray(regions.shape) - 1), -1, 0)
        labels = regions[rows, cols]
        hits = within & (labels > 0)
        first = labels[np.arange(len(labels)), np.argmax(hits, axis=1)][
            hits.any(axis=1)
        ]
        counts = np.bincount(first)
        if len(first) < 4 or counts.max() < max(4, len(first) - 1):
            return None
        sided_regions.append(int(counts.argmax()))
    return tuple(sided_regions)


def _foil_shared_caps(mask, arcs, center, quadratic):
    import numpy as np
    from scipy import ndimage as ndi

    barrier = np.zeros_like(mask)
    bridges = []
    for component, bounds, contacts, points, _ in arcs:
        barrier[bounds] |= component
        for axis, wall, point, _ in contacts:
            if point[axis] == wall:
                continue
            normal = (np.asarray(point) - center) @ quadratic
            normal /= np.linalg.norm(normal)
            bridge = _carbon_gap_bridge(
                component, bounds, mask.shape, axis, wall, point, normal
            )
            if bridge is None:
                return None
            barrier[bridge] = True
            bridges.append(bridge)
    regions, _ = ndi.label(~barrier)
    perimeter = np.unique(
        np.concatenate((regions[0], regions[-1], regions[:, 0], regions[:, -1]))
    )
    perimeter = set(perimeter) - {0}
    if len(perimeter) != len(arcs) + 1:
        return None
    inside_labels = set()
    outside_labels = set()
    for _, _, _, points, half_width in arcs:
        pair = _foil_adjacent_regions(regions, points, half_width, center, quadratic)
        if pair is None:
            return None
        inside, outside = pair
        inside_labels.add(inside)
        outside_labels.add(outside)
    if (
        len(inside_labels) != 1
        or len(outside_labels) != len(arcs)
        or inside_labels | outside_labels != perimeter
    ):
        return None

    # The fitted rim only validates orientation. Pixels are filled in observed
    # detector-connected caps, subject to a second geometric check at the rim.
    y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
    y = y - center[0]
    x = x - center[1]
    exterior = (
        quadratic[0, 0] * y**2 + 2 * quadratic[0, 1] * y * x + quadratic[1, 1] * x**2
        >= 1
    )
    addition = np.isin(regions, list(outside_labels))
    for bridge in bridges:
        addition[bridge] = True
    addition &= exterior
    return addition if np.any(addition & ~mask) else None


def _fill_shared_hole(mask, components, fragments):
    """Recognize disjoint edge fragments of a shared circular or tilted foil hole."""
    import numpy as np

    arcs = []
    rim_indices = []
    for index, bounds, contacts in fragments:
        start, stop = (np.asarray(point) for _, _, point, _ in contacts)
        span = np.linalg.norm(stop - start)
        if span < max(9, 0.03 * min(mask.shape)):
            continue
        if any(width > 0.25 * mask.shape[1 - axis] for axis, _, _, width in contacts):
            return None
        actual_gap = max(abs(point[axis] - wall) for axis, wall, point, _ in contacts)
        if span <= 3 * actual_gap:
            return None
        component = components[bounds] == index
        sampled = _foil_arc_samples(component, bounds, contacts)
        if sampled is None:
            return None
        points, half_width = sampled
        arcs.append((component, bounds, contacts, points, half_width))
        rim_indices.append(index)
    if not 2 <= len(arcs) <= 4:
        return None

    for center, quadratic in _foil_models(
        np.concatenate([arc[3] for arc in arcs]), mask.shape
    ):
        if _foil_model_matches(arcs, center, quadratic):
            addition = _foil_shared_caps(mask, arcs, center, quadratic)
            if addition is not None:
                return addition, rim_indices
    return None


def find_carbon_fill(
    mask,
    *,
    edge_gap_fraction=0.025,
    min_bow_fraction=0.025,
    min_rim_percent=0,
    match=None,
):
    """Return new convex-side pixels and an audit reason for a 2D junk mask.

    Edge gap is a fraction of the short detector side. Minimum bow is a
    fraction of the endpoint chord length. Existing foreground is never
    included in the returned addition.
    """

    import numpy as np
    from scipy import ndimage as ndi

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not all(mask.shape):
        raise ValueError("The carbon/gold mask must be a nonempty 2D array")
    if not 0 <= edge_gap_fraction < 0.5 or not 0 < min_bow_fraction < 0.5:
        raise ValueError("Edge gap and minimum bow must be fractions below 0.5")

    gap = int(edge_gap_fraction * min(mask.shape))
    edge_width = gap + 1
    edge_bands = (
        mask[:edge_width],
        mask[-edge_width:],
        mask[:, :edge_width],
        mask[:, -edge_width:],
    )
    if sum(band.any() for band in edge_bands) < 2:
        return np.zeros_like(mask), "no_two_edge_crescent"

    components, count = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    fragments = []
    other_edge_components = []
    for index, bounds in enumerate(ndi.find_objects(components, max_label=count), 1):
        nearby_edges = sum(
            (bound.start <= gap) + (length - bound.stop <= gap)
            for bound, length in zip(bounds, mask.shape)
        )
        if nearby_edges > 2:
            other_edge_components.append((index, bounds))
        if nearby_edges != 2:
            continue
        component = components[bounds] == index
        contacts = _carbon_edge_contacts(component, bounds, mask.shape, gap)
        fragments.append((index, bounds, contacts))

    addition, reason = None, "no_two_edge_crescent"
    if len(fragments) > 1:
        shared = _fill_shared_hole(mask, components, fragments)
        if shared is not None:
            addition, rim_indices = shared
    if addition is None:
        accepted = None
        for index, bounds, contacts in fragments:
            candidate, status = _carbon_component_fill(
                components[bounds] == index,
                bounds,
                mask.shape,
                contacts,
                min_bow_fraction,
            )
            if candidate is None:
                reason = status
                continue
            if accepted is not None:
                return np.zeros_like(mask), "multiple_crescents"
            addition, accepted = candidate, index
        if addition is None:
            return np.zeros_like(mask), reason
        rim_indices = [accepted]

        # An unresolved second rim inside the proposed cap may delimit a different hole.
        minimum_span = max(12, 0.10 * min(mask.shape))
        for index, bounds, contacts in fragments:
            if (
                index == accepted
                or math.dist(contacts[0][2], contacts[1][2]) < minimum_span
            ):
                continue
            if np.any(addition[bounds] & (components[bounds] == index)):
                return np.zeros_like(mask), "multiple_crescents"

    if any(
        np.any(addition[bounds] & (components[bounds] == index))
        for index, bounds in other_edge_components
    ):
        return np.zeros_like(mask), "ambiguous_multi_edge_rim"

    # Ice enclosed by a separate closed rim can lie inside a candidate cap.
    protected = ndi.binary_fill_holes(mask) if count > 1 else mask
    if min_rim_percent or match is not None:
        rim = np.isin(components, rim_indices)
        rim_pixels = int(np.count_nonzero(rim))
        rim_percent = 100 * (rim_pixels / mask.size)
        if match is not None:
            match.update(rim_pixels=rim_pixels, rim_percent=rim_percent)
        if rim_percent < min_rim_percent:
            return np.zeros_like(mask), "below_min_rim_percent"
        if match is not None:
            match["confirmed_region"] = rim | (addition & (mask | ~protected))
    addition &= ~protected
    if not addition.any():
        return addition, "no_exterior_to_fill"
    return addition, "filled"


def uid(value, prefix):
    match = re.fullmatch(rf"{prefix}?([0-9]+)", value.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"Use a {prefix} UID such as {prefix}42.")
    return f"{prefix}{int(match[1])}"


def endpoint(value):
    job, separator, output = value.partition(":")
    if separator and not output.strip():
        raise argparse.ArgumentTypeError("Specify JOB or JOB:OUTPUT.")
    return uid(job, "J"), output.strip() or None


def component_area(value):
    try:
        area = float(value)
    except ValueError:
        area = math.nan
    if not math.isfinite(area) or area < 0:
        raise argparse.ArgumentTypeError("Enter a finite, nonnegative area in Å².")
    return area


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "project",
        type=lambda value: uid(value, "P"),
        metavar="PROJECT",
        help="CryoSPARC project UID, such as P1",
    )
    parser.add_argument(
        "workspace",
        type=lambda value: uid(value, "W"),
        metavar="WORKSPACE",
        help="Destination workspace UID, such as W1",
    )
    parser.add_argument(
        "source",
        type=endpoint,
        metavar="JOB[:OUTPUT]",
        help="Job number, such as j123. Add :OUTPUT to select an annotated exposure output explicitly.",
    )
    parser.add_argument(
        "--instance-info",
        type=Path,
        help="Connection JSON, defaults to ~/instance_info.json if present",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        help="Local mount of the CryoSPARC project directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze the original masks without creating a job",
    )
    parser.add_argument(
        "--report",
        type=Path,
        metavar="CSV",
        help="Write a CSV of inspected exposures to this new file. Published jobs include a CSV.",
    )
    parser.add_argument(
        "--micrograph",
        action="append",
        default=[],
        metavar="UID_OR_FILENAME",
        help="Inspect only this exposure UID or exact micrograph filename. Repeat to select several.",
    )
    parser.add_argument(
        "--extrinsic-ice-edge",
        dest="micrograph",
        action="append",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--max-exposures",
        type=int,
        metavar="N",
        help="Consider at most N selected rows in input order before applying the area cutoff. "
        "Publishing retains all source exposures.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent mask readers (default %(default)s). Use 1 for serial processing.",
    )
    parser.add_argument(
        "--min-rim-percent",
        type=float,
        default=2.0,
        metavar="PERCENT",
        help="Minimum coverage of the qualifying rim on the primary label grid (default %(default)g%%).",
    )
    parser.add_argument(
        "--min-carbon-gold-percent",
        dest="min_rim_percent",
        type=float,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--keep-categories",
        action="append",
        metavar="CATEGORY[,CATEGORY...]",
        help="After backfill, keep only these categories on each inspected exposure. "
        "Use names such as extrinsic-ice, intrinsic-ice, or carbon-gold. Repeat or separate with commas.",
    )
    parser.add_argument(
        "--min-component-area-a2",
        type=component_area,
        metavar="AREA",
        help="After backfill, keep only same-category connected regions strictly larger than AREA in Å². "
        "Uses the primary annotation grid. Applies to all categories unless --keep-categories is set.",
    )
    parser.add_argument(
        "--edge-gap-fraction",
        type=float,
        default=0.025,
        metavar="FRACTION",
        help="Maximum end gap to an edge, relative to the shorter detector dimension (default 0.025)",
    )
    parser.add_argument(
        "--min-bow-fraction",
        type=float,
        default=0.025,
        metavar="FRACTION",
        help="Minimum bow for a single crescent, relative to its span between detector edges (default 0.025)",
    )
    args = parser.parse_intermixed_args(argv)
    if args.max_exposures is not None and args.max_exposures < 1:
        parser.error("--max-exposures must be positive.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if not 0 <= args.min_rim_percent <= 100:
        parser.error("--min-rim-percent must be between 0 and 100.")
    if not 0 <= args.edge_gap_fraction <= 0.1:
        parser.error("--edge-gap-fraction must be between 0 and 0.1.")
    if not 0 < args.min_bow_fraction <= 0.25:
        parser.error("--min-bow-fraction must be greater than 0 and at most 0.25.")
    if args.keep_categories is not None:
        args.keep_categories = frozenset(
            category
            for value in args.keep_categories
            for category in normalized_label_names(value)
        )
        if "" in args.keep_categories:
            parser.error("--keep-categories needs one or more nonempty category names.")
    return args


def connect(instance_info):
    from cryosparc.errors import APIError
    from cryosparc.tools import CryoSPARC

    path = (instance_info or Path.home() / "instance_info.json").expanduser()
    info = {}
    if instance_info or path.is_file():
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise RuntimeError(
                f"Could not read CryoSPARC connection JSON from {path}."
            ) from None
        if not isinstance(info, dict):
            raise ValueError(f"Expected a JSON object in {path}.")
    try:
        cs = CryoSPARC(**info)
        connected = cs.test_connection()
    except (APIError, OSError, RuntimeError, TypeError, ValueError):
        connected = False
    if not connected:
        raise RuntimeError(
            "Could not connect to CryoSPARC. Check your instance-info JSON or cryosparc-tools login."
        )
    return cs


def compatible_outputs(job):
    matches = {}
    for key, spec in job.outputs.items():
        slots = {slot.name: slot.dtype for slot in (*spec.slots, *spec.results)}
        if spec.type == "exposure" and spec.num_items != 0 and ANNOTATION in slots:
            matches[key] = (slots, spec.num_items)
    return matches


def read_choice(prompt):
    try:
        answer = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        raise ValueError("Selection cancelled.") from None
    if answer.lower() in {"q", "quit"}:
        raise ValueError("Selection cancelled.")
    return answer


def choose_option(prompt, choices, explicit_hint):
    if len(choices) == 1:
        return next(iter(choices))
    if not sys.stdin.isatty():
        raise ValueError(f"{prompt} from {', '.join(choices)}. {explicit_hint}")
    print(f"{prompt}.", flush=True)
    keys = list(choices)
    for index, (key, label) in enumerate(choices.items(), 1):
        detail = f"  {label}" if label else ""
        print(f"  {index}. {key}{detail}", flush=True)
    while True:
        answer = read_choice("Enter a number or ID (Enter to cancel): ")
        if not answer:
            raise ValueError("Selection cancelled.")
        if answer in choices:
            return answer
        if answer.upper() in choices:
            return answer.upper()
        if answer.isdecimal() and 1 <= int(answer) <= len(keys):
            return keys[int(answer) - 1]
        print(f"Enter a number from 1 to {len(keys)} or a displayed ID.", flush=True)


def select_output(job, name):
    matches = compatible_outputs(job)
    if name is None and matches:
        name = choose_option(
            f"Choose an annotated exposure output from {job.uid}",
            {
                key: f"{count:,} exposures" if count is not None else ""
                for key, (_, count) in matches.items()
            },
            f"Specify {job.uid}:OUTPUT directly.",
        )
    if name is None:
        raise ValueError(f"{job.uid} has no populated annotated exposure outputs.")
    if name not in matches:
        choices = ", ".join(f"{job.uid}:{key}" for key in matches)
        detail = (
            f"Available annotated exposures are {choices}."
            if choices
            else "No annotated exposure outputs found."
        )
        raise ValueError(f"Select JOB:OUTPUT from {job.uid}. {detail}")
    return name, matches[name][0]


def stored_text(value):
    return os.fsdecode(value) if isinstance(value, (str, bytes, os.PathLike)) else ""


def status(message):
    global STDOUT_AVAILABLE
    if STDOUT_AVAILABLE:
        try:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
        except OSError:
            STDOUT_AVAILABLE = False


def normalized_label_names(value):
    return [
        re.sub(r"[^a-z0-9]+", "", name.lower())
        for name in stored_text(value).split(",")
    ]


def background_label(value):
    names = normalized_label_names(value)
    background = [
        index
        for index, name in enumerate(names)
        if name in {"nolabel", "background", "unlabeled", "unlabelled"}
    ]
    if len(background) == 1:
        return background[0], len(names)
    return None


def mask_categories(exposures, rows):
    """List non-background labels in input order, even across different schemas."""
    import numpy as np

    names = np.asarray(exposures[f"{ANNOTATION}/label_names"])
    categories = {}
    for schema in dict.fromkeys(stored_text(names[row]) for row in rows):
        ids = background_label(schema)
        if ids is None:
            continue
        labels = zip(normalized_label_names(schema), schema.split(","))
        for index, (key, name) in enumerate(labels):
            if index != ids[0] and key:
                categories.setdefault(key, name.strip())
    return categories


def choose_filters(categories):
    print("Choose mask categories to keep after backfill (q to cancel).", flush=True)
    numbers = {}
    for index, (key, name) in enumerate(categories.items(), 1):
        numbers[str(index)] = key
        print(f"  {index}. {name}", flush=True)
    while True:
        answer = read_choice("Numbers or names, separated by commas [Enter for all]: ")
        if not answer or answer.lower() == "all":
            selected = None
            break
        selected = frozenset(
            numbers.get(item.strip(), normalized_label_names(item)[0])
            for item in answer.split(",")
        )
        if selected <= categories.keys():
            break
        print("Choose listed categories, for example 1 or 1,2.", flush=True)
    while True:
        answer = read_choice("Keep connected regions larger than (Å²) [Enter for any size]: ")
        if not answer:
            return selected, None
        try:
            return selected, component_area(answer)
        except argparse.ArgumentTypeError as error:
            print(error, flush=True)


def native_junk_areas(source, exposures):
    """Use area statistics from the native job that produced the label arrays."""
    import numpy as np

    fields = ("junk_stats/junk_area", "junk_stats/label_names", "junk_stats/num_labels")
    if getattr(source, "type", None) != "junk_detector_v1" or not set(fields) <= set(
        exposures.fields()
    ):
        return None
    areas, names, counts = (np.asarray(exposures[field]) for field in fields)
    if (
        areas.ndim != 2
        or areas.dtype.kind != "f"
        or names.ndim != 1
        or counts.ndim != 1
    ):
        return None
    valid = ((areas >= 0) & (areas <= 1)).all(axis=1) & np.isclose(
        areas.sum(axis=1), 1, rtol=0, atol=1e-5
    )
    return areas, names, counts, valid, np.finfo(areas.dtype).eps


def prefilter_percent(junk_areas, row, names, background, num_labels, cutoff):
    """Return the native percentage only when it can safely exclude this row."""
    areas, stats_names, counts, valid, epsilon = junk_areas
    if (
        not valid[row]
        or counts[row] != num_labels
        or areas.shape[1] != num_labels
        or stored_text(stats_names[row]) != stored_text(names)
    ):
        return None
    fractions = areas[row]
    fraction = float(fractions.sum(dtype="float64") - fractions[background])
    # Open the label array for an exact count when the stored fraction rounds near the cutoff.
    if fraction == 0 or (fraction + epsilon * num_labels) * 100 < cutoff:
        return fraction * 100
    return None


def select_rows(exposures, columns, names, limit):
    if not names:
        return range(min(len(exposures), limit or len(exposures)))
    matches = {name: [] for name in names}
    paths = columns.get("micrograph_blob/path", [""] * len(exposures))
    for i, (row_uid, path) in enumerate(zip(columns["uid"], paths)):
        keys = {str(int(row_uid)), Path(stored_text(path).removeprefix(">")).name}
        for key in matches.keys() & keys:
            matches[key].append(i)
    selected = set()
    for name, rows in matches.items():
        if len(rows) != 1:
            raise ValueError(
                f"Expected one match for micrograph {name!r}, found {len(rows)}. Use the exposure UID."
            )
        selected.add(rows[0])
    return sorted(selected)[:limit]


def load_label_grid(project_dir, stored_path, index, expected_shape, num_labels):
    import numpy as np

    path = project_dir / Path(stored_path.removeprefix(">")).expanduser()
    labels = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(labels, np.ndarray):
        labels.close()
        raise TypeError(f"Expected a single NumPy .npy label array in {path}.")
    if labels.ndim == 3 and 0 <= index < len(labels):
        labels = labels[index]
    elif labels.ndim != 2 or index != 0:
        raise ValueError(
            f"Invalid label index {index} for {path} with shape {labels.shape}."
        )
    if all(expected_shape) and expected_shape != labels.shape:
        raise ValueError(
            f"Label grid {path} has shape {labels.shape}, expected {expected_shape}."
        )
    if (
        not labels.size
        or labels.dtype.kind not in "bui"
        or labels.min() < 0
        or labels.max() >= num_labels
    ):
        raise ValueError(
            f"Expected integer labels 0 through {num_labels - 1} in {path}."
        )
    return labels


def resize_proposal(proposal, shape):
    """Map detector pixels to another grid covering the same field of view."""
    import numpy as np

    if proposal.shape == shape:
        return proposal
    y, x = (
        np.floor((np.arange(size) + 0.5) * original / size).astype(np.intp)
        for size, original in zip(shape, proposal.shape)
    )
    return proposal[np.ix_(y, x)]


def find_junk_fill(labels, edge, args, match):
    """Check the pooled rim first, then try cleaner class combinations if needed."""
    import numpy as np
    from scipy import ndimage as ndi

    settings = {
        "edge_gap_fraction": args.edge_gap_fraction,
        "min_bow_fraction": args.min_bow_fraction,
        "min_rim_percent": args.min_rim_percent,
    }
    proposal, reason = find_carbon_fill(edge, **settings, match=match)
    if reason in {"filled", "multiple_crescents", "ambiguous_multi_edge_rim"}:
        return proposal, reason

    ids, sizes = np.unique(labels[edge], return_counts=True)
    if len(ids) < 2:
        return proposal, reason
    # Native annotations have up to three junk classes. For larger custom
    # schemas, try single classes without enumerating an exponential search.
    subset_sizes = range(len(ids) - 1, 0, -1) if len(ids) <= 3 else (1,)
    protected = ndi.binary_fill_holes(edge)
    chosen = None
    for size in subset_sizes:
        for subset in combinations(zip(ids, sizes), size):
            if (
                100 * (sum(area for _, area in subset) / labels.size)
                < args.min_rim_percent
            ):
                continue
            mask = np.isin(labels, [label for label, _ in subset])
            details = {}
            fill, result = find_carbon_fill(mask, **settings, match=details)
            if result != "filled":
                continue
            fill &= ~protected
            if not fill.any():
                continue
            if chosen is not None and not np.array_equal(chosen[0], fill):
                return np.zeros_like(edge), "ambiguous_junk_rims"
            if chosen is None:
                chosen = fill, details
    if chosen is None:
        return proposal, reason
    match.update(chosen[1])
    return chosen[0], "filled"


def filter_components(labels, background, keep_ids, minimum_area, pixel_size):
    """Filter same-label, 8-connected regions on the primary annotation grid."""
    import numpy as np
    from scipy import ndimage as ndi

    dtype = np.promote_types(labels.dtype, np.min_scalar_type(background))
    labels = labels.astype(dtype, copy=False)
    if minimum_area is None:
        return np.where(np.isin(labels, keep_ids), labels, background), None

    pixel_area = pixel_size * pixel_size
    if not (pixel_size > 0 and math.isfinite(pixel_area) and pixel_area > 0):
        raise ValueError("A positive annotation pixel size in Å is required for area filtering.")
    filtered = np.full_like(labels, background)
    connectivity = np.ones((3, 3), dtype=bool)
    remaining = 0
    for label in keep_ids:
        mask = labels == label
        if np.count_nonzero(mask) * pixel_area <= minimum_area:
            continue
        components, _ = ndi.label(mask, structure=connectivity)
        keep = np.bincount(components.ravel()) * pixel_area > minimum_area
        keep[0] = False
        remaining += int(np.count_nonzero(keep))
        filtered[keep[components]] = label
    return filtered, remaining


def repair_filtered_gaps(primary, filtered, background):
    """Restore mixed-label patches surrounded by a retained mask, in place.

    A gap can open onto one detector edge. Reject the entire gap if it
    contains any pre-filter background, including enclosed clean ice.
    """
    import numpy as np
    from scipy import ndimage as ndi

    # Four-connected background is the dual of the eight-connected masks.
    gaps, count = ndi.label(filtered == background)
    repaired = restored = 0
    for index, bounds in enumerate(ndi.find_objects(gaps, max_label=count), 1):
        contacts = sum(
            (part.start == 0) + (part.stop == size)
            for part, size in zip(bounds, filtered.shape)
        )
        if contacts > 1:
            continue
        window = tuple(
            slice(max(0, part.start - 1), part.stop + 1) for part in bounds
        )
        gap = gaps[window] == index
        if np.any(primary[window][gap] == background):
            continue
        border = ndi.binary_dilation(gap) & ~gap
        surrounding = np.unique(filtered[window][border])
        if len(surrounding) != 1 or surrounding[0] == background:
            continue
        filtered[window][gap] = surrounding[0]
        repaired += 1
        restored += int(np.count_nonzero(gap))
    return repaired, restored


def repair_filtered_rim(filtered, background, args):
    """Retry the convex-side fit on the remaining mask after filtering."""
    import numpy as np
    from scipy import ndimage as ndi

    edge = filtered != background
    match = {}
    addition, reason = find_carbon_fill(
        edge,
        edge_gap_fraction=args.edge_gap_fraction,
        min_bow_fraction=args.min_bow_fraction,
        min_rim_percent=args.min_rim_percent,
        match=match,
    )
    if reason != "filled":
        return 0
    rim = match["confirmed_region"] & edge
    labels = np.unique(filtered[rim])
    if len(labels) != 1:
        return 0
    # Extend only the retained component. A disconnected island could evade
    # the minimum-area filter or belong to a different hole.
    connected = ndi.binary_propagation(
        rim, structure=np.ones((3, 3), dtype=bool), mask=rim | addition
    )
    addition &= connected
    filtered[addition] = labels[0]
    return int(np.count_nonzero(addition))


def repair_row(
    project_dir,
    annotation,
    row,
    args,
    output_dir,
    record,
    *,
    junk_areas=None,
):
    import numpy as np

    def value(field, default):
        values = annotation.get(f"{ANNOTATION}/{field}")
        return values[row] if values is not None else default

    full_path = stored_text(value("path", ""))
    small_path = stored_text(value("path_small", ""))
    record["mask_path"] = full_path or small_path
    if not value("is_annotated", True) or not (full_path or small_path):
        return "no_annotation", {}
    names = value("label_names", "")
    filtering = (
        args.keep_categories is not None or args.min_component_area_a2 is not None
    )
    ids = background_label(names)
    if ids is None:
        if filtering:
            raise ValueError("Filtering needs an unambiguous background label in annotation metadata.")
        return "no_background_label", {}
    background, num_labels = ids
    declared_count = int(value("num_labels", 0))
    if declared_count and declared_count != num_labels:
        raise ValueError(
            f"Label count ({declared_count}) and names disagree in {full_path or small_path}."
        )
    primary_suffix = "" if full_path else "_small"
    index = int(value("idx", 0))
    shape = tuple(value(f"shape{primary_suffix}", (0, 0)))
    if (
        not filtering and junk_areas is not None and full_path
        and len(shape) == 2 and min(shape) > 0
    ):
        percent = prefilter_percent(
            junk_areas, row, names, background, num_labels, args.min_rim_percent
        )
        if percent is not None:
            record["rows"], record["cols"] = shape
            record["junk_percent"] = percent
            record["junk_percent_source"] = "junk_stats"
            if percent == 0:
                return "no_junk_pixels", {}
            return "below_min_rim_percent", {}
    labels = load_label_grid(
        project_dir, full_path or small_path, index, shape, num_labels
    )
    edge = labels != background
    edge_count = int(np.count_nonzero(edge))
    record["rows"], record["cols"] = labels.shape
    percent = 100 * (edge_count / labels.size)
    record["junk_percent"] = percent
    record["junk_percent_source"] = "label_grid"
    match = {}
    if not edge_count:
        reason = "no_junk_pixels"
    elif percent < args.min_rim_percent:
        reason = "below_min_rim_percent"
    else:
        proposal, reason = find_junk_fill(labels, edge, args, match)
    for field in ("rim_pixels", "rim_percent"):
        if field in match:
            record[field] = match[field]
    if reason != "filled" and not filtering:
        return reason, {}

    grids = {primary_suffix: labels}
    if full_path and small_path:
        grids["_small"] = load_label_grid(
            project_dir,
            small_path,
            index,
            tuple(value("shape_small", (0, 0))),
            num_labels,
        )
    updates = {}
    edited = grids.copy()
    flag_field = f"{JUNK_PARAMS}/label_is_junk"
    if reason == "filled":
        additions = {}
        for suffix, grid in grids.items():
            change = resize_proposal(proposal, grid.shape) & (grid == background)
            additions[suffix] = change
            count_field = (
                "pixels_added" if suffix == primary_suffix else "small_pixels_added"
            )
            record[count_field] = np.count_nonzero(change)
        if not (record["pixels_added"] or record["small_pixels_added"]):
            reason = "no_background_to_fill"
        elif output_dir is not None or filtering:
            involved = set()
            for grid in grids.values():
                confirmed = resize_proposal(match["confirmed_region"], grid.shape)
                involved.update(map(int, np.unique(grid[confirmed])))
            involved.discard(background)
            if not involved:
                raise ValueError("The matched rim has no usable junk label.")
            involved = sorted(involved)
            fill_label = involved[0]
            if flag_field in annotation:
                flags = np.array(annotation[flag_field][row], copy=True)
                if flags.ndim != 1 or involved[-1] >= len(flags):
                    raise ValueError(
                        "Junk-mask flags do not cover the labels in the matched rim."
                    )
                fill_label = next((label for label in involved if flags[label]), fill_label)
                if not np.all(flags[involved]):
                    flags[involved] = 1
                    updates[flag_field] = flags
            for suffix, grid in grids.items():
                dtype = np.promote_types(grid.dtype, np.min_scalar_type(fill_label))
                edited[suffix] = grid.astype(dtype, copy=True)
                edited[suffix][additions[suffix]] = fill_label

    if filtering:
        keep_ids = tuple(
            label
            for label, name in enumerate(normalized_label_names(names))
            if label != background
            and (args.keep_categories is None or name in args.keep_categories)
        )
        primary = edited[primary_suffix]
        minimum = args.min_component_area_a2
        pixel_size = float(value(f"psize_A{primary_suffix}", 0)) if minimum is not None else 0
        filtered, components = filter_components(
            primary, background, keep_ids, minimum, pixel_size
        )
        remaining = int(np.count_nonzero(filtered != background))
        removed = int(np.count_nonzero(primary != background)) - remaining
        repaired = restored = second_fill = 0
        if removed and remaining:
            repaired, restored = repair_filtered_gaps(primary, filtered, background)
            if (
                removed > restored
                and 100 * ((remaining + restored) / primary.size) >= args.min_rim_percent
            ):
                second_fill = repair_filtered_rim(filtered, background, args)
        record["filter_removed_pixels"] = removed
        record["patches_repaired"] = repaired
        record["patch_pixels_restored"] = restored
        record["second_rim_pixels_added"] = second_fill
        record["filter_remaining_pixels"] = remaining + restored + second_fill
        changed = removed > 0
        if components is not None:
            if (restored or second_fill) and components > 1:
                from scipy import ndimage as ndi

                # A restored patch can reconnect fragments of one category.
                components = sum(
                    ndi.label(filtered == label, structure=np.ones((3, 3)))[1]
                    for label in keep_ids
                )
            record["filter_remaining_components"] = components
        edited[primary_suffix] = filtered
        if full_path and small_path:
            small = edited["_small"]
            if minimum is not None or restored or second_fill:
                edited["_small"] = resize_proposal(filtered, small.shape)
            else:
                edited["_small"], _ = filter_components(small, background, keep_ids, None, 0)
            changed = changed or not np.array_equal(small, edited["_small"])
        if args.keep_categories is not None and flag_field in annotation:
            original = annotation[flag_field][row]
            flags = np.array(updates.get(flag_field, original), copy=True)
            if flags.ndim != 1 or len(flags) < num_labels:
                raise ValueError("Junk-mask flags do not cover the annotation labels.")
            flags[~np.isin(np.arange(len(flags)), keep_ids)] = 0
            if not np.array_equal(flags, original):
                updates[flag_field] = flags
                changed = True
            else:
                updates.pop(flag_field, None)
        record["filter_changed"] = changed

    if output_dir is None:
        return reason, {}
    changed_grids = [
        suffix for suffix, grid in grids.items()
        if not np.array_equal(grid, edited[suffix])
    ]
    # The two stored grids share one stack index. Reset it only when both point at standalone arrays.
    to_write = grids if changed_grids and (index or not filtering) else changed_grids
    for suffix in to_write:
        target = output_dir / f"{record['uid']}_junk{suffix}.npy"
        with target.open("xb") as handle:
            np.save(handle, edited[suffix], allow_pickle=False)
        updates[f"{ANNOTATION}/path{suffix}"] = target.relative_to(
            project_dir
        ).as_posix()
    if changed_grids and f"{ANNOTATION}/idx" in annotation:
        updates[f"{ANNOTATION}/idx"] = 0
    return reason, updates


def inspect_in_order(rows, inspect, workers):
    """Keep a bounded queue of repairs and yield results in exposure order."""
    if workers == 1:
        yield from map(inspect, rows)
        return
    rows = iter(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(inspect, row) for row in islice(rows, 2 * workers))
        for row in rows:
            result = pending.popleft().result()
            pending.append(pool.submit(inspect, row))
            yield result
        while pending:
            yield pending.popleft().result()


def scan(
    project_dir,
    exposures,
    rows,
    args,
    *,
    junk_areas=None,
    output_dir=None,
    job=None,
):
    import numpy as np

    annotation = exposures.filter_fields(
        lambda field: field.partition("/")[0] in {ANNOTATION, JUNK_PARAMS}, copy=True
    )
    columns = {key: np.asarray(exposures[key]) for key in annotation.fields()}
    paths = (
        np.asarray(exposures["micrograph_blob/path"])
        if "micrograph_blob/path" in exposures.fields()
        else None
    )
    reports = []
    started = updated = time.monotonic()
    progress = (
        job.log(f"Inspecting 0/{len(rows):,} exposures.", name="script_progress")
        if job is not None
        else None
    )

    def inspect(row):
        record = {
            "uid": int(columns["uid"][row]),
            "micrograph": stored_text(paths[row]) if paths is not None else "",
            "pixels_added": 0,
            "small_pixels_added": 0,
        }
        try:
            record["status"], changes = repair_row(
                project_dir,
                columns,
                row,
                args,
                output_dir,
                record,
                junk_areas=junk_areas,
            )
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(
                f"Exposure {record['uid']} ({record['micrograph'] or record.get('mask_path')}): {error}"
            ) from error
        return row, record, changes

    for count, (row, record, changes) in enumerate(
        inspect_in_order(rows, inspect, args.workers), start=1
    ):
        for key, value in changes.items():
            annotation[key][row] = value
        reports.append(record)
        now = time.monotonic()
        if now - updated >= 10 or count == len(rows):
            elapsed = max(now - started, 1e-6)
            eta = elapsed * (len(rows) - count) / count
            line = (
                f"Inspected {count:,}/{len(rows):,} exposures in {elapsed:.1f} s "
                f"({count / elapsed:.1f}/s, ETA {eta / 60:.1f} min)."
            )
            status(line)
            if job is not None:
                job.log(line, id=progress)
            updated = now
    return annotation, reports


def write_report(path, reports):
    fields = REPORT_FIELDS
    if any("filter_remaining_pixels" in row for row in reports):
        fields += FILTER_REPORT_FIELDS
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(reports)


def report_summary(reports):
    counts = Counter(row["status"] for row in reports)
    changed = counts.pop("filled", 0)
    skipped = ", ".join(
        f"{reason.replace('_', ' ')} {count:,}"
        for reason, count in sorted(counts.items())
    )
    summary = f"Filled {changed:,} of {len(reports):,} inspected masks."
    if skipped:
        summary += f" Skipped {skipped}."
    prefiltered = sum(row.get("junk_percent_source") == "junk_stats" for row in reports)
    if prefiltered:
        summary += f" Native area statistics avoided {prefiltered:,} mask opens."
    filtered = [row for row in reports if "filter_remaining_pixels" in row]
    if filtered:
        retained = sum(row["filter_remaining_pixels"] > 0 for row in filtered)
        removed = sum(row["filter_removed_pixels"] for row in filtered)
        patches = sum(row["patches_repaired"] for row in filtered)
        restored = sum(row["patch_pixels_restored"] for row in filtered)
        patched = sum(row["patches_repaired"] > 0 for row in filtered)
        refilled = sum(row["second_rim_pixels_added"] > 0 for row in filtered)
        changed = sum(row["filter_changed"] for row in filtered)
        summary += (
            f" After backfill, filtering changed {changed:,} of {len(filtered):,} annotations, "
            f"removing {removed:,} primary-grid pixels. The second pass restored {restored:,} "
            f"pixels in {patches:,} patches on {patched:,} exposures. "
            f"Refitting the retained rims filled {refilled:,} exposures. "
            f"Final masks cover {retained:,} exposures."
        )
        if "filter_remaining_components" in filtered[0]:
            components = sum(row["filter_remaining_components"] for row in filtered)
            summary += f" Retained {components:,} connected regions on the primary grids."
    return summary


def verify_output(project, job_uid, exposures, annotations):
    import numpy as np

    actual = project.find_job(job_uid).load_output("micrographs")
    actual_fields = set(actual.fields())
    overridden_slots = {field.partition("/")[0] for field in annotations.fields()}
    for dataset in (exposures, annotations):
        for field in dataset.fields():
            slot = field.partition("/")[0]
            if dataset is exposures and (
                slot in overridden_slots or slot in STALE_SLOTS
            ):
                continue
            expected = np.asarray(dataset[field])
            if field not in actual_fields or not np.array_equal(
                expected,
                np.asarray(actual[field]),
                equal_nan=expected.dtype.kind in "fc",
            ):
                raise RuntimeError(
                    f"Published exposure field {field} differs from the expected values."
                )


def run(args):
    import numpy as np

    # Check processing dependencies before creating a job, while keeping --help independent of them.
    import_module("scipy.ndimage")
    if args.report is not None and (
        args.report.exists() or not args.report.parent.is_dir()
    ):
        raise ValueError(
            f"--report needs a new file path in an existing directory, got {args.report}."
        )
    status(f"Connecting to CryoSPARC {args.project}/{args.workspace}.")
    cs = connect(args.instance_info)
    project = cs.find_project(args.project)
    project.find_workspace(args.workspace)
    source = project.find_job(args.source[0])
    name, slots = select_output(source, args.source[1])
    project_dir = Path(args.project_dir or project.dir).expanduser().resolve()
    if not project_dir.is_dir():
        raise ValueError(
            f"Project directory {project_dir} is unavailable. Use --project-dir or run on the project host."
        )
    exposures = source.load_output(name)
    fields = set(exposures.fields())
    required = {f"{ANNOTATION}/label_names"}
    if not required <= fields or not fields.intersection(
        {f"{ANNOTATION}/path", f"{ANNOTATION}/path_small"}
    ):
        raise ValueError(
            f"{source.uid}:{name} needs annotation label names and a full or small label path."
        )
    columns = {
        field: np.asarray(exposures[field])
        for field in ("uid", "micrograph_blob/path")
        if field in fields
    }
    if len(np.unique(columns["uid"])) != len(exposures):
        raise ValueError(f"{source.uid}:{name} has duplicate exposure UIDs.")
    rows = select_rows(
        exposures,
        columns,
        args.micrograph,
        args.max_exposures,
    )
    prompt_filters = (
        args.source[1] is None
        and args.keep_categories is None
        and args.min_component_area_a2 is None
        and sys.stdin.isatty()
    )
    if prompt_filters or args.keep_categories is not None:
        available = mask_categories(exposures, rows)
        if prompt_filters and available:
            args.keep_categories, args.min_component_area_a2 = choose_filters(available)
    filtering = (
        args.keep_categories is not None or args.min_component_area_a2 is not None
    )
    category_description = "all categories"
    if args.keep_categories is not None:
        unknown = args.keep_categories - available.keys()
        if unknown:
            raise ValueError(
                f"Unknown mask categories {', '.join(sorted(unknown))}. "
                f"Available categories: {', '.join(sorted(available.values())) or 'none'}."
            )
        category_description = ", ".join(
            available[name] for name in sorted(args.keep_categories)
        )
    junk_areas = native_junk_areas(source, exposures)
    summary = (
        f"Inspecting {len(rows):,} of {len(exposures):,} exposures from {project.uid}/{source.uid}:{name}. "
        f"Minimum matched rim area {args.min_rim_percent:g}%. "
        f"Maximum edge gap {args.edge_gap_fraction:.1%}, minimum bow {args.min_bow_fraction:.1%}."
    )
    if filtering:
        summary += f" After backfill, keep {category_description}"
        if args.min_component_area_a2 is not None:
            summary += f" in connected regions larger than {args.min_component_area_a2:g} Å²"
        summary += ". Repair mixed-category gaps after filtering."
    status(summary)
    if args.dry_run:
        _, reports = scan(
            project_dir,
            exposures,
            rows,
            args,
            junk_areas=junk_areas,
        )
        if args.report is not None:
            write_report(args.report, reports)
        status(report_summary(reports))
        return None

    title = "Backfill and filter junk masks" if filtering else "Backfill junk masks"
    job = project.create_external_job(args.workspace, title=title)
    status(f"Created External job {project.uid}/{job.uid}.")
    job.add_input(
        type="exposure",
        name="exposures",
        min=1,
        max=1,
        slots=[
            {"name": key, "dtype": dtype, "required": key == ANNOTATION}
            for key, dtype in slots.items()
            if key not in STALE_SLOTS
        ],
    )
    if (
        job.connect(
            target_input="exposures", source_job_uid=source.uid, source_output=name
        )
        is False
    ):
        raise RuntimeError(f"Could not connect {source.uid}:{name} to {job.uid}.")
    job.add_output(
        type="exposure",
        name="micrographs",
        slots=[
            {"name": slot, "dtype": slots[slot]}
            for slot in (ANNOTATION, JUNK_PARAMS)
            if slot in slots and any(field.startswith(f"{slot}/") for field in fields)
        ],
        passthrough="exposures",
    )
    with job.run():
        job.log(summary)
        output_dir = project_dir / job.uid / "junk_labels"
        output_dir.mkdir()
        annotations, reports = scan(
            project_dir,
            exposures,
            rows,
            args,
            junk_areas=junk_areas,
            output_dir=output_dir,
            job=job,
        )
        write_report(output_dir.parent / "junk_backfill.csv", reports)
        job.log(report_summary(reports))
        job.save_output("micrographs", annotations)
    verify_output(project, job.uid, exposures, annotations)
    if args.report is not None:
        write_report(args.report, reports)
    status(f"Verified {project.uid}/{job.uid}:micrographs. {report_summary(reports)}")
    return job.uid


def main():
    try:
        run(parse_args())
    except ImportError as error:
        print(
            f"Error: {error}. Install NumPy, SciPy, and the cryosparc-tools release matching your server.",
            file=sys.stderr,
        )
        return 1
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

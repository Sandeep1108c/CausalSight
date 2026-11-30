"""4-Layer Hardened Verification Pipeline for CausalSight.

Implements:
1. Dual Independent Solver check (Solver A constructive == Solver B isolated SceneIR oracle)
2. SVG DOM Parse-Back Oracle (Solver C) validating emitted <svg> XML primitives
3. Resolution-Aware Gate 1 (edge-to-edge >= 6.0 px after 1024->512 downsample) +
   Zero-Collision Gate 2 (IoU == 0 on ALL 3 images: Anchor, Counterfactual, Style Twin)
4. Gate 3 Counterfactual ROI pixel-delta & background preservation + orthogonal
   clean raster pixel checks on rendered PNGs.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from causalsight.fonts import png_bytes_to_pil
from causalsight.schemas import BBox, PerVariantGateResult, VerificationReport

CANVAS_SIZE = 1024
VLM_TARGET_SIZE = 512
MIN_EFFECTIVE_MARGIN_512PX = 6.0  # >= 12 px edge-to-edge at 1024x1024
VIEWPORT_SAFE_PAD = 12.0


def boxes_overlap(a: BBox, b: BBox, margin: float = 0.0) -> bool:
    """Return True if two 2D bounding boxes intersect (strictly IoU > 0)."""
    return not (
        a.x2 + margin <= b.x
        or b.x2 + margin <= a.x
        or a.y2 + margin <= b.y
        or b.y2 + margin <= a.y
    )


def check_collisions_and_clipping(
    bboxes: List[BBox], canvas_size: int = CANVAS_SIZE
) -> Tuple[int, int, List[str]]:
    """Verify IoU == 0 among all text/legend/badge/node bboxes and zero viewport clipping."""
    notes: List[str] = []
    clip_count = 0
    for box in bboxes:
        if (
            box.x < VIEWPORT_SAFE_PAD
            or box.y < VIEWPORT_SAFE_PAD
            or box.x2 > canvas_size - VIEWPORT_SAFE_PAD
            or box.y2 > canvas_size - VIEWPORT_SAFE_PAD
        ):
            clip_count += 1
            notes.append(
                f"Clipped bbox '{box.label}' ({box.x:.1f},{box.y:.1f},{box.x2:.1f},{box.y2:.1f})"
            )

    collision_count = 0
    checkable = [b for b in bboxes if b.kind in ("text", "legend", "badge", "node")]
    for i in range(len(checkable)):
        for j in range(i + 1, len(checkable)):
            a, b = checkable[i], checkable[j]
            if boxes_overlap(a, b):
                collision_count += 1
                notes.append(f"Collision: '{a.label}' ({a.kind}) vs '{b.label}' ({b.kind})")
    return collision_count, clip_count, notes


def verify_svg_parseback(svg_str: str, expected_counts: Dict[str, int]) -> Tuple[bool, str]:
    """Solver C: Parse emitted <svg> XML directly to detect serializer/compiler bugs."""
    try:
        root = ET.fromstring(svg_str)
    except ET.ParseError as exc:
        return False, f"XML parse error: {exc}"

    tag_counts: Dict[str, int] = {}
    for elem in root.iter():
        role = elem.attrib.get("data-cs-role")
        if role:
            tag_counts[role] = tag_counts.get(role, 0) + 1

    mismatches = []
    for role, expected in expected_counts.items():
        actual = tag_counts.get(role, 0)
        if actual != expected:
            mismatches.append(f"{role}: expected {expected}, svg has {actual}")

    if mismatches:
        return False, "; ".join(mismatches)
    summary = ", ".join(f"{k}={v}" for k, v in sorted(expected_counts.items()))
    return True, f"Verified emitted SVG DOM ({summary})"


def compute_roi_delta_and_bg_sim(
    anchor_png: bytes, cf_png: bytes, roi: BBox
) -> Tuple[float, float, bool]:
    """Gate 3A: Verify surgical counterfactual edit is visibly rendered inside ROI
    while keeping non-ROI background structurally preserved."""
    arr_a = np.asarray(png_bytes_to_pil(anchor_png), dtype=np.float32) / 255.0
    arr_c = np.asarray(png_bytes_to_pil(cf_png), dtype=np.float32) / 255.0
    if arr_a.shape != arr_c.shape:
        return 0.0, 0.0, False

    h, w, _ = arr_a.shape
    x0 = max(0, int(np.floor(roi.x)))
    y0 = max(0, int(np.floor(roi.y)))
    x1 = min(w, int(np.ceil(roi.x2)))
    y1 = min(h, int(np.ceil(roi.y2)))
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, False

    diff = np.abs(arr_a - arr_c)
    roi_diff = diff[y0:y1, x0:x1, :]
    roi_l1 = float(np.mean(roi_diff))
    roi_changed_frac = float(np.mean(np.max(roi_diff, axis=2) > 0.08))

    mask = np.ones((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = False
    bg_diff = diff[mask]
    bg_sim = float(1.0 - np.mean(bg_diff))

    passed = (roi_l1 >= 0.004 or roi_changed_frac >= 0.015) and bg_sim >= 0.985
    return round(roi_l1, 5), round(bg_sim, 5), passed


def raster_wire_connectivity_check(
    png_bytes: bytes,
    wire_rgb: Tuple[int, int, int],
    start_xy: Tuple[int, int],
    end_xy: Tuple[int, int],
    expected_connected: bool,
    tolerance: int = 38,
) -> Tuple[bool, str]:
    """Orthogonal pixel-level BFS flood-fill directly on rendered schematic PNG.

    Downsamples cleanly to 512x512 (matching target VLM resolution), thresholds the
    high-contrast wire color, and checks pixel connected-component reachability from
    start terminal perimeter to end terminal perimeter.
    """
    img = png_bytes_to_pil(png_bytes).resize((512, 512), Image.Resampling.NEAREST)
    arr = np.asarray(img, dtype=np.int16)
    target = np.array(wire_rgb, dtype=np.int16)
    dist = np.max(np.abs(arr - target), axis=2)
    wire_mask = dist <= tolerance

    sx, sy = int(round(start_xy[0] * 0.5)), int(round(start_xy[1] * 0.5))
    ex, ey = int(round(end_xy[0] * 0.5)), int(round(end_xy[1] * 0.5))

    h, w = wire_mask.shape
    visited = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()
    for dy in range(-18, 19):
        for dx in range(-18, 19):
            nx, ny = sx + dx, sy + dy
            if 0 <= nx < w and 0 <= ny < h and wire_mask[ny, nx]:
                if not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((nx, ny))

    reached = False
    while q:
        cx, cy = q.popleft()
        if abs(cx - ex) <= 18 and abs(cy - ey) <= 18:
            reached = True
            break
        for dx, dy in (
            (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and wire_mask[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                q.append((nx, ny))

    ok = reached == expected_connected
    return ok, f"512px pixel BFS reached={reached}, expected={expected_connected}"


def raster_mask_overlap_check(
    png_bytes: bytes,
    target_rgb: Tuple[int, int, int],
    intersection_points: List[Tuple[float, float]],
    tolerance: int = 42,
) -> Tuple[bool, str]:
    """Orthogonal raster check for geometric intersections: confirms Target-colored
    stroke pixels exist at 512x512 in every expected intersection neighborhood AND
    detects rendered Target ink presence directly on output PNG bytes."""
    img = png_bytes_to_pil(png_bytes).resize((512, 512), Image.Resampling.NEAREST)
    arr = np.asarray(img, dtype=np.int16)
    target = np.array(target_rgb, dtype=np.int16)
    t_mask = np.max(np.abs(arr - target), axis=2) <= tolerance
    total_target_px = int(np.sum(t_mask))
    if total_target_px < 40:
        return False, f"Rendered target ink too faint ({total_target_px} px at 512x512)"

    missing = 0
    for ix, iy in intersection_points:
        px = int(round(ix * 0.5))
        py = int(round(iy * 0.5))
        y0, y1 = max(0, py - 4), min(512, py + 5)
        x0, x1 = max(0, px - 4), min(512, px + 5)
        if not np.any(t_mask[y0:y1, x0:x1]):
            # Either target pixel was occluded by reference stroke right at crossing
            # (meaning non-target pixel sits at crossing), check slightly wider halo
            wy0, wy1 = max(0, py - 10), min(512, py + 11)
            wx0, wx1 = max(0, px - 10), min(512, px + 11)
            if not np.any(t_mask[wy0:wy1, wx0:wx1]):
                missing += 1

    ok = missing == 0
    return ok, (
        f"512px raster check: target_ink_px={total_target_px}, "
        f"verified_crossings={len(intersection_points) - missing}/{len(intersection_points)}"
    )


def build_verification_report(
    solver_a: Dict[str, Any],
    solver_b: Dict[str, Any],
    per_variant_results: Dict[str, PerVariantGateResult],
    roi_delta_l1: float,
    bg_similarity: float,
    roi_pass: bool,
) -> VerificationReport:
    dual_match = (
        solver_a["anchor"] == solver_b["anchor"]
        and solver_a["counterfactual"] == solver_b["counterfactual"]
        and solver_a["style_invariant"] == solver_b["style_invariant"]
    )
    cf_flipped = solver_a["counterfactual"] != solver_a["anchor"]
    style_preserved = solver_a["style_invariant"] == solver_a["anchor"]

    reasons: List[str] = []
    if not dual_match:
        reasons.append(f"Dual-solver mismatch: A={solver_a} vs B={solver_b}")
    if not cf_flipped:
        reasons.append("Counterfactual answer failed to flip")
    if not style_preserved:
        reasons.append("Style twin answer failed to preserve anchor ground truth")
    if not roi_pass:
        reasons.append(f"Gate 3 ROI delta failed (l1={roi_delta_l1}, bg_sim={bg_similarity})")

    for role, res in per_variant_results.items():
        if not res.svg_parseback_ok:
            reasons.append(f"[{role}] SVG parse-back failed: {res.svg_parseback_detail}")
        if not res.margin_pass:
            reasons.append(
                f"[{role}] Gate 1 512px margin {res.margin_512px_min:.2f}px < {MIN_EFFECTIVE_MARGIN_512PX}px"
            )
        if not res.collision_pass:
            reasons.append(
                f"[{role}] Gate 2 collisions={res.collision_count}, clips={res.clip_count}"
            )
        if not res.raster_check_ok:
            reasons.append(f"[{role}] Orthogonal raster check failed: {res.raster_detail}")

    return VerificationReport(
        dual_solver_match=dual_match,
        solver_a_answers=solver_a,
        solver_b_answers=solver_b,
        counterfactual_flipped=cf_flipped,
        style_preserved=style_preserved,
        per_variant=per_variant_results,
        roi_delta_l1=roi_delta_l1,
        background_similarity=bg_similarity,
        roi_pass=roi_pass,
        all_passed=(len(reasons) == 0),
        failure_reasons=reasons,
    )

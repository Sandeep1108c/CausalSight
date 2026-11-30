"""Family 2: Fine-Grained Geometric Intersections (BlindTest / BLINK Lineage).

Generates crisp 1024x1024 vector line-intersection scenes where a highlighted
Target Segment is crossed by k in {1, 2, 3, 4} dark Reference Segments, with a
designated Counterfactual Pivot Segment that shifts cleanly along the target axis
past the endpoint to flip intersection count k -> k +/- 1.

Verified by:
- Solver A (constructive scene truth)
- Solver B (isolated NumPy analytic segment-intersection oracle on SceneIR)
- Solver C (emitted <svg> XML coordinate parse-back & analytic re-solve!)
- Orthogonal 512x512 rendered PNG mask presence check at crossing coordinates
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from causalsight.fonts import (
    SVG_FONT_FAMILIES,
    measure_text_px,
    png_bytes_to_b64,
    rasterize_svg_to_png_bytes,
    sha256_bytes,
    sha256_text,
)
from causalsight.schemas import (
    BBox,
    ClutterLevel,
    DifficultyTier,
    PerVariantGateResult,
    VariantArtifact,
)
from causalsight.verification.gates import (
    CANVAS_SIZE,
    MIN_EFFECTIVE_MARGIN_512PX,
    check_collisions_and_clipping,
    compute_roi_delta_and_bg_sim,
    raster_mask_overlap_check,
    verify_svg_parseback,
)

PALETTE_DEFAULT = {
    "name": "Warm Paper + Terracotta Target",
    "bg": "#FAF9F6",
    "target": "#D97757",
    "target_rgb": (217, 119, 87),
    "target_name": "Coral-Orange",
    "ref": "#18181B",
    "ref_name": "Dark Charcoal",
    "decoy": "#CBD5E1",
    "font_kind": "sans",
    "font_bold": "sans_bold",
}

PALETTE_INVARIANT = {
    "name": "Okabe-Ito Blue/Vermillion Serif",
    "bg": "#F4F6F9",
    "target": "#0072B2",
    "target_rgb": (0, 114, 178),
    "target_name": "Blue",
    "ref": "#D55E00",
    "ref_name": "Vermillion",
    "decoy": "#94A3B8",
    "font_kind": "serif",
    "font_bold": "serif_bold",
}

QUESTION_TEMPLATE = (
    "Count how many solid non-dashed Reference Segments intersect the highlighted "
    "Target Segment (ignore faint dashed gray decoy shapes). Answer with an exact integer."
)


def _rng_for_seed(seed: str, attempt: int) -> random.Random:
    digest = hashlib.sha256(f"geometry:{seed}:{attempt}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _seg_intersection(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    """Exact 2D analytic segment intersection via NumPy 2x2 determinant."""
    a = np.array(p1, dtype=np.float64)
    b = np.array(p2, dtype=np.float64)
    c = np.array(q1, dtype=np.float64)
    d = np.array(q2, dtype=np.float64)
    r = b - a
    s = d - c
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-6:
        return None
    u = c - a
    t = float(u[0] * s[1] - u[1] * s[0]) / denom
    v = float(u[0] * r[1] - u[1] * r[0]) / denom
    if 0.0 < t < 1.0 and 0.0 < v < 1.0:
        pt = a + t * r
        return (float(pt[0]), float(pt[1]))
    return None


def _point_to_seg_dist(pt: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    p = np.array(pt, dtype=np.float64)
    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)
    ab = vb - va
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(p - va))
    t = max(0.0, min(1.0, float(np.dot(p - va, ab)) / denom))
    proj = va + t * ab
    return float(np.linalg.norm(p - proj))


def _seg_to_seg_min_dist(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> float:
    if _seg_intersection(p1, p2, q1, q2) is not None:
        return 0.0
    return min(
        _point_to_seg_dist(p1, q1, q2),
        _point_to_seg_dist(p2, q1, q2),
        _point_to_seg_dist(q1, p1, p2),
        _point_to_seg_dist(q2, p1, p2),
    )


def _solve_geometry_numpy(
    target: List[float], refs: List[List[float]]
) -> Tuple[int, List[Tuple[float, float]], float]:
    """Isolated Solver B: counts intersections via analytic NumPy and computes minimum non-crossing clearance."""
    p1 = (target[0], target[1])
    p2 = (target[2], target[3])
    pts: List[Tuple[float, float]] = []
    min_non_cross_dist = 9999.0
    for seg in refs:
        q1, q2 = (seg[0], seg[1]), (seg[2], seg[3])
        inter = _seg_intersection(p1, p2, q1, q2)
        if inter is not None:
            pts.append(inter)
        else:
            d = _seg_to_seg_min_dist(p1, p2, q1, q2)
            min_non_cross_dist = min(min_non_cross_dist, d)
    # Subtract stroke radii (target=4.5, ref=3.5 -> sum=8.0 px) for true edge-to-edge clearance
    edge_clearance_512 = max(0.0, (min_non_cross_dist - 8.0) * 0.5)
    return len(pts), pts, min(edge_clearance_512, 16.0)


def _verify_svg_coords_oracle(svg_str: str, expected_count: int) -> Tuple[bool, str]:
    """Solver C extension: parses exact <line> x1,y1,x2,y2 attributes back from SVG XML."""
    root = ET.fromstring(svg_str)
    target_seg = None
    ref_segs = []
    for elem in root.iter():
        role = elem.attrib.get("data-cs-role")
        if role == "target_seg":
            target_seg = [
                float(elem.attrib["x1"]),
                float(elem.attrib["y1"]),
                float(elem.attrib["x2"]),
                float(elem.attrib["y2"]),
            ]
        elif role == "ref_seg":
            ref_segs.append([
                float(elem.attrib["x1"]),
                float(elem.attrib["y1"]),
                float(elem.attrib["x2"]),
                float(elem.attrib["y2"]),
            ])
    if target_seg is None:
        return False, "Missing target_seg in SVG"
    cnt, _, _ = _solve_geometry_numpy(target_seg, ref_segs)
    return (cnt == expected_count), f"SVG parsed intersection count={cnt}, expected={expected_count}"


def _build_geometry_scene(
    seed: str, difficulty: DifficultyTier, clutter: ClutterLevel, attempt: int = 0
) -> Dict[str, Any]:
    rng = _rng_for_seed(seed, attempt)
    seed_val = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)

    # Tier determines total reference segments N and possible target intersection count k
    tier_cfg = {
        DifficultyTier.L1: (3, [1, 2]),
        DifficultyTier.L2: (4, [1, 2, 3]),
        DifficultyTier.L3: (5, [1, 2, 3, 4]),
        DifficultyTier.L4: (6, [2, 3, 4]),
    }
    total_refs, allowed_k = tier_cfg[difficulty]
    k_anchor = allowed_k[seed_val % len(allowed_k)]
    # Pivot flips cleanly k -> k - 1 (if k >= 2) or k -> k + 1 (if k == 1)
    k_cf = k_anchor - 1 if k_anchor >= 2 else k_anchor + 1

    # Target segment positioned comfortably inside central arena y in [220..820], x in [170..760]
    angle_deg = rng.uniform(-22.0, 22.0)
    rad = math.radians(angle_deg)
    cx, cy = 465.0, 520.0
    half_len = 250.0  # 500 px long target segment
    tx1 = cx - half_len * math.cos(rad)
    ty1 = cy - half_len * math.sin(rad)
    tx2 = cx + half_len * math.cos(rad)
    ty2 = cy + half_len * math.sin(rad)
    target = [round(tx1, 1), round(ty1, 1), round(tx2, 1), round(ty2, 1)]

    ux, uy = math.cos(rad), math.sin(rad)
    nx, ny = -uy, ux  # Unit normal perpendicular to target

    # Sample evenly spaced crossing slots along Target t in [0.16 .. 0.84]
    max_k = max(k_anchor, k_cf)
    t_slots = list(np.linspace(0.16, 0.84, max(max_k, 4)))
    rng.shuffle(t_slots)

    anchor_refs: List[List[float]] = []
    cf_refs: List[List[float]] = []

    # First build shared crossing segments (min(k_anchor, k_cf))
    shared_cross = min(k_anchor, k_cf)
    for idx in range(shared_cross):
        t = float(t_slots[idx])
        px = tx1 + t * (tx2 - tx1)
        py = ty1 + t * (ty2 - ty1)
        # Crossing angle between 48 and 132 deg relative to target
        cross_deg = angle_deg + rng.choice([-1, 1]) * rng.uniform(52.0, 84.0)
        cr = math.radians(cross_deg)
        seg_half = rng.uniform(115.0, 155.0)
        seg = [
            round(px - seg_half * math.cos(cr), 1),
            round(py - seg_half * math.sin(cr), 1),
            round(px + seg_half * math.cos(cr), 1),
            round(py + seg_half * math.sin(cr), 1),
        ]
        anchor_refs.append(seg)
        cf_refs.append(list(seg))

    # Build the 1 Pivot Segment cleanly near the right end of Target (t=0.88 vs past t=1.10)
    # Shifting strictly past the endpoint guarantees >= 45 px edge-to-edge clearance when uncrossed!
    pivot_cross_pt = (tx1 + 0.87 * (tx2 - tx1), ty1 + 0.87 * (ty2 - ty1))
    pivot_off_pt = (tx2 + 64.0 * ux, ty2 + 64.0 * uy)
    pivot_angle = math.radians(angle_deg + 78.0)
    p_half = 125.0

    def _seg_at(pt: Tuple[float, float]) -> List[float]:
        return [
            round(pt[0] - p_half * math.cos(pivot_angle), 1),
            round(pt[1] - p_half * math.sin(pivot_angle), 1),
            round(pt[0] + p_half * math.cos(pivot_angle), 1),
            round(pt[1] + p_half * math.sin(pivot_angle), 1),
        ]

    seg_pivot_cross = _seg_at(pivot_cross_pt)
    seg_pivot_off = _seg_at(pivot_off_pt)

    if k_anchor > k_cf:
        anchor_refs.append(seg_pivot_cross)
        cf_refs.append(seg_pivot_off)
    else:
        anchor_refs.append(seg_pivot_off)
        cf_refs.append(seg_pivot_cross)

    # Remaining non-crossing Reference Segments placed strictly outside Target strip (clearance >= 44 px)
    non_cross_needed = total_refs - len(anchor_refs)
    for idx in range(non_cross_needed):
        side = 1.0 if idx % 2 == 0 else -1.0
        offset_n = side * rng.uniform(135.0, 195.0)
        shift_u = rng.uniform(-160.0, 140.0)
        mx = cx + shift_u * ux + offset_n * nx
        my = cy + shift_u * uy + offset_n * ny
        # Keep non-cross segment roughly parallel/mild tilt so it never crosses target
        s_ang = math.radians(angle_deg + rng.uniform(-14.0, 14.0))
        s_half = rng.uniform(95.0, 140.0)
        seg = [
            round(mx - s_half * math.cos(s_ang), 1),
            round(my - s_half * math.sin(s_ang), 1),
            round(mx + s_half * math.cos(s_ang), 1),
            round(my + s_half * math.sin(s_ang), 1),
        ]
        anchor_refs.append(seg)
        cf_refs.append(list(seg))

    # Decoy faint dashed shapes (circles/triangles) scaling with clutter
    decoys: List[Dict[str, Any]] = []
    if clutter == ClutterLevel.HIGH or difficulty in (DifficultyTier.L3, DifficultyTier.L4):
        n_decoys = 3 if clutter == ClutterLevel.HIGH else 2
        for i in range(n_decoys):
            dcx = rng.uniform(170, 830)
            dcy = rng.choice([rng.uniform(210, 310), rng.uniform(730, 845)])
            dr = rng.uniform(42, 68)
            decoys.append({"cx": round(dcx, 1), "cy": round(dcy, 1), "r": round(dr, 1)})

    # ROI bounds cover both pivot positions cleanly
    all_px = [seg_pivot_cross[0], seg_pivot_cross[2], seg_pivot_off[0], seg_pivot_off[2]]
    all_py = [seg_pivot_cross[1], seg_pivot_cross[3], seg_pivot_off[1], seg_pivot_off[3]]
    roi = {
        "x": round(min(all_px) - 24, 1),
        "y": round(min(all_py) - 24, 1),
        "w": round(max(all_px) - min(all_px) + 48, 1),
        "h": round(max(all_py) - min(all_py) + 48, 1),
    }

    return {
        "target": target,
        "anchor_refs": anchor_refs,
        "cf_refs": cf_refs,
        "decoys": decoys,
        "k_anchor": k_anchor,
        "k_cf": k_cf,
        "roi": roi,
    }


def _render_geometry_svg(
    scene_ir: Dict[str, Any],
    refs: List[List[float]],
    palette: Dict[str, Any],
    variant_label: str,
) -> Tuple[str, List[BBox], Dict[str, int]]:
    bg = palette["bg"]
    tc = palette["target"]
    rc = palette["ref"]
    dc = palette["decoy"]
    font_kind = palette["font_kind"]
    svg_font = SVG_FONT_FAMILIES[font_kind]

    bboxes: List[BBox] = []
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" viewBox="0 0 {CANVAS_SIZE} {CANVAS_SIZE}">',
        f'<rect width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" fill="{bg}"/>',
    ]

    title_txt = f"GEOMETRIC INTERSECTION // {variant_label}"
    tw, th = measure_text_px(title_txt, font_kind, 20)
    parts.append(f'<text x="48" y="64" fill="#57534E" font-family="{svg_font}" font-size="20">{title_txt}</text>')
    bboxes.append(BBox(x=44, y=64 - th + 6, w=tw, h=th, label="header_title", kind="text"))

    leg_txt = f"Target ({palette['target_name']})   |   Reference ({palette['ref_name']})   |   Dashed = Decoy"
    lw, lh = measure_text_px(leg_txt, font_kind, 18)
    box_h = max(44.0, lh + 10.0)
    parts.append(
        f'<rect x="44" y="934" width="{lw + 24:.1f}" height="{box_h:.1f}" rx="8" fill="#FFFFFF" stroke="#D6D3D1" stroke-width="1.5"/>'
    )
    parts.append(f'<text x="56" y="{934 + box_h * 0.5 + 6.5:.1f}" fill="#18181B" font-family="{svg_font}" font-size="18">{leg_txt}</text>')
    bboxes.append(BBox(x=44, y=934, w=lw + 24, h=box_h, label="legend_strip", kind="legend"))

    # Decoy faint truly-dashed circles (explicit arc segments so all SVG rasterizers render clean dashes)
    for dec in scene_ir["decoys"]:
        dcx, dcy, dr = dec["cx"], dec["cy"], dec["r"]
        n_seg = 16
        for si in range(n_seg):
            a0 = (2.0 * math.pi * si) / n_seg
            a1 = a0 + (2.0 * math.pi / n_seg) * 0.52
            x0, y0 = dcx + dr * math.cos(a0), dcy + dr * math.sin(a0)
            x1, y1 = dcx + dr * math.cos(a1), dcy + dr * math.sin(a1)
            parts.append(
                f'<path d="M {x0:.1f} {y0:.1f} A {dr:.1f} {dr:.1f} 0 0 1 {x1:.1f} {y1:.1f}" '
                f'fill="none" stroke="{dc}" stroke-width="3" stroke-linecap="round"/>'
            )

    # Target Segment (thick highlighted line)
    tx1, ty1, tx2, ty2 = scene_ir["target"]
    parts.append(
        f'<line data-cs-role="target_seg" x1="{tx1}" y1="{ty1}" x2="{tx2}" y2="{ty2}" '
        f'stroke="{tc}" stroke-width="9" stroke-linecap="round"/>'
    )

    # Reference Segments
    for seg in refs:
        parts.append(
            f'<line data-cs-role="ref_seg" x1="{seg[0]}" y1="{seg[1]}" x2="{seg[2]}" y2="{seg[3]}" '
            f'stroke="{rc}" stroke-width="7" stroke-linecap="round"/>'
        )

    parts.append("</svg>")
    return "\n".join(parts), bboxes, {"target_seg": 1, "ref_seg": len(refs)}


def generate_geometry_triad(
    seed: str, difficulty: DifficultyTier, clutter: ClutterLevel, attempt: int = 0
) -> Tuple[Dict[str, Any], Dict[str, VariantArtifact], Dict[str, Any], Dict[str, Any], Dict[str, PerVariantGateResult], float, float, bool]:
    scene_ir = _build_geometry_scene(seed, difficulty, clutter, attempt)
    k_a = int(scene_ir["k_anchor"])
    k_c = int(scene_ir["k_cf"])

    solver_a = {"anchor": k_a, "counterfactual": k_c, "style_invariant": k_a}
    cnt_a, pts_a, clr_a = _solve_geometry_numpy(scene_ir["target"], scene_ir["anchor_refs"])
    cnt_c, pts_c, clr_c = _solve_geometry_numpy(scene_ir["target"], scene_ir["cf_refs"])
    solver_b = {"anchor": cnt_a, "counterfactual": cnt_c, "style_invariant": cnt_a}

    roi = scene_ir["roi"]
    roi_box = BBox(x=roi["x"], y=roi["y"], w=roi["w"], h=roi["h"], label="pivot_segment", kind="roi")

    configs = [
        ("anchor", k_a, scene_ir["anchor_refs"], pts_a, clr_a, PALETTE_DEFAULT, "ANCHOR"),
        ("counterfactual", k_c, scene_ir["cf_refs"], pts_c, clr_c, PALETTE_DEFAULT, "COUNTERFACTUAL"),
        ("style_invariant", k_a, scene_ir["anchor_refs"], pts_a, clr_a, PALETTE_INVARIANT, "STYLE-INVARIANT (OKABE-ITO)"),
    ]

    artifacts: Dict[str, VariantArtifact] = {}
    png_map: Dict[str, bytes] = {}
    per_variant_gates: Dict[str, PerVariantGateResult] = {}

    for role, expected_k, refs, cross_pts, clr_512, pal, label in configs:
        svg_str, bboxes, exp_counts = _render_geometry_svg(scene_ir, refs, pal, label)
        png_bytes = rasterize_svg_to_png_bytes(svg_str, size=CANVAS_SIZE)
        png_map[role] = png_bytes

        dom_ok, dom_detail = verify_svg_parseback(svg_str, exp_counts)
        coords_ok, coords_detail = _verify_svg_coords_oracle(svg_str, expected_k)
        col_cnt, clip_cnt, _ = check_collisions_and_clipping(bboxes, CANVAS_SIZE)
        raster_ok, raster_detail = raster_mask_overlap_check(png_bytes, pal["target_rgb"], cross_pts)

        per_variant_gates[role] = PerVariantGateResult(
            role=role,
            svg_parseback_ok=(dom_ok and coords_ok),
            svg_parseback_detail=f"{dom_detail} | {coords_detail}",
            margin_512px_min=round(clr_512, 2),
            margin_pass=(clr_512 >= MIN_EFFECTIVE_MARGIN_512PX),
            collision_count=col_cnt,
            clip_count=clip_cnt,
            collision_pass=(col_cnt == 0 and clip_cnt == 0),
            raster_check_ok=raster_ok,
            raster_detail=raster_detail,
        )

        artifacts[role] = VariantArtifact(
            role=role,
            ground_truth=expected_k,
            svg=svg_str,
            png_b64=png_bytes_to_b64(png_bytes),
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bboxes=bboxes,
            roi_box=roi_box,
            style_summary=pal["name"],
            svg_sha256=sha256_text(svg_str),
            png_sha256=sha256_bytes(png_bytes),
        )

    roi_l1, bg_sim, roi_pass = compute_roi_delta_and_bg_sim(
        png_map["anchor"], png_map["counterfactual"], roi_box
    )
    return scene_ir, artifacts, solver_a, solver_b, per_variant_gates, roi_l1, bg_sim, roi_pass

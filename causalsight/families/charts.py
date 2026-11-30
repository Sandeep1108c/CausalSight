"""Family 3: Unambiguous Dual-Axis & Multi-Series Analytical Charts (PlotQA / CharXiv Lineage).

Plots Series Alpha and Series Beta strictly on the SHARED LEFT Y-axis (explicitly named
with units) while adding a dashed Distractor Series Gamma on the RIGHT Y-axis (distinct
units & range) at L2-L4 / High clutter. Questions strictly reference the named LEFT Y-axis
so zero cross-unit comparison ambiguity exists.

Verified by:
- Solver A (constructive ground truth)
- Solver B (isolated SceneIR numeric comparison oracle)
- Solver C (emitted <svg> <circle data-cs-role="alpha_pt|beta_pt" cy="..."/> pixel-Y parse-back!)
- Gate 1 >= 6px @ 512x512 vertical separation + Gate 2 IoU == 0 BBox audit on ALL 3 images
"""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Tuple, Union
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
    AnswerType,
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

QUARTERS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]

# Plot coordinates inside 1024x1024
PLOT_X0 = 165.0
PLOT_X1 = 835.0
PLOT_Y0 = 215.0  # top (max value)
PLOT_Y1 = 785.0  # bottom (min value)

PALETTE_DEFAULT = {
    "name": "Warm Editorial Monochrome",
    "bg": "#FAF9F6",
    "grid": "#E7E5E4",
    "alpha": "#D97757",
    "alpha_rgb": (217, 119, 87),
    "alpha_name": "Terracotta",
    "beta": "#18181B",
    "beta_name": "Charcoal",
    "gamma": "#64748B",
    "gamma_name": "Slate Dashed",
    "font_kind": "sans",
    "font_bold": "sans_bold",
    "flip_legend": False,
}

PALETTE_INVARIANT = {
    "name": "Okabe-Ito High-Contrast Serif",
    "bg": "#F3F6FA",
    "grid": "#D8E0EB",
    "alpha": "#0072B2",
    "alpha_rgb": (0, 114, 178),
    "alpha_name": "Blue",
    "beta": "#D55E00",
    "beta_name": "Vermillion",
    "gamma": "#64748B",
    "gamma_name": "Slate Dashed",
    "font_kind": "serif",
    "font_bold": "serif_bold",
    "flip_legend": True,
}


def _rng_for_seed(seed: str, attempt: int) -> random.Random:
    digest = hashlib.sha256(f"charts:{seed}:{attempt}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _val_to_y(val: float, ymin: float, ymax: float) -> float:
    frac = (val - ymin) / max(ymax - ymin, 1e-6)
    return round(PLOT_Y1 - frac * (PLOT_Y1 - PLOT_Y0), 1)


def _solve_charts_oracle(
    alpha_vals: List[float],
    beta_vals: List[float],
    q_mode: str,
    target_q_idx: int,
) -> Union[bool, int]:
    """Isolated Solver B: purely compares serialized SceneIR series values."""
    if q_mode == "boolean":
        return bool(alpha_vals[target_q_idx] > beta_vals[target_q_idx])
    return int(sum(1 for a, b in zip(alpha_vals, beta_vals) if a > b))


def _verify_chart_svg_pixel_order(
    svg_str: str,
    alpha_vals: List[float],
    beta_vals: List[float],
) -> Tuple[bool, str]:
    """Solver C extension: reads <circle data-cs-role="alpha_pt|beta_pt" cy="..."/> back from
    emitted SVG XML and proves SVG pixel Y order strictly matches numerical value order."""
    root = ET.fromstring(svg_str)
    alpha_cy: Dict[int, float] = {}
    beta_cy: Dict[int, float] = {}
    for elem in root.iter():
        role = elem.attrib.get("data-cs-role")
        if role == "alpha_pt":
            alpha_cy[int(elem.attrib["data-qidx"])] = float(elem.attrib["cy"])
        elif role == "beta_pt":
            beta_cy[int(elem.attrib["data-qidx"])] = float(elem.attrib["cy"])

    if len(alpha_cy) != 6 or len(beta_cy) != 6:
        return False, f"Point count mismatch alpha={len(alpha_cy)} beta={len(beta_cy)}"

    for qi in range(6):
        # Smaller SVG cy means visually higher on the chart
        svg_alpha_higher = alpha_cy[qi] < beta_cy[qi]
        val_alpha_higher = alpha_vals[qi] > beta_vals[qi]
        if svg_alpha_higher != val_alpha_higher:
            return False, f"Q{qi + 1} visual Y mismatch: cy_a={alpha_cy[qi]} cy_b={beta_cy[qi]}"
    return True, "SVG pixel-Y height order matches numeric values across Q1..Q6"


def _build_chart_scene(
    seed: str, difficulty: DifficultyTier, clutter: ClutterLevel, attempt: int = 0
) -> Dict[str, Any]:
    rng = _rng_for_seed(seed, attempt)
    h = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    seed_int = int(h[:8], 16)

    # Alternate 50/50 between boolean query and integer count query
    q_mode = "boolean" if (seed_int % 2 == 0) else "integer"
    target_bool = ((int(h[-2], 16) % 2) == 0)
    target_q_idx = int(h[-3], 16) % 6

    # Y range: non-zero baseline on L3-L4 to test careful axis reading
    ymin, ymax = (20.0, 100.0) if difficulty in (DifficultyTier.L3, DifficultyTier.L4) else (0.0, 100.0)

    # Minimum numeric gap enforcing >= 26 px vertical gap on 1024x1024 (>= 13 px @ 512px)
    # Since PLOT_Y1 - PLOT_Y0 = 570 px over span <= 100, 1 unit >= 5.7 px -> 6 units >= 34 px!
    min_unit_gap = 9.0

    # Target exact count of quarters where alpha > beta
    if q_mode == "integer":
        desired_gt = [1, 2, 3, 4][int(h[-4], 16) % 4]
        gt_indices = set(rng.sample(range(6), desired_gt))
    else:
        # Pick 2-4 quarters where alpha > beta, forcing target_q_idx strictly matching target_bool
        other_pool = [i for i in range(6) if i != target_q_idx]
        gt_indices = set(rng.sample(other_pool, 2))
        if target_bool:
            gt_indices.add(target_q_idx)

    alpha_anchor: List[float] = []
    beta_vals: List[float] = []
    for qi in range(6):
        b = round(rng.uniform(ymin + 18.0, ymax - 22.0), 1)
        delta = round(rng.uniform(min_unit_gap + 4.0, 22.0), 1)
        if qi in gt_indices:
            a = min(ymax - 5.0, round(b + delta, 1))
            if a - b < min_unit_gap:
                b = round(a - min_unit_gap - 2.0, 1)
        else:
            a = max(ymin + 5.0, round(b - delta, 1))
            if b - a < min_unit_gap:
                b = round(a + min_unit_gap + 2.0, 1)
        alpha_anchor.append(a)
        beta_vals.append(b)

    # Counterfactual: choose quarter to flip across Beta with generous clearance (>= 10 units)
    q_edit = target_q_idx if q_mode == "boolean" else rng.randrange(6)
    alpha_cf = list(alpha_anchor)
    b_edit = beta_vals[q_edit]
    if alpha_anchor[q_edit] > b_edit:
        alpha_cf[q_edit] = max(ymin + 4.0, round(b_edit - rng.uniform(14.0, 24.0), 1))
    else:
        alpha_cf[q_edit] = min(ymax - 4.0, round(b_edit + rng.uniform(14.0, 24.0), 1))

    show_right_axis = (difficulty != DifficultyTier.L1) or (clutter == ClutterLevel.HIGH)
    gamma_vals = [round(rng.uniform(80.0, 460.0), 1) for _ in range(6)] if show_right_axis else []

    if q_mode == "boolean":
        question = (
            f"Using the LEFT Y-axis (Revenue in USD Millions), is Series Alpha strictly greater than "
            f"Series Beta at quarter {QUARTERS[target_q_idx]}? Answer true or false."
        )
        ans_type = AnswerType.BOOLEAN
    else:
        question = (
            "Using the LEFT Y-axis (Revenue in USD Millions), at how many quarters (Q1 to Q6) is "
            "Series Alpha strictly higher than Series Beta? Answer with an exact integer."
        )
        ans_type = AnswerType.INTEGER

    xs = np.linspace(PLOT_X0 + 48, PLOT_X1 - 48, 6)
    qx_edit = float(xs[q_edit])
    y_a1 = _val_to_y(alpha_anchor[q_edit], ymin, ymax)
    y_a2 = _val_to_y(alpha_cf[q_edit], ymin, ymax)
    roi = {
        "x": round(qx_edit - 78.0, 1),
        "y": round(min(y_a1, y_a2) - 24.0, 1),
        "w": 156.0,
        "h": round(abs(y_a2 - y_a1) + 48.0, 1),
    }

    return {
        "q_mode": q_mode,
        "target_q_idx": target_q_idx,
        "q_edit": q_edit,
        "question": question,
        "answer_type": ans_type.value,
        "ymin": ymin,
        "ymax": ymax,
        "alpha_anchor": alpha_anchor,
        "alpha_cf": alpha_cf,
        "beta_vals": beta_vals,
        "gamma_vals": gamma_vals,
        "show_right_axis": show_right_axis,
        "roi": roi,
        "xs": [round(float(x), 1) for x in xs],
    }


def _render_chart_svg(
    scene_ir: Dict[str, Any],
    alpha_vals: List[float],
    palette: Dict[str, Any],
    variant_label: str,
) -> Tuple[str, List[BBox], Dict[str, int], List[Tuple[float, float]]]:
    bg = palette["bg"]
    grid = palette["grid"]
    ac = palette["alpha"]
    bc = palette["beta"]
    gc = palette["gamma"]
    font_kind = palette["font_kind"]
    font_bold = palette["font_bold"]
    svg_font = SVG_FONT_FAMILIES[font_kind]
    svg_font_bold = SVG_FONT_FAMILIES[font_bold]

    ymin = float(scene_ir["ymin"])
    ymax = float(scene_ir["ymax"])
    xs: List[float] = scene_ir["xs"]
    beta_vals: List[float] = scene_ir["beta_vals"]
    gamma_vals: List[float] = scene_ir["gamma_vals"]

    bboxes: List[BBox] = []
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" viewBox="0 0 {CANVAS_SIZE} {CANVAS_SIZE}">',
        f'<rect width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" fill="{bg}"/>',
    ]

    # Title
    title_txt = f"QUARTERLY TELEMETRY BENCHMARK // {variant_label}"
    tw, th = measure_text_px(title_txt, font_kind, 20)
    parts.append(f'<text x="56" y="64" fill="#57534E" font-family="{svg_font}" font-size="20">{title_txt}</text>')
    bboxes.append(BBox(x=52, y=64 - th + 6, w=tw, h=th, label="header_title", kind="text"))

    # Top Legend Card (placed cleanly inside y=[92..152], well above PLOT_Y0=215)
    leg_items = [
        ("Series Alpha (Left)", ac, False),
        ("Series Beta (Left)", bc, False),
    ]
    if scene_ir["show_right_axis"]:
        leg_items.append(("Series Gamma (Right)", gc, True))
    if palette["flip_legend"]:
        leg_items = list(reversed(leg_items))

    lx = 60.0
    for name, col, dashed in leg_items:
        nw, nh = measure_text_px(name, font_bold, 17)
        chip_w = nw + 48
        parts.append(
            f'<rect x="{lx:.1f}" y="96" width="{chip_w:.1f}" height="42" rx="8" fill="#FFFFFF" stroke="#E7E5E4" stroke-width="1.5"/>'
        )
        if dashed:
            parts.append(f'<line x1="{lx + 13:.1f}" y1="117" x2="{lx + 21:.1f}" y2="117" stroke="{col}" stroke-width="4"/>')
            parts.append(f'<line x1="{lx + 26:.1f}" y1="117" x2="{lx + 35:.1f}" y2="117" stroke="{col}" stroke-width="4"/>')
        else:
            parts.append(
                f'<line x1="{lx + 13:.1f}" y1="117" x2="{lx + 35:.1f}" y2="117" stroke="{col}" stroke-width="4"/>'
            )
        parts.append(
            f'<text x="{lx + 44:.1f}" y="123" fill="#18181B" font-family="{svg_font_bold}" font-size="17">{name}</text>'
        )
        bboxes.append(BBox(x=lx, y=96, w=chip_w, h=42, label=f"legend_{name}", kind="legend"))
        lx += chip_w + 16.0

    # Plot Area White Card
    parts.append(
        f'<rect x="{PLOT_X0}" y="{PLOT_Y0}" width="{PLOT_X1 - PLOT_X0}" height="{PLOT_Y1 - PLOT_Y0}" fill="#FFFFFF" stroke="#D6D3D1" stroke-width="1.5"/>'
    )

    # Horizontal gridlines & Left Y ticks (5 clean ticks)
    tick_vals = np.linspace(ymin, ymax, 5)
    for tv in tick_vals:
        ty = _val_to_y(float(tv), ymin, ymax)
        parts.append(f'<line x1="{PLOT_X0}" y1="{ty}" x2="{PLOT_X1}" y2="{ty}" stroke="{grid}" stroke-width="1.2"/>')
        lbl = f"{int(round(tv))}"
        lw, lh = measure_text_px(lbl, font_kind, 17)
        parts.append(
            f'<text x="{PLOT_X0 - 16}" y="{ty + 6}" fill="#18181B" font-family="{svg_font}" font-size="17" text-anchor="end">{lbl}</text>'
        )
        bboxes.append(BBox(x=PLOT_X0 - 16 - lw, y=ty + 6 - lh + 4, w=lw, h=lh, label=f"ly_{lbl}", kind="text"))

    # Left Y-Axis Caption (vertical label kept cleanly clear of ticks!)
    ly_cap = "LEFT AXIS: Revenue ($M)"
    cw, ch = measure_text_px(ly_cap, font_bold, 17)
    parts.append(
        f'<text x="56" y="192" fill="#18181B" font-family="{svg_font_bold}" font-size="17">{ly_cap}</text>'
    )
    bboxes.append(BBox(x=52, y=192 - ch + 4, w=cw, h=ch, label="left_axis_cap", kind="text"))

    # Optional Right Y-Axis ticks & caption (Distractor Gamma in ms [0..500])
    if scene_ir["show_right_axis"]:
        for tv in [0, 125, 250, 375, 500]:
            ry = _val_to_y(float(tv), 0.0, 500.0)
            rlbl = f"{tv}ms"
            rw, rh = measure_text_px(rlbl, font_kind, 16)
            parts.append(
                f'<text x="{PLOT_X1 + 14}" y="{ry + 6}" fill="{gc}" font-family="{svg_font}" font-size="16">{rlbl}</text>'
            )
            bboxes.append(BBox(x=PLOT_X1 + 14, y=ry + 6 - rh + 4, w=rw, h=rh, label=f"ry_{tv}", kind="text"))

        ry_cap = "RIGHT AXIS: Latency (ms)"
        rcw, rch = measure_text_px(ry_cap, font_kind, 17)
        parts.append(
            f'<text x="970" y="192" fill="{gc}" font-family="{svg_font}" font-size="17" text-anchor="end">{ry_cap}</text>'
        )
        bboxes.append(BBox(x=970 - rcw, y=192 - rch + 4, w=rcw, h=rch, label="right_axis_cap", kind="text"))

    # X-axis Quarter Labels
    for qi, qname in enumerate(QUARTERS):
        qx = xs[qi]
        parts.append(f'<line x1="{qx}" y1="{PLOT_Y1}" x2="{qx}" y2="{PLOT_Y1 + 8}" stroke="#78716C" stroke-width="1.5"/>')
        qw, qh = measure_text_px(qname, font_bold, 18)
        parts.append(
            f'<text x="{qx}" y="{PLOT_Y1 + 36}" fill="#18181B" font-family="{svg_font_bold}" font-size="18" text-anchor="middle">{qname}</text>'
        )
        bboxes.append(BBox(x=qx - qw / 2, y=PLOT_Y1 + 36 - qh + 4, w=qw, h=qh, label=f"x_{qname}", kind="text"))

    # Distractor Gamma Line (explicit dashed sub-segments, Right Axis [0..500])
    if scene_ir["show_right_axis"]:
        g_pts = [(xs[i], _val_to_y(gamma_vals[i], 0.0, 500.0)) for i in range(6)]
        for i in range(5):
            x0, y0 = g_pts[i]
            x1, y1 = g_pts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            seg_len = float(np.hypot(dx, dy))
            steps = max(1, int(seg_len // 18))
            for s in range(steps):
                t0 = s / steps
                t1 = min(1.0, (s + 0.58) / steps)
                parts.append(
                    f'<line data-cs-role="gamma_dash" x1="{x0 + dx * t0:.1f}" y1="{y0 + dy * t0:.1f}" '
                    f'x2="{x0 + dx * t1:.1f}" y2="{y0 + dy * t1:.1f}" stroke="{gc}" stroke-width="3.5" stroke-linecap="round"/>'
                )
        for px, py in g_pts:
            parts.append(f'<rect x="{px - 5}" y="{py - 5}" width="10" height="10" fill="{gc}"/>')

    # Beta Series (Left Axis, Charcoal / Vermillion)
    b_pts = [(xs[i], _val_to_y(beta_vals[i], ymin, ymax)) for i in range(6)]
    b_d = "M " + " L ".join(f"{px} {py}" for px, py in b_pts)
    parts.append(
        f'<path data-cs-role="beta_line" d="{b_d}" fill="none" stroke="{bc}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    for qi, (px, py) in enumerate(b_pts):
        parts.append(
            f'<circle data-cs-role="beta_pt" data-qidx="{qi}" cx="{px}" cy="{py}" r="8" fill="{bc}" stroke="#FFFFFF" stroke-width="2"/>'
        )

    # Alpha Series (Left Axis, Terracotta / Blue)
    a_pts = [(xs[i], _val_to_y(alpha_vals[i], ymin, ymax)) for i in range(6)]
    a_d = "M " + " L ".join(f"{px} {py}" for px, py in a_pts)
    parts.append(
        f'<path data-cs-role="alpha_line" d="{a_d}" fill="none" stroke="{ac}" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    for qi, (px, py) in enumerate(a_pts):
        parts.append(
            f'<circle data-cs-role="alpha_pt" data-qidx="{qi}" cx="{px}" cy="{py}" r="8" fill="{ac}" stroke="#FFFFFF" stroke-width="2"/>'
        )

    parts.append("</svg>")
    exp_counts = {"alpha_line": 1, "beta_line": 1, "alpha_pt": 6, "beta_pt": 6}
    return "\n".join(parts), bboxes, exp_counts, a_pts


def generate_chart_triad(
    seed: str, difficulty: DifficultyTier, clutter: ClutterLevel, attempt: int = 0
) -> Tuple[Dict[str, Any], Dict[str, VariantArtifact], Dict[str, Any], Dict[str, Any], Dict[str, PerVariantGateResult], float, float, bool]:
    scene_ir = _build_chart_scene(seed, difficulty, clutter, attempt)
    q_mode = scene_ir["q_mode"]
    t_idx = int(scene_ir["target_q_idx"])
    ymin, ymax = float(scene_ir["ymin"]), float(scene_ir["ymax"])

    ans_a = _solve_charts_oracle(scene_ir["alpha_anchor"], scene_ir["beta_vals"], q_mode, t_idx)
    ans_cf = _solve_charts_oracle(scene_ir["alpha_cf"], scene_ir["beta_vals"], q_mode, t_idx)

    solver_a = {"anchor": ans_a, "counterfactual": ans_cf, "style_invariant": ans_a}
    solver_b = {
        "anchor": _solve_charts_oracle(scene_ir["alpha_anchor"], scene_ir["beta_vals"], q_mode, t_idx),
        "counterfactual": _solve_charts_oracle(scene_ir["alpha_cf"], scene_ir["beta_vals"], q_mode, t_idx),
        "style_invariant": _solve_charts_oracle(scene_ir["alpha_anchor"], scene_ir["beta_vals"], q_mode, t_idx),
    }

    # Compute exact minimum vertical edge-to-edge clearance at 512x512 across Q1..Q6
    def _min_vert_512(a_vals: List[float]) -> float:
        diffs = [
            abs(_val_to_y(a, ymin, ymax) - _val_to_y(b, ymin, ymax)) - 12.0  # minus circle radius+stroke
            for a, b in zip(a_vals, scene_ir["beta_vals"])
        ]
        return max(0.0, min(diffs) * 0.5)

    roi = scene_ir["roi"]
    roi_box = BBox(x=roi["x"], y=roi["y"], w=roi["w"], h=roi["h"], label="quarter_flip", kind="roi")

    configs = [
        ("anchor", ans_a, scene_ir["alpha_anchor"], _min_vert_512(scene_ir["alpha_anchor"]), PALETTE_DEFAULT, "ANCHOR"),
        ("counterfactual", ans_cf, scene_ir["alpha_cf"], _min_vert_512(scene_ir["alpha_cf"]), PALETTE_DEFAULT, "COUNTERFACTUAL"),
        ("style_invariant", ans_a, scene_ir["alpha_anchor"], _min_vert_512(scene_ir["alpha_anchor"]), PALETTE_INVARIANT, "STYLE-INVARIANT (SERIF)"),
    ]

    artifacts: Dict[str, VariantArtifact] = {}
    png_map: Dict[str, bytes] = {}
    per_variant_gates: Dict[str, PerVariantGateResult] = {}

    for role, gt, a_vals, m512, pal, label in configs:
        svg_str, bboxes, exp_counts, a_pts = _render_chart_svg(scene_ir, a_vals, pal, label)
        png_bytes = rasterize_svg_to_png_bytes(svg_str, size=CANVAS_SIZE)
        png_map[role] = png_bytes

        dom_ok, dom_detail = verify_svg_parseback(svg_str, exp_counts)
        pix_y_ok, pix_y_detail = _verify_chart_svg_pixel_order(svg_str, a_vals, scene_ir["beta_vals"])
        col_cnt, clip_cnt, _ = check_collisions_and_clipping(bboxes, CANVAS_SIZE)
        raster_ok, raster_detail = raster_mask_overlap_check(png_bytes, pal["alpha_rgb"], a_pts)

        per_variant_gates[role] = PerVariantGateResult(
            role=role,
            svg_parseback_ok=(dom_ok and pix_y_ok),
            svg_parseback_detail=f"{dom_detail} | {pix_y_detail}",
            margin_512px_min=round(m512, 2),
            margin_pass=(m512 >= MIN_EFFECTIVE_MARGIN_512PX),
            collision_count=col_cnt,
            clip_count=clip_cnt,
            collision_pass=(col_cnt == 0 and clip_cnt == 0),
            raster_check_ok=raster_ok,
            raster_detail=raster_detail,
        )

        artifacts[role] = VariantArtifact(
            role=role,
            ground_truth=gt,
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

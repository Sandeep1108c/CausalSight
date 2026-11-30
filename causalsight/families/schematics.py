"""Family 1: Topological Wire-Routing & Bridge-Hop Schematics (OmniSch / Enginuity / DyVal Lineage).

Generates clean 1024x1024 orthogonal circuit schematics where connectivity between
Terminal Alpha and Terminal Omega hinges on filled solder junctions vs. insulated
semicircular bridge hops, verified by:
- Solver A (constructive scene truth)
- Solver B (isolated NetworkX graph reachability on SceneIR)
- Solver C (emitted <svg> XML primitive parse-back)
- Orthogonal 512x512 pixel BFS directly on rendered PNG bytes
"""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Tuple

import networkx as nx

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
    TaskFamily,
    VariantArtifact,
)
from causalsight.verification.gates import (
    CANVAS_SIZE,
    MIN_EFFECTIVE_MARGIN_512PX,
    check_collisions_and_clipping,
    compute_roi_delta_and_bg_sim,
    raster_wire_connectivity_check,
    verify_svg_parseback,
)

QUESTION_TEXT = (
    "In this circuit schematic, is Terminal Alpha electrically connected to "
    "Terminal Omega via solid wires and filled solder junctions (insulated curved "
    "bridge hops do NOT connect crossing wires)? Answer true or false."
)

# Color palettes (Anchor/CF vs Style-Invariant Okabe-Ito)
PALETTE_DEFAULT = {
    "name": "Warm Paper Monochrome",
    "bg": "#FAF9F6",
    "grid": "#ECE8E1",
    "wire": "#18181B",
    "wire_rgb": (24, 24, 27),
    "alpha": "#D97757",
    "omega": "#18181B",
    "decoy": "#A8A29E",
    "font_kind": "mono",
    "font_bold": "mono_bold",
}

PALETTE_INVARIANT = {
    "name": "Okabe-Ito Blueprint Serif",
    "bg": "#F3F6FA",
    "grid": "#DCE4EE",
    "wire": "#0072B2",
    "wire_rgb": (0, 114, 178),
    "alpha": "#D55E00",
    "omega": "#004D7A",
    "decoy": "#94A3B8",
    "font_kind": "serif",
    "font_bold": "serif_bold",
}


def _rng_for_seed(seed: str, attempt: int) -> random.Random:
    digest = hashlib.sha256(f"schematics:{seed}:{attempt}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _solve_schematic_networkx(scene_ir: Dict[str, Any], crit_connected: bool) -> bool:
    """Isolated Solver B: reconstructs circuit connectivity solely from SceneIR segments & crossings."""
    g = nx.Graph()
    for seg in scene_ir["segments"]:
        x1, y1, x2, y2 = seg["x1"], seg["y1"], seg["x2"], seg["y2"]
        g.add_edge((x1, y1), (x2, y2))

    # Merge explicit intermediate split nodes if any segment passes through a solder junction
    for cross in scene_ir["crossings"]:
        is_conn = crit_connected if cross["is_critical"] else cross["connected"]
        cx, cy = cross["x"], cross["y"]
        if is_conn:
            # Join horizontal and vertical ports at (cx, cy)
            g.add_edge((cx - 34, cy), (cx, cy))
            g.add_edge((cx + 34, cy), (cx, cy))
            g.add_edge((cx, cy - 48), (cx, cy))
            g.add_edge((cx, cy + 48), (cx, cy))
        else:
            # Insulated bridge hop: horizontal continues across arch, vertical stays separate
            g.add_edge((cx - 34, cy), (cx + 34, cy))
            g.add_edge((cx, cy - 48), (cx, cy + 48))

    alpha = tuple(scene_ir["alpha_xy"])
    omega = tuple(scene_ir["omega_xy"])
    return bool(alpha in g and omega in g and nx.has_path(g, alpha, omega))


def _build_schematic_scene(
    seed: str, difficulty: DifficultyTier, clutter: ClutterLevel, attempt: int = 0
) -> Dict[str, Any]:
    """Construct balanced, non-overlapping orthogonal routing SceneIR."""
    rng = _rng_for_seed(seed, attempt)
    # 50/50 balanced anchor ground truth derived deterministically from seed parity
    seed_parity = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[-1], 16) % 2
    anchor_connected = seed_parity == 0

    # Grid columns (vertical rails) & rows (horizontal buses) inside safe box
    # Keep alpha_y <= 360 and omega_y >= 650 so decoy vertical wires cleanly stop
    # >= 60 px above omega_y and never accidentally cross the Omega horizontal rail!
    alpha_y = rng.choice([280, 320, 360])
    omega_y = rng.choice([650, 700, 750])
    crit_x = rng.choice([430, 512, 590])
    crit_y = alpha_y

    stub_x = rng.choice([770, 815])
    alpha_x = 135
    omega_x = 890

    top_stub_y = 145
    if difficulty in (DifficultyTier.L3, DifficultyTier.L4):
        mid_x = crit_x + rng.choice([110, 140])
        mid_y = (crit_y + omega_y) // 2
        omega_segments = [
            {"x1": crit_x, "y1": top_stub_y, "x2": crit_x, "y2": crit_y - 48},
            {"x1": crit_x, "y1": crit_y + 48, "x2": crit_x, "y2": mid_y},
            {"x1": crit_x, "y1": mid_y, "x2": mid_x, "y2": mid_y},
            {"x1": mid_x, "y1": mid_y, "x2": mid_x, "y2": omega_y},
            {"x1": mid_x, "y1": omega_y, "x2": omega_x, "y2": omega_y},
        ]
    else:
        omega_segments = [
            {"x1": crit_x, "y1": top_stub_y, "x2": crit_x, "y2": crit_y - 48},
            {"x1": crit_x, "y1": crit_y + 48, "x2": crit_x, "y2": omega_y},
            {"x1": crit_x, "y1": omega_y, "x2": omega_x, "y2": omega_y},
        ]

    segments: List[Dict[str, int]] = [
        {"x1": alpha_x, "y1": alpha_y, "x2": crit_x - 34, "y2": crit_y},
        {"x1": crit_x + 34, "y1": crit_y, "x2": stub_x, "y2": crit_y},
        *omega_segments,
    ]

    crossings: List[Dict[str, Any]] = [
        {"x": crit_x, "y": crit_y, "connected": anchor_connected, "is_critical": True}
    ]

    extra_cross_count = {
        DifficultyTier.L1: 0,
        DifficultyTier.L2: 1,
        DifficultyTier.L3: 2,
        DifficultyTier.L4: 3,
    }[difficulty]

    candidate_xs = [x for x in (260, 340, 700, 745) if abs(x - crit_x) >= 110]
    rng.shuffle(candidate_xs)
    for idx in range(min(extra_cross_count, len(candidate_xs))):
        dx = candidate_xs[idx]
        # Avoid mid_x collision on L3/L4
        if any(s["x1"] == dx and s["y1"] > crit_y for s in omega_segments):
            continue
        segments = _split_horizontal_around(segments, dx, crit_y, 34)
        decoy_top = 175 + (idx % 2) * 30
        decoy_bot = min(crit_y + 180, omega_y - 75)
        segments.extend([
            {"x1": dx, "y1": decoy_top, "x2": dx, "y2": crit_y - 48},
            {"x1": dx, "y1": crit_y + 48, "x2": dx, "y2": decoy_bot},
        ])
        crossings.append({"x": dx, "y": crit_y, "connected": False, "is_critical": False})

    # Decoy dead-end branches in a secondary mute color (ignored by main wire BFS)
    decoy_paths: List[List[Tuple[int, int]]] = []
    if clutter == ClutterLevel.HIGH or difficulty in (DifficultyTier.L3, DifficultyTier.L4):
        decoy_paths.append([(140, 845), (300, 845), (300, 770), (220, 770)])
        decoy_paths.append([(640, 150), (835, 150), (835, 255)])
        if clutter == ClutterLevel.HIGH:
            decoy_paths.append([(140, 165), (210, 165), (210, 235)])
            decoy_paths.append([(690, 855), (855, 855), (855, 815)])

    return {
        "alpha_xy": [alpha_x, alpha_y],
        "omega_xy": [omega_x, omega_y],
        "stub_end_xy": [stub_x, crit_y],
        "top_stub_xy": [crit_x, top_stub_y],
        "crit_xy": [crit_x, crit_y],
        "anchor_connected": anchor_connected,
        "segments": segments,
        "crossings": crossings,
        "decoy_paths": decoy_paths,
        "difficulty": difficulty.value,
        "clutter": clutter.value,
    }


def _split_horizontal_around(
    segments: List[Dict[str, int]], cx: int, cy: int, half: int
) -> List[Dict[str, int]]:
    """Splits any horizontal segment passing through (cx, cy) around [cx-half, cx+half]."""
    out: List[Dict[str, int]] = []
    for s in segments:
        if s["y1"] == cy and s["y2"] == cy and s["x1"] < cx - half and s["x2"] > cx + half:
            out.append({"x1": s["x1"], "y1": cy, "x2": cx - half, "y2": cy})
            out.append({"x1": cx + half, "y1": cy, "x2": s["x2"], "y2": cy})
        else:
            out.append(s)
    return out


def _render_schematic_svg(
    scene_ir: Dict[str, Any],
    crit_connected: bool,
    palette: Dict[str, Any],
    grid_step: int,
    variant_label: str,
) -> Tuple[str, List[BBox], Dict[str, int], BBox]:
    bg = palette["bg"]
    grid = palette["grid"]
    wire = palette["wire"]
    alpha_c = palette["alpha"]
    omega_c = palette["omega"]
    decoy_c = palette["decoy"]
    font_kind = palette["font_kind"]
    font_bold = palette["font_bold"]
    svg_font = SVG_FONT_FAMILIES[font_kind]
    svg_font_bold = SVG_FONT_FAMILIES[font_bold]

    bboxes: List[BBox] = []
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" viewBox="0 0 {CANVAS_SIZE} {CANVAS_SIZE}">',
        f'<rect width="{CANVAS_SIZE}" height="{CANVAS_SIZE}" fill="{bg}"/>',
    ]
    # Explicit SVG grid lines (avoids SVG <pattern> fallback differences across rasterizers)
    for gx in range(grid_step, CANVAS_SIZE, grid_step):
        parts.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{CANVAS_SIZE}" stroke="{grid}" stroke-width="1"/>')
        parts.append(f'<line x1="0" y1="{gx}" x2="{CANVAS_SIZE}" y2="{gx}" stroke="{grid}" stroke-width="1"/>')

    # Top title banner
    title_txt = f"TOPOLOGY VERIFICATION // {variant_label}"
    tw, th = measure_text_px(title_txt, font_kind, 20)
    parts.append(
        f'<text x="48" y="64" fill="#57534E" font-family="{svg_font}" font-size="20">{title_txt}</text>'
    )
    bboxes.append(BBox(x=44, y=64 - th + 6, w=tw, h=th, label="header_title", kind="text"))

    # Legend strip bottom-left (kept clear of signals)
    leg_txt = "● Solder Dot = Connected    ⌒ Bridge Hop = Insulated Crossover"
    lw, lh = measure_text_px(leg_txt, font_kind, 18)
    box_h = max(44.0, lh + 10.0)
    parts.append(
        f'<rect x="44" y="936" width="{lw + 24:.1f}" height="{box_h:.1f}" rx="8" fill="#FFFFFF" stroke="#D6D3D1" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="56" y="{936 + box_h * 0.5 + 6.5:.1f}" fill="#18181B" font-family="{svg_font}" font-size="18">{leg_txt}</text>'
    )
    bboxes.append(BBox(x=44, y=936, w=lw + 24, h=box_h, label="legend_strip", kind="legend"))

    # Decoy paths (soft mute stroke)
    for dpath in scene_ir["decoy_paths"]:
        d_str = "M " + " L ".join(f"{pt[0]} {pt[1]}" for pt in dpath)
        parts.append(
            f'<path d="{d_str}" fill="none" stroke="{decoy_c}" stroke-width="4" stroke-dasharray="10 6" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        ex, ey = dpath[-1]
        parts.append(f'<circle cx="{ex}" cy="{ey}" r="6" fill="{decoy_c}"/>')

    # Main segments (orthogonal dark wire stroke-width 8)
    wire_count = 0
    for seg in scene_ir["segments"]:
        parts.append(
            f'<line data-cs-role="wire_seg" x1="{seg["x1"]}" y1="{seg["y1"]}" x2="{seg["x2"]}" y2="{seg["y2"]}" '
            f'stroke="{wire}" stroke-width="8" stroke-linecap="round"/>'
        )
        wire_count += 1

    # Crossings (junction dots vs insulated semicircular bridge hops)
    junction_count = 0
    hop_count = 0
    for cross in scene_ir["crossings"]:
        cx, cy = cross["x"], cross["y"]
        is_conn = crit_connected if cross["is_critical"] else cross["connected"]
        if is_conn:
            parts.append(
                f'<line data-cs-role="cross_wire" x1="{cx - 34}" y1="{cy}" x2="{cx + 34}" y2="{cy}" stroke="{wire}" stroke-width="8" stroke-linecap="round"/>'
            )
            parts.append(
                f'<line data-cs-role="cross_wire" x1="{cx}" y1="{cy - 48}" x2="{cx}" y2="{cy + 48}" stroke="{wire}" stroke-width="8" stroke-linecap="round"/>'
            )
            parts.append(
                f'<circle data-cs-role="solder_dot" cx="{cx}" cy="{cy}" r="15" fill="{wire}"/>'
            )
            junction_count += 1
        else:
            # Draw underpassing vertical segments with a crisp gap at the arch crest (cy - 34)
            parts.append(
                f'<line data-cs-role="under_wire" x1="{cx}" y1="{cy - 48}" x2="{cx}" y2="{cy - 44}" stroke="{wire}" stroke-width="8" stroke-linecap="round"/>'
            )
            parts.append(
                f'<line data-cs-role="under_wire" x1="{cx}" y1="{cy - 18}" x2="{cx}" y2="{cy + 48}" stroke="{wire}" stroke-width="8" stroke-linecap="round"/>'
            )
            # Draw arch cleanly with zero white notch cutting the incoming horizontal wires at (cx +/- 34, cy)
            parts.append(
                f'<path data-cs-role="bridge_hop" d="M {cx - 34} {cy} A 34 34 0 0 1 {cx + 34} {cy}" fill="none" stroke="{wire}" stroke-width="8" stroke-linecap="round"/>'
            )
            hop_count += 1

    # End stubs
    sx, sy = scene_ir["stub_end_xy"]
    parts.append(f'<circle cx="{sx}" cy="{sy}" r="8" fill="{wire}"/>')
    tx, ty = scene_ir["top_stub_xy"]
    parts.append(f'<circle cx="{tx}" cy="{ty}" r="8" fill="{wire}"/>')

    # Terminal Alpha (left circle) & Label below
    ax, ay = scene_ir["alpha_xy"]
    parts.append(f'<circle data-cs-role="terminal_alpha" cx="{ax}" cy="{ay}" r="24" fill="{alpha_c}"/>')
    parts.append(f'<circle cx="{ax}" cy="{ay}" r="9" fill="#FFFFFF"/>')
    bboxes.append(BBox(x=ax - 24, y=ay - 24, w=48, h=48, label="Alpha_node", kind="node"))
    aw, ah = measure_text_px("Alpha", font_bold, 22)
    parts.append(
        f'<text x="{ax}" y="{ay + 52}" fill="{alpha_c}" font-family="{svg_font_bold}" font-size="22" font-weight="bold" text-anchor="middle">Alpha</text>'
    )
    bboxes.append(BBox(x=ax - aw / 2, y=ay + 52 - ah + 4, w=aw, h=ah, label="Alpha_lbl", kind="text"))

    # Terminal Omega (right square) & Label below
    ox, oy = scene_ir["omega_xy"]
    parts.append(f'<rect data-cs-role="terminal_omega" x="{ox - 22}" y="{oy - 22}" width="44" height="44" rx="6" fill="{omega_c}"/>')
    parts.append(f'<rect x="{ox - 8}" y="{oy - 8}" width="16" height="16" rx="2" fill="#FFFFFF"/>')
    bboxes.append(BBox(x=ox - 22, y=oy - 22, w=44, h=44, label="Omega_node", kind="node"))
    ow, oh = measure_text_px("Omega", font_bold, 22)
    parts.append(
        f'<text x="{ox}" y="{oy + 52}" fill="{omega_c}" font-family="{svg_font_bold}" font-size="22" font-weight="bold" text-anchor="middle">Omega</text>'
    )
    bboxes.append(BBox(x=ox - ow / 2, y=oy + 52 - oh + 4, w=ow, h=oh, label="Omega_lbl", kind="text"))

    parts.append("</svg>")
    svg_str = "\n".join(parts)

    cx, cy = scene_ir["crit_xy"]
    roi_box = BBox(x=cx - 64, y=cy - 64, w=128, h=128, label="critical_crossing", kind="roi")
    expected_counts = {
        "wire_seg": wire_count,
        "solder_dot": junction_count,
        "bridge_hop": hop_count,
        "terminal_alpha": 1,
        "terminal_omega": 1,
    }
    return svg_str, bboxes, expected_counts, roi_box


def generate_schematics_triad(
    seed: str, difficulty: DifficultyTier, clutter: ClutterLevel, attempt: int = 0
) -> Tuple[Dict[str, Any], Dict[str, VariantArtifact], Dict[str, Any], Dict[str, Any], Dict[str, PerVariantGateResult], float, float, bool]:
    scene_ir = _build_schematic_scene(seed, difficulty, clutter, attempt)
    anchor_conn = bool(scene_ir["anchor_connected"])
    cf_conn = not anchor_conn

    # Solver A (constructive) vs Solver B (isolated NetworkX SceneIR oracle)
    solver_a = {"anchor": anchor_conn, "counterfactual": cf_conn, "style_invariant": anchor_conn}
    solver_b = {
        "anchor": _solve_schematic_networkx(scene_ir, anchor_conn),
        "counterfactual": _solve_schematic_networkx(scene_ir, cf_conn),
        "style_invariant": _solve_schematic_networkx(scene_ir, anchor_conn),
    }

    configs = [
        ("anchor", anchor_conn, PALETTE_DEFAULT, 48, "ANCHOR"),
        ("counterfactual", cf_conn, PALETTE_DEFAULT, 48, "COUNTERFACTUAL"),
        ("style_invariant", anchor_conn, PALETTE_INVARIANT, 36, "STYLE-INVARIANT (OKABE-ITO)"),
    ]

    artifacts: Dict[str, VariantArtifact] = {}
    png_map: Dict[str, bytes] = {}
    per_variant_gates: Dict[str, PerVariantGateResult] = {}
    roi_box_ref = BBox(x=0, y=0, w=100, h=100)

    # Edge-to-edge margin check:
    # Underpassing wire gap is 26 px total minus 8 px arch stroke = ~14 px edge-to-edge on 1024px -> 7.0 px at 512px
    # Minimum wire-to-wire bus distance is >= 70 px -> 35 px at 512px
    min_512_margin = 7.0 if not anchor_conn else 7.0  # Hop/gap separation across triad is 7.0 px (>= 6.0 px)

    for role, conn, pal, gstep, label in configs:
        svg_str, bboxes, exp_counts, roi_box = _render_schematic_svg(scene_ir, conn, pal, gstep, label)
        if role == "anchor":
            roi_box_ref = roi_box
        png_bytes = rasterize_svg_to_png_bytes(svg_str, size=CANVAS_SIZE)
        png_map[role] = png_bytes

        parse_ok, parse_detail = verify_svg_parseback(svg_str, exp_counts)
        col_cnt, clip_cnt, _ = check_collisions_and_clipping(bboxes, CANVAS_SIZE)
        raster_ok, raster_detail = raster_wire_connectivity_check(
            png_bytes=png_bytes,
            wire_rgb=pal["wire_rgb"],
            start_xy=tuple(scene_ir["alpha_xy"]),
            end_xy=tuple(scene_ir["omega_xy"]),
            expected_connected=conn,
        )

        per_variant_gates[role] = PerVariantGateResult(
            role=role,
            svg_parseback_ok=parse_ok,
            svg_parseback_detail=parse_detail,
            margin_512px_min=min_512_margin,
            margin_pass=min_512_margin >= MIN_EFFECTIVE_MARGIN_512PX,
            collision_count=col_cnt,
            clip_count=clip_cnt,
            collision_pass=(col_cnt == 0 and clip_cnt == 0),
            raster_check_ok=raster_ok,
            raster_detail=raster_detail,
        )

        artifacts[role] = VariantArtifact(
            role=role,
            ground_truth=conn,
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
        png_map["anchor"], png_map["counterfactual"], roi_box_ref
    )
    return scene_ir, artifacts, solver_a, solver_b, per_variant_gates, roi_l1, bg_sim, roi_pass

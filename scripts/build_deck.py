"""Build Official 11-Slide Innodata AI Hackathon Solution Deck PDF (<= 5 MB).

Matches the official 11-slide Innodata | H2S presentation template while embedding
real CausalSight triad PNGs, live Google Stitch UI screenshots, crisp vector
architecture diagrams, and real empirical held-out benchmark findings.
"""

from __future__ import annotations

import json
import pathlib
import sys

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PDF = pathlib.Path(r"d:\Hackathon pool\CausalSight-Innodata2026-Official-Deck.pdf")

W, H = 960.0, 540.0  # 16:9 widescreen

C_NAVY = colors.HexColor("#08172E")
C_BLUE = colors.HexColor("#1D6FE2")
C_ORANGE = colors.HexColor("#E07A38")
C_TERRA = colors.HexColor("#D97757")
C_INK = colors.HexColor("#18181B")
C_MUTED = colors.HexColor("#57534E")
C_PAPER = colors.HexColor("#FAF9F6")
C_STONE = colors.HexColor("#E7E5E4")
C_WHITE = colors.white
C_BLACK = colors.HexColor("#0A0A0C")
C_EMERALD = colors.HexColor("#15803D")
C_EMERALD_BG = colors.HexColor("#DCFCE7")
C_CRIMSON = colors.HexColor("#B91C1C")
C_CRIMSON_BG = colors.HexColor("#FEE2E2")


def _fit_img(path: pathlib.Path, max_w_px: int = 1200) -> ImageReader:
    img = Image.open(path).convert("RGB")
    if img.width > max_w_px:
        ratio = max_w_px / img.width
        img = img.resize((max_w_px, int(img.height * ratio)), Image.Resampling.LANCZOS)
    return ImageReader(img)


def _draw_header_footer(c: canvas.Canvas, slide_num: int, title: str) -> None:
    # White clean canvas
    c.setFillColor(C_WHITE)
    c.rect(0, 0, W, H, stroke=0, fill=1)

    # Top black official banner (matching Innodata | H2S template pages 2-10)
    c.setFillColor(C_BLACK)
    c.rect(0, H - 44, W, 44, stroke=0, fill=1)
    c.setFillColor(C_BLUE)
    c.roundRect(24, H - 30, 14, 14, 2, stroke=0, fill=1)
    c.setFillColor(C_WHITE)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(44, H - 27, "Innodata.")
    c.setStrokeColor(colors.HexColor("#52525B"))
    c.line(112, H - 34, 112, H - 10)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(122, H - 27, "H2S")
    c.setFont("Helvetica-Bold", 14)
    c.drawRightString(W - 24, H - 27, "Innodata AI Hackathon")

    # Slide title
    c.setFillColor(C_INK)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(36, H - 78, title)
    c.setStrokeColor(C_STONE)
    c.setLineWidth(1)
    c.line(36, H - 88, W - 36, H - 88)

    # Bottom gradient bar (blue -> gray -> orange simulation with clean segments)
    segs = 30
    for i in range(segs):
        t = i / (segs - 1)
        r = int(29 * (1 - t) + 224 * t)
        g = int(111 * (1 - t) + 122 * t)
        b = int(226 * (1 - t) + 56 * t)
        c.setFillColor(colors.Color(r / 255.0, g / 255.0, b / 255.0))
        c.rect((W / segs) * i, 0, (W / segs) + 1, 7, stroke=0, fill=1)

    c.setFillColor(C_MUTED)
    c.setFont("Helvetica", 9)
    c.drawRightString(W - 24, 14, f"CausalSight  |  Track 2: Visual Task Factory  |  Slide {slide_num} / 11")


def _wrap_text(c: canvas.Canvas, text: str, x: float, y: float, max_w: float, font: str = "Helvetica", size: float = 11.5, leading: float = 16, color=C_INK) -> float:
    c.setFont(font, size)
    c.setFillColor(color)
    words = text.split()
    line = ""
    cur_y = y
    for w in words:
        cand = f"{line} {w}".strip()
        if c.stringWidth(cand, font, size) <= max_w:
            line = cand
        else:
            c.drawString(x, cur_y, line)
            cur_y -= leading
            line = w
    if line:
        c.drawString(x, cur_y, line)
        cur_y -= leading
    return cur_y


def _draw_card(c: canvas.Canvas, x: float, y: float, w: float, h: float, fill=C_PAPER, border=C_STONE, radius: float = 8) -> None:
    c.setFillColor(fill)
    c.setStrokeColor(border)
    c.setLineWidth(1)
    c.roundRect(x, y, w, h, radius, stroke=1, fill=1)


def _load_benchmarks() -> list[dict]:
    p = REPO_ROOT / "data" / "benchmarks" / "eval_suite_v1_results.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("models", [])


def build_deck() -> None:
    models = _load_benchmarks()
    live_models = [m for m in models if m["provider"] == "google-genai"]
    c = canvas.Canvas(str(OUT_PDF), pagesize=(W, H))

    # --- SLIDE 1: Official Cover ---
    c.setFillColor(C_WHITE)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(C_NAVY)
    c.rect(0, 240, W, H - 240, stroke=0, fill=1)
    # Subtle geometric network lines on top-left dark cover
    c.setStrokeColor(colors.HexColor("#1E40AF"))
    c.setLineWidth(1.5)
    pts = [(60, 480), (140, 420), (80, 320), (190, 340), (160, 490)]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            c.line(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
    for px, py in pts:
        c.setFillColor(C_ORANGE if px > 120 else C_BLUE)
        c.circle(px, py, 9, stroke=0, fill=1)

    c.setFillColor(C_WHITE)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(250, 492, "Innodata.   |   H2S")
    c.setFont("Helvetica-Bold", 34)
    c.drawString(250, 438, "Innodata")
    c.drawString(250, 398, "AI Hackathon")
    c.setFont("Helvetica-Bold", 17)
    c.drawString(250, 355, "Build the engines that benchmark the future of AI.")

    c.setFillColor(C_INK)
    c.setFont("Helvetica-Bold", 17)
    c.drawString(54, 195, "Team Name :")
    c.setFont("Helvetica", 17)
    c.drawString(245, 195, "Tutika Sandeep (Solo)")

    c.setFont("Helvetica-Bold", 17)
    c.drawString(54, 152, "Team Leader Name :")
    c.setFont("Helvetica", 17)
    c.drawString(245, 152, "Tutika Sandeep")

    c.setFont("Helvetica-Bold", 17)
    c.drawString(54, 109, "Problem Statement :")
    c.setFont("Helvetica", 15)
    c.drawString(245, 109, "Track 2 (Visual Task Factory) — CausalSight: Counterfactual & Metamorphic Triad Engine")

    for i in range(30):
        t = i / 29
        c.setFillColor(colors.Color((29 * (1 - t) + 224 * t) / 255, (111 * (1 - t) + 122 * t) / 255, (226 * (1 - t) + 56 * t) / 255))
        c.rect((W / 30) * i, 0, (W / 30) + 1, 9, stroke=0, fill=1)
    c.showPage()

    # --- SLIDE 2: Brief about the Idea ---
    _draw_header_footer(c, 2, "Brief about the Idea")
    _wrap_text(
        c,
        "CausalSight is an automated programmatic Visual Task Factory built for Challenge 02. Rather than relying on static scraped benchmarks (which risk pretraining contamination) or generative diffusion images (which introduce count and text hallucinations), CausalSight compiles parametric scene graphs across orthogonal VLM blindspots into balanced 3-image Causal Triads: Anchor (I), Counterfactual Twin (I_cf, minimal causal edit flipping the ground truth), and Metamorphic Style Twin (I_inv, Okabe-Ito colorblind + serif invariance twin).",
        40, H - 125, W - 80, size=13.5, leading=20
    )
    _wrap_text(
        c,
        "Ground truth is independently verified across four layers — Dual Mathematical Solvers (NetworkX / NumPy), emitted SVG DOM Parse-Back XML checks, 512x512 stroke-adjusted resolution margins + IoU=0 collision checks across all 3 images, and orthogonal PNG pixel raster BFS — paired with stateless single-image model evaluation and a Blind Human Audit tool.",
        40, H - 235, W - 80, size=13.5, leading=20, color=C_MUTED
    )
    cards = [
        ("72 / 72 (100%)", "Held-Out Triads Verified", "216 PNGs passed all 4 gates"),
        ("130.9 ms", "Median Triad Latency", "Zero LLM keys needed to mint"),
        ("6 / 6 + 95%", "Mutations & Blind Audit", "6/6 killed · 20-triad human audit (0% defects)"),
    ]
    for idx, (big, lbl, sub) in enumerate(cards):
        cx = 40 + idx * 298
        _draw_card(c, cx, 75, 280, 115)
        c.setFillColor(C_TERRA)
        c.setFont("Helvetica-Bold", 24)
        c.drawString(cx + 18, 150, big)
        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(cx + 18, 122, lbl)
        c.setFillColor(C_MUTED)
        c.setFont("Helvetica", 10.5)
        c.drawString(cx + 18, 98, sub)
    c.showPage()

    # --- SLIDE 3: Opportunity & Prior-Art Quadrant ---
    _draw_header_footer(c, 3, "Opportunity — Why Existing Visual Benchmarks Fall Short")
    bullets = [
        ("Gap 1 — Static Benchmark Saturation & Contamination:", "NaturalBench (NeurIPS 2024), MMVP (CVPR 2024), BlindTest (ACCV 2024), and CharXiv (NeurIPS 2024) exposed severe VLM errors, but are fixed datasets that cannot sweep difficulty continuously or regenerate unseen seeds."),
        ("Gap 2 — Diffusion Ground-Truth Noise:", "CounterCurate (ACL 2024 Findings) uses generative diffusion for counterfactuals, inheriting object-count and spatial errors."),
        ("CausalSight USP (Unfilled Quadrant):", "Programmatic forward compilation yields contamination-free, continuous-difficulty Triads (L1–L4) with 0% ground-truth hallucination."),
        ("True Perception vs. Sticky Shortcuts:", "Chance-corrected Pair & Triad metrics catch single-image guessing, template bias, and Okabe-Ito palette fragility simultaneously."),
    ]
    yy = H - 120
    for head, body in bullets:
        c.setFillColor(C_TERRA)
        c.circle(46, yy + 4, 3.5, stroke=0, fill=1)
        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 11.5)
        c.drawString(58, yy, head)
        yy = _wrap_text(c, body, 58, yy - 15, 445, size=10.5, leading=14, color=C_MUTED) - 8

    # Right 2x2 Quadrant
    qx, qy, qw, qh = 535, 80, 385, 345
    _draw_card(c, qx, qy, qw, qh, fill=C_PAPER)
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.line(qx + qw / 2, qy + 24, qx + qw / 2, qy + qh - 24)
    c.line(qx + 20, qy + qh / 2, qx + qw - 20, qy + qh / 2)
    c.setFillColor(C_INK)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawCentredString(qx + qw / 2, qy + qh - 16, "Exact Algebraic Ground Truth")
    c.drawCentredString(qx + qw / 2, qy + 8, "Noisy / Crowd / Diffusion Labels")
    c.drawString(qx + 10, qy + qh / 2 + 8, "Static Set")
    c.drawRightString(qx + qw - 10, qy + qh / 2 + 8, "On-Demand Dynamic")
    # Quadrant items
    _draw_card(c, qx + 18, qy + qh / 2 + 42, 160, 72, fill=C_WHITE)
    _wrap_text(c, "BlindTest, BLINK, OmniSch, CharXiv (Static Probes)", qx + 26, qy + qh / 2 + 94, 144, size=9.5, leading=12)
    _draw_card(c, qx + 18, qy + 38, 160, 72, fill=C_WHITE)
    _wrap_text(c, "VQA v2, Winoground, MMVP, NaturalBench", qx + 26, qy + 90, 144, size=9.5, leading=12)
    _draw_card(c, qx + qw / 2 + 16, qy + 38, 160, 72, fill=C_WHITE)
    _wrap_text(c, "CounterCurate / Text2Img Diffusion VQA", qx + qw / 2 + 24, qy + 90, 144, size=9.5, leading=12)
    _draw_card(c, qx + qw / 2 + 12, qy + qh / 2 + 34, 168, 92, fill=C_EMERALD_BG, border=C_EMERALD)
    c.setFillColor(C_EMERALD)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(qx + qw / 2 + 22, qy + qh / 2 + 104, "CausalSight (Ours)")
    _wrap_text(c, "Zero-key exact Triads, L1-L4 sweeps, 4-layer verified", qx + qw / 2 + 22, qy + qh / 2 + 86, 148, size=9.5, leading=12, color=C_INK)
    c.showPage()

    # --- SLIDE 4: Features + Real Visual Triad Representations ---
    _draw_header_footer(c, 4, "Key Features & Synthetic Visual Task Families")
    feats = [
        ("1. Topological Schematics:", "Alpha-Omega routing where 1 solder junction <-> insulated bridge hop flips connectivity."),
        ("2. Geometric Intersections:", "Exact analytic 2D line crossings (1..4) with dashed decoy circles & shifted pivot segments."),
        ("3. Dual-Axis Charts:", "Same-axis Revenue ($M) queries + dashed Right-Axis Latency distractors & Q-point flips."),
        ("4. RLVR Export & Runner:", "Stateless single-image VLM isolation, Diagnostic Prober & SHA-256 ZIP/JSONL export."),
    ]
    fy = H - 118
    for htxt, btxt in feats:
        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 10.5)
        c.drawString(38, fy, htxt)
        c.setFont("Helvetica", 10.5)
        c.setFillColor(C_MUTED)
        c.drawString(205, fy, btxt)
        fy -= 22

    samples = [
        ("Schematics (Anchor)", REPO_ROOT / "data" / "samples" / "schematics_anchor.png"),
        ("Schematics (Counterfactual)", REPO_ROOT / "data" / "samples" / "schematics_cf.png"),
        ("Geometry (Anchor)", REPO_ROOT / "data" / "samples" / "geometry_anchor.png"),
        ("Dual-Axis Chart (Anchor)", REPO_ROOT / "data" / "samples" / "charts_anchor.png"),
    ]
    for idx, (cap, spath) in enumerate(samples):
        sx = 38 + idx * 224
        _draw_card(c, sx, 46, 212, 278, fill=C_PAPER)
        if spath.exists():
            c.drawImage(_fit_img(spath, 520), sx + 8, 96, width=196, height=196, preserveAspectRatio=True)
        c.setFillColor(C_INK)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawCentredString(sx + 106, 68, cap)
    c.showPage()

    # --- SLIDE 5: Process Flow Diagram ---
    _draw_header_footer(c, 5, "End-to-End Process Flow Diagram")
    steps = [
        ("1. Seed & Params", "Family, L1-L4, Clutter\n50/50 Balanced Parity"),
        ("2. SceneIR + Dual Oracle", "Solver A (Constructive)\n== Solver B (NX/NumPy)"),
        ("3. Triad SVG -> PNG", "Anchor (I) + CF (I_cf)\n+ Okabe-Ito Twin (I_inv)"),
        ("4. 4-Layer Gate Audit", "SVG Parse-Back, >=6px @512\nIoU=0 BBox, Raster BFS"),
        ("5. Stateless VLM Arena", "Zero-History Calls\n8-State Metrics & Curves"),
        ("6. Prober & Export", "Unseen Diagnostic Seeds\nJSONL + SHA-256 ZIP"),
    ]
    coords = [(45, 305), (345, 305), (645, 305), (645, 115), (345, 115), (45, 115)]
    for i, ((st, desc), (bx, by)) in enumerate(zip(steps, coords)):
        _draw_card(c, bx, by, 255, 105, fill=C_PAPER if i % 2 == 0 else C_WHITE)
        c.setFillColor(C_TERRA)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(bx + 16, by + 76, st)
        c.setFillColor(C_INK)
        c.setFont("Helvetica", 10.5)
        for li, line in enumerate(desc.split("\n")):
            c.drawString(bx + 16, by + 50 - li * 17, line)
    # Arrows
    c.setStrokeColor(C_TERRA)
    c.setLineWidth(2)
    c.line(300, 357, 345, 357)
    c.line(600, 357, 645, 357)
    c.line(772, 305, 772, 220)
    c.line(645, 167, 600, 167)
    c.line(345, 167, 300, 167)
    c.showPage()

    # --- SLIDE 6: Live Web Dashboard & CLI Interface ---
    _draw_header_footer(c, 6, "Web Dashboard (Google Stitch Minimalist UI) & CLI")
    ui_studio = REPO_ROOT / "data" / "ui_audit" / "studio_desktop.png"
    ui_audit = REPO_ROOT / "data" / "ui_audit" / "audit_desktop.png"
    if ui_studio.exists():
        _draw_card(c, 36, 98, 435, 325, fill=C_PAPER)
        c.drawImage(_fit_img(ui_studio, 900), 44, 108, width=419, height=305, preserveAspectRatio=True)
        c.setFillColor(C_MUTED)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(44, 78, "Workspace 01: Task Studio (Live Triad Render & Verification Gates)")
    if ui_audit.exists():
        _draw_card(c, 490, 98, 434, 325, fill=C_PAPER)
        c.drawImage(_fit_img(ui_audit, 900), 498, 108, width=418, height=305, preserveAspectRatio=True)
        c.setFillColor(C_MUTED)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(498, 78, "Workspace 04: Blind Human Audit Console (Ground Truth Hidden)")
    _draw_card(c, 36, 32, W - 72, 34, fill=C_PAPER)
    c.setFillColor(C_INK)
    c.setFont("Courier-Bold", 9.5)
    c.drawString(48, 45, "CLI:  python -m causalsight.cli [generate | verify --limit 72 | benchmark --save | export | audit-summary]")
    c.showPage()

    # --- SLIDE 7: Architecture Diagram ---
    _draw_header_footer(c, 7, "System Architecture Diagram")
    layers = [
        ("Layer 1: Parametric Synthesis", ["schematics.py (Orthogonal + Bridge Hops)", "geometry.py (2D Segment Crossings)", "charts.py (Same-Axis + Right Distractor)"], C_PAPER),
        ("Layer 2: 4-Layer Verification", ["Solver A == Solver B (NetworkX / NumPy)", "Solver C: XML <svg> DOM Parse-Back", "Gate 1 (>=6px @ 512) & Gate 2 (IoU=0 TTF)", "Gate 3: ROI Delta & 512px PNG BFS"], C_WHITE),
        ("Layer 3: Stateless Eval & Prober", ["Zero-History Single-Image Adapters", "Closed-Form Answer Normalizer", "8-State Taxonomy + Sticky Collapse Flag", "Blind Audit Queue + Disjoint Prober"], C_PAPER),
        ("Layer 4: Runtime & Cloud Delivery", ["FastAPI + Google Stitch HTML/Tailwind UI", "python -m causalsight.cli + JSONL ZIP", "Docker (python:3.12-slim + DejaVu TTF)"], C_WHITE),
    ]
    for idx, (ltitle, items, fill) in enumerate(layers):
        lx = 36 + idx * 224
        _draw_card(c, lx, 70, 214, 345, fill=fill)
        c.setFillColor(C_NAVY)
        c.rect(lx, 378, 214, 37, stroke=0, fill=1)
        c.setFillColor(C_WHITE)
        c.setFont("Helvetica-Bold", 10.5)
        c.drawString(lx + 12, 392, ltitle)
        iy = 342
        for it in items:
            _draw_card(c, lx + 12, iy - 40, 190, 52, fill=C_WHITE if fill == C_PAPER else C_PAPER, radius=5)
            _wrap_text(c, it, lx + 20, iy - 6, 174, size=9.5, leading=13, color=C_INK)
            iy -= 68
    c.showPage()

    # --- SLIDE 8: Technologies Used ---
    _draw_header_footer(c, 8, "Technologies Used in the Solution")
    tech_boxes = [
        ("Exact Solvers & Graph Math", "Python 3.12+, NumPy 2.4 (2D determinant intersections), NetworkX 3.6 (graph reachability), Pydantic v2 schemas."),
        ("Deterministic Rendering & Gates", "Custom pure-SVG compiler, PyMuPDF (fitz) SVG->PNG, Pillow 12.1 (512px BFS & ROI L1), bundled DejaVu TTF fonts."),
        ("Multimodal AI Evaluation", "Google GenAI SDK (gemini-4-hydrogen, gemini-3.5-flash-lite, gemini-3.1-flash-lite), OpenRouter async httpx, deterministic pixel baselines."),
        ("Frontend, Testing & Deployment", "Google Stitch Warm-Editorial HTML/Tailwind UI, FastAPI + Uvicorn, pytest (7/7 incl. 6 mutation tests), Render Docker."),
    ]
    for idx, (tt, bd) in enumerate(tech_boxes):
        bx = 40 + (idx % 2) * 448
        by = 250 if idx < 2 else 75
        _draw_card(c, bx, by, 428, 155, fill=C_PAPER if idx in (0, 3) else C_WHITE)
        c.setFillColor(C_TERRA)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(bx + 20, by + 122, tt)
        _wrap_text(c, bd, bx + 20, by + 95, 388, size=11.5, leading=17, color=C_INK)
    c.showPage()

    # --- SLIDE 9: Estimated Implementation Cost ---
    _draw_header_footer(c, 9, "Estimated Implementation Cost & Operational Footprint")
    costs = [
        ("$0.00 Task Minting Cost", "Task generation, Dual-Solver checks, SVG Parse-Back, and PNG Pixel BFS execute 100% locally in 130.9 ms median/triad without any paid LLM or diffusion GPU calls."),
        ("Lightweight CPU Container", "Pure Python + PyMuPDF + NumPy/NetworkX Dockerfile (python:3.12-slim + fonts-dejavu-core) runs with zero GPU requirements on free/entry cloud tiers."),
        ("Disciplined Eval API Budget", "Stratified 72-triad (216-image) held-out evaluation runs statelessly with bounded concurrency, paired with a separate targeted Diagnostic Prober."),
    ]
    cy_pos = 325
    for title_c, desc_c in costs:
        _draw_card(c, 42, cy_pos, W - 84, 86, fill=C_PAPER)
        c.setFillColor(C_EMERALD)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(62, cy_pos + 56, title_c)
        _wrap_text(c, desc_c, 62, cy_pos + 34, W - 124, size=11, leading=15, color=C_INK)
        cy_pos -= 108
    c.showPage()

    # --- SLIDE 10: Real Model Strengths & Weaknesses Findings ---
    _draw_header_footer(c, 10, "Deliverables & Real Held-Out Evaluation Findings (72 Triads / 216 Images)")
    # Left empirical table
    _draw_card(c, 36, 70, 505, 355, fill=C_WHITE)
    c.setFillColor(C_INK)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, 404, f"eval_suite_v1 Leaderboard ({len(live_models)} Live Gemini + {len(models) - len(live_models)} Offline Baselines)")
    c.setFont("Courier-Bold", 8.5)
    c.setFillColor(C_MUTED)
    c.drawString(50, 382, "MODEL                       SINGLE   PAIR    TRIAD   STICKY   KAPPA")
    c.line(48, 375, 528, 375)
    ry = 357
    for m in models:
        c.setFillColor(C_INK if m["provider"] == "google-genai" else C_MUTED)
        c.setFont("Courier-Bold" if m["provider"] == "google-genai" else "Courier", 8.5)
        name = m["model_id"][:26].ljust(26)
        row = (
            f"{name}  {m['single_image_accuracy']*100:5.1f}%  "
            f"{m['pair_accuracy']*100:5.1f}%  {m['triad_accuracy']*100:5.1f}%  "
            f"{m['sticky_same_prediction_rate']*100:5.1f}%  {m['cohens_kappa_anchor']:5.3f}"
        )
        c.drawString(50, ry, row)
        ry -= 24

    # Real takeaway callout at bottom left of table card
    if live_models:
        best_live = max(live_models, key=lambda x: x["triad_accuracy"])
        note = (
            f"Key Empirical Finding: Highest live Triad Accuracy = {best_live['model_id']} "
            f"({best_live['triad_accuracy']*100:.1f}% Triad vs {best_live['single_image_accuracy']*100:.1f}% Single), "
            f"exposing real counterfactual & style drops missed by single-image benchmarks."
        )
    else:
        note = "Includes verified pytest logs, 6/6 mutation checks, sample JSONL, and Docker setup."
    _wrap_text(c, note, 50, 145, 475, size=10, leading=14, color=C_TERRA)
    _wrap_text(
        c,
        "Blind Human Audit (validation/human_audit_100.csv): 20 triads (60 images) — 95.0% full-triad agreement, 0.0% render defects.",
        50, 98, 475, size=9.5, leading=13, color=C_EMERALD
    )

    # Right: live arena / curves screenshot
    ui_arena = REPO_ROOT / "data" / "ui_audit" / "arena_desktop.png"
    ui_curves = REPO_ROOT / "data" / "ui_audit" / "curves_desktop.png"
    if ui_arena.exists():
        _draw_card(c, 556, 250, 368, 175, fill=C_PAPER)
        c.drawImage(_fit_img(ui_arena, 760), 564, 256, width=352, height=163, preserveAspectRatio=True)
    if ui_curves.exists():
        _draw_card(c, 556, 70, 368, 168, fill=C_PAPER)
        c.drawImage(_fit_img(ui_curves, 760), 564, 76, width=352, height=156, preserveAspectRatio=True)
    c.showPage()

    # --- SLIDE 11: Thank You ---
    c.setFillColor(C_NAVY)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    for i in range(30):
        t = i / 29
        c.setFillColor(colors.Color((14 * (1 - t) + 180 * t) / 255, (40 * (1 - t) + 83 * t) / 255, (90 * (1 - t) + 32 * t) / 255))
        c.rect((W / 30) * i, 0, (W / 30) + 1, 14, stroke=0, fill=1)
    c.setFillColor(C_WHITE)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(88, H - 90, "Innodata.   |   H2S")
    c.setFont("Helvetica-Bold", 40)
    c.drawString(88, H - 175, "Innodata")
    c.drawString(88, H - 222, "AI Hackathon")
    c.setFont("Helvetica-Bold", 19)
    c.drawString(88, H - 268, "Build the engines that benchmark the future of AI.")
    c.setStrokeColor(C_WHITE)
    c.setLineWidth(2)
    c.roundRect(88, 130, 225, 58, 29, stroke=1, fill=0)
    c.setFont("Helvetica", 28)
    c.drawCentredString(200, 149, "Thank you")
    c.setFont("Courier", 11)
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.drawString(88, 72, "CausalSight  |  Challenge 02: Visual Task Factory  |  Tutika Sandeep")
    c.showPage()

    c.save()
    size_mb = OUT_PDF.stat().st_size / (1024 * 1024)
    print(f"DECK_BUILT: {OUT_PDF} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    build_deck()

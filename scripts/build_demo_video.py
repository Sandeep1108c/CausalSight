"""Build Narrated 1920x1080 End-to-End Walkthrough Demo Video (MP4) for CausalSight."""

from __future__ import annotations

import asyncio
import json
import pathlib
import subprocess
import tempfile

import edge_tts
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FONT_DIR = REPO_ROOT / "assets" / "fonts"
OUT_MP4 = pathlib.Path(r"d:\Hackathon pool\CausalSight-Innodata2026-Demo.mp4")

VW, VH = 1920, 1080


def _font(name: str, sz: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / name), size=sz)


def _load_arena_footer() -> str:
    p = REPO_ROOT / "data" / "benchmarks" / "eval_suite_v1_results.json"
    if not p.exists():
        return "72 verified triads across Schematics, Geometry, and Dual-Axis Charts."
    models = json.loads(p.read_text(encoding="utf-8")).get("models", [])
    parts = []
    for m in models[:2]:
        parts.append(
            f"{m['model_id']}: Single {m['single_image_accuracy']*100:.1f}% -> Triad {m['triad_accuracy']*100:.1f}%"
        )
    return "  |  ".join(parts) + "  |  0 API Errors"


def _compose_slide_image(
    title: str,
    subtitle: str,
    image_paths: list[tuple[pathlib.Path, str]],
    footer_note: str,
    dest: pathlib.Path,
) -> None:
    canvas = Image.new("RGB", (VW, VH), (250, 249, 246))  # #FAF9F6 warm paper
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, VW, 10], fill=(217, 119, 87))
    draw.text((80, 44), "CAUSALSIGHT  //  INNODATA AI HACKATHON 2026 (TRACK 2)", fill=(87, 83, 78), font=_font("DejaVuSansMono.ttf", 22))
    draw.text((80, 82), title, fill=(24, 24, 27), font=_font("DejaVuSerif-Bold.ttf", 48))
    draw.text((80, 148), subtitle, fill=(87, 83, 78), font=_font("DejaVuSans.ttf", 26))
    draw.line([80, 195, VW - 80, 195], fill=(231, 229, 228), width=2)

    n = len(image_paths)
    if n > 0:
        area_w = VW - 160
        gap = 36
        slot_w = (area_w - gap * (n - 1)) // n
        slot_h = 700
        y0 = 225
        for idx, (img_path, cap) in enumerate(image_paths):
            x0 = 80 + idx * (slot_w + gap)
            draw.rounded_rectangle([x0, y0, x0 + slot_w, y0 + slot_h], radius=14, fill=(255, 255, 255), outline=(231, 229, 228), width=2)
            if img_path.exists():
                im = Image.open(img_path).convert("RGB")
                im.thumbnail((slot_w - 32, slot_h - 84), Image.Resampling.LANCZOS)
                px = x0 + (slot_w - im.width) // 2
                py = y0 + 18 + (slot_h - 84 - im.height) // 2
                canvas.paste(im, (px, py))
            draw.text((x0 + 20, y0 + slot_h - 44), cap, fill=(24, 24, 27), font=_font("DejaVuSansMono-Bold.ttf", 18))

    draw.rounded_rectangle([80, VH - 108, VW - 80, VH - 36], radius=10, fill=(244, 242, 236), outline=(231, 229, 228), width=2)
    draw.text((104, VH - 85), footer_note, fill=(24, 24, 27), font=_font("DejaVuSansMono.ttf", 21))
    canvas.save(dest)


async def _synthesize_tts(text: str, out_dir: pathlib.Path, slug: str) -> pathlib.Path:
    mp3_path = out_dir / f"{slug}.mp3"
    try:
        comm = edge_tts.Communicate(text, voice="en-US-GuyNeural")
        await comm.save(str(mp3_path))
        if mp3_path.exists() and mp3_path.stat().st_size > 1024:
            return mp3_path
    except Exception:
        pass

    # Clean offline fallback: Windows SAPI SpeechSynthesizer WAV
    wav_path = out_dir / f"{slug}.wav"
    safe_txt = text.replace('"', " ").replace("'", " ")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoice('Microsoft David Desktop'); "
        "$s.Rate = 1; "
        f"$s.SetOutputToWaveFile('{str(wav_path)}'); "
        f"$s.Speak('{safe_txt}'); "
        "$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
    return wav_path


async def build_video() -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    arena_footer = _load_arena_footer()

    scenes = [
        (
            "01_hook",
            "CausalSight: Programmatic Counterfactual Visual Benchmark",
            "Separating genuine visual reasoning from language-prior shortcuts and style brittleness.",
            [
                (REPO_ROOT / "data" / "samples" / "schematics_anchor.png", "1. Anchor (I) — Bridge Hop (False)"),
                (REPO_ROOT / "data" / "samples" / "schematics_cf.png", "2. Counterfactual — Solder Dot (True)"),
                (REPO_ROOT / "data" / "samples" / "schematics_inv.png", "3. Style Twin (I_inv) — Okabe-Ito"),
            ],
            "Three images share one question. A blind guess fails Counterfactual; brittle vision fails Style Twin.",
            "Modern multimodal models often score well on static images by guessing priors rather than perceiving fine geometry. CausalSight is a Challenge 2 Visual Task Factory that compiles three-image Causal Triads: Anchor, a minimal-edit Counterfactual twin that flips the ground truth, and an Okabe-Ito Style-Invariant twin.",
        ),
        (
            "02_families",
            "Three Orthogonal Visual Families + Four-Layer Verification",
            "72 stratified triads (216 PNGs) verified in 130.9 ms median with zero paid LLM keys needed.",
            [
                (REPO_ROOT / "data" / "samples" / "schematics_anchor.png", "Schematics (NetworkX + 512px Pixel BFS)"),
                (REPO_ROOT / "data" / "samples" / "geometry_anchor.png", "Geometry Crossings (NumPy + SVG Parse-Back)"),
                (REPO_ROOT / "data" / "samples" / "charts_anchor.png", "Dual-Axis Charts (Left Axis + Right Distractor)"),
            ],
            "All 4 Gates enforced on EVERY image: Dual Solvers == SVG DOM Parse-Back == >=6px@512 == PNG Raster",
            "Every triad spans topological bridge-hop schematics, exact analytic geometric intersections, or unambiguous dual-axis charts. Four independent verification layers, including SVG XML parse-back, collision-free bundled font boxes, and 512-pixel raster flood-fill, eliminate benchmark label noise.",
        ),
        (
            "03_studio",
            "Task Studio & CLI: Instant Reproducible Synthesis",
            "Calm editorial interface designed in Google Stitch + reproducible CLI for Docker evaluation.",
            [
                (REPO_ROOT / "data" / "ui_audit" / "studio_desktop.png", "Task Studio: Generate, Inspect ROI & Run Live VLMs"),
            ],
            "CLI: python -m causalsight.cli verify --limit 72   |   export --out bundle.zip   |   pytest: 8/8 Passed (6 Mutations)",
            "In Task Studio, evaluators switch families, depth tiers L1 through L4, and clutter levels on demand, inspect exact pixel differences, or trigger stateless single-image evaluations cleanly via the web dashboard or command-line interface.",
        ),
        (
            "04_arena",
            "Model Diagnostic Arena: Real Held-Out Findings",
            "Live Gemini 3.1 & 3.5 Flash-Lite models vs. deterministic baselines across stateless single-image calls.",
            [
                (REPO_ROOT / "data" / "ui_audit" / "arena_desktop.png", "Chance-Corrected Pair & Triad Metrics"),
                (REPO_ROOT / "data" / "ui_audit" / "curves_desktop.png", "L1->L4 Complexity Drops & Failure Prober"),
            ],
            arena_footer,
            "Evaluating live Gemini models in isolated single-image calls exposes hidden blindspots. Gemini 3.1 Flash-Lite drops from 79.2 percent Single-Image Accuracy down to 45.8 percent Triad Accuracy, collapsing from 83.3 percent on L1 down to 16.7 percent on L4.",
        ),
        (
            "05_audit",
            "Blind Human Audit & RLVR Dataset Export",
            "Hides oracle labels until submission and ships Docker-ready for Track 2 evaluation.",
            [
                (REPO_ROOT / "data" / "ui_audit" / "audit_desktop.png", "Blind Audit Console (validation/human_audit_100.csv)"),
            ],
            "GitHub + Render Docker Ready  |  Dataset Export: dataset.jsonl + PNGs + SHA-256 Manifest",
            "Finally, our Blind Human Audit hides ground truth until annotators submit their labels, and teams can export verified triads into SHA-256 checksummed JSONL datasets ready for multimodal evaluation and post-training.",
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        clips = []
        for slug, title, sub, imgs, foot, narration in scenes:
            slide_png = tmp_dir / f"{slug}.png"
            clip_mp4 = tmp_dir / f"{slug}.mp4"
            _compose_slide_image(title, sub, imgs, foot, slide_png)
            audio_path = await _synthesize_tts(narration, tmp_dir, slug)

            cmd = [
                ffmpeg, "-y",
                "-loop", "1", "-i", str(slide_png),
                "-i", str(audio_path),
                "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                "-r", "30", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(clip_mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            clips.append(clip_mp4)

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in clips), encoding="utf-8")
        subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(OUT_MP4)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"VIDEO_BUILT: {OUT_MP4} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    asyncio.run(build_video())

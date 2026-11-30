"""Bundled TTF font resolution and bit-consistent text bounding-box measurement.

Ensures identical text metrics and Gate-2 collision checks across Windows dev and
Linux Render Docker containers by loading fonts directly from `assets/fonts/`.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import io
import pathlib
from typing import Literal, Tuple

import fitz
from PIL import Image, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FONT_DIR = REPO_ROOT / "assets" / "fonts"

FontKind = Literal["sans", "sans_bold", "serif", "serif_bold", "mono", "mono_bold"]

FONT_FILES = {
    "sans": "DejaVuSans.ttf",
    "sans_bold": "DejaVuSans-Bold.ttf",
    "serif": "DejaVuSerif.ttf",
    "serif_bold": "DejaVuSerif-Bold.ttf",
    "mono": "DejaVuSansMono.ttf",
    "mono_bold": "DejaVuSansMono-Bold.ttf",
}

SVG_FONT_FAMILIES = {
    "sans": "DejaVu Sans, sans-serif",
    "sans_bold": "DejaVu Sans, sans-serif",
    "serif": "DejaVu Serif, serif",
    "serif_bold": "DejaVu Serif, serif",
    "mono": "DejaVu Sans Mono, monospace",
    "mono_bold": "DejaVu Sans Mono, monospace",
}


def get_font_path(kind: FontKind) -> pathlib.Path:
    p = FONT_DIR / FONT_FILES[kind]
    if p.exists():
        return p
    import matplotlib
    fallback = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf" / FONT_FILES[kind]
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Bundled font missing: {p}")


@functools.lru_cache(maxsize=64)
def load_pil_font(kind: FontKind, size_px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(get_font_path(kind)), size=size_px)


def measure_text_px(text: str, kind: FontKind, size_px: int, pad_px: float = 4.0) -> Tuple[float, float]:
    """Return conservative (width, height) in SVG canvas pixels using bundled TTF."""
    font = load_pil_font(kind, size_px)
    left, top, right, bottom = font.getbbox(text)
    w = (right - left) * 1.06 + 2.0 * pad_px
    h = max(bottom - top, size_px) * 1.08 + 2.0 * pad_px
    return float(w), float(h)


def rasterize_svg_to_png_bytes(svg_str: str, size: int = 1024) -> bytes:
    """Deterministically rasterize a 1024x1024 SVG string to crisp RGB PNG bytes via PyMuPDF."""
    doc = fitz.open(stream=svg_str.encode("utf-8"), filetype="svg")
    try:
        page = doc[0]
        rect = page.rect
        sx = size / max(rect.width, 1.0)
        sy = size / max(rect.height, 1.0)
        pix = page.get_pixmap(matrix=fitz.Matrix(sx, sy), alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def png_bytes_to_pil(png_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(png_bytes)).convert("RGB")


def png_bytes_to_b64(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode("ascii")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

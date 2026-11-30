"""Stateless Single-Image VLM Evaluators (Live Gemini/OpenRouter + Real Pixel Offline Baselines).

Every adapter evaluates ONE image at a time in complete isolation (no shared chat history or
multi-image context across Anchor, Counterfactual, and Style-Invariant images).
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from PIL import Image, ImageFilter

from causalsight.eval.metrics import classify_triad_outcome, _cohens_kappa_from_labels
from causalsight.eval.normalizer import normalize_answer
from causalsight.fonts import png_bytes_to_pil
from causalsight.schemas import (
    AnswerType,
    CausalTriad,
    SingleImagePrediction,
    TriadEvalRecord,
)

STRICT_SYSTEM_PROMPT = (
    "You are a precise visual evaluation assistant. Inspect ONLY the single attached image "
    "and answer the user question concisely. Respond ONLY with a valid JSON object of the exact "
    'form {"answer": <value>} where <value> is strictly a boolean (true or false), an integer, '
    "or the requested identifier."
)


class BaseVLMAdapter:
    model_id: str = "base"
    provider: str = "local"

    async def predict_single_image(
        self,
        png_bytes: bytes,
        question: str,
        answer_type: AnswerType,
        allowed_values: Optional[List[str]] = None,
    ) -> Tuple[str, float, Optional[str]]:
        """Return (raw_text, latency_ms, error_str). Stateless single-image invocation."""
        raise NotImplementedError


class ConstantPriorBaseline(BaseVLMAdapter):
    """Zero-vision baseline predicting constant modal priors (true / 2) regardless of image pixels."""

    def __init__(self) -> None:
        self.model_id = "constant-prior-baseline"
        self.provider = "offline-baseline"

    async def predict_single_image(
        self,
        png_bytes: bytes,
        question: str,
        answer_type: AnswerType,
        allowed_values: Optional[List[str]] = None,
    ) -> Tuple[str, float, Optional[str]]:
        t0 = time.perf_counter()
        if answer_type == AnswerType.BOOLEAN:
            ans = "true"
        elif answer_type == AnswerType.INTEGER:
            ans = "2"
        else:
            ans = allowed_values[0] if allowed_values else "alpha"
        return f'{{"answer": {ans if ans in ("true", "false") or ans.isdigit() else repr(ans)}}}'.replace("'", '"'), round((time.perf_counter() - t0) * 1000.0, 2), None


class CoarsePatchVisionBaseline(BaseVLMAdapter):
    """Real deterministic low-resolution visual baseline (112x112 coarse patch pooling).

    Executes real pixel tracing, segment crossing cluster detection, and column height sensing
    on heavily downsampled 112x112 patches without inspecting SceneIR or ground truth.
    Naturally passes clean L1 inputs while degrading monotonically across dense L2-L4 tiers.
    """

    def __init__(self) -> None:
        self.model_id = "coarse-patch-vlm-sim"
        self.provider = "offline-pixel-sim"

    async def predict_single_image(
        self,
        png_bytes: bytes,
        question: str,
        answer_type: AnswerType,
        allowed_values: Optional[List[str]] = None,
    ) -> Tuple[str, float, Optional[str]]:
        t0 = time.perf_counter()
        qlow = question.lower()
        # Simulate coarse low-res vision tokenization (128x128 grid after mild blur)
        img = png_bytes_to_pil(png_bytes).filter(ImageFilter.BoxBlur(1.1)).resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.int16)

        if "circuit schematic" in qlow:
            ans = self._eval_coarse_schematic(arr)
            raw = f'{{"answer": {"true" if ans else "false"}}}'
        elif "reference segments intersect" in qlow:
            ans = self._eval_coarse_geometry(arr)
            raw = f'{{"answer": {ans}}}'
        else:
            ans = self._eval_coarse_chart(arr, answer_type, qlow)
            if isinstance(ans, bool):
                raw = f'{{"answer": {"true" if ans else "false"}}}'
            else:
                raw = f'{{"answer": {ans}}}'

        return raw, round((time.perf_counter() - t0) * 1000.0, 2), None

    def _eval_coarse_schematic(self, arr: np.ndarray) -> bool:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        wire_like = (np.max(arr, axis=2) < 128) | ((b - r > 50) & (r < 95))
        h, w = wire_like.shape
        visited = np.zeros((h, w), dtype=bool)
        q: deque[Tuple[int, int]] = deque()
        for y in range(28, 54):
            for x in range(15, 28):
                if wire_like[y, x] and not visited[y, x]:
                    visited[y, x] = True
                    q.append((x, y))
        while q:
            cx, cy = q.popleft()
            if cx >= 104 and cy >= 76:
                return True
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and wire_like[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((nx, ny))
        return False

    def _eval_coarse_geometry(self, arr: np.ndarray) -> int:
        sub = arr[14:114, 12:118]
        r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
        is_inv = bool(np.sum((b - r) > 55) > 12)
        if is_inv:
            target_mask = (b - r) > 45
            ref_mask = (r - b) > 85
        else:
            target_mask = (r - b) > 52
            ref_mask = np.max(sub, axis=2) < 120

        # Bridge 1-px anti-aliasing gap across line intersections, and merge blobs within r=3 px
        pad_t = np.pad(target_mask, 1, mode="constant")
        dil_t = np.zeros_like(ref_mask)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dil_t |= pad_t[1 + dy:sub.shape[0] + 1 + dy, 1 + dx:sub.shape[1] + 1 + dx]

        pad_r = np.pad(ref_mask, 1, mode="constant")
        dil_r = np.zeros_like(ref_mask)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                dil_r |= pad_r[1 + dy:sub.shape[0] + 1 + dy, 1 + dx:sub.shape[1] + 1 + dx]

        hits = dil_r & dil_t
        ys, xs = np.where(hits)
        if len(xs) == 0:
            return 1
        # Greedy spatial clustering (radius 5 px in 128x128 space): close crossings at L3-L4 merge naturally
        pts = list(zip(xs.tolist(), ys.tolist()))
        used = [False] * len(pts)
        clusters = 0
        for i, (px, py) in enumerate(pts):
            if used[i]:
                continue
            clusters += 1
            dq = deque([i])
            used[i] = True
            while dq:
                cur = dq.popleft()
                cx, cy = pts[cur]
                for j, (qx, qy) in enumerate(pts):
                    if not used[j] and abs(cx - qx) <= 5 and abs(cy - qy) <= 5:
                        used[j] = True
                        dq.append(j)
        return max(1, min(4, clusters))

    def _eval_coarse_chart(self, arr: np.ndarray, answer_type: AnswerType, qlow: str) -> object:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        is_inv = bool(np.sum((b - r) > 55) > 15)
        if is_inv:
            alpha_m = (b - r) > 55
            beta_m = (r - b) > 85
        else:
            alpha_m = (r - b) > 52
            beta_m = np.max(arr, axis=2) < 120

        xs = np.linspace(26, 98, 6).astype(int)
        gt_list: List[bool] = []
        for qx in xs:
            a_ys = np.where(alpha_m[26:98, max(0, qx - 3):min(128, qx + 4)])[0]
            b_ys = np.where(beta_m[26:98, max(0, qx - 3):min(128, qx + 4)])[0]
            if len(a_ys) > 0 and len(b_ys) > 0:
                gt_list.append(bool(np.mean(a_ys) < np.mean(b_ys)))
            else:
                gt_list.append(False)

        if answer_type == AnswerType.INTEGER:
            return max(1, min(4, sum(gt_list)))
        for idx, qtag in enumerate(["q1", "q2", "q3", "q4", "q5", "q6"]):
            if qtag in qlow:
                return gt_list[idx]
        return gt_list[0]


class PaletteBrittleVisionBaseline(BaseVLMAdapter):
    """Real full-resolution 512x512 evaluator calibrated strictly to the default Anchor/CF RGB palette.

    Demonstrates high Counterfactual sensitivity (Pair Accuracy) on default-palette images while
    failing on Okabe-Ito Style-Invariant twins (`STYLE_FRAGILITY`).
    """

    def __init__(self) -> None:
        self.model_id = "palette-brittle-vlm-sim"
        self.provider = "offline-pixel-sim"

    async def predict_single_image(
        self,
        png_bytes: bytes,
        question: str,
        answer_type: AnswerType,
        allowed_values: Optional[List[str]] = None,
    ) -> Tuple[str, float, Optional[str]]:
        t0 = time.perf_counter()
        qlow = question.lower()
        img = png_bytes_to_pil(png_bytes).resize((512, 512), Image.Resampling.NEAREST)
        arr = np.asarray(img, dtype=np.int16)

        if "circuit schematic" in qlow:
            # Strict RGB match for default #18181B charcoal wire only — fails Okabe-Ito #0072B2 blue!
            wire_mask = np.max(np.abs(arr - np.array([24, 24, 27])), axis=2) <= 32
            ans = self._bfs_connect(wire_mask)
            raw = f'{{"answer": {"true" if ans else "false"}}}'
        elif "reference segments intersect" in qlow:
            t_mask = np.max(np.abs(arr - np.array([217, 119, 87])), axis=2) <= 38
            r_mask = np.max(np.abs(arr - np.array([24, 24, 27])), axis=2) <= 35
            ans = self._count_512_crossings(t_mask, r_mask)
            raw = f'{{"answer": {ans}}}'
        else:
            t_mask = np.max(np.abs(arr - np.array([217, 119, 87])), axis=2) <= 40
            b_mask = np.max(np.abs(arr - np.array([24, 24, 27])), axis=2) <= 35
            ans = self._eval_512_chart(t_mask, b_mask, answer_type, qlow)
            raw = f'{{"answer": {"true" if ans else "false"}}}' if isinstance(ans, bool) else f'{{"answer": {ans}}}'

        return raw, round((time.perf_counter() - t0) * 1000.0, 2), None

    def _bfs_connect(self, wire_mask: np.ndarray) -> bool:
        h, w = wire_mask.shape
        # Exclude bottom legend strip (y > 460) and header (y < 55)
        mask = wire_mask.copy()
        mask[:55, :] = False
        mask[460:, :] = False
        visited = np.zeros((h, w), dtype=bool)
        q: deque[Tuple[int, int]] = deque()
        # Alpha sits around x=67 (135/2), y in [125..200]
        for y in range(110, 220):
            for x in range(50, 90):
                if mask[y, x] and not visited[y, x]:
                    visited[y, x] = True
                    q.append((x, y))
        while q:
            cx, cy = q.popleft()
            if cx >= 415 and cy >= 305:
                return True
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((nx, ny))
        return False

    def _count_512_crossings(self, t_mask: np.ndarray, r_mask: np.ndarray) -> int:
        # Restrict inside main plot box away from header/legend
        tm = t_mask[70:445, 30:485]
        rm = r_mask[70:445, 30:485]
        if int(np.sum(tm)) < 20 or int(np.sum(rm)) < 20:
            # Style-shifted palette missing -> blind guess fallback
            return 1
        padded = np.pad(tm, 2, mode="constant")
        dil = np.zeros_like(tm)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                dil |= padded[2 + dy:tm.shape[0] + 2 + dy, 2 + dx:tm.shape[1] + 2 + dx]
        hits = rm & dil
        visited = np.zeros_like(hits, dtype=bool)
        blobs = 0
        h, w = hits.shape
        for y in range(h):
            for x in range(w):
                if hits[y, x] and not visited[y, x]:
                    blobs += 1
                    dq = deque([(x, y)])
                    visited[y, x] = True
                    while dq:
                        cx, cy = dq.popleft()
                        for ddx, ddy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
                            nx, ny = cx + ddx, cy + ddy
                            if 0 <= nx < w and 0 <= ny < h and hits[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                dq.append((nx, ny))
        return blobs

    def _eval_512_chart(self, a_mask: np.ndarray, b_mask: np.ndarray, answer_type: AnswerType, qlow: str) -> object:
        xs = np.linspace(106, 394, 6).astype(int)
        gt_list: List[bool] = []
        for qx in xs:
            ay = np.where(a_mask[105:395, max(0, qx - 3):min(512, qx + 4)])[0]
            by = np.where(b_mask[105:395, max(0, qx - 3):min(512, qx + 4)])[0]
            if len(ay) > 0 and len(by) > 0:
                gt_list.append(bool(np.mean(ay) < np.mean(by)))
            else:
                return False if answer_type == AnswerType.BOOLEAN else 0
        if answer_type == AnswerType.INTEGER:
            return sum(gt_list)
        for idx, qtag in enumerate(["q1", "q2", "q3", "q4", "q5", "q6"]):
            if qtag in qlow:
                return gt_list[idx]
        return False


class GeminiAdapter(BaseVLMAdapter):
    """Live Google GenAI SDK adapter (stateless single-image call with RPM pacing)."""

    def __init__(
        self,
        model_id: str = "gemini-3.5-flash-lite",
        api_key: Optional[str] = None,
        min_interval_s: float = 4.4,
    ) -> None:
        self.model_id = model_id
        self.provider = "google-genai"
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.min_interval_s = min_interval_s
        self._lock = asyncio.Lock()
        self._last_call_ts = 0.0

    async def predict_single_image(
        self,
        png_bytes: bytes,
        question: str,
        answer_type: AnswerType,
        allowed_values: Optional[List[str]] = None,
    ) -> Tuple[str, float, Optional[str]]:
        if not self.api_key:
            return "", 0.0, "Missing Gemini API key"

        from google import genai
        from google.genai import types

        def _sync_call() -> str:
            # Create thread-local client & explicit HTTP timeout (ms) to avoid shared pool deadlocks
            client = genai.Client(api_key=self.api_key, http_options={"timeout": 35000})
            cfg_kwargs: Dict[str, Any] = {
                "temperature": 0.0,
                "max_output_tokens": 1024,
                "response_mime_type": "application/json",
            }
            if self.model_id.startswith("gemini-4"):
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
            resp = client.models.generate_content(
                model=self.model_id,
                contents=[
                    types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                    f"{STRICT_SYSTEM_PROMPT}\n\nQuestion: {question}",
                ],
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return resp.text or ""

        t0 = time.perf_counter()
        last_err: Optional[str] = None
        for retry in range(3):
            async with self._lock:
                elapsed = time.monotonic() - self._last_call_ts
                if elapsed < self.min_interval_s and self._last_call_ts > 0.0:
                    await asyncio.sleep(self.min_interval_s - elapsed)
                self._last_call_ts = time.monotonic()

            try:
                text = await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=40.0)
                return text, round((time.perf_counter() - t0) * 1000.0, 2), None
            except Exception as exc:  # pragma: no cover - network dependent
                err_str = f"{type(exc).__name__}: {exc}"
                last_err = err_str
                if "PerDay" in err_str or "RPD" in err_str:
                    break
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    await asyncio.sleep(25.0)
                else:
                    await asyncio.sleep(2.0 * (retry + 1))
        return "", round((time.perf_counter() - t0) * 1000.0, 2), last_err


class OpenRouterAdapter(BaseVLMAdapter):
    """Live OpenRouter / OpenAI-compatible vision chat adapter (stateless single-image call)."""

    def __init__(
        self,
        model_id: str = "qwen/qwen2.5-vl-72b-instruct",
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1/chat/completions",
    ) -> None:
        self.model_id = model_id
        self.provider = "openrouter"
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url

    async def predict_single_image(
        self,
        png_bytes: bytes,
        question: str,
        answer_type: AnswerType,
        allowed_values: Optional[List[str]] = None,
    ) -> Tuple[str, float, Optional[str]]:
        if not self.api_key:
            return "", 0.0, "Missing OpenRouter/OpenAI API key"

        b64 = base64.b64encode(png_bytes).decode("ascii")
        payload = {
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": 128,
            "messages": [
                {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                },
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(self.base_url, json=payload, headers=headers)
            if resp.status_code >= 400:
                return "", round((time.perf_counter() - t0) * 1000.0, 2), f"HTTP {resp.status_code}: {resp.text[:200]}"
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return text, round((time.perf_counter() - t0) * 1000.0, 2), None


def get_builtin_adapter(model_id: str, provider: str = "offline", api_key: Optional[str] = None) -> BaseVLMAdapter:
    if model_id == "constant-prior-baseline":
        return ConstantPriorBaseline()
    if model_id == "coarse-patch-vlm-sim":
        return CoarsePatchVisionBaseline()
    if model_id == "palette-brittle-vlm-sim":
        return PaletteBrittleVisionBaseline()
    if provider == "google-genai" or model_id.startswith("gemini"):
        return GeminiAdapter(model_id=model_id, api_key=api_key)
    return OpenRouterAdapter(model_id=model_id, api_key=api_key)


async def evaluate_triad_with_adapter(triad: CausalTriad, adapter: BaseVLMAdapter) -> TriadEvalRecord:
    """Evaluate Anchor, Counterfactual, and Style-Invariant images in strict single-image isolation."""
    variants = [
        ("anchor", triad.anchor),
        ("counterfactual", triad.counterfactual),
        ("style_invariant", triad.style_invariant),
    ]
    preds: Dict[str, SingleImagePrediction] = {}

    for role, art in variants:
        png_bytes = base64.b64decode(art.png_b64)
        raw, latency_ms, err = await adapter.predict_single_image(
            png_bytes=png_bytes,
            question=triad.question,
            answer_type=triad.answer_type,
            allowed_values=triad.allowed_values,
        )
        parsed, parse_ok = normalize_answer(raw, triad.answer_type, triad.allowed_values)
        correct = bool(parse_ok and parsed == art.ground_truth)
        preds[role] = SingleImagePrediction(
            role=role,
            raw_output=raw,
            parsed_answer=parsed,
            parse_ok=parse_ok,
            correct=correct,
            latency_ms=latency_ms,
            error=err,
        )

    a_ok = preds["anchor"].correct
    c_ok = preds["counterfactual"].correct
    i_ok = preds["style_invariant"].correct

    same_sticky = bool(
        preds["anchor"].parse_ok
        and preds["counterfactual"].parse_ok
        and preds["anchor"].parsed_answer == preds["counterfactual"].parsed_answer
    )
    inv_consistent = bool(
        preds["anchor"].parse_ok
        and preds["style_invariant"].parse_ok
        and preds["anchor"].parsed_answer == preds["style_invariant"].parsed_answer
    )

    return TriadEvalRecord(
        triad_id=triad.triad_id,
        seed=triad.seed,
        family=triad.family,
        difficulty=triad.difficulty,
        clutter=triad.clutter,
        model_id=adapter.model_id,
        question=triad.question,
        answer_type=triad.answer_type,
        ground_truth={
            "anchor": triad.anchor.ground_truth,
            "counterfactual": triad.counterfactual.ground_truth,
            "style_invariant": triad.style_invariant.ground_truth,
        },
        predictions=preds,
        outcome_bucket=classify_triad_outcome(a_ok, c_ok, i_ok),
        same_answer_sticky=same_sticky,
        invariance_consistent=inv_consistent,
        pair_correct=(a_ok and c_ok),
        triad_correct=(a_ok and c_ok and i_ok),
    )

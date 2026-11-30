"""Core CausalSight Triad Orchestrator & Reproducible Dataset Exporter."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import zipfile
from typing import Dict, List, Optional

from causalsight.families.charts import generate_chart_triad
from causalsight.families.geometry import QUESTION_TEMPLATE as GEOM_QUESTION, generate_geometry_triad
from causalsight.families.schematics import QUESTION_TEXT as SCHEM_QUESTION, generate_schematics_triad
from causalsight.fonts import sha256_text
from causalsight.schemas import (
    AnswerType,
    CausalTriad,
    ClutterLevel,
    DifficultyTier,
    TaskFamily,
)
from causalsight.verification.gates import build_verification_report


def generate_triad(
    family: TaskFamily,
    difficulty: DifficultyTier,
    clutter: ClutterLevel,
    seed: str,
    max_attempts: int = 8,
) -> CausalTriad:
    """Deterministically generate and verify a 3-image Causal Triad across all 4 validation layers."""
    t0 = time.perf_counter()
    last_reasons: List[str] = []

    for attempt in range(max_attempts):
        if family == TaskFamily.SCHEMATICS:
            ir, arts, sa, sb, pvg, rl1, bgs, rpass = generate_schematics_triad(seed, difficulty, clutter, attempt)
            question = SCHEM_QUESTION
            ans_type = AnswerType.BOOLEAN
            allowed = ["true", "false"]
            summary = (
                f"Critical crossing ({ir['crit_xy'][0]}, {ir['crit_xy'][1]}) toggled between "
                f"filled solder junction (Connected=true) and insulated semicircular bridge hop (Disconnected=false)."
            )
        elif family == TaskFamily.GEOMETRY:
            ir, arts, sa, sb, pvg, rl1, bgs, rpass = generate_geometry_triad(seed, difficulty, clutter, attempt)
            question = GEOM_QUESTION
            ans_type = AnswerType.INTEGER
            allowed = ["0", "1", "2", "3", "4", "5", "6"]
            summary = (
                f"Designated pivot Reference Segment translated cleanly past Target endpoint "
                f"to shift exact intersection count ({ir['k_anchor']} -> {ir['k_cf']})."
            )
        elif family == TaskFamily.CHARTS:
            ir, arts, sa, sb, pvg, rl1, bgs, rpass = generate_chart_triad(seed, difficulty, clutter, attempt)
            question = ir["question"]
            ans_type = AnswerType(ir["answer_type"])
            allowed = ["true", "false"] if ans_type == AnswerType.BOOLEAN else ["0", "1", "2", "3", "4", "5", "6"]
            summary = (
                f"Series Alpha shifted vertically across Series Beta at quarter Q{ir['q_edit'] + 1} "
                f"on the shared LEFT Y-axis ({sa['anchor']} -> {sa['counterfactual']})."
            )
        else:
            raise ValueError(f"Unsupported task family: {family}")

        report = build_verification_report(sa, sb, pvg, rl1, bgs, rpass)
        if report.all_passed:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            triad_id = f"{family.value}-{difficulty.value.lower()}-{clutter.value}-{sha256_text(seed)[:8]}"
            manifest_payload = json.dumps(
                {
                    "triad_id": triad_id,
                    "seed": seed,
                    "anchor_png": arts["anchor"].png_sha256,
                    "cf_png": arts["counterfactual"].png_sha256,
                    "inv_png": arts["style_invariant"].png_sha256,
                    "gt": sa,
                },
                sort_keys=True,
            )
            return CausalTriad(
                triad_id=triad_id,
                seed=seed,
                family=family,
                difficulty=difficulty,
                clutter=clutter,
                question=question,
                answer_type=ans_type,
                allowed_values=allowed,
                intervention_summary=summary,
                scene_ir=ir,
                anchor=arts["anchor"],
                counterfactual=arts["counterfactual"],
                style_invariant=arts["style_invariant"],
                verification=report,
                generation_ms=dt_ms,
                retries_used=attempt,
                manifest_sha256=sha256_text(manifest_payload),
            )
        last_reasons = report.failure_reasons

    raise RuntimeError(
        f"Failed to verify triad ({family.value}, {difficulty.value}, {clutter.value}, seed={seed}) "
        f"after {max_attempts} attempts: {last_reasons}"
    )


def export_triads_zip(triads: List[CausalTriad]) -> bytes:
    """Package generated triads as an RLVR-ready .zip containing dataset.jsonl, PNGs, SVGs & SHA-256 manifest."""
    buf = io.BytesIO()
    jsonl_lines: List[str] = []
    manifest_entries: List[Dict[str, object]] = []

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for triad in triads:
            base_dir = f"images/{triad.triad_id}"
            for role, art in (
                ("anchor", triad.anchor),
                ("counterfactual", triad.counterfactual),
                ("style_invariant", triad.style_invariant),
            ):
                png_bytes = base64.b64decode(art.png_b64)
                zf.writestr(f"{base_dir}/{role}.png", png_bytes)
                zf.writestr(f"{base_dir}/{role}.svg", art.svg.encode("utf-8"))

            row = {
                "triad_id": triad.triad_id,
                "seed": triad.seed,
                "family": triad.family.value,
                "difficulty": triad.difficulty.value,
                "clutter": triad.clutter.value,
                "question": triad.question,
                "answer_type": triad.answer_type.value,
                "intervention_summary": triad.intervention_summary,
                "images": {
                    "anchor": f"{base_dir}/anchor.png",
                    "counterfactual": f"{base_dir}/counterfactual.png",
                    "style_invariant": f"{base_dir}/style_invariant.png",
                },
                "ground_truth": {
                    "anchor": triad.anchor.ground_truth,
                    "counterfactual": triad.counterfactual.ground_truth,
                    "style_invariant": triad.style_invariant.ground_truth,
                },
                "verification_passed": triad.verification.all_passed,
                "manifest_sha256": triad.manifest_sha256,
            }
            jsonl_lines.append(json.dumps(row))
            manifest_entries.append(
                {
                    "triad_id": triad.triad_id,
                    "manifest_sha256": triad.manifest_sha256,
                    "anchor_png_sha256": triad.anchor.png_sha256,
                    "counterfactual_png_sha256": triad.counterfactual.png_sha256,
                    "style_invariant_png_sha256": triad.style_invariant.png_sha256,
                }
            )

        zf.writestr("dataset.jsonl", "\n".join(jsonl_lines).encode("utf-8"))
        manifest_obj = {
            "engine": "CausalSight",
            "total_triads": len(triads),
            "total_images": len(triads) * 3,
            "entries": manifest_entries,
        }
        zf.writestr("manifest_sha256.json", json.dumps(manifest_obj, indent=2).encode("utf-8"))

    buf.seek(0)
    return buf.read()

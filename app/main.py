"""FastAPI application for CausalSight — Visual Task Factory & VLM Diagnostic Engine."""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from causalsight import __version__
from causalsight.engine import export_triads_zip, generate_triad
from causalsight.eval.adapters import evaluate_triad_with_adapter, get_builtin_adapter
from causalsight.eval.audit import (
    get_audit_summary,
    get_next_blind_audit_item,
    submit_blind_audit,
)
from causalsight.eval.suite import (
    generate_heldout_triads,
    load_cached_benchmarks,
    propose_diagnostic_batch,
    run_heldout_evaluation,
    save_cached_benchmarks,
)
from causalsight.fonts import FONT_FILES, get_font_path
from causalsight.schemas import (
    CausalTriad,
    ClutterLevel,
    DifficultyTier,
    TaskFamily,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="CausalSight — Visual Task Factory",
    description="Programmatic Counterfactual & Metamorphic Triad Visual Task Factory (InnoData 2026).",
    version=__version__,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TriadGenerateReq(BaseModel):
    family: TaskFamily = TaskFamily.SCHEMATICS
    difficulty: DifficultyTier = DifficultyTier.L2
    clutter: ClutterLevel = ClutterLevel.HIGH
    seed: str = "seed-4021"


class ModelTargetReq(BaseModel):
    model_id: str
    provider: str = "offline"
    api_key: Optional[str] = None


class TriadEvalReq(BaseModel):
    family: TaskFamily = TaskFamily.SCHEMATICS
    difficulty: DifficultyTier = DifficultyTier.L2
    clutter: ClutterLevel = ClutterLevel.HIGH
    seed: str = "seed-4021"
    models: List[ModelTargetReq] = Field(
        default_factory=lambda: [
            ModelTargetReq(model_id="coarse-patch-vlm-sim", provider="offline"),
            ModelTargetReq(model_id="palette-brittle-vlm-sim", provider="offline"),
            ModelTargetReq(model_id="constant-prior-baseline", provider="offline"),
        ]
    )


class BenchmarkRunReq(BaseModel):
    model_id: str = "coarse-patch-vlm-sim"
    provider: str = "offline"
    api_key: Optional[str] = None
    limit: int = Field(default=24, ge=4, le=72)


class ProberReq(BaseModel):
    model_id: str = "coarse-patch-vlm-sim"
    count: int = Field(default=6, ge=1, le=12)
    run_tag: str = "diag-probe"


class ExportReq(BaseModel):
    specs: List[TriadGenerateReq] = Field(default_factory=list)


class BlindAuditSubmitReq(BaseModel):
    family: TaskFamily
    difficulty: DifficultyTier
    clutter: ClutterLevel
    seed: str
    human_anchor: str
    human_counterfactual: str
    human_style_twin: str
    render_defect_flag: bool = False
    auditor_id: str = "solo-author-blind"
    notes: str = ""


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    fonts_ok = all(get_font_path(k).exists() for k in FONT_FILES)
    cached = load_cached_benchmarks()
    audit = get_audit_summary()
    return {
        "status": "ok",
        "version": __version__,
        "families": [f.value for f in TaskFamily],
        "difficulties": [d.value for d in DifficultyTier],
        "bundled_fonts_ready": fonts_ok,
        "cached_benchmark_models": len(cached),
        "heldout_suite_size": 72,
        "audit_completed": audit["completed_triads"],
        "audit_total": audit["queue_total"],
    }


@app.post("/api/triad/generate", response_model=CausalTriad)
def api_generate_triad(req: TriadGenerateReq) -> CausalTriad:
    return generate_triad(req.family, req.difficulty, req.clutter, req.seed)


@app.post("/api/triad/evaluate")
async def api_evaluate_triad(req: TriadEvalReq) -> Dict[str, Any]:
    triad = generate_triad(req.family, req.difficulty, req.clutter, req.seed)
    results = []
    for target in req.models:
        adapter = get_builtin_adapter(target.model_id, target.provider, target.api_key)
        rec = await evaluate_triad_with_adapter(triad, adapter)
        results.append(rec.model_dump())
    return {"triad_id": triad.triad_id, "evaluations": results}


@app.get("/api/benchmarks")
def api_get_benchmarks() -> Dict[str, Any]:
    models = load_cached_benchmarks()
    return {"suite_id": "eval_suite_v1", "models": [m.model_dump(exclude={"records"}) for m in models]}


@app.post("/api/benchmarks/run")
async def api_run_benchmark(req: BenchmarkRunReq) -> Dict[str, Any]:
    adapter = get_builtin_adapter(req.model_id, req.provider, req.api_key)
    summary = await run_heldout_evaluation(adapter=adapter, limit=req.limit, include_records=False)

    # Merge into cached benchmarks cleanly if running full 72-triad suite
    if req.limit == 72:
        existing = [m for m in load_cached_benchmarks() if m.model_id != summary.model_id]
        existing.append(summary)
        save_cached_benchmarks(existing)
    return summary.model_dump()


@app.post("/api/prober/generate")
def api_run_prober(req: ProberReq) -> Dict[str, Any]:
    cached = load_cached_benchmarks()
    summary = next((m for m in cached if m.model_id == req.model_id), None)
    if summary is None:
        if not cached:
            raise HTTPException(status_code=404, detail="No cached benchmark summaries found.")
        summary = cached[0]
    targets_meta, triads = propose_diagnostic_batch(summary, count=req.count, run_tag=req.run_tag)
    return {
        "source_model": summary.model_id,
        "targeted_specs": targets_meta,
        "triads": [
            {
                "triad_id": t.triad_id,
                "seed": t.seed,
                "family": t.family.value,
                "difficulty": t.difficulty.value,
                "clutter": t.clutter.value,
                "question": t.question,
                "ground_truth": {
                    "anchor": t.anchor.ground_truth,
                    "counterfactual": t.counterfactual.ground_truth,
                    "style_invariant": t.style_invariant.ground_truth,
                },
                "all_gates_passed": t.verification.all_passed,
                "generation_ms": t.generation_ms,
                "anchor_png_b64": t.anchor.png_b64,
                "cf_png_b64": t.counterfactual.png_b64,
            }
            for t in triads
        ],
    }


@app.post("/api/export/zip")
def api_export_zip(req: ExportReq) -> Response:
    if req.specs:
        triads = [generate_triad(s.family, s.difficulty, s.clutter, s.seed) for s in req.specs]
    else:
        # Export a balanced 12-triad sample across all families & difficulties
        triads = generate_heldout_triads(limit=12)
    zip_bytes = export_triads_zip(triads)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="causalsight_triads_bundle.zip"'},
    )


@app.get("/api/audit/next")
def api_audit_next() -> Dict[str, Any]:
    item = get_next_blind_audit_item()
    summary = get_audit_summary()
    return {"next_item": item, "summary": summary}


@app.post("/api/audit/submit")
def api_audit_submit(req: BlindAuditSubmitReq) -> Dict[str, Any]:
    entry = submit_blind_audit(
        family=req.family,
        difficulty=req.difficulty,
        clutter=req.clutter,
        seed=req.seed,
        human_anchor=req.human_anchor,
        human_counterfactual=req.human_counterfactual,
        human_style_twin=req.human_style_twin,
        render_defect_flag=req.render_defect_flag,
        auditor_id=req.auditor_id,
        notes=req.notes,
    )
    return {"submitted": entry.model_dump(), "summary": get_audit_summary()}


@app.get("/api/audit/summary")
def api_audit_summary() -> Dict[str, Any]:
    return get_audit_summary()

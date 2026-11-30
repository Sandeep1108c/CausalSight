"""Comprehensive pytest verification suite for CausalSight.

Covers:
1. Seed reproducibility & SHA-256 bit-determinism across all 3 families
2. Full 72-triad eval_suite_v1 gate verification (Dual Solvers, SVG Parse-Back, 512px Margin, IoU=0, ROI, Raster)
3. Balanced answer distributions across eval_suite_v1
4. Broken-render mutation tests proving Gates 1-3 & Solver C catch injected defects
5. Deterministic Answer Normalizer & 8-state outcome metrics (Constant Collapse & Style Fragility)
6. FastAPI endpoint integration & Blind Human Audit Ground-Truth hiding check
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import zipfile

from fastapi.testclient import TestClient

from app.main import app
from causalsight.engine import export_triads_zip, generate_triad
from causalsight.eval.adapters import (
    CoarsePatchVisionBaseline,
    ConstantPriorBaseline,
    PaletteBrittleVisionBaseline,
)
from causalsight.eval.metrics import classify_triad_outcome
from causalsight.eval.normalizer import normalize_answer
from causalsight.eval.suite import generate_heldout_triads, propose_diagnostic_batch, run_heldout_evaluation
from causalsight.fonts import rasterize_svg_to_png_bytes
from causalsight.schemas import (
    AnswerType,
    BBox,
    ClutterLevel,
    DifficultyTier,
    PerVariantGateResult,
    TaskFamily,
)
from causalsight.verification.gates import (
    build_verification_report,
    check_collisions_and_clipping,
    compute_roi_delta_and_bg_sim,
    raster_wire_connectivity_check,
    verify_svg_parseback,
)


def test_deterministic_seed_replay() -> None:
    for fam in TaskFamily:
        t1 = generate_triad(fam, DifficultyTier.L2, ClutterLevel.HIGH, "repro-seed-42")
        t2 = generate_triad(fam, DifficultyTier.L2, ClutterLevel.HIGH, "repro-seed-42")
        assert t1.manifest_sha256 == t2.manifest_sha256
        assert t1.anchor.png_sha256 == t2.anchor.png_sha256
        assert t1.counterfactual.png_sha256 == t2.counterfactual.png_sha256
        assert t1.style_invariant.png_sha256 == t2.style_invariant.png_sha256


def test_eval_suite_72_all_gates_and_balance() -> None:
    triads = generate_heldout_triads(limit=72)
    assert len(triads) == 72

    bool_true = 0
    bool_total = 0
    geom_counts = set()
    for t in triads:
        assert t.verification.all_passed, f"{t.triad_id} failed: {t.verification.failure_reasons}"
        assert t.anchor.ground_truth != t.counterfactual.ground_truth
        assert t.anchor.ground_truth == t.style_invariant.ground_truth
        if t.answer_type == AnswerType.BOOLEAN:
            bool_total += 1
            if t.anchor.ground_truth is True:
                bool_true += 1
        elif t.family == TaskFamily.GEOMETRY:
            geom_counts.add(t.anchor.ground_truth)

    assert bool_total >= 24
    ratio = bool_true / bool_total
    assert 0.35 <= ratio <= 0.65, f"Unbalanced boolean distribution: {ratio}"
    assert {1, 2, 3, 4}.issubset(geom_counts)


def test_broken_render_mutation_rejections() -> None:
    # Mutation 1: Overlapping BBoxes -> Gate 2 must catch collision
    col, clip, _ = check_collisions_and_clipping(
        [
            BBox(x=100, y=100, w=80, h=30, label="lbl_a", kind="text"),
            BBox(x=150, y=110, w=80, h=30, label="lbl_b", kind="legend"),
        ]
    )
    assert col == 1
    assert clip == 0

    # Mutation 2: Clipped near edge -> Gate 2 must catch clip
    col2, clip2, _ = check_collisions_and_clipping(
        [BBox(x=4, y=200, w=80, h=30, label="edge_lbl", kind="text")]
    )
    assert clip2 == 1

    # Mutation 3: Identical PNG for Anchor & Counterfactual -> Gate 3 ROI must reject
    t = generate_triad(TaskFamily.SCHEMATICS, DifficultyTier.L1, ClutterLevel.LOW, "mut-seed-1")
    png = base64.b64decode(t.anchor.png_b64)
    l1, bg_sim, roi_ok = compute_roi_delta_and_bg_sim(png, png, t.anchor.roi_box)
    assert l1 == 0.0
    assert roi_ok is False

    # Mutation 4: Corrupted SVG missing element -> Solver C parse-back must reject
    corrupt_svg = t.anchor.svg.replace('data-cs-role="terminal_omega"', 'data-cs-role="corrupted"')
    ok_svg, _ = verify_svg_parseback(corrupt_svg, {"terminal_omega": 1})
    assert ok_svg is False

    # Mutation 5: Narrow < 6px 512px margin -> Gate 1 must reject in VerificationReport
    bad_pv = PerVariantGateResult(
        role="anchor",
        svg_parseback_ok=True,
        svg_parseback_detail="ok",
        margin_512px_min=3.2,
        margin_pass=False,
        collision_count=0,
        clip_count=0,
        collision_pass=True,
        raster_check_ok=True,
        raster_detail="ok",
    )
    ok_rep = t.verification.per_variant
    rep = build_verification_report(
        t.verification.solver_a_answers,
        t.verification.solver_b_answers,
        {"anchor": bad_pv, "counterfactual": ok_rep["counterfactual"], "style_invariant": ok_rep["style_invariant"]},
        t.verification.roi_delta_l1,
        t.verification.background_similarity,
        True,
    )
    assert rep.all_passed is False

    # Mutation 6: Solid wire blanked out in PNG -> Orthogonal Raster BFS must fail when expected=True
    blank_png = rasterize_svg_to_png_bytes('<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024"><rect width="1024" height="1024" fill="#FAF9F6"/></svg>')
    bfs_ok, _ = raster_wire_connectivity_check(blank_png, (24, 24, 27), (135, 320), (890, 700), expected_connected=True)
    assert bfs_ok is False


def test_answer_normalizer_and_8state_taxonomy() -> None:
    assert normalize_answer('{"answer": true}', AnswerType.BOOLEAN) == (True, True)
    assert normalize_answer("```json\n{\"answer\": \"FALSE\"}\n```", AnswerType.BOOLEAN) == (False, True)
    assert normalize_answer("Yes, they are connected.", AnswerType.BOOLEAN) == (True, True)
    assert normalize_answer("Final Answer: 3 intersections", AnswerType.INTEGER) == (3, True)
    assert normalize_answer("three", AnswerType.INTEGER) == (3, True)
    assert normalize_answer("ambiguous nonsense", AnswerType.INTEGER) == (None, False)

    assert classify_triad_outcome(True, True, True) == "TRIAD_PASS"
    assert classify_triad_outcome(True, False, True) == "VISUAL_INSENSITIVITY"
    assert classify_triad_outcome(True, False, False) == "VISUAL_INSENSITIVITY"
    assert classify_triad_outcome(True, True, False) == "STYLE_FRAGILITY"
    assert classify_triad_outcome(False, True, False) == "ASYMMETRIC_FLIP"
    assert classify_triad_outcome(False, False, True) == "CORE_PERCEPTION_FAIL"


def test_offline_baselines_constant_collapse_and_style_fragility() -> None:
    triads = generate_heldout_triads(limit=24)

    const_summary = asyncio.run(run_heldout_evaluation(ConstantPriorBaseline(), triads=triads))
    assert const_summary.pair_accuracy == 0.0
    assert const_summary.triad_accuracy == 0.0
    assert const_summary.sticky_same_prediction_rate == 1.0
    assert const_summary.constant_collapse_flag is True

    brittle_summary = asyncio.run(run_heldout_evaluation(PaletteBrittleVisionBaseline(), triads=triads))
    assert brittle_summary.pair_accuracy > 0.70
    assert brittle_summary.outcome_counts["STYLE_FRAGILITY"] > 0

    coarse_summary = asyncio.run(run_heldout_evaluation(CoarsePatchVisionBaseline(), triads=triads))
    assert coarse_summary.by_difficulty["L1"]["triad_accuracy"] >= coarse_summary.by_difficulty["L4"]["triad_accuracy"]

    meta, diag_triads = propose_diagnostic_batch(coarse_summary, count=4, run_tag="pytest")
    assert len(diag_triads) == 4
    assert all(d.verification.all_passed for d in diag_triads)
    assert meta[0]["seed"].startswith("prober-pytest")


def test_export_zip_contains_valid_jsonl_and_images() -> None:
    triad = generate_triad(TaskFamily.CHARTS, DifficultyTier.L3, ClutterLevel.HIGH, "zip-seed-99")
    raw_zip = export_triads_zip([triad])
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        names = set(zf.namelist())
        assert "dataset.jsonl" in names
        assert "manifest_sha256.json" in names
        assert f"images/{triad.triad_id}/anchor.png" in names
        assert f"images/{triad.triad_id}/counterfactual.png" in names
        assert f"images/{triad.triad_id}/style_invariant.png" in names
        row = json.loads(zf.read("dataset.jsonl").decode("utf-8").strip())
        assert row["manifest_sha256"] == triad.manifest_sha256


def test_fastapi_endpoints_and_blind_audit_hiding() -> None:
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["bundled_fonts_ready"] is True

    g = client.post(
        "/api/triad/generate",
        json={"family": "schematics", "difficulty": "L2", "clutter": "high", "seed": "api-seed-1"},
    )
    assert g.status_code == 200
    assert g.json()["verification"]["all_passed"] is True

    ev = client.post(
        "/api/triad/evaluate",
        json={"family": "geometry", "difficulty": "L1", "clutter": "low", "seed": "api-seed-2"},
    )
    assert ev.status_code == 200
    assert len(ev.json()["evaluations"]) == 3

    aud = client.get("/api/audit/next")
    assert aud.status_code == 200
    next_item = aud.json()["next_item"]
    if next_item is not None:
        assert "ground_truth" not in json.dumps(next_item)
        assert "gt_anchor" not in next_item


def test_cli_verify_and_export(tmp_path) -> None:
    from causalsight.cli import main as cli_main

    assert cli_main(["verify", "--limit", "6"]) == 0
    zip_dest = tmp_path / "cli_bundle.zip"
    assert cli_main(["export", "--limit", "3", "--out", str(zip_dest)]) == 0
    assert zip_dest.exists() and zip_dest.stat().st_size > 10000


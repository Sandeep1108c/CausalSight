"""Command-line interface for CausalSight (generate, verify, benchmark, export, audit)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import pathlib
import statistics
import sys

from causalsight.engine import export_triads_zip, generate_triad
from causalsight.eval.adapters import (
    CoarsePatchVisionBaseline,
    ConstantPriorBaseline,
    GeminiAdapter,
    PaletteBrittleVisionBaseline,
)
from causalsight.eval.audit import get_audit_summary
from causalsight.eval.suite import (
    generate_heldout_triads,
    run_heldout_evaluation,
    save_cached_benchmarks,
)
from causalsight.schemas import ClutterLevel, DifficultyTier, TaskFamily


def cmd_generate(args: argparse.Namespace) -> int:
    triad = generate_triad(
        TaskFamily(args.family),
        DifficultyTier(args.difficulty),
        ClutterLevel(args.clutter),
        args.seed,
    )
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for role, art in (
        ("anchor", triad.anchor),
        ("counterfactual", triad.counterfactual),
        ("style_invariant", triad.style_invariant),
    ):
        (out_dir / f"{triad.triad_id}_{role}.png").write_bytes(base64.b64decode(art.png_b64))
        (out_dir / f"{triad.triad_id}_{role}.svg").write_text(art.svg, encoding="utf-8")

    meta = {
        "triad_id": triad.triad_id,
        "seed": triad.seed,
        "family": triad.family.value,
        "difficulty": triad.difficulty.value,
        "clutter": triad.clutter.value,
        "question": triad.question,
        "ground_truth": {
            "anchor": triad.anchor.ground_truth,
            "counterfactual": triad.counterfactual.ground_truth,
            "style_invariant": triad.style_invariant.ground_truth,
        },
        "verification": triad.verification.model_dump(),
        "generation_ms": triad.generation_ms,
        "manifest_sha256": triad.manifest_sha256,
    }
    (out_dir / f"{triad.triad_id}_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated {triad.triad_id} -> {out_dir} (all_passed={triad.verification.all_passed}, {triad.generation_ms:.1f}ms)")
    return 0 if triad.verification.all_passed else 1


def cmd_verify(args: argparse.Namespace) -> int:
    triads = generate_heldout_triads(limit=args.limit)
    passed = sum(1 for t in triads if t.verification.all_passed)
    lat = [t.generation_ms for t in triads]
    print(
        f"Verified {passed}/{len(triads)} held-out triads "
        f"({len(triads) * 3} images) | median={statistics.median(lat):.1f}ms | "
        f"mean={statistics.mean(lat):.1f}ms | max={max(lat):.1f}ms"
    )
    return 0 if passed == len(triads) else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    triads = generate_heldout_triads(limit=args.limit)
    adapters = []
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    for m in args.models:
        if m == "coarse-patch-vlm-sim":
            adapters.append(CoarsePatchVisionBaseline())
        elif m == "palette-brittle-vlm-sim":
            adapters.append(PaletteBrittleVisionBaseline())
        elif m == "constant-prior-baseline":
            adapters.append(ConstantPriorBaseline())
        elif m.startswith("gemini"):
            if not api_key:
                print(f"Skipping {m}: GEMINI_API_KEY not set in environment", file=sys.stderr)
                continue
            adapters.append(GeminiAdapter(model_id=m, api_key=api_key))

    async def _run() -> None:
        summaries = []
        for ad in adapters:
            s = await run_heldout_evaluation(ad, triads=triads, include_records=False)
            summaries.append(s)
            print(
                f"{s.model_id:26s} | Single={s.single_image_accuracy*100:5.1f}% | "
                f"Pair={s.pair_accuracy*100:5.1f}% | Triad={s.triad_accuracy*100:5.1f}% | "
                f"Sticky={s.sticky_same_prediction_rate*100:5.1f}% | Kappa={s.cohens_kappa_anchor:5.3f}"
            )
        if args.save and summaries:
            save_cached_benchmarks(summaries)
            print("Saved benchmark summaries to data/benchmarks/eval_suite_v1_results.json")

    asyncio.run(_run())
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    triads = generate_heldout_triads(limit=args.limit)
    raw = export_triads_zip(triads)
    out_path = pathlib.Path(args.out)
    out_path.write_bytes(raw)
    print(f"Exported {len(triads)} triads ({len(triads)*3} images) -> {out_path} ({len(raw)} bytes)")
    return 0


def cmd_audit_summary(_args: argparse.Namespace) -> int:
    print(json.dumps(get_audit_summary(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="causalsight", description="CausalSight Visual Task Factory CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pg = sub.add_parser("generate", help="Generate and verify a single 3-image Causal Triad")
    pg.add_argument("--family", default="schematics", choices=[f.value for f in TaskFamily])
    pg.add_argument("--difficulty", default="L2", choices=[d.value for d in DifficultyTier])
    pg.add_argument("--clutter", default="high", choices=[c.value for c in ClutterLevel])
    pg.add_argument("--seed", default="seed-4021")
    pg.add_argument("--out", default="data/cli_output")
    pg.set_defaults(func=cmd_generate)

    pv = sub.add_parser("verify", help="Verify stratified held-out triads across all 4 gates")
    pv.add_argument("--limit", type=int, default=72)
    pv.set_defaults(func=cmd_verify)

    pb = sub.add_parser("benchmark", help="Evaluate models on held-out eval_suite_v1")
    pb.add_argument(
        "--models",
        nargs="+",
        default=["coarse-patch-vlm-sim", "palette-brittle-vlm-sim", "constant-prior-baseline"],
    )
    pb.add_argument("--limit", type=int, default=72)
    pb.add_argument("--save", action="store_true")
    pb.set_defaults(func=cmd_benchmark)

    pe = sub.add_parser("export", help="Export verified triads into an RLVR ZIP + JSONL bundle")
    pe.add_argument("--limit", type=int, default=12)
    pe.add_argument("--out", default="causalsight_bundle.zip")
    pe.set_defaults(func=cmd_export)

    pa = sub.add_parser("audit-summary", help="Print blind human audit summary JSON")
    pa.set_defaults(func=cmd_audit_summary)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Execute held-out benchmark (`eval_suite_v1`): 72 triads offline + 24-triad stratified live Gemini."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import statistics
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from causalsight.eval.adapters import (
    CoarsePatchVisionBaseline,
    ConstantPriorBaseline,
    GeminiAdapter,
    PaletteBrittleVisionBaseline,
)
from causalsight.eval.suite import (
    generate_heldout_triads,
    run_heldout_evaluation,
    save_cached_benchmarks,
)


def _stratified_24_subset(all_72):
    """Select 24 perfectly balanced triads (3 families x 4 tiers x 2 triads: 1 low + 1 high clutter)."""
    # generate_heldout_triads produces blocks of 6 per (family, tier): indices [0,1,2]=LOW, [3,4,5]=HIGH
    subset = []
    for base in range(0, len(all_72), 6):
        subset.append(all_72[base])      # r0 low
        subset.append(all_72[base + 4])  # r1 high (flipped parity)
    return subset


async def _eval_live(adapter: GeminiAdapter, triads_24):
    print(f"Starting live evaluation: {adapter.model_id} across {len(triads_24)} triads ({len(triads_24)*3} isolated images)...", flush=True)
    summary = await run_heldout_evaluation(
        adapter,
        triads=triads_24,
        include_records=True,
        concurrency=1,  # Strict RPM pacing inside adapter
    )
    err_cnt = 0
    failures = []
    for rec in summary.records:
        for pred in rec.predictions.values():
            if pred.error:
                err_cnt += 1
        if not rec.triad_correct:
            failures.append(
                {
                    "model_id": rec.model_id,
                    "triad_id": rec.triad_id,
                    "seed": rec.seed,
                    "family": rec.family.value,
                    "difficulty": rec.difficulty.value,
                    "clutter": rec.clutter.value,
                    "question": rec.question,
                    "ground_truth": rec.ground_truth,
                    "predictions": {
                        k: {
                            "parsed_answer": v.parsed_answer,
                            "correct": v.correct,
                            "error": v.error,
                        }
                        for k, v in rec.predictions.items()
                    },
                    "outcome_bucket": rec.outcome_bucket,
                    "same_answer_sticky": rec.same_answer_sticky,
                }
            )
    summary.records = []
    print(
        f"[{summary.model_id}] Errors={err_cnt}/{summary.total_images} | "
        f"Single={summary.single_image_accuracy:.3f} | Pair={summary.pair_accuracy:.3f} | "
        f"Triad={summary.triad_accuracy:.3f} | Sticky={summary.sticky_same_prediction_rate:.3f} | "
        f"Kappa={summary.cohens_kappa_anchor:.3f} | "
        f"L1->L4={[summary.by_difficulty[t]['triad_accuracy'] for t in ['L1','L2','L3','L4']]}",
        flush=True,
    )
    return summary, err_cnt, failures


async def main() -> None:
    print("Generating 72-triad (216-image) fixed held-out benchmark suite...", flush=True)
    triads_72 = generate_heldout_triads(limit=72)
    latencies = [t.generation_ms for t in triads_72]
    all_ok = sum(1 for t in triads_72 if t.verification.all_passed)
    print(
        f"Verified {all_ok}/{len(triads_72)} triads | "
        f"median={statistics.median(latencies):.1f} ms | "
        f"mean={statistics.mean(latencies):.1f} ms | "
        f"max={max(latencies):.1f} ms",
        flush=True,
    )

    summaries = []
    live_failures = []

    gem_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gem_key:
        triads_24 = _stratified_24_subset(triads_72)
        live_adapters = [
            GeminiAdapter(model_id="gemini-3.5-flash-lite", api_key=gem_key, min_interval_s=4.4),
            GeminiAdapter(model_id="gemini-3.1-flash-lite", api_key=gem_key, min_interval_s=4.4),
        ]
        live_results = await asyncio.gather(*[_eval_live(ad, triads_24) for ad in live_adapters])
        for summary, err_cnt, fails in live_results:
            if err_cnt == 0:
                summaries.append(summary)
                live_failures.extend(fails)
            else:
                print(f"WARNING: Excluded {summary.model_id} due to {err_cnt} API errors.", flush=True)

    for ad in [
        CoarsePatchVisionBaseline(),
        PaletteBrittleVisionBaseline(),
        ConstantPriorBaseline(),
    ]:
        s = await run_heldout_evaluation(ad, triads=triads_72, include_records=False)
        summaries.append(s)
        print(
            f"[{s.model_id}] Single={s.single_image_accuracy:.3f} | "
            f"Pair={s.pair_accuracy:.3f} | Triad={s.triad_accuracy:.3f} | "
            f"Sticky={s.sticky_same_prediction_rate:.3f} | Kappa={s.cohens_kappa_anchor:.3f} | "
            f"L1->L4={[s.by_difficulty[t]['triad_accuracy'] for t in ['L1','L2','L3','L4']]}",
            flush=True,
        )

    save_cached_benchmarks(summaries)

    if live_failures:
        fail_path = REPO_ROOT / "data" / "benchmarks" / "live_vlm_failure_cases.json"
        fail_path.write_text(json.dumps(live_failures, indent=2), encoding="utf-8")
        print(f"Saved {len(live_failures)} live VLM failure cases to {fail_path}", flush=True)

    sample_dir = REPO_ROOT / "data" / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    jsonl_rows = []
    for t in triads_72[:6]:
        jsonl_rows.append(
            json.dumps(
                {
                    "triad_id": t.triad_id,
                    "family": t.family.value,
                    "difficulty": t.difficulty.value,
                    "clutter": t.clutter.value,
                    "seed": t.seed,
                    "question": t.question,
                    "ground_truth": {
                        "anchor": t.anchor.ground_truth,
                        "counterfactual": t.counterfactual.ground_truth,
                        "style_invariant": t.style_invariant.ground_truth,
                    },
                    "generation_ms": t.generation_ms,
                    "manifest_sha256": t.manifest_sha256,
                }
            )
        )
    (sample_dir / "sample_triads.jsonl").write_text("\n".join(jsonl_rows), encoding="utf-8")
    print("Saved data/benchmarks/eval_suite_v1_results.json and data/samples/sample_triads.jsonl", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

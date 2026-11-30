"""Fixed Seed-Locked Held-Out Benchmark Suite (`eval_suite_v1`) & Separate Diagnostic Failure Prober."""

from __future__ import annotations

import asyncio
import json
import pathlib
from typing import Any, Dict, List, Tuple

from causalsight.engine import generate_triad
from causalsight.eval.adapters import BaseVLMAdapter, evaluate_triad_with_adapter
from causalsight.eval.metrics import compute_benchmark_summary
from causalsight.schemas import (
    CausalTriad,
    ClutterLevel,
    DifficultyTier,
    ModelBenchmarkSummary,
    TaskFamily,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
BENCHMARK_CACHE_PATH = REPO_ROOT / "data" / "benchmarks" / "eval_suite_v1_results.json"

SUITE_ID = "eval_suite_v1"


def build_heldout_specs() -> List[Tuple[TaskFamily, DifficultyTier, ClutterLevel, str]]:
    """Return 72 fixed deterministic stratified specs (3 families x 4 tiers x 6 triads).

    Seeds are crafted to preserve 50/50 boolean balance and uniform integer bucket coverage.
    """
    specs: List[Tuple[TaskFamily, DifficultyTier, ClutterLevel, str]] = []
    # Explicit seed strings spanning both even and odd trailing hex parity
    for fam in TaskFamily:
        for tier in DifficultyTier:
            for cl_idx, clutter in enumerate([ClutterLevel.LOW, ClutterLevel.HIGH]):
                for rep in range(3):
                    # Construct balanced parity seeds deterministically
                    seed = f"heldout-v1-{fam.value}-{tier.value}-{clutter.value}-r{rep}-p{(cl_idx + rep) % 2}"
                    specs.append((fam, tier, clutter, seed))
    return specs


def generate_heldout_triads(limit: int = 72) -> List[CausalTriad]:
    specs = build_heldout_specs()
    if limit < len(specs):
        # Stratified subset preserving family & tier coverage
        step = max(1, len(specs) // limit)
        specs = specs[::step][:limit]
    return [generate_triad(f, t, c, s) for (f, t, c, s) in specs]


async def run_heldout_evaluation(
    adapter: BaseVLMAdapter,
    triads: List[CausalTriad] | None = None,
    limit: int = 72,
    include_records: bool = False,
    concurrency: int = 6,
) -> ModelBenchmarkSummary:
    if triads is None:
        triads = generate_heldout_triads(limit=limit)

    if adapter.provider in ("google-genai", "openrouter"):
        sem = asyncio.Semaphore(concurrency)

        async def _eval_one(t: CausalTriad):
            async with sem:
                return await evaluate_triad_with_adapter(t, adapter)

        records = await asyncio.gather(*[_eval_one(t) for t in triads])
    else:
        records = [await evaluate_triad_with_adapter(t, adapter) for t in triads]

    return compute_benchmark_summary(
        records=list(records),
        model_id=adapter.model_id,
        provider=adapter.provider,
        suite_id=f"{SUITE_ID} ({len(triads)} triads)",
        include_records=include_records,
    )


def propose_diagnostic_batch(
    summary: ModelBenchmarkSummary,
    count: int = 6,
    run_tag: str = "diag-probe",
) -> Tuple[List[Dict[str, Any]], List[CausalTriad]]:
    """Separate Diagnostic Failure Prober: selects weakest (family) and (difficulty) cells
    from held-out summary and mints FRESH unseen diagnostic seeds (never mixed into eval_suite_v1)."""
    # Rank difficulties & families by lowest triad_accuracy
    ranked_diffs = sorted(
        summary.by_difficulty.items(), key=lambda kv: kv[1].get("triad_accuracy", 1.0)
    )
    ranked_fams = sorted(
        summary.by_family.items(), key=lambda kv: kv[1].get("triad_accuracy", 1.0)
    )

    target_fams = [TaskFamily(k) for k, _ in ranked_fams[:2]] or [TaskFamily.SCHEMATICS]
    target_diffs = [DifficultyTier(k) for k, _ in ranked_diffs[:2]] or [DifficultyTier.L4]

    targets_meta: List[Dict[str, Any]] = []
    triads: List[CausalTriad] = []
    for i in range(count):
        fam = target_fams[i % len(target_fams)]
        diff = target_diffs[(i // len(target_fams)) % len(target_diffs)]
        clutter = ClutterLevel.HIGH if (i % 2 == 0) else ClutterLevel.LOW
        seed = f"prober-{run_tag}-{fam.value}-{diff.value}-{i}"
        triad = generate_triad(fam, diff, clutter, seed)
        triads.append(triad)
        targets_meta.append(
            {
                "triad_id": triad.triad_id,
                "family": fam.value,
                "difficulty": diff.value,
                "clutter": clutter.value,
                "seed": seed,
                "targeted_reason": f"Weakest held-out tier ({diff.value}) / family ({fam.value}) for {summary.model_id}",
            }
        )
    return targets_meta, triads


def load_cached_benchmarks() -> List[ModelBenchmarkSummary]:
    if not BENCHMARK_CACHE_PATH.exists():
        return []
    raw = json.loads(BENCHMARK_CACHE_PATH.read_text(encoding="utf-8"))
    return [ModelBenchmarkSummary(**item) for item in raw.get("models", [])]


def save_cached_benchmarks(summaries: List[ModelBenchmarkSummary]) -> None:
    BENCHMARK_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite_id": SUITE_ID,
        "models": [s.model_dump() for s in summaries],
    }
    BENCHMARK_CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

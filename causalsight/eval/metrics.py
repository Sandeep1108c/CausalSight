"""Chance-Corrected 8-State Triad Outcome Classification & Summary Metrics."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Literal

from causalsight.schemas import (
    ModelBenchmarkSummary,
    TriadEvalRecord,
)

OUTCOME_BUCKETS = [
    "TRIAD_PASS",
    "VISUAL_INSENSITIVITY",
    "STYLE_FRAGILITY",
    "ASYMMETRIC_FLIP",
    "CORE_PERCEPTION_FAIL",
]


def classify_triad_outcome(
    a_ok: bool, cf_ok: bool, inv_ok: bool
) -> Literal[
    "TRIAD_PASS",
    "VISUAL_INSENSITIVITY",
    "STYLE_FRAGILITY",
    "ASYMMETRIC_FLIP",
    "CORE_PERCEPTION_FAIL",
]:
    """Complete mapping of all 2^3 = 8 binary triad outcomes."""
    if a_ok and cf_ok and inv_ok:
        return "TRIAD_PASS"
    if a_ok and not cf_ok:
        return "VISUAL_INSENSITIVITY"
    if a_ok and cf_ok and not inv_ok:
        return "STYLE_FRAGILITY"
    if not a_ok and cf_ok:
        return "ASYMMETRIC_FLIP"
    return "CORE_PERCEPTION_FAIL"


def _cohens_kappa_from_labels(y_true: List[str], y_pred: List[str]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    labels = sorted(set(y_true) | set(y_pred))
    p_o = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    p_e = 0.0
    for lbl in labels:
        p_t = sum(1 for t in y_true if t == lbl) / n
        p_p = sum(1 for p in y_pred if p == lbl) / n
        p_e += p_t * p_p
    if p_e >= 0.999999:
        return 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def _group_metrics(records: List[TriadEvalRecord]) -> Dict[str, float]:
    n = len(records)
    if n == 0:
        return {}
    single_hits = sum(
        int(r.predictions["anchor"].correct)
        + int(r.predictions["counterfactual"].correct)
        + int(r.predictions["style_invariant"].correct)
        for r in records
    )
    return {
        "count": float(n),
        "single_image_accuracy": round(single_hits / (3 * n), 4),
        "anchor_accuracy": round(sum(int(r.predictions["anchor"].correct) for r in records) / n, 4),
        "counterfactual_accuracy": round(sum(int(r.predictions["counterfactual"].correct) for r in records) / n, 4),
        "style_twin_accuracy": round(sum(int(r.predictions["style_invariant"].correct) for r in records) / n, 4),
        "pair_accuracy": round(sum(int(r.pair_correct) for r in records) / n, 4),
        "triad_accuracy": round(sum(int(r.triad_correct) for r in records) / n, 4),
        "sticky_same_prediction_rate": round(sum(int(r.same_answer_sticky) for r in records) / n, 4),
        "invariance_consistency_rate": round(sum(int(r.invariance_consistent) for r in records) / n, 4),
    }


def compute_benchmark_summary(
    records: List[TriadEvalRecord],
    model_id: str,
    provider: str,
    suite_id: str,
    include_records: bool = True,
) -> ModelBenchmarkSummary:
    n = len(records)
    overall = _group_metrics(records)
    outcome_counts = {k: 0 for k in OUTCOME_BUCKETS}
    for r in records:
        outcome_counts[r.outcome_bucket] += 1

    y_true = [str(r.ground_truth["anchor"]).lower() for r in records]
    y_pred = [
        str(r.predictions["anchor"].parsed_answer).lower()
        if r.predictions["anchor"].parse_ok
        else "__UNPARSED__"
        for r in records
    ]
    kappa = _cohens_kappa_from_labels(y_true, y_pred)

    by_fam_raw: Dict[str, List[TriadEvalRecord]] = defaultdict(list)
    by_diff_raw: Dict[str, List[TriadEvalRecord]] = defaultdict(list)
    for r in records:
        by_fam_raw[r.family.value].append(r)
        by_diff_raw[r.difficulty.value].append(r)

    by_family = {k: _group_metrics(v) for k, v in sorted(by_fam_raw.items())}
    by_difficulty = {
        k: _group_metrics(by_diff_raw[k])
        for k in ["L1", "L2", "L3", "L4"]
        if k in by_diff_raw
    }

    sticky = overall.get("sticky_same_prediction_rate", 0.0)
    pair_acc = overall.get("pair_accuracy", 0.0)
    collapse = (n >= 4) and (sticky >= 0.85) and (pair_acc <= 0.15)

    return ModelBenchmarkSummary(
        model_id=model_id,
        provider=provider,
        suite_id=suite_id,
        evaluated_at=datetime.now(timezone.utc).isoformat(),
        total_triads=n,
        total_images=n * 3,
        single_image_accuracy=overall.get("single_image_accuracy", 0.0),
        anchor_accuracy=overall.get("anchor_accuracy", 0.0),
        counterfactual_accuracy=overall.get("counterfactual_accuracy", 0.0),
        style_twin_accuracy=overall.get("style_twin_accuracy", 0.0),
        pair_accuracy=pair_acc,
        triad_accuracy=overall.get("triad_accuracy", 0.0),
        sticky_same_prediction_rate=sticky,
        invariance_consistency_rate=overall.get("invariance_consistency_rate", 0.0),
        cohens_kappa_anchor=kappa,
        constant_collapse_flag=collapse,
        outcome_counts=outcome_counts,
        by_family=by_family,
        by_difficulty=by_difficulty,
        records=records if include_records else [],
    )

"""Blind Human Audit Protocol (Hides Ground Truth Until Submitted, Logs CSV)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import pathlib
from typing import Any, Dict, List, Optional

from causalsight.engine import generate_triad
from causalsight.eval.normalizer import normalize_answer
from causalsight.schemas import (
    BlindAuditEntry,
    CausalTriad,
    ClutterLevel,
    DifficultyTier,
    TaskFamily,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
AUDIT_CSV_PATH = REPO_ROOT / "validation" / "human_audit_100.csv"
AUDIT_QUEUE_PATH = REPO_ROOT / "validation" / "audit_queue_100.json"

CSV_COLUMNS = [
    "triad_id",
    "seed",
    "family",
    "difficulty",
    "clutter",
    "auditor_id",
    "human_anchor",
    "human_counterfactual",
    "human_style_twin",
    "gt_anchor",
    "gt_counterfactual",
    "gt_style_twin",
    "anchor_match",
    "counterfactual_match",
    "style_match",
    "triad_match",
    "render_defect_flag",
    "notes",
    "timestamp",
]


def ensure_audit_queue_100() -> List[Dict[str, str]]:
    """Build or load a fixed 100-triad stratified blind human audit queue."""
    if AUDIT_QUEUE_PATH.exists():
        return json.loads(AUDIT_QUEUE_PATH.read_text(encoding="utf-8"))

    queue: List[Dict[str, str]] = []
    idx = 0
    families = [TaskFamily.SCHEMATICS, TaskFamily.GEOMETRY, TaskFamily.CHARTS]
    tiers = [DifficultyTier.L1, DifficultyTier.L2, DifficultyTier.L3, DifficultyTier.L4]
    while len(queue) < 100:
        fam = families[idx % 3]
        tier = tiers[(idx // 3) % 4]
        clutter = ClutterLevel.HIGH if (idx % 2 == 1) else ClutterLevel.LOW
        seed = f"audit100-{fam.value}-{tier.value}-{clutter.value}-n{idx:03d}"
        queue.append(
            {
                "index": str(idx),
                "family": fam.value,
                "difficulty": tier.value,
                "clutter": clutter.value,
                "seed": seed,
            }
        )
        idx += 1

    AUDIT_QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_QUEUE_PATH.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    return queue


def read_audit_entries() -> List[BlindAuditEntry]:
    if not AUDIT_CSV_PATH.exists():
        return []
    entries: List[BlindAuditEntry] = []
    with AUDIT_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(
                BlindAuditEntry(
                    triad_id=row["triad_id"],
                    seed=row["seed"],
                    family=row["family"],
                    difficulty=row["difficulty"],
                    clutter=row["clutter"],
                    auditor_id=row["auditor_id"],
                    human_anchor=row["human_anchor"],
                    human_counterfactual=row["human_counterfactual"],
                    human_style_twin=row["human_style_twin"],
                    gt_anchor=row["gt_anchor"],
                    gt_counterfactual=row["gt_counterfactual"],
                    gt_style_twin=row["gt_style_twin"],
                    anchor_match=row["anchor_match"].lower() == "true",
                    counterfactual_match=row["counterfactual_match"].lower() == "true",
                    style_match=row["style_match"].lower() == "true",
                    triad_match=row["triad_match"].lower() == "true",
                    render_defect_flag=row["render_defect_flag"].lower() == "true",
                    notes=row.get("notes", ""),
                    timestamp=row.get("timestamp", ""),
                )
            )
    return entries


def get_next_blind_audit_item() -> Optional[Dict[str, Any]]:
    """Return the next unaudited triad from the 100-item queue WITH GROUND TRUTH STRIPPED."""
    queue = ensure_audit_queue_100()
    done_seeds = {e.seed for e in read_audit_entries()}
    for item in queue:
        if item["seed"] not in done_seeds:
            triad: CausalTriad = generate_triad(
                TaskFamily(item["family"]),
                DifficultyTier(item["difficulty"]),
                ClutterLevel(item["clutter"]),
                item["seed"],
            )
            return {
                "queue_index": int(item["index"]),
                "queue_total": len(queue),
                "completed_count": len(done_seeds),
                "triad_id": triad.triad_id,
                "seed": triad.seed,
                "family": triad.family.value,
                "difficulty": triad.difficulty.value,
                "clutter": triad.clutter.value,
                "question": triad.question,
                "answer_type": triad.answer_type.value,
                "allowed_values": triad.allowed_values,
                # Strictly NO ground truth exposed before submission!
                "images": {
                    "anchor_png_b64": triad.anchor.png_b64,
                    "counterfactual_png_b64": triad.counterfactual.png_b64,
                    "style_invariant_png_b64": triad.style_invariant.png_b64,
                },
            }
    return None


def submit_blind_audit(
    family: TaskFamily,
    difficulty: DifficultyTier,
    clutter: ClutterLevel,
    seed: str,
    human_anchor: str,
    human_counterfactual: str,
    human_style_twin: str,
    render_defect_flag: bool = False,
    auditor_id: str = "solo-author-blind",
    notes: str = "",
) -> BlindAuditEntry:
    """Compare blind human answers against re-derived oracle truth and append to CSV."""
    triad = generate_triad(family, difficulty, clutter, seed)

    p_a, ok_a = normalize_answer(human_anchor, triad.answer_type, triad.allowed_values)
    p_c, ok_c = normalize_answer(human_counterfactual, triad.answer_type, triad.allowed_values)
    p_i, ok_i = normalize_answer(human_style_twin, triad.answer_type, triad.allowed_values)

    m_a = bool(ok_a and p_a == triad.anchor.ground_truth)
    m_c = bool(ok_c and p_c == triad.counterfactual.ground_truth)
    m_i = bool(ok_i and p_i == triad.style_invariant.ground_truth)

    entry = BlindAuditEntry(
        triad_id=triad.triad_id,
        seed=triad.seed,
        family=triad.family.value,
        difficulty=triad.difficulty.value,
        clutter=triad.clutter.value,
        auditor_id=auditor_id,
        human_anchor=str(p_a if ok_a else human_anchor),
        human_counterfactual=str(p_c if ok_c else human_counterfactual),
        human_style_twin=str(p_i if ok_i else human_style_twin),
        gt_anchor=str(triad.anchor.ground_truth),
        gt_counterfactual=str(triad.counterfactual.ground_truth),
        gt_style_twin=str(triad.style_invariant.ground_truth),
        anchor_match=m_a,
        counterfactual_match=m_c,
        style_match=m_i,
        triad_match=(m_a and m_c and m_i),
        render_defect_flag=render_defect_flag,
        notes=notes,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    AUDIT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not AUDIT_CSV_PATH.exists()
    with AUDIT_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(entry.model_dump())

    return entry


def get_audit_summary() -> Dict[str, Any]:
    queue = ensure_audit_queue_100()
    entries = read_audit_entries()
    n = len(entries)
    if n == 0:
        return {
            "queue_total": len(queue),
            "completed_triads": 0,
            "completed_images": 0,
            "anchor_agreement": None,
            "counterfactual_agreement": None,
            "style_agreement": None,
            "full_triad_agreement": None,
            "render_defect_rate": None,
            "csv_path": str(AUDIT_CSV_PATH),
            "recent_entries": [],
        }

    return {
        "queue_total": len(queue),
        "completed_triads": n,
        "completed_images": n * 3,
        "anchor_agreement": round(sum(int(e.anchor_match) for e in entries) / n, 4),
        "counterfactual_agreement": round(sum(int(e.counterfactual_match) for e in entries) / n, 4),
        "style_agreement": round(sum(int(e.style_match) for e in entries) / n, 4),
        "full_triad_agreement": round(sum(int(e.triad_match) for e in entries) / n, 4),
        "render_defect_rate": round(sum(int(e.render_defect_flag) for e in entries) / n, 4),
        "csv_path": str(AUDIT_CSV_PATH),
        "recent_entries": [e.model_dump() for e in entries[-10:]][::-1],
    }

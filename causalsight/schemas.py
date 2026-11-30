"""Typed Pydantic v2 schemas for CausalSight SceneIR, Triads, Verification Gates & Metrics."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class TaskFamily(str, Enum):
    SCHEMATICS = "schematics"
    GEOMETRY = "geometry"
    CHARTS = "charts"


class DifficultyTier(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"


class ClutterLevel(str, Enum):
    LOW = "low"
    HIGH = "high"


class AnswerType(str, Enum):
    BOOLEAN = "boolean"
    INTEGER = "integer"
    ENTITY_ID = "entity_id"


class BBox(BaseModel):
    x: float
    y: float
    w: float
    h: float
    label: str = ""
    kind: str = "text"  # text | node | legend | badge | roi

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h


class VariantArtifact(BaseModel):
    role: Literal["anchor", "counterfactual", "style_invariant"]
    ground_truth: Union[bool, int, str]
    svg: str
    png_b64: str
    width: int = 1024
    height: int = 1024
    bboxes: List[BBox] = Field(default_factory=list)
    roi_box: Optional[BBox] = None
    style_summary: str = ""
    svg_sha256: str = ""
    png_sha256: str = ""


class PerVariantGateResult(BaseModel):
    role: Literal["anchor", "counterfactual", "style_invariant"]
    svg_parseback_ok: bool
    svg_parseback_detail: str
    margin_512px_min: float
    margin_pass: bool
    collision_count: int
    clip_count: int
    collision_pass: bool
    raster_check_ok: bool
    raster_detail: str


class VerificationReport(BaseModel):
    dual_solver_match: bool
    solver_a_answers: Dict[str, Union[bool, int, str]]
    solver_b_answers: Dict[str, Union[bool, int, str]]
    counterfactual_flipped: bool
    style_preserved: bool
    per_variant: Dict[str, PerVariantGateResult]
    roi_delta_l1: float
    background_similarity: float
    roi_pass: bool
    all_passed: bool
    failure_reasons: List[str] = Field(default_factory=list)


class CausalTriad(BaseModel):
    triad_id: str
    seed: str
    family: TaskFamily
    difficulty: DifficultyTier
    clutter: ClutterLevel
    question: str
    answer_type: AnswerType
    allowed_values: List[str] = Field(default_factory=list)
    intervention_summary: str
    scene_ir: Dict[str, Any]
    anchor: VariantArtifact
    counterfactual: VariantArtifact
    style_invariant: VariantArtifact
    verification: VerificationReport
    generation_ms: float
    retries_used: int = 0
    manifest_sha256: str = ""


class SingleImagePrediction(BaseModel):
    role: Literal["anchor", "counterfactual", "style_invariant"]
    raw_output: str
    parsed_answer: Optional[Union[bool, int, str]] = None
    parse_ok: bool
    correct: bool
    latency_ms: float = 0.0
    error: Optional[str] = None


class TriadEvalRecord(BaseModel):
    triad_id: str
    seed: str
    family: TaskFamily
    difficulty: DifficultyTier
    clutter: ClutterLevel
    model_id: str
    question: str
    answer_type: AnswerType
    ground_truth: Dict[str, Union[bool, int, str]]
    predictions: Dict[str, SingleImagePrediction]
    outcome_bucket: Literal[
        "TRIAD_PASS",
        "VISUAL_INSENSITIVITY",
        "STYLE_FRAGILITY",
        "ASYMMETRIC_FLIP",
        "CORE_PERCEPTION_FAIL",
    ]
    same_answer_sticky: bool
    invariance_consistent: bool
    pair_correct: bool
    triad_correct: bool


class ModelBenchmarkSummary(BaseModel):
    model_id: str
    provider: str
    suite_id: str
    evaluated_at: str
    total_triads: int
    total_images: int
    single_image_accuracy: float
    anchor_accuracy: float
    counterfactual_accuracy: float
    style_twin_accuracy: float
    pair_accuracy: float
    triad_accuracy: float
    sticky_same_prediction_rate: float
    invariance_consistency_rate: float
    cohens_kappa_anchor: float
    constant_collapse_flag: bool
    outcome_counts: Dict[str, int]
    by_family: Dict[str, Dict[str, float]]
    by_difficulty: Dict[str, Dict[str, float]]
    records: List[TriadEvalRecord] = Field(default_factory=list)


class BlindAuditEntry(BaseModel):
    triad_id: str
    seed: str
    family: str
    difficulty: str
    clutter: str
    auditor_id: str = "solo-author-blind"
    human_anchor: str
    human_counterfactual: str
    human_style_twin: str
    gt_anchor: str
    gt_counterfactual: str
    gt_style_twin: str
    anchor_match: bool
    counterfactual_match: bool
    style_match: bool
    triad_match: bool
    render_defect_flag: bool = False
    notes: str = ""
    timestamp: str = ""

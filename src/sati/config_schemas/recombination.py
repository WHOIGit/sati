"""Stage-local covisibility fusion settings and their projection for validation and hashing.

Only empirically impactful knobs are exposed in user-facing config; dormant or
flat guard parameters (seam tolerance, sliver rescue, diagonal cut absorption,
boundary extension check, cluster verification thresholds, exclusivity, and whole
geometry preference) are fixed internal constants in :mod:`sati.recombination`.

Feature-disabling values (no redundant ``enable_*`` wrappers):
- ``enable_merge: false`` — bypasses the entire stage (inputs pass through
  transformed with provenance; in ``cross_level`` also skips cut removal).
- ``class_agnostic: false`` — requires matching ``class_id`` before merging.
- ``intra_level.same_slice_iou_threshold: 1.0`` — disables same-slice dedup
  except for identical boxes.
- ``edge_fusion_mode: "best_single"`` — disables coordinate averaging (picks
  the highest-weighted observation per edge).
- ``class_voting_mode: "max_score"`` — disables weighted class voting (keeps
  the highest-scoring member's class).
- ``score_aggregation_mode: "max"`` — disables whole-view score preference.
- ``cross_level.resolution_weight_power: 0.0`` — disables finer-level
  resolution weighting (all levels weighted equally by score).
- ``cross_level.enable_unresolved_cut_removal: false`` — disables post-merge
  deletion of finals still strictly cut by an interior tile border (useful at
  ``<= 1%`` tile overlap).
"""

from __future__ import annotations

from typing import Any, Literal

from honbu import StrictModel
from pydantic import Field, model_validator

EdgeFusionMode = Literal["weighted_mean", "weighted_median", "best_single"]
ClassVotingMode = Literal["whole_weighted", "all_weighted", "max_score"]
ScoreAggregationMode = Literal["max_whole_preferred", "max"]
CutOnlyPerpMode = Literal["envelope", "fuse_uncut"]

# Internal seam-tolerance lower bound (native level pixels), shared with sati.recombination.
INTERNAL_SEAM_MIN_PX = 14.0


class _StageCommon(StrictModel):
    enable_merge: bool = True
    class_agnostic: bool = True
    edge_fusion_mode: EdgeFusionMode = "weighted_mean"
    class_voting_mode: ClassVotingMode = "whole_weighted"
    score_aggregation_mode: ScoreAggregationMode = "max_whole_preferred"


class IntraLevelConfig(_StageCommon):
    """Stage 1: stitch slice predictions within one level (level pixels)."""

    same_slice_iou_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    covis_iou_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    cut_only_perp_mode: CutOnlyPerpMode = "envelope"


class CrossLevelConfig(_StageCommon):
    """Stage 2: fuse level detections across levels (full-resolution pixels)."""

    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    covis_iou_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    resolution_weight_power: float = Field(default=0.5, ge=0.0)
    enable_unresolved_cut_removal: bool = True
    cut_tolerance_px: float = Field(default=2.5, ge=0.0)

    @model_validator(mode="after")
    def _active_relations(self) -> "CrossLevelConfig":
        active = effective_stage_settings(self)
        if "cut_tolerance_px" in active and active["cut_tolerance_px"] > INTERNAL_SEAM_MIN_PX:
            raise ValueError(
                f"recombination.cross_level.cut_tolerance_px ({active['cut_tolerance_px']}) "
                f"must be <= internal seam tolerance min_px ({INTERNAL_SEAM_MIN_PX})"
            )
        return self


class RecombinationConfig(StrictModel):
    """``covis_fusion``: two strict, independently switchable stages.

    The algorithm name is provenance, not a selector. The input confidence cutoff
    lives at ``prediction.confidence_threshold`` and applies before either stage.
    """

    intra_level: IntraLevelConfig = Field(default_factory=IntraLevelConfig)
    cross_level: CrossLevelConfig = Field(default_factory=CrossLevelConfig)


# --------------------------------------------------------------------------- #
# Effective-settings projection (explicit consumer dependencies)
# --------------------------------------------------------------------------- #


def effective_stage_settings(stage: _StageCommon) -> dict[str, Any]:
    """Settings of one stage that can influence its output, by enabled code path.

    A bypassed stage is ``{"enable_merge": False}`` alone. When Stage 2 runs
    with ``enable_unresolved_cut_removal=False``, ``cut_tolerance_px`` is inert
    and omitted. Class-aware stages also omit the voting mode.
    """
    if not stage.enable_merge:
        return {"enable_merge": False}
    if not isinstance(stage, (IntraLevelConfig, CrossLevelConfig)):
        raise TypeError(f"unsupported stage config: {type(stage).__name__}")
    out = stage.model_dump(mode="json")
    if not stage.class_agnostic:
        del out["class_voting_mode"]
    if isinstance(stage, CrossLevelConfig) and not stage.enable_unresolved_cut_removal:
        del out["cut_tolerance_px"]
    return out


def effective_recombination_settings(
    recombination: RecombinationConfig,
    scope: Literal["level_merge", "final_merge"] = "final_merge",
) -> dict[str, Any]:
    """Effective settings of the stages a row scope depends on."""
    out = {"intra_level": effective_stage_settings(recombination.intra_level)}
    if scope == "final_merge":
        out["cross_level"] = effective_stage_settings(recombination.cross_level)
    return out


__all__ = [
    "ClassVotingMode",
    "CrossLevelConfig",
    "CutOnlyPerpMode",
    "EdgeFusionMode",
    "INTERNAL_SEAM_MIN_PX",
    "IntraLevelConfig",
    "RecombinationConfig",
    "ScoreAggregationMode",
    "effective_recombination_settings",
    "effective_stage_settings",
]

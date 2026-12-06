"""Strict ``covis_fusion`` recombination schemas and their effective-settings projection.

Two independent stages: ``intra_level`` stitches slice predictions within one
level, ``cross_level`` fuses level detections across levels. Every matching,
verification and resolution step has its own ``enable_*`` switch (all default
``True``); numeric settings are authored per stage even where both stages use
the same field name.

:func:`effective_stage_settings` is the **single** configuration-based projection
of which settings can influence output. Schema validation (cross-field relations
apply only to active consumers), both scoped ``recombination_hash`` sources,
infer/eval ``config_hash`` and hash inspection all read it, so activity can never
disagree between validation and identity. It depends only on configuration,
never on frame contents.
"""

from __future__ import annotations

from typing import Any, Literal

from honbu import StrictModel
from pydantic import Field, model_validator

EdgeFusionMode = Literal["weighted_mean", "weighted_median", "best_single"]
ClassVotingMode = Literal["whole_weighted", "all_weighted", "max_score"]
ScoreAggregationMode = Literal["max_whole_preferred", "max", "consensus_boost"]
CutOnlyPerpMode = Literal["fuse_uncut", "envelope"]

class SeamToleranceConfig(StrictModel):
    """Adaptive seam tolerance in *native level pixels*.

    Per side: ``clamp(rel_box_fraction * box_dimension, min_px, max_px)`` using
    the box dimension perpendicular to the border.
    """

    rel_box_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    min_px: float = Field(default=14.0, ge=0.0)
    max_px: float = Field(default=32.0, ge=0.0)

    @model_validator(mode="after")
    def _ordered_bounds(self) -> "SeamToleranceConfig":
        if self.min_px > self.max_px:
            raise ValueError(
                f"seam_tolerance.min_px ({self.min_px}) must be <= max_px ({self.max_px})"
            )
        return self


class _StageCommon(StrictModel):
    enable_merge: bool = True
    class_agnostic: bool = True
    enable_boundary_extension_check: bool = True
    enable_sliver_rescue: bool = True
    enable_transitive_stitching: bool = True
    enable_exclusivity_check: bool = True
    enable_cluster_verification: bool = True
    enable_edge_fusion: bool = True
    enable_whole_geometry_preference: bool = True
    enable_class_voting: bool = True
    enable_score_aggregation: bool = True

    min_covis_dim_px: float = Field(default=3.0, gt=0.0)
    seam_tolerance: SeamToleranceConfig = Field(default_factory=SeamToleranceConfig)
    sliver_ios_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    perp_axis_1d_iou: float = Field(default=0.60, ge=0.0, le=1.0)
    corner_min_1d_iou: float = Field(default=0.45, ge=0.0, le=1.0)
    edge_fusion_mode: EdgeFusionMode = "weighted_mean"
    class_voting_mode: ClassVotingMode = "whole_weighted"
    score_aggregation_mode: ScoreAggregationMode = "max_whole_preferred"

    def _check_active_relations(self, scope: str) -> None:
        active = effective_stage_settings(self)
        if "verify_covis_iou" in active:
            matching = ["covis_iou_threshold", "iou_threshold"]
            if active.get("enable_same_slice_matching"):
                matching.append("same_slice_iou_threshold")
            for name in matching:
                if name in active and active["verify_covis_iou"] > active[name]:
                    raise ValueError(
                        f"recombination.{scope}.verify_covis_iou ({active['verify_covis_iou']}) "
                        f"must be <= {name} ({active[name]})"
                    )
        if "corner_min_1d_iou" in active and active["corner_min_1d_iou"] > active["perp_axis_1d_iou"]:
            raise ValueError(
                f"recombination.{scope}.corner_min_1d_iou ({self.corner_min_1d_iou}) must be "
                f"<= perp_axis_1d_iou ({self.perp_axis_1d_iou})"
            )
        if "cut_tolerance_px" in active and "seam_tolerance" in active:
            if active["cut_tolerance_px"] > active["seam_tolerance"]["min_px"]:
                raise ValueError(
                    f"recombination.{scope}.cut_tolerance_px ({active['cut_tolerance_px']}) "
                    f"must be <= seam_tolerance.min_px ({self.seam_tolerance.min_px})"
                )


class IntraLevelConfig(_StageCommon):
    """Stage 1: stitch slice predictions within one level (level pixels)."""

    enable_same_slice_matching: bool = True
    enable_overlap_matching: bool = True

    same_slice_iou_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    covis_iou_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    verify_covis_iou: float = Field(default=0.40, ge=0.0, le=1.0)
    cut_only_perp_mode: CutOnlyPerpMode = "fuse_uncut"

    @model_validator(mode="after")
    def _active_relations(self) -> "IntraLevelConfig":
        self._check_active_relations("intra_level")
        return self


class CrossLevelConfig(_StageCommon):
    """Stage 2: fuse level detections across levels (full-resolution pixels)."""

    enable_whole_box_matching: bool = True
    enable_cut_bridging: bool = True
    enable_diagonal_cut_absorption: bool = True
    enable_resolution_weighting: bool = True
    enable_unresolved_cut_removal: bool = True

    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    covis_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    verify_covis_iou: float = Field(default=0.35, ge=0.0, le=1.0)
    cut_tolerance_px: float = Field(default=2.5, ge=0.0)
    diagonal_ios_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    cut_axis_1d_iou: float = Field(default=0.70, ge=0.0, le=1.0)
    require_outer_perp_edge: bool = True
    resolution_weight_power: float = Field(default=2.0, ge=0.0)
    class_resolution_power: float = Field(default=0.0, ge=0.0)
    finest_whole_level_only: bool = False

    @model_validator(mode="after")
    def _active_relations(self) -> "CrossLevelConfig":
        self._check_active_relations("cross_level")
        return self


class RecombinationConfig(StrictModel):
    """``covis_fusion`` v1: two strict, independently switchable stages.

    The algorithm name is provenance, not a selector. The input confidence cutoff
    lives at ``prediction.confidence_threshold`` and applies before either stage.
    """

    intra_level: IntraLevelConfig = Field(default_factory=IntraLevelConfig)
    cross_level: CrossLevelConfig = Field(default_factory=CrossLevelConfig)


# --------------------------------------------------------------------------- #
# Effective-settings projection (explicit consumer dependencies)
# --------------------------------------------------------------------------- #


def _uses_whole_flags(stage: _StageCommon) -> bool:
    """Whether multi-member resolution consults seam (whole/cut) flags."""
    return (
        stage.enable_edge_fusion
        or stage.enable_whole_geometry_preference
        or (stage.enable_class_voting and stage.class_voting_mode == "whole_weighted")
        or (
            stage.enable_score_aggregation
            and stage.score_aggregation_mode in ("max_whole_preferred", "consensus_boost")
        )
    )


def _resolution_settings(stage: _StageCommon, out: dict[str, Any]) -> None:
    out["enable_transitive_stitching"] = stage.enable_transitive_stitching
    out["enable_exclusivity_check"] = stage.enable_exclusivity_check
    out["enable_cluster_verification"] = stage.enable_cluster_verification
    if stage.enable_cluster_verification:
        out["verify_covis_iou"] = stage.verify_covis_iou
    out["enable_edge_fusion"] = stage.enable_edge_fusion
    if stage.enable_edge_fusion:
        out["edge_fusion_mode"] = stage.edge_fusion_mode
    out["enable_whole_geometry_preference"] = stage.enable_whole_geometry_preference
    out["enable_class_voting"] = stage.enable_class_voting
    if stage.enable_class_voting:
        out["class_voting_mode"] = stage.class_voting_mode
    out["enable_score_aggregation"] = stage.enable_score_aggregation
    if stage.enable_score_aggregation:
        out["score_aggregation_mode"] = stage.score_aggregation_mode


def _covis_settings(stage: _StageCommon, out: dict[str, Any]) -> None:
    out["covis_iou_threshold"] = stage.covis_iou_threshold  # type: ignore[attr-defined]
    out["min_covis_dim_px"] = stage.min_covis_dim_px
    out["enable_boundary_extension_check"] = stage.enable_boundary_extension_check
    out["enable_sliver_rescue"] = stage.enable_sliver_rescue
    if stage.enable_sliver_rescue:
        out["sliver_ios_threshold"] = stage.sliver_ios_threshold
        out["perp_axis_1d_iou"] = stage.perp_axis_1d_iou
        out["corner_min_1d_iou"] = stage.corner_min_1d_iou


def _effective_intra(stage: IntraLevelConfig) -> dict[str, Any]:
    out: dict[str, Any] = {"enable_merge": True}
    same, overlap = stage.enable_same_slice_matching, stage.enable_overlap_matching
    out["enable_same_slice_matching"] = same
    out["enable_overlap_matching"] = overlap
    if not (same or overlap):
        return out  # singleton processing only
    out["class_agnostic"] = stage.class_agnostic
    # Same-slice IoU: the matching rule, or the exclusivity check when a
    # transitive union through other slices can contain two same-slice boxes.
    if same or (stage.enable_exclusivity_check and overlap and stage.enable_transitive_stitching):
        out["same_slice_iou_threshold"] = stage.same_slice_iou_threshold
    if overlap:
        _covis_settings(stage, out)
    _resolution_settings(stage, out)
    if stage.enable_edge_fusion:
        out["cut_only_perp_mode"] = stage.cut_only_perp_mode
    if overlap or _uses_whole_flags(stage):
        out["seam_tolerance"] = stage.seam_tolerance.model_dump(mode="json")
    return out


def _effective_cross(stage: CrossLevelConfig) -> dict[str, Any]:
    out: dict[str, Any] = {"enable_merge": True}
    whole, bridge = stage.enable_whole_box_matching, stage.enable_cut_bridging
    out["enable_whole_box_matching"] = whole
    out["enable_cut_bridging"] = bridge
    any_match = whole or bridge
    if any_match:
        out["class_agnostic"] = stage.class_agnostic
    if whole:
        out["iou_threshold"] = stage.iou_threshold
    if bridge:
        _covis_settings(stage, out)
        out["enable_diagonal_cut_absorption"] = stage.enable_diagonal_cut_absorption
        if stage.enable_diagonal_cut_absorption:
            out["diagonal_ios_threshold"] = stage.diagonal_ios_threshold
            out["cut_axis_1d_iou"] = stage.cut_axis_1d_iou
            out["require_outer_perp_edge"] = stage.require_outer_perp_edge
    if any_match:
        _resolution_settings(stage, out)
        if stage.enable_edge_fusion:
            out["enable_resolution_weighting"] = stage.enable_resolution_weighting
            if stage.enable_resolution_weighting:
                out["resolution_weight_power"] = stage.resolution_weight_power
        if stage.enable_whole_geometry_preference:
            out["finest_whole_level_only"] = stage.finest_whole_level_only
        if stage.enable_class_voting and stage.class_voting_mode != "max_score":
            out["class_resolution_power"] = stage.class_resolution_power
        # Seam flags route every pair to whole matching or bridging.
        out["seam_tolerance"] = stage.seam_tolerance.model_dump(mode="json")
    out["enable_unresolved_cut_removal"] = stage.enable_unresolved_cut_removal
    if stage.enable_unresolved_cut_removal:
        out["cut_tolerance_px"] = stage.cut_tolerance_px
    return out


def effective_stage_settings(stage: _StageCommon) -> dict[str, Any]:
    """Settings of one stage that can influence its output, by enabled code path.

    A bypassed stage is ``{"enable_merge": False}`` alone. Reachable switches carry
    their state; unreachable switches and knobs are omitted. A value stays while it
    has at least one active consumer.
    """
    if not stage.enable_merge:
        return {"enable_merge": False}
    if isinstance(stage, IntraLevelConfig):
        return _effective_intra(stage)
    if isinstance(stage, CrossLevelConfig):
        return _effective_cross(stage)
    raise TypeError(f"unsupported stage config: {type(stage).__name__}")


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
    "IntraLevelConfig",
    "RecombinationConfig",
    "ScoreAggregationMode",
    "SeamToleranceConfig",
    "effective_recombination_settings",
    "effective_stage_settings",
]

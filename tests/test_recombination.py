"""covis_fusion recombination (openspec slicing-and-recombination).

Geometry fixtures use small single- or two-level plans so every expectation can
be derived by hand. Every public run also asserts that the spatial index and the
exhaustive oracle agree on the complete ordered output.
"""

from __future__ import annotations

import random

import pytest

from sati.config_schemas import (
    CrossLevelConfig,
    IntraLevelConfig,
    RecombinationConfig,
    SlicingConfig,
    effective_stage_settings,
)
from sati.recombination import (
    ALGORITHM_NAME,
    ALGORITHM_VERSION,
    SlicePrediction,
    _make_obs,
    _resolve_box,
    _resolve_class,
    _resolve_score,
    _verifies,
    recombine_frame,
)
from sati.tiling import plan_frame

CUTOFF = 0.05


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def rec(**dotted) -> RecombinationConfig:
    """``rec(intra_level__enable_merge=False, cross_level__seam_tolerance__min_px=4)``."""
    tree: dict = {}
    for key, value in dotted.items():
        node = tree
        *parents, leaf = key.split("__")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return RecombinationConfig.model_validate(tree)


def two_tiles():
    """One level, 973x512: tile 0 = [0, 512), tile 1 = [461, 973); overlap [461, 512)."""
    plan = plan_frame((973, 512), SlicingConfig(nominal_slice_size=512, max_levels=1))
    assert [s.slice_xy for s in plan.slices] == [(0, 0), (461, 0)]
    return plan


def two_levels():
    """Level 0 = two_tiles(); level 1 = 486x256, one stretched whole-level slice (id 2)."""
    plan = plan_frame((973, 512), SlicingConfig(nominal_slice_size=512))
    assert [lv.index for lv in plan.levels] == [0, 1]
    assert [s.slice_id for s in plan.slices if s.level == 1] == [2]
    return plan


def three_tiles():
    """One level, 1400x512: tiles at x = 0, 461, 888."""
    plan = plan_frame((1400, 512), SlicingConfig(nominal_slice_size=512, max_levels=1))
    assert [s.slice_xy[0] for s in plan.slices] == [0, 461, 888]
    return plan


def pred(plan, slice_id, fullres_box, score=0.9, cls=0) -> SlicePrediction:
    """A slice prediction whose box is given in full-res coordinates."""
    spec = next(s for s in plan.slices if s.slice_id == slice_id)
    level = plan.level(spec.level)
    sx, sy = level.width / plan.fullres_wh[0], level.height / plan.fullres_wh[1]
    x1, y1, x2, y2 = fullres_box
    lvl = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
    box = spec.affine_slice_to_level.invert().apply_box(lvl)
    return SlicePrediction(slice_id=slice_id, level=spec.level, bbox_slice_xyxy=box, score=score, class_id=cls)


def clipped_preds(plan, box, score=0.9, cls=0, level=0):
    """One prediction per slice of ``level`` that sees ``box`` (clipped to the window)."""
    out = []
    for spec in plan.slices:
        if spec.level != level:
            continue
        x0, y0 = spec.slice_xy
        x1, y1 = x0 + spec.slice_wh[0], y0 + spec.slice_wh[1]
        c = (max(box[0], x0), max(box[1], y0), min(box[2], x1), min(box[3], y1))
        if c[2] > c[0] and c[3] > c[1]:
            out.append(pred(plan, spec.slice_id, c, score, cls))
    return out


def run(preds, plan, recombination=None, cutoff=CUTOFF):
    recombination = recombination or RecombinationConfig()
    fast = recombine_frame(preds, plan, recombination, confidence_threshold=cutoff)
    oracle = recombine_frame(
        preds, plan, recombination, confidence_threshold=cutoff, exhaustive=True
    )
    assert fast == oracle
    return fast


def approx_box(box, expected, tol=1e-6):
    return all(abs(a - b) <= tol for a, b in zip(box, expected))


def obs(oid, box, *, score=0.5, cls=0, window=(0, 0, 1000, 1000), stage=None, level=0, scale=(1.0, 1.0)):
    stage = stage or IntraLevelConfig()
    domain = (1000.0 * scale[0], 1000.0 * scale[1])
    return _make_obs(
        oid=oid,
        level=level,
        slice_id=oid,
        box=box,
        window=window,
        scale=scale,
        domain=domain,
        score=score,
        class_id=cls,
        classes=frozenset((cls,)),
        slice_ids=(oid,),
        member_ids=(oid,),
        stage=stage,
    )


# --------------------------------------------------------------------------- #
# Stage 1: intra-level
# --------------------------------------------------------------------------- #


def test_three_tile_spine_stitches_into_one_uncut_detection():
    plan = three_tiles()
    preds = clipped_preds(plan, (400, 100, 1000, 300))
    assert len(preds) == 3
    result = run(preds, plan)
    (level,) = result.level_detections
    assert approx_box(level.bbox_level_xyxy, (400, 100, 1000, 300))
    assert level.source_slice_ids == (0, 1, 2)
    assert level.viewport_level_xyxy == (0.0, 0.0, 1400.0, 512.0)
    (final,) = result.final_detections
    assert final.source_slice_ids == (0, 1, 2)


def test_seam_narrower_than_min_covis_dim_cannot_supply_an_edge():
    plan = two_tiles()
    narrow = [pred(plan, 0, (300, 100, 463, 300)), pred(plan, 1, (461, 100, 463, 300))]
    assert len(run(narrow, plan).level_detections) == 2
    wide = [pred(plan, 0, (300, 100, 470, 300)), pred(plan, 1, (461, 100, 470, 300))]
    assert len(run(wide, plan).level_detections) == 1


def _same_slice_conflict(plan):
    # A1/A2 share slice 0 at IoU 0.538 (< 0.60); B in slice 1 matches both at 0.739.
    return [
        pred(plan, 0, (470, 100, 480, 110), 0.9),
        pred(plan, 0, (473, 100, 483, 110), 0.8),
        pred(plan, 1, (471.5, 100, 481.5, 110), 0.7),
    ]


def test_same_slice_conflict_blocks_a_transitive_union():
    plan = two_tiles()
    result = run(_same_slice_conflict(plan), plan)
    sizes = sorted(len(d.source_slice_ids) for d in result.level_detections)
    assert sizes == [1, 2]
    unguarded = run(_same_slice_conflict(plan), plan, rec(intra_level__enable_exclusivity_check=False))
    assert len(unguarded.level_detections) == 1


def test_same_slice_duplicates_merge_at_the_same_slice_threshold():
    plan = two_tiles()
    dupes = [pred(plan, 0, (100, 100, 200, 200), 0.9, 0), pred(plan, 0, (102, 100, 202, 200), 0.8, 1)]
    (det,) = run(dupes, plan).level_detections
    assert det.class_id == 0 and det.merged_class_ids == (0, 1) and det.member_ids == (0, 1)
    off = run(dupes, plan, rec(intra_level__enable_same_slice_matching=False))
    assert len(off.level_detections) == 2


def test_nested_teeth_stay_separate_within_and_across_levels():
    plan = two_levels()
    big, small = (100, 100, 400, 400), (200, 200, 240, 240)
    preds = [
        pred(plan, 0, big, 0.6),
        pred(plan, 0, small, 0.9),  # same slice, nested
        pred(plan, 2, big, 0.6),  # coarse whole view of the big one
    ]
    result = run(preds, plan)
    assert len([d for d in result.level_detections if d.level == 0]) == 2
    assert sorted(len(d.source_levels) for d in result.final_detections) == [1, 2]


def _tip_scenario(plan, *, pullback=8):
    # Tile 0 sees the object whole (class 0, 0.6); tile 1 sees only a tip that
    # the detector pulled back `pullback` px from its left border (class 1, 0.9).
    return [
        pred(plan, 0, (400, 100, 480, 300), 0.6, 0),
        pred(plan, 1, (461 + pullback, 100, 480, 300), 0.9, 1),
    ]


def test_pulled_back_misclassified_tip_defers_to_the_whole_view():
    plan = two_tiles()
    result = run(_tip_scenario(plan), plan)
    (det,) = result.level_detections
    assert approx_box(det.bbox_level_xyxy, (400, 100, 480, 300))
    assert (det.class_id, det.score, det.merged_class_ids) == (0, 0.6, (0, 1))
    # 8 px is seam-cut (<= 14) but not strict-cut (> 2.5): alone, the tip survives
    # strict-cut final removal.
    alone = run(_tip_scenario(plan), plan, rec(intra_level__enable_overlap_matching=False))
    assert len(alone.final_detections) == 2
    assert alone.cut_removed == 0


def test_singleton_passthrough_carries_provenance():
    plan = two_tiles()
    p = pred(plan, 1, (600, 100, 700, 200), 0.4, 1)
    result = run([p], plan)
    (det,) = result.level_detections
    assert approx_box(det.bbox_level_xyxy, (600, 100, 700, 200))
    assert (det.score, det.class_id, det.source_slice_ids, det.merged_class_ids) == (0.4, 1, (1,), (1,))
    assert det.viewport_level_xyxy == (461.0, 0.0, 973.0, 512.0)


def test_confidence_cutoff_is_inclusive_and_applied_before_stage_one():
    plan = two_tiles()
    preds = [pred(plan, 0, (10, 10, 50, 50), 0.05), pred(plan, 0, (100, 10, 150, 50), 0.0499)]
    for recombination in (RecombinationConfig(), rec(intra_level__enable_merge=False, cross_level__enable_merge=False)):
        result = run(preds, plan, recombination)
        assert [d.score for d in result.level_detections] == [0.05]
        assert [d.score for d in result.final_detections] == [0.05]


# --------------------------------------------------------------------------- #
# Stage 2: cross-level
# --------------------------------------------------------------------------- #


def _bridge(plan):
    obj = (300, 100, 700, 300)
    return [*clipped_preds(plan, obj, 0.8, 0, level=0), pred(plan, 2, obj, 0.7, 0)]


def test_coarse_whole_bridges_two_fine_cuts():
    plan = two_levels()
    no_stitch = rec(intra_level__enable_overlap_matching=False)
    result = run(_bridge(plan), plan, no_stitch)
    assert len([d for d in result.level_detections if d.level == 0]) == 2
    (final,) = result.final_detections
    assert final.source_levels == (0, 1) and final.source_slice_ids == (0, 1, 2)
    assert approx_box(final.bbox_fullres_xyxy, (300, 100, 700, 300), tol=1e-3)
    assert result.cut_removed == 0
    off = run(_bridge(plan), plan, rec(intra_level__enable_overlap_matching=False, cross_level__enable_cut_bridging=False))
    assert len(off.final_detections) == 1  # the coarse whole alone; both strict-cut fragments removed
    assert off.cut_removed == 2


def test_exclusivity_keeps_two_whole_detections_of_one_level_apart():
    plan = two_levels()
    preds = [
        pred(plan, 0, (100, 100, 200, 200), 0.9),
        pred(plan, 0, (120, 100, 220, 200), 0.8),
        pred(plan, 2, (110, 100, 210, 200), 0.7),
    ]
    separate = rec(intra_level__enable_same_slice_matching=False)
    result = run(preds, plan, separate)
    assert sorted(len(f.source_levels) for f in result.final_detections) == [1, 2]
    joined = run(preds, plan, rec(intra_level__enable_same_slice_matching=False, cross_level__enable_exclusivity_check=False))
    assert len(joined.final_detections) == 1


def _diagonal(plan, *, small=True):
    # Coarse whole diagonal object; tile 0 sees its steep tip (cut on the right, covis IoU 0.30 < 0.35);
    # a separate small box sits beside the seam inside the coarse box.
    preds = [
        pred(plan, 2, (300, 100, 700, 300), 0.7, 0),
        pred(plan, 0, (300, 240, 512, 300), 0.8, 0),
    ]
    if small:
        preds.append(pred(plan, 0, (470, 105, 500, 140), 0.6, 1))
    return preds


def test_diagonal_tip_is_absorbed_but_the_nested_small_box_is_not():
    plan = two_levels()
    result = run(_diagonal(plan), plan)
    by_levels = sorted(result.final_detections, key=lambda f: f.source_levels)
    assert [f.source_levels for f in by_levels] == [(0,), (0, 1)]
    absorbed = by_levels[1]
    assert absorbed.source_slice_ids == (0, 2) and absorbed.class_id == 0
    assert approx_box(absorbed.bbox_fullres_xyxy, (300, 100, 700, 300), tol=1e-3)
    assert by_levels[0].class_id == 1  # the small box keeps its own detection
    off = run(_diagonal(plan, small=False), plan, rec(cross_level__enable_diagonal_cut_absorption=False))
    assert sorted(f.source_levels for f in off.final_detections) == [(1,)]  # tip strict-cut, removed


def test_guarded_diagonal_absorption_rejects_a_narrow_cut_axis_span():
    plan = two_levels()
    preds = [pred(plan, 2, (300, 100, 700, 300), 0.7, 0), pred(plan, 0, (470, 105, 512, 140), 0.6, 1)]
    keep = rec(cross_level__enable_unresolved_cut_removal=False)
    result = run(preds, plan, keep)
    assert sorted(f.source_levels for f in result.final_detections) == [(0,), (1,)]


def test_missing_corner_viewport_approximation():
    plan = plan_frame((973, 973), SlicingConfig(nominal_slice_size=512, max_levels=1))
    assert len(plan.slices) == 4
    corner = (470, 470, 500, 500)
    preds = [p for p in clipped_preds(plan, corner) if p.slice_id != 3]  # BR tile missed it
    (det,) = run(preds, plan).level_detections
    assert det.source_slice_ids == (0, 1, 2)
    assert det.viewport_level_xyxy == (0.0, 0.0, 973.0, 973.0)  # includes the missing corner


def test_stage_local_cut_tolerance_leaves_level_rows_identical():
    plan = two_levels()
    # Fine tip pulled back 8 px from the tile-1 border; coarse whole view.
    preds = [pred(plan, 1, (469, 100, 600, 300), 0.9, 0), pred(plan, 2, (300, 100, 600, 300), 0.7, 0)]
    wide = run(preds, plan)
    narrow = run(preds, plan, rec(cross_level__seam_tolerance__min_px=4.0, cross_level__seam_tolerance__rel_box_fraction=0.0, cross_level__cut_tolerance_px=2.0))
    assert wide.level_detections == narrow.level_detections
    # 8 px seam-cut at min_px 14 -> bridged; at 4 px both are whole and IoU-matched poorly.
    assert [f.source_levels for f in wide.final_detections] == [(0, 1)]
    assert sorted(f.source_levels for f in narrow.final_detections) == [(0,), (1,)]


def test_lift_uses_realized_per_axis_scale():
    plan = two_levels()
    level1 = plan.level(1)
    sx, sy = 973 / level1.width, 512 / level1.height
    assert sx != sy
    off = rec(intra_level__enable_merge=False, cross_level__enable_merge=False)
    (final,) = run([pred(plan, 2, (100, 50, 300, 250))], plan, off).final_detections
    assert approx_box(final.bbox_fullres_xyxy, (100, 50, 300, 250))


def test_strict_cut_finals_are_removed_unless_disabled():
    plan = two_tiles()
    cut_only = [pred(plan, 0, (480, 100, 512, 200))]  # ends on tile 0's interior border
    assert run(cut_only, plan).final_detections == ()
    kept = run(cut_only, plan, rec(cross_level__enable_unresolved_cut_removal=False)).final_detections
    assert [f.source_slice_ids for f in kept] == [(0,)]


# --------------------------------------------------------------------------- #
# Switches, combinations, modes
# --------------------------------------------------------------------------- #


INTRA_SWITCHES = [n for n in IntraLevelConfig.model_fields if n.startswith("enable_")]
CROSS_SWITCHES = [n for n in CrossLevelConfig.model_fields if n.startswith("enable_")]


def _random_frame(seed, plan, n_objects=25):
    rng = random.Random(seed)
    fw, fh = plan.fullres_wh
    preds = []
    for _ in range(n_objects):
        w, h = rng.uniform(8, 260), rng.uniform(8, 260)
        x, y = rng.uniform(0, fw - w), rng.uniform(0, fh - h)
        cls = rng.randrange(3)
        for level in plan.levels:
            for spec in plan.slices:
                if spec.level != level.index:
                    continue
                if rng.random() < 0.15:
                    continue  # detector miss
                sx, sy = level.width / fw, level.height / fh
                wx0, wy0 = spec.slice_xy[0] / sx, spec.slice_xy[1] / sy
                wx1 = (spec.slice_xy[0] + spec.slice_wh[0]) / sx
                wy1 = (spec.slice_xy[1] + spec.slice_wh[1]) / sy
                c = [max(x, wx0), max(y, wy0), min(x + w, wx1), min(y + h, wy1)]
                if c[2] - c[0] < 2 or c[3] - c[1] < 2:
                    continue
                jitter = [rng.uniform(-3, 3) for _ in range(4)]
                c = [c[0] + jitter[0], c[1] + jitter[1], c[2] + jitter[2], c[3] + jitter[3]]
                if c[2] <= c[0] or c[3] <= c[1]:
                    continue
                score = rng.choice([0.3, 0.5, 0.5, 0.7, 0.9])  # repeated scores exercise ties
                preds.append(pred(plan, spec.slice_id, tuple(c), score, rng.choice([cls, cls, (cls + 1) % 3])))
    rng.shuffle(preds)
    return preds


def _random_plan():
    return plan_frame((1300, 900), SlicingConfig(nominal_slice_size=320, overlap_ratio=0.2))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    "recombination",
    [
        RecombinationConfig(),
        rec(intra_level__enable_transitive_stitching=False, cross_level__enable_cluster_verification=False),
        rec(intra_level__enable_boundary_extension_check=False, cross_level__enable_boundary_extension_check=False, intra_level__class_agnostic=False),
        rec(intra_level__edge_fusion_mode="weighted_median", cross_level__edge_fusion_mode="best_single", cross_level__finest_whole_level_only=True),
    ],
    ids=["defaults", "direct-pairs", "no-veto-class-aware", "modes"],
)
def test_spatial_index_matches_exhaustive_oracle(seed, recombination):
    plan = _random_plan()
    assert len(plan.levels) >= 3
    run(_random_frame(seed, plan), plan, recombination)


@pytest.mark.parametrize(
    "stage,switch",
    [("intra_level", s) for s in INTRA_SWITCHES] + [("cross_level", s) for s in CROSS_SWITCHES],
)
def test_each_switch_disables_independently(stage, switch):
    recombination = rec(**{f"{stage}__{switch}": False})
    effective = effective_stage_settings(getattr(recombination, stage))
    if switch == "enable_merge":
        assert effective == {"enable_merge": False}
    else:
        assert effective.get(switch, False) is False
    plan = _random_plan()
    result = run(_random_frame(11, plan), plan, recombination)
    assert result.final_detections or result.cut_removed


@pytest.mark.parametrize("intra_on", [True, False])
@pytest.mark.parametrize("cross_on", [True, False])
def test_all_four_stage_enable_combinations(intra_on, cross_on):
    plan = _random_plan()
    preds = _random_frame(3, plan)
    accepted = [p for p in preds if p.score >= CUTOFF]
    result = run(preds, plan, rec(intra_level__enable_merge=intra_on, cross_level__enable_merge=cross_on))
    levels, finals = result.level_detections, result.final_detections
    if not intra_on:
        assert len(levels) == len(accepted)
        assert all(len(d.member_ids) == 1 and d.merged_class_ids == (d.class_id,) for d in levels)
    else:
        assert len(levels) < len(accepted)
    if not cross_on:
        assert len(finals) == len(levels) and result.cut_removed == 0
        assert [f.member_ids for f in finals] == sorted((d.member_ids for d in levels), key=min)
    # Provenance is complete either way: every final member is an accepted prediction.
    ids = {i for f in finals for i in f.member_ids}
    assert ids <= set(range(len(preds)))


def test_bypassed_stages_pass_through_each_prediction():
    plan = two_levels()
    preds = [pred(plan, 0, (10, 10, 60, 60), 0.5, 2), pred(plan, 2, (100, 50, 300, 250), 0.7, 1)]
    off = rec(intra_level__enable_merge=False, cross_level__enable_merge=False)
    result = run(preds, plan, off)
    assert [(d.level, d.class_id, d.score, d.source_slice_ids) for d in result.level_detections] == [
        (0, 2, 0.5, (0,)),
        (1, 1, 0.7, (2,)),
    ]
    assert [(f.source_levels, f.class_id, f.score, f.merged_class_ids) for f in result.final_detections] == [
        ((0,), 2, 0.5, (2,)),
        ((1,), 1, 0.7, (1,)),
    ]


def test_transitive_stitching_off_accepts_disjoint_direct_pairs_only():
    plan = three_tiles()
    preds = clipped_preds(plan, (400, 100, 1000, 300))
    direct = rec(intra_level__enable_transitive_stitching=False, cross_level__enable_unresolved_cut_removal=False)
    levels = run(preds, plan, direct).level_detections
    assert sorted(len(d.member_ids) for d in levels) == [1, 2]


def test_boundary_extension_veto():
    plan = two_tiles()
    # Slice 1's box extends past tile 0's right border, but tile 0's box stops 17 px short.
    preds = [pred(plan, 0, (463, 100, 495, 200), 0.9), pred(plan, 1, (465, 100, 530, 200), 0.8)]
    assert len(run(preds, plan).level_detections) == 2
    assert len(run(preds, plan, rec(intra_level__enable_boundary_extension_check=False)).level_detections) == 1


def test_sliver_rescue_matches_a_deeply_pulled_back_tip():
    plan = two_tiles()
    preds = _tip_scenario(plan, pullback=11)  # clipped IoU 8/19 < 0.5
    assert len(run(preds, plan).level_detections) == 1
    assert len(run(preds, plan, rec(intra_level__enable_sliver_rescue=False)).level_detections) == 2


def test_cluster_verification_rejects_an_inconsistent_union():
    plan = two_tiles()
    preds = [pred(plan, 0, (463, 100, 495, 200), 0.9), pred(plan, 1, (465, 100, 540, 200), 0.8)]
    no_veto = rec(intra_level__enable_boundary_extension_check=False)
    assert len(run(preds, plan, no_veto).level_detections) == 2
    unverified = rec(intra_level__enable_boundary_extension_check=False, intra_level__enable_cluster_verification=False)
    assert len(run(preds, plan, unverified).level_detections) == 1


def test_geometry_and_class_resolve_independently():
    plan = two_tiles()
    copy_best = rec(
        intra_level__enable_edge_fusion=False,
        intra_level__enable_whole_geometry_preference=False,
        # the copied tip box would fail the whole view's member check
        intra_level__enable_cluster_verification=False,
    )
    (det,) = run(_tip_scenario(plan), plan, copy_best).level_detections
    assert approx_box(det.bbox_level_xyxy, (469, 100, 480, 300))  # the 0.9 tip's box
    assert det.class_id == 0  # whole-weighted vote still prefers the whole view


def test_whole_geometry_preference_off_fuses_cut_members_per_side():
    plan = two_tiles()
    preds = [pred(plan, 0, (400, 100, 480, 300), 0.6), pred(plan, 1, (469, 110, 480, 290), 0.6)]
    (pref,) = run(preds, plan).level_detections
    assert approx_box(pref.bbox_level_xyxy, (400, 100, 480, 300))
    (mixed,) = run(preds, plan, rec(intra_level__enable_whole_geometry_preference=False)).level_detections
    # left only from the uncut-on-left whole view; top/bottom averaged
    assert approx_box(mixed.bbox_level_xyxy, (400, 105, 480, 295))


def test_class_voting_and_score_aggregation_switches():
    plan = two_tiles()
    (voted,) = run(_tip_scenario(plan), plan).level_detections
    assert (voted.class_id, voted.score) == (0, 0.6)
    (raw,) = run(
        _tip_scenario(plan),
        plan,
        rec(intra_level__enable_class_voting=False, intra_level__enable_score_aggregation=False),
    ).level_detections
    assert (raw.class_id, raw.score) == (1, 0.9)
    assert raw.merged_class_ids == (1, 0)


def test_resolution_weighting_switch():
    plan = two_levels()
    preds = [pred(plan, 0, (100, 100, 200, 200), 0.5), pred(plan, 2, (110, 100, 210, 200), 0.5)]
    (weighted,) = run(preds, plan).final_detections
    (flat,) = run(preds, plan, rec(cross_level__enable_resolution_weighting=False)).final_detections
    assert abs(flat.bbox_fullres_xyxy[0] - 105.0) < 1e-6
    assert 100.0 < weighted.bbox_fullres_xyxy[0] < 104.5  # fine level weighs ~sqrt(2)x at power=0.5


def test_class_aware_cross_stage_only():
    plan = two_levels()
    preds = [pred(plan, 0, (100, 100, 200, 200), 0.6, 0), pred(plan, 2, (100, 100, 200, 200), 0.7, 1)]
    agnostic = run(preds, plan).final_detections
    assert len(agnostic) == 1 and agnostic[0].merged_class_ids == (1, 0)
    aware = run(preds, plan, rec(cross_level__class_agnostic=False))
    assert aware.level_detections == run(preds, plan).level_detections
    assert len(aware.final_detections) == 2


def test_one_class_vote_per_level_observation():
    plan = two_levels()
    obj = (470, 100, 505, 140)  # inside both level-0 tiles: two whole class-1 views
    preds = [
        pred(plan, 0, obj, 0.6, 1),
        pred(plan, 1, obj, 0.6, 1),
        pred(plan, 2, obj, 0.7, 0),
    ]
    result = run(preds, plan)
    (level0,) = [d for d in result.level_detections if d.level == 0]
    assert level0.member_ids == (0, 1) and level0.class_id == 1
    (final,) = result.final_detections
    assert final.class_id == 0  # 0.7 beats one 0.6 vote, not two
    assert final.merged_class_ids == (0, 1)


def test_stable_ties_and_input_order_independence():
    plan = two_levels()
    preds = _random_frame(5, plan, n_objects=12)
    base = run(preds, plan)
    # Shuffling across slices keeps every stable ID (level, slice, within-slice ordinal).
    by_slice: dict[int, list] = {}
    for p in preds:
        by_slice.setdefault(p.slice_id, []).append(p)
    shuffled = [p for sid in sorted(by_slice, reverse=True) for p in by_slice[sid]]
    assert run(shuffled, plan) == base
    # Equal scores: the lowest stable ID wins selection.
    tie = [pred(plan, 0, (100, 100, 200, 200), 0.5, 2), pred(plan, 0, (101, 100, 201, 200), 0.5, 1)]
    copy_best = rec(intra_level__enable_edge_fusion=False, intra_level__enable_class_voting=False)
    (det,) = run(tie, plan, copy_best).level_detections
    assert det.class_id == 2 and approx_box(det.bbox_level_xyxy, (100, 100, 200, 200))


# -- modes (resolution helpers on hand-built observations) -------------------


def test_edge_fusion_modes():
    a = obs(0, (10, 10, 50, 50), score=0.9)
    b = obs(1, (14, 10, 54, 50), score=0.3)
    for mode, x1 in (("weighted_mean", 11.0), ("weighted_median", 10.0), ("best_single", 10.0)):
        stage = IntraLevelConfig(edge_fusion_mode=mode)
        assert abs(_resolve_box([a, b], stage, cross=False)[0] - x1) < 1e-9, mode


def test_cut_only_perpendicular_mode():
    window = (0, 0, 100, 1000)
    a = obs(0, (40, 10, 100, 60), score=0.5, window=window)
    b = obs(1, (50, 20, 100, 70), score=0.5, window=window)
    assert a.seam_cut[2] and b.seam_cut[2]
    outer = _resolve_box([a, b], IntraLevelConfig(), cross=False)
    assert approx_box(outer[1:2] + outer[3:4], (10.0, 70.0))
    fused = _resolve_box([a, b], IntraLevelConfig(cut_only_perp_mode="fuse_uncut"), cross=False)
    assert approx_box(fused[1:2] + fused[3:4], (15.0, 65.0))


def test_class_voting_modes():
    window = (0, 0, 100, 1000)
    whole_a = obs(0, (10, 10, 50, 50), score=0.5, cls=0)
    whole_b = obs(1, (10, 10, 50, 50), score=0.4, cls=1)
    cut_c = obs(2, (60, 10, 100, 50), score=0.9, cls=1, window=window)
    members = [whole_a, whole_b, cut_c]
    expected = {"whole_weighted": 0, "all_weighted": 1, "max_score": 1}
    for mode, cls in expected.items():
        assert _resolve_class(members, IntraLevelConfig(class_voting_mode=mode), cross=False) == cls
    tied = [obs(0, (0, 0, 9, 9), score=0.5, cls=3), obs(1, (0, 0, 9, 9), score=0.5, cls=1)]
    assert _resolve_class(tied, IntraLevelConfig(), cross=False) == 1  # lowest class ID


def test_cross_level_class_resolution_power():
    stage = CrossLevelConfig(class_resolution_power=2.0)
    fine = obs(0, (0, 0, 90, 90), score=0.5, cls=0, stage=stage, level=0)
    coarse = obs(1, (0, 0, 90, 90), score=0.6, cls=1, stage=stage, level=1, scale=(2.0, 2.0))
    assert _resolve_class([fine, coarse], stage, cross=True) == 0
    assert _resolve_class([fine, coarse], CrossLevelConfig(), cross=True) == 1


def test_score_aggregation_modes():
    window = (0, 0, 100, 1000)
    whole = obs(0, (10, 10, 50, 50), score=0.5)
    cut = obs(1, (60, 10, 100, 50), score=0.9, window=window)
    expected = {"max_whole_preferred": 0.5, "max": 0.9, "consensus_boost": 0.51}
    for mode, score in expected.items():
        got = _resolve_score([whole, cut], IntraLevelConfig(score_aggregation_mode=mode))
        assert abs(got - score) < 1e-12, mode


def test_finest_whole_level_only_restricts_geometry():
    stage = CrossLevelConfig(finest_whole_level_only=True)
    fine = obs(0, (100, 100, 200, 200), score=0.5, stage=stage, level=0)
    coarse = obs(1, (110, 100, 210, 200), score=0.9, stage=stage, level=1, scale=(2.0, 2.0))
    assert approx_box(_resolve_box([fine, coarse], stage, cross=True), (100, 100, 200, 200))


def test_algorithm_identity_constants():
    assert (ALGORITHM_NAME, ALGORITHM_VERSION) == ("covis_fusion", 2)


@pytest.mark.parametrize("require_edge,expected", [(True, [(0,), (1,)]), (False, [(0, 1)])])
def test_tile_boundary_cannot_supply_diagonal_outer_edge(require_edge, expected):
    plan = plan_frame((1024, 1024), SlicingConfig(nominal_slice_size=512))
    coarse = next(s for s in plan.slices if s.level == 1)
    predictions = [
        pred(plan, 0, (400, 470, 512, 510), cls=1),
        pred(plan, coarse.slice_id, (400, 100, 800, 535)),
    ]
    cfg = rec(
        cross_level__require_outer_perp_edge=require_edge,
        cross_level__enable_unresolved_cut_removal=False,
    )
    assert [d.source_levels for d in run(predictions, plan, cfg).final_detections] == expected


@pytest.mark.parametrize("remove", [False, True])
def test_strict_tolerance_only_changes_results_when_removing_cuts(remove):
    plan = two_tiles()
    predictions = [pred(plan, 0, (400, 100, 510, 300))]  # 2 px from the interior border
    narrow, wide = [
        run(predictions, plan, rec(cross_level__cut_tolerance_px=t,
                                   cross_level__enable_unresolved_cut_removal=remove))
        for t in (1, 3)
    ]
    assert len(narrow.final_detections) == 1 and narrow.cut_removed == 0
    if remove:
        assert wide.final_detections == () and wide.cut_removed == 1
    else:
        assert wide == narrow


def test_large_powers_keep_finest_eligible_weight():
    stage = CrossLevelConfig(resolution_weight_power=2048, class_resolution_power=2048)
    fine = obs(1, (100, 100, 200, 200), level=1, scale=(2, 2), cls=1)
    coarse = obs(2, (102, 102, 202, 202), level=2, scale=(4, 4), cls=0)
    assert _resolve_box([fine, coarse], stage, cross=True) == fine.box
    assert _resolve_class([fine, coarse], stage, cross=True) == fine.class_id


@pytest.mark.parametrize("right,verified", [(534, False), (560, True)])
def test_sliver_verification_requires_extension_at_both_scales(right, verified):
    stage = CrossLevelConfig(enable_diagonal_cut_absorption=False)
    fine = obs(0, (490, 100, 512, 200), window=(0, 0, 512, 512), stage=stage)
    coarse = obs(1, (400, 100, right, 200), level=1, scale=(2, 2), stage=stage)
    assert _verifies(fine, coarse.box, [fine, coarse], stage, cross=True) is verified

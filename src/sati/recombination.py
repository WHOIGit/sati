"""Two-stage covisibility fusion (``covis_fusion``) — SATI's only recombination.

Stage 1 (``intra_level``) stitches confidence-filtered slice predictions within
one level, in level pixels. Stage 2 (``cross_level``) fuses the resulting level
detections across levels, in full-resolution pixels. Each stage reads only its
own config block and its own input observations; either can be bypassed, in
which case every accepted input passes through, still transformed into the
target coordinate space and carrying its provenance.

Per stage: candidate pairs are enumerated (spatial sweep, or exhaustively as a
test oracle — both yield identical output), scored by the enabled matching
rules, sorted, and accepted greedily into clusters subject to the optional
transitivity, exclusivity and verification guards. Each cluster then resolves
one box, one class and one score.

Coordinates are top-left origin, half-open ``xyxy``. Tolerances are authored in
*native level pixels* and converted to the stage's space by the realized
per-axis scale (``1`` within a level).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from sati.config_schemas import CrossLevelConfig, IntraLevelConfig, RecombinationConfig
from sati.tiling import Box, FramePlan, SliceSpec, box_area, box_iou

ALGORITHM_NAME = "covis_fusion"
ALGORITHM_VERSION = 2

# Side order everywhere: left, top, right, bottom.
LEFT, TOP, RIGHT, BOTTOM = 0, 1, 2, 3
SIDES = (LEFT, TOP, RIGHT, BOTTOM)
_AXIS_OF_SIDE = (0, 1, 0, 1)  # 0 = x, 1 = y
_MIN_WEIGHT = 1e-4


@dataclass(frozen=True)
class SlicePrediction:
    """One raw detection in emitted-slice pixels (a ``slice_prediction`` row)."""

    slice_id: int
    level: int
    bbox_slice_xyxy: Box
    score: float
    class_id: int


@dataclass(frozen=True)
class LevelDetection:
    """One resolved intra-level detection in level coordinates (a ``level_merge`` row).

    ``viewport_level_xyxy`` is the enclosing rectangle of the contributing slice
    windows. For an L-shaped group of tiles it includes the missing corner — the
    chosen approximation for cross-level clipping.
    """

    level: int
    bbox_level_xyxy: Box
    score: float
    class_id: int
    source_slice_ids: tuple[int, ...]
    merged_class_ids: tuple[int, ...]  # resolved class first, then all others ascending
    viewport_level_xyxy: Box
    member_ids: tuple[int, ...]  # stable IDs of contributing slice predictions

    @property
    def stable_id(self) -> int:
        return min(self.member_ids)


@dataclass(frozen=True)
class FinalDetection:
    """One resolved cross-level detection in full-res coordinates (a ``final_merge`` row)."""

    bbox_fullres_xyxy: Box
    score: float
    class_id: int
    source_levels: tuple[int, ...]
    merged_class_ids: tuple[int, ...]
    source_slice_ids: tuple[int, ...] = ()
    member_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class Recombination:
    """Both stages' output for one frame."""

    level_detections: tuple[LevelDetection, ...]
    final_detections: tuple[FinalDetection, ...]
    cut_removed: int = 0  # finals removed by cross_level.enable_unresolved_cut_removal


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #


def _clip(box: Box, window: Box) -> Box | None:
    x1, y1 = max(box[0], window[0]), max(box[1], window[1])
    x2, y2 = min(box[2], window[2]), min(box[3], window[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _ios(a: Box, b: Box) -> float:
    inter = _clip(a, b)
    if inter is None:
        return 0.0
    smaller = min(box_area(a), box_area(b))
    return box_area(inter) / smaller if smaller > 0.0 else 0.0


def _iou_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = min(a1, b1) - max(a0, b0)
    if inter <= 0.0:
        return 0.0
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0.0 else 0.0


def _axis_iou(a: Box, b: Box, axis: int) -> float:
    return _iou_1d(a[axis], a[axis + 2], b[axis], b[axis + 2])


def _enclosing(boxes: Sequence[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _positive_overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _slice_window(spec: SliceSpec) -> Box:
    x0, y0 = spec.slice_xy
    return (float(x0), float(y0), float(x0 + spec.slice_wh[0]), float(y0 + spec.slice_wh[1]))


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Obs:
    """One stage input in that stage's coordinate space."""

    oid: int  # stable ID (lowest contributing prediction ID)
    level: int
    slice_id: int | None  # set within a level; None across levels
    box: Box
    window: Box
    scale: tuple[float, float]  # full-res px per native level px, per axis
    score: float
    class_id: int
    classes: frozenset[int]  # every contributing slice class
    slice_ids: tuple[int, ...]
    member_ids: tuple[int, ...]
    interior: tuple[bool, bool, bool, bool]  # window side is not a frame border
    seam_tol: tuple[float, float]  # stage-space adaptive tolerance (x, y)
    seam_cut: tuple[bool, bool, bool, bool]

    @property
    def whole(self) -> bool:
        return not any(self.seam_cut)

    @property
    def resolution(self) -> float:
        """Geometric-mean realized scale (level px per full-res px); larger is finer."""
        return 1.0 / math.sqrt(self.scale[0] * self.scale[1])


def _seam_tolerance(box: Box, scale: tuple[float, float], stage) -> tuple[float, float]:
    seam = stage.seam_tolerance
    out = []
    for axis in (0, 1):
        native_dim = (box[axis + 2] - box[axis]) / scale[axis]
        native_tol = min(seam.max_px, max(seam.min_px, seam.rel_box_fraction * native_dim))
        out.append(native_tol * scale[axis])
    return out[0], out[1]


def _make_obs(
    *,
    oid: int,
    level: int,
    slice_id: int | None,
    box: Box,
    window: Box,
    scale: tuple[float, float],
    domain: tuple[float, float],
    score: float,
    class_id: int,
    classes: frozenset[int],
    slice_ids: tuple[int, ...],
    member_ids: tuple[int, ...],
    stage,
) -> _Obs:
    width, height = domain
    eps_x, eps_y = 1e-6 * max(1.0, width), 1e-6 * max(1.0, height)
    interior = (
        window[0] > eps_x,
        window[1] > eps_y,
        window[2] < width - eps_x,
        window[3] < height - eps_y,
    )
    tol = _seam_tolerance(box, scale, stage)
    seam_cut = tuple(
        interior[side] and _gap_to_border(box, window, side) <= tol[_AXIS_OF_SIDE[side]]
        for side in SIDES
    )
    return _Obs(
        oid=oid,
        level=level,
        slice_id=slice_id,
        box=box,
        window=window,
        scale=scale,
        score=score,
        class_id=class_id,
        classes=classes,
        slice_ids=slice_ids,
        member_ids=member_ids,
        interior=interior,
        seam_tol=tol,
        seam_cut=seam_cut,  # type: ignore[arg-type]
    )


def _gap_to_border(box: Box, window: Box, side: int) -> float:
    """Distance from a box side inward to the same side of its window."""
    if side in (LEFT, TOP):
        return box[side] - window[side]
    return window[side] - box[side]


def _extends_beyond(other: Box, window: Box, side: int, margin: float) -> bool:
    if side in (LEFT, TOP):
        return other[side] < window[side] - margin
    return other[side] > window[side] + margin


# --------------------------------------------------------------------------- #
# Pair rules
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Extension:
    vetoed: bool
    # (local, other, side): ``other`` extends beyond ``local``'s window side and
    # ``local`` ends within its own tolerance of that border.
    verified: tuple[tuple[_Obs, _Obs, int], ...]


def _extension(a: _Obs, b: _Obs, veto_enabled: bool) -> _Extension:
    verified: list[tuple[_Obs, _Obs, int]] = []
    missing = False
    for local, other in ((a, b), (b, a)):
        for side in SIDES:
            if not local.interior[side]:
                continue
            axis = _AXIS_OF_SIDE[side]
            margin = max(local.seam_tol[axis], other.seam_tol[axis])
            if not _extends_beyond(other.box, local.window, side, margin):
                continue
            if _gap_to_border(local.box, local.window, side) <= local.seam_tol[axis]:
                verified.append((local, other, side))
            else:
                missing = True
    return _Extension(vetoed=veto_enabled and missing, verified=tuple(verified))


def _sliver_score(
    av: Box, bv: Box, seam_axes: set[int], stage
) -> float | None:
    """Sliver rescue inside a shared viewport, given the axes with verified seams."""
    if not seam_axes or _ios(av, bv) < stage.sliver_ios_threshold:
        return None
    clipped_iou = box_iou(av, bv)
    iou_x, iou_y = _axis_iou(av, bv, 0), _axis_iou(av, bv, 1)
    if seam_axes == {0}:
        return 0.5 * (clipped_iou + iou_y) if iou_y >= stage.perp_axis_1d_iou else None
    if seam_axes == {1}:
        return 0.5 * (clipped_iou + iou_x) if iou_x >= stage.perp_axis_1d_iou else None
    corner = min(iou_x, iou_y)
    return 0.5 * (clipped_iou + corner) if corner >= stage.corner_min_1d_iou else None


def _diagonal_score(fine: _Obs, coarse: _Obs, stage: CrossLevelConfig) -> float | None:
    """Guarded diagonal absorption of a seam-cut fine member by a coarser whole one."""
    if not (fine.resolution > coarse.resolution and coarse.whole and not fine.whole):
        return None
    cut_axes: set[int] = set()
    for side in SIDES:
        if not fine.interior[side]:
            continue
        axis = _AXIS_OF_SIDE[side]
        margin = max(fine.seam_tol[axis], coarse.seam_tol[axis])
        if _extends_beyond(coarse.box, fine.window, side, margin) and (
            _gap_to_border(fine.box, fine.window, side) <= fine.seam_tol[axis]
        ):
            cut_axes.add(axis)
    if not cut_axes:
        return None
    clipped = _clip(coarse.box, fine.window)
    if clipped is None or not _positive_overlap(fine.box, clipped):
        return None
    ios = _ios(fine.box, clipped)
    if ios < stage.diagonal_ios_threshold:
        return None
    cut_iou = min(_axis_iou(fine.box, clipped, axis) for axis in cut_axes)
    if cut_iou < stage.cut_axis_1d_iou:
        return None
    if stage.require_outer_perp_edge:
        aligned = False
        for axis in cut_axes:
            perp = 1 - axis
            tol = fine.seam_tol[perp]
            if (
                abs(fine.box[perp] - coarse.box[perp]) <= tol
                or abs(fine.box[perp + 2] - coarse.box[perp + 2]) <= tol
            ):
                aligned = True
        if not aligned:
            return None
    return 0.5 * (ios + cut_iou)


def _covis_score(a: _Obs, b: _Obs, stage, threshold: float, *, diagonal: bool) -> float | None:
    """Co-visible match: clipped IoU, optional sliver rescue, optional diagonal absorption."""
    if not _positive_overlap(a.box, b.box):
        return None
    ext = _extension(a, b, stage.enable_boundary_extension_check)
    if ext.vetoed:
        return None
    scores: list[float] = []
    shared = _clip(a.window, b.window)
    av = _clip(a.box, shared) if shared is not None else None
    bv = _clip(b.box, shared) if shared is not None else None
    if av is not None and bv is not None:
        min_x = stage.min_covis_dim_px * min(a.scale[0], b.scale[0])
        min_y = stage.min_covis_dim_px * min(a.scale[1], b.scale[1])
        if (
            av[2] - av[0] >= min_x
            and av[3] - av[1] >= min_y
            and bv[2] - bv[0] >= min_x
            and bv[3] - bv[1] >= min_y
        ):
            clipped_iou = box_iou(av, bv)
            if clipped_iou >= threshold:
                scores.append(clipped_iou)
            if stage.enable_sliver_rescue:
                axes = {_AXIS_OF_SIDE[side] for _, _, side in ext.verified}
                rescued = _sliver_score(av, bv, axes, stage)
                if rescued is not None:
                    scores.append(rescued)
    if diagonal:
        for fine, coarse in ((a, b), (b, a)):
            absorbed = _diagonal_score(fine, coarse, stage)
            if absorbed is not None:
                scores.append(absorbed)
    return max(scores) if scores else None


def _intra_edge(a: _Obs, b: _Obs, stage: IntraLevelConfig) -> float | None:
    if not stage.class_agnostic and a.class_id != b.class_id:
        return None
    if a.slice_id == b.slice_id:
        if not stage.enable_same_slice_matching or not _positive_overlap(a.box, b.box):
            return None
        iou = box_iou(a.box, b.box)
        return iou if iou >= stage.same_slice_iou_threshold else None
    if not stage.enable_overlap_matching:
        return None
    return _covis_score(a, b, stage, stage.covis_iou_threshold, diagonal=False)


def _cross_edge(a: _Obs, b: _Obs, stage: CrossLevelConfig) -> float | None:
    if a.level == b.level:
        return None  # already stitched within the level
    if not stage.class_agnostic and a.class_id != b.class_id:
        return None
    if a.whole and b.whole:
        if not stage.enable_whole_box_matching or not _positive_overlap(a.box, b.box):
            return None
        iou = box_iou(a.box, b.box)
        return iou if iou >= stage.iou_threshold else None
    if not stage.enable_cut_bridging:
        return None
    return _covis_score(
        a, b, stage, stage.covis_iou_threshold, diagonal=stage.enable_diagonal_cut_absorption
    )


# --------------------------------------------------------------------------- #
# Candidate enumeration (spatial index, or exhaustive oracle)
# --------------------------------------------------------------------------- #


def _sweep(indices: list[int], boxes: Sequence[Box], out: set[tuple[int, int]], skip=None) -> None:
    order = sorted(indices, key=lambda k: (boxes[k][0], k))
    for p, i in enumerate(order):
        a = boxes[i]
        for next_pos in range(p + 1, len(order)):
            j = order[next_pos]
            b = boxes[j]
            if b[0] >= a[2]:
                break
            if skip is not None and skip(i, j):
                continue
            if b[1] < a[3] and a[1] < b[3] and b[2] > a[0]:
                out.add((min(i, j), max(i, j)))


def _candidate_pairs(obs: Sequence[_Obs], *, cross: bool, exhaustive: bool) -> list[tuple[int, int]]:
    n = len(obs)
    if exhaustive:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    boxes = [o.box for o in obs]
    pairs: set[tuple[int, int]] = set()
    if cross:
        _sweep(list(range(n)), boxes, pairs, skip=lambda i, j: obs[i].level == obs[j].level)
        return sorted(pairs)
    by_slice: dict[int, list[int]] = {}
    windows: dict[int, Box] = {}
    for idx, o in enumerate(obs):
        assert o.slice_id is not None
        by_slice.setdefault(o.slice_id, []).append(idx)
        windows[o.slice_id] = o.window
    for members in by_slice.values():
        _sweep(members, boxes, pairs)
    slice_order = sorted(windows, key=lambda s: (windows[s][0], s))
    for p, sa in enumerate(slice_order):
        wa = windows[sa]
        for next_pos in range(p + 1, len(slice_order)):
            sb = slice_order[next_pos]
            wb = windows[sb]
            if wb[0] >= wa[2]:
                break
            shared = _clip(wa, wb)
            if shared is None:
                continue
            in_a = [i for i in by_slice[sa] if _positive_overlap(boxes[i], shared)]
            in_b = [j for j in by_slice[sb] if _positive_overlap(boxes[j], shared)]
            for i in in_a:
                for j in in_b:
                    if _positive_overlap(boxes[i], boxes[j]):
                        pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #


def _best(members: Sequence[_Obs]) -> _Obs:
    """Highest score, lowest stable ID on ties."""
    return min(members, key=lambda m: (-m.score, m.oid))


def _fuse(values: list[float], weights: list[float], ids: list[int], mode: str) -> float:
    if mode == "best_single" or len(values) == 1:
        k = min(range(len(values)), key=lambda i: (-weights[i], ids[i]))
        return values[k]
    if mode == "weighted_median":
        order = sorted(range(len(values)), key=lambda i: (values[i], ids[i]))
        half = 0.5 * sum(weights)
        acc = 0.0
        for i in order:
            acc += weights[i]
            if acc >= half:
                return values[i]
        return values[order[-1]]
    total = sum(weights)
    return sum(v * w for v, w in zip(values, weights)) / total


def _geometry_pool(members: Sequence[_Obs], stage, *, cross: bool) -> list[_Obs]:
    pool = list(members)
    whole = [m for m in members if m.whole]
    if stage.enable_whole_geometry_preference and whole:
        pool = whole
        if cross and stage.finest_whole_level_only:
            finest = min(pool, key=lambda m: (-m.resolution, m.level)).level
            pool = [m for m in pool if m.level == finest]
    return pool


def _resolve_box(members: Sequence[_Obs], stage, *, cross: bool) -> Box:
    pool = _geometry_pool(members, stage, cross=cross)
    if not stage.enable_edge_fusion:
        return _best(pool).box
    envelope_axes: set[int] = set()
    if (
        not cross
        and stage.cut_only_perp_mode == "envelope"
        and not any(m.whole for m in members)
    ):
        if all(m.seam_cut[LEFT] or m.seam_cut[RIGHT] for m in pool):
            envelope_axes.add(1)
        if all(m.seam_cut[TOP] or m.seam_cut[BOTTOM] for m in pool):
            envelope_axes.add(0)
    weighting = cross and stage.enable_resolution_weighting
    coords: list[float] = []
    for side in SIDES:
        axis = _AXIS_OF_SIDE[side]
        outer = min if side in (LEFT, TOP) else max
        eligible = [m for m in pool if not m.seam_cut[side]]
        if axis in envelope_axes or not eligible:
            coords.append(outer(m.box[side] for m in pool))
            continue
        finest_scale = min(m.scale[axis] for m in eligible) if weighting else 1.0
        weights = [
            max(_MIN_WEIGHT, m.score)
            * ((finest_scale / m.scale[axis]) ** stage.resolution_weight_power if weighting else 1.0)
            for m in eligible
        ]
        coords.append(
            _fuse(
                [m.box[side] for m in eligible],
                weights,
                [m.oid for m in eligible],
                stage.edge_fusion_mode,
            )
        )
    x1, y1, x2, y2 = coords
    if x2 <= x1:
        x1, x2 = min(m.box[0] for m in pool), max(m.box[2] for m in pool)
    if y2 <= y1:
        y1, y2 = min(m.box[1] for m in pool), max(m.box[3] for m in pool)
    return (x1, y1, x2, y2)


def _resolve_class(members: Sequence[_Obs], stage, *, cross: bool) -> int:
    if not stage.enable_class_voting or stage.class_voting_mode == "max_score":
        return _best(members).class_id
    whole = [m for m in members if m.whole]
    pool = whole if (stage.class_voting_mode == "whole_weighted" and whole) else list(members)
    totals: dict[int, float] = {}
    if cross and stage.class_resolution_power:
        voters = [m for m in pool if m.score > 0]
        if not voters:
            return min(m.class_id for m in pool)
        finest = max(m.resolution for m in voters)
        for m in voters:
            weight = (m.resolution / finest) ** stage.class_resolution_power
            totals[m.class_id] = totals.get(m.class_id, 0.0) + m.score * weight
    else:
        for m in pool:
            totals[m.class_id] = totals.get(m.class_id, 0.0) + m.score
    return min(totals, key=lambda c: (-totals[c], c))


def _resolve_score(members: Sequence[_Obs], stage) -> float:
    if not stage.enable_score_aggregation or stage.score_aggregation_mode == "max":
        return max(m.score for m in members)
    whole = [m for m in members if m.whole]
    peak = max(m.score for m in (whole or members))
    if stage.score_aggregation_mode == "consensus_boost":
        return min(1.0, peak + 0.02 * (len(members) - 1) * (1.0 - peak))
    return peak


def _resolve_cluster(members: Sequence[_Obs], stage, *, cross: bool) -> tuple[Box, int, float]:
    if len(members) == 1:
        member = members[0]
        return member.box, member.class_id, member.score
    return (
        _resolve_box(members, stage, cross=cross),
        _resolve_class(members, stage, cross=cross),
        _resolve_score(members, stage),
    )


def _strict_cut(
    box: Box, members: Sequence[_Obs], domain: tuple[float, float], tolerance_px: float
) -> bool:
    """A side is unresolved if it lies on an interior border unseen beyond by any member."""
    frame = (0.0, 0.0, *domain)
    for side in SIDES:
        axis = _AXIS_OF_SIDE[side]
        frame_tolerance = tolerance_px * min(m.scale[axis] for m in members)
        if _gap_to_border(box, frame, side) <= frame_tolerance:
            continue
        if all(
            m.interior[side]
            and _gap_to_border(box, m.window, side) <= tolerance_px * m.scale[axis]
            for m in members
        ):
            return True
    return False


def _merged_classes(class_id: int, members: Sequence[_Obs]) -> tuple[int, ...]:
    every = set().union(*(m.classes for m in members))
    return (class_id, *sorted(every - {class_id}))


# --------------------------------------------------------------------------- #
# Constrained stitching
# --------------------------------------------------------------------------- #


def _verifies(member: _Obs, box: Box, members: Sequence[_Obs], stage, *, cross: bool) -> bool:
    clipped = _clip(box, member.window)
    if clipped is not None and box_iou(member.box, clipped) >= stage.verify_covis_iou:
        return True
    on_rescue_path = stage.enable_cut_bridging if cross else stage.enable_overlap_matching
    if not on_rescue_path:
        return False
    if stage.enable_sliver_rescue and clipped is not None:
        for other in members:
            same_view = member.level == other.level if cross else member.slice_id == other.slice_id
            if same_view or not _positive_overlap(member.box, other.box):
                continue
            extension = _extension(member, other, stage.enable_boundary_extension_check)
            if extension.vetoed:
                continue
            axes = set()
            for local, _, side in extension.verified:
                axis = _AXIS_OF_SIDE[side]
                margin = max(member.seam_tol[axis], other.seam_tol[axis])
                if local is member and _extends_beyond(box, member.window, side, margin):
                    axes.add(axis)
            if _sliver_score(member.box, clipped, axes, stage) is not None:
                return True
    if cross and stage.enable_diagonal_cut_absorption:
        return any(
            other is not member and _diagonal_score(member, other, stage) is not None
            for other in members
        )
    return False


def _conflict(left: Sequence[_Obs], right: Sequence[_Obs], stage, *, cross: bool) -> bool:
    for x in left:
        for y in right:
            if cross:
                if x.level == y.level and x.whole and y.whole:
                    return True
            elif x.slice_id == y.slice_id and box_iou(x.box, y.box) < stage.same_slice_iou_threshold:
                return True
    return False


def _cluster(obs: list[_Obs], stage, *, cross: bool, exhaustive: bool) -> list[list[_Obs]]:
    if not stage.enable_merge:
        return [[o] for o in obs]
    rule = _cross_edge if cross else _intra_edge
    edges: list[tuple[float, float, int, int, int, int]] = []
    for i, j in _candidate_pairs(obs, cross=cross, exhaustive=exhaustive):
        score = rule(obs[i], obs[j], stage)
        if score is None:
            continue
        lo, hi = sorted((obs[i].oid, obs[j].oid))
        edges.append((-score, -(obs[i].score + obs[j].score), lo, hi, i, j))
    edges.sort()

    root = list(range(len(obs)))
    groups: dict[int, list[int]] = {i: [i] for i in range(len(obs))}

    def find(x: int) -> int:
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    check_exclusivity = stage.enable_transitive_stitching and stage.enable_exclusivity_check
    for *_, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        gi, gj = groups[ri], groups[rj]
        if not stage.enable_transitive_stitching and (len(gi) > 1 or len(gj) > 1):
            continue
        left, right = [obs[k] for k in gi], [obs[k] for k in gj]
        if check_exclusivity and _conflict(left, right, stage, cross=cross):
            continue
        union = left + right
        if stage.enable_cluster_verification:
            box = _resolve_box(union, stage, cross=cross)
            if not all(_verifies(m, box, union, stage, cross=cross) for m in union):
                continue
        keep, drop = (ri, rj) if ri < rj else (rj, ri)
        root[drop] = keep
        groups[keep] = sorted(groups[keep] + groups.pop(drop), key=lambda k: obs[k].oid)
    clusters = [[obs[k] for k in members] for members in groups.values()]
    return sorted(clusters, key=lambda c: min(m.oid for m in c))


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #


def _stable_ids(predictions: Sequence[SlicePrediction]) -> list[int]:
    """Stable member ID per prediction: rank of (level, slice, original ordinal)."""
    order = sorted(
        range(len(predictions)),
        key=lambda k: (predictions[k].level, predictions[k].slice_id, k),
    )
    ids = [0] * len(predictions)
    for rank, k in enumerate(order):
        ids[k] = rank
    return ids


def merge_within_level(
    predictions: Sequence[SlicePrediction],
    plan: FramePlan,
    recombination: RecombinationConfig,
    *,
    confidence_threshold: float,
    exhaustive: bool = False,
) -> tuple[LevelDetection, ...]:
    """Stage 1: inclusive confidence cutoff, lift to level coords, intra-level fusion."""
    stage = recombination.intra_level
    slices_by_id = {s.slice_id: s for s in plan.slices}
    ids = _stable_ids(predictions)
    out: list[LevelDetection] = []
    for level in plan.levels:
        domain = (float(level.width), float(level.height))
        obs: list[_Obs] = []
        for k, pred in enumerate(predictions):
            if pred.level != level.index or pred.score < confidence_threshold:
                continue
            spec = slices_by_id[pred.slice_id]
            obs.append(
                _make_obs(
                    oid=ids[k],
                    level=level.index,
                    slice_id=pred.slice_id,
                    box=spec.affine_slice_to_level.apply_box(pred.bbox_slice_xyxy),
                    window=_slice_window(spec),
                    scale=(1.0, 1.0),
                    domain=domain,
                    score=pred.score,
                    class_id=pred.class_id,
                    classes=frozenset((pred.class_id,)),
                    slice_ids=(pred.slice_id,),
                    member_ids=(ids[k],),
                    stage=stage,
                )
            )
        obs.sort(key=lambda o: o.oid)
        for members in _cluster(obs, stage, cross=False, exhaustive=exhaustive):
            box, class_id, score = _resolve_cluster(members, stage, cross=False)
            out.append(
                LevelDetection(
                    level=level.index,
                    bbox_level_xyxy=box,
                    score=score,
                    class_id=class_id,
                    source_slice_ids=tuple(sorted({s for m in members for s in m.slice_ids})),
                    merged_class_ids=_merged_classes(class_id, members),
                    viewport_level_xyxy=_enclosing([m.window for m in members]),
                    member_ids=tuple(sorted(i for m in members for i in m.member_ids)),
                )
            )
    return tuple(out)


def level_to_fullres_scale(plan: FramePlan, level_index: int) -> tuple[float, float]:
    """Realized per-axis scale (full-res px per level px) of one level."""
    fullres_w, fullres_h = plan.fullres_wh
    level = plan.level(level_index)
    return fullres_w / level.width, fullres_h / level.height


def _lift(box: Box, scale: tuple[float, float]) -> Box:
    return (box[0] * scale[0], box[1] * scale[1], box[2] * scale[0], box[3] * scale[1])


def merge_cross_level(
    level_detections: Sequence[LevelDetection],
    plan: FramePlan,
    recombination: RecombinationConfig,
    *,
    exhaustive: bool = False,
) -> tuple[tuple[FinalDetection, ...], int]:
    """Stage 2: lift by realized scale, cross-level fusion, strict-cut removal.

    Returns the final detections and how many strict-cut finals were removed.
    """
    stage = recombination.cross_level
    domain = (float(plan.fullres_wh[0]), float(plan.fullres_wh[1]))
    obs: list[_Obs] = []
    for det in level_detections:
        scale = level_to_fullres_scale(plan, det.level)
        obs.append(
            _make_obs(
                oid=det.stable_id,
                level=det.level,
                slice_id=None,
                box=_lift(det.bbox_level_xyxy, scale),
                window=_lift(det.viewport_level_xyxy, scale),
                scale=scale,
                domain=domain,
                score=det.score,
                class_id=det.class_id,
                classes=frozenset(det.merged_class_ids),
                slice_ids=det.source_slice_ids,
                member_ids=det.member_ids,
                stage=stage,
            )
        )
    obs.sort(key=lambda o: o.oid)
    finals: list[FinalDetection] = []
    removed = 0
    remove_cuts = stage.enable_merge and stage.enable_unresolved_cut_removal
    for members in _cluster(obs, stage, cross=True, exhaustive=exhaustive):
        box, class_id, score = _resolve_cluster(members, stage, cross=True)
        if remove_cuts and _strict_cut(box, members, domain, stage.cut_tolerance_px):
            removed += 1
            continue
        finals.append(
            FinalDetection(
                bbox_fullres_xyxy=box,
                score=score,
                class_id=class_id,
                source_levels=tuple(sorted({m.level for m in members})),
                merged_class_ids=_merged_classes(class_id, members),
                source_slice_ids=tuple(sorted({s for m in members for s in m.slice_ids})),
                member_ids=tuple(sorted(i for m in members for i in m.member_ids)),
            )
        )
    return tuple(finals), removed


def recombine_frame(
    predictions: Sequence[SlicePrediction],
    plan: FramePlan,
    recombination: RecombinationConfig,
    *,
    confidence_threshold: float,
    exhaustive: bool = False,
) -> Recombination:
    """Both stages for one frame."""
    levels = merge_within_level(
        predictions,
        plan,
        recombination,
        confidence_threshold=confidence_threshold,
        exhaustive=exhaustive,
    )
    finals, removed = merge_cross_level(levels, plan, recombination, exhaustive=exhaustive)
    return Recombination(level_detections=levels, final_detections=finals, cut_removed=removed)


def recombine(
    predictions: Sequence[SlicePrediction],
    plan: FramePlan,
    recombination: RecombinationConfig,
    *,
    confidence_threshold: float,
) -> tuple[tuple[LevelDetection, ...], tuple[FinalDetection, ...]]:
    """Both stages for one frame; returns (level_merge rows, final_merge rows)."""
    result = recombine_frame(
        predictions, plan, recombination, confidence_threshold=confidence_threshold
    )
    return result.level_detections, result.final_detections


__all__ = [
    "ALGORITHM_NAME",
    "ALGORITHM_VERSION",
    "FinalDetection",
    "LevelDetection",
    "Recombination",
    "SlicePrediction",
    "level_to_fullres_scale",
    "merge_cross_level",
    "merge_within_level",
    "recombine",
    "recombine_frame",
]

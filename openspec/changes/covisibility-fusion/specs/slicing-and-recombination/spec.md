## MODIFIED Requirements

### Requirement: Two-stage recombination strategies
The system SHALL confidence-filter detections, combine detections within each
level into level detections, and then map level detections to full resolution
and combine across levels into full-frame full-resolution detections. The
recombination configuration SHALL be a strict discriminated union keyed on
`method`, supporting `covis` (covisibility-fusion, the default) alongside the
legacy greedy strategies `nms` and `greedy_nmm`.

#### Scenario: Default suppression mode
- **WHEN** `method: nms` (legacy suppression mode) is configured without
  `prefer_whole_boxes`
- **THEN** each surviving detection's box is exactly one input box

#### Scenario: Default covisibility-fusion mode
- **WHEN** no recombination method is configured
- **THEN** the resolved method is `covis` with its documented `within_level`
  and `cross_level` defaults

#### Scenario: Fragment outranks whole detection
- **WHEN** a slice-clipped fragment and the whole detection of the same object
  match, and the fragment carries the higher score
- **THEN** under `greedy_nmm` (within its growth bound) or `covis`, the
  resulting box covers the whole object regardless of which member scored higher

#### Scenario: Final detection
- **WHEN** a detection survives cross-level recombination
- **THEN** its final box is in full-frame full-resolution coordinates and
  records its contributing source levels

## ADDED Requirements

### Requirement: Covisibility-fusion within-level matching and stitching
Under `method: covis`, Stage 1 SHALL track per-side interior border cuts at
strict (`cut_tolerance_px`) and adaptive (`seam_tolerance`) tolerances.
Overlapping-slice pairs SHALL match via Co-Visible IoU inside `V = W_a ∩ W_b`
with boundary-extension consistency (plus optional pullback `sliver_rescue`),
and same-slice pairs via plain IoU. Edges SHALL merge deterministically via
constrained graph stitching enforcing same-slice exclusivity and
`within_level.slice_verify_covis_iou`.

#### Scenario: Multi-tile object stitches across three slices
- **WHEN** a long thin object spans three adjacent tiles at one level (cut in
  every tile) with positive overlap between consecutive tiles
- **THEN** Stage 1 links the consecutive seam pairs into one cluster and
  reconstructs the full object spanning all three tiles with cut status cleared
  on all four sides

#### Scenario: Nested small object is not absorbed by an enclosing bounding box
- **WHEN** a small uncut object lies wholly inside a large diagonal object's
  bounding box
- **THEN** their Co-Visible IoU falls below threshold and boundary-extension and
  same-slice guards prevent merging, so both objects survive separately

#### Scenario: Pulled-back cut fragment still matches its whole neighbor
- **WHEN** detector jitter pulls a tile-cut edge inward beyond
  `cut_tolerance_px` but within `seam_tolerance`, while its uncut perpendicular
  axis agrees with the overlapping whole detection
- **THEN** `sliver_rescue` matches the pulled-back fragment to the whole
  detection instead of leaving a border duplicate

### Requirement: Covisibility-fusion edge-aware box fusion
Under `method: covis`, cluster boxes SHALL fuse each side independently via
`edge_fusion` (`weighted_mean`, `weighted_median`, or `best_single`). When
`prefer_whole_geometry` is enabled and whole members exist, only whole members
SHALL contribute coordinates; otherwise each side SHALL fuse only members uncut
on that side (or use outer extent / `cut_only_perp_mode` when cut-only), and
cut flags SHALL be recomputed against the union of contributing slice windows.

#### Scenario: Clipped side does not shrink a whole detection
- **WHEN** a tile-cut detection and a whole detection from an overlapping tile
  merge into one cluster
- **THEN** the clipped side never pulls the fused edge inward and the fused box
  is marked uncut on all four sides

#### Scenario: Multi-view fusion reduces unbiased edge noise
- **WHEN** an object is detected whole in multiple overlapping slices with
  independent edge perturbations
- **THEN** `edge_fusion: weighted_mean` averages corresponding uncut edges by
  weight rather than selecting one noisy box or inflating via envelope

### Requirement: Covisibility-fusion cross-level compilation
Under `method: covis`, Stage 2 SHALL match whole-vs-whole cross-level pairs by
full-resolution IoU (`>= cross_level.iou_threshold`), bridge seam-cut detections
via Co-Visible IoU and optional guarded `diagonal_cut_absorption` when
`allow_cut_bridging` is true, forbid bridging distinct whole same-level boxes,
verify clusters at `cross_level.level_verify_covis_iou`, weight box coordinates
by `score * (level_scale ** resolution_weight_power)`, and optionally drop
unresolved tile-cut finals.

#### Scenario: Finer resolution anchors box geometry across levels
- **WHEN** an object is detected whole at both a fine level and a coarser level
  with `resolution_weight_power: 2.0`
- **THEN** the fine level receives inverse-variance weight `(s_fine / s_coarse)^2`
  relative to the coarse level in fused box coordinates even when the coarse
  detection carries a slightly higher raw score

#### Scenario: Coarser whole box bridges disconnected finer cut halves
- **WHEN** a missing tile leaves two disconnected cut pieces at a finer level
  and a coarser level detects the whole object covering both
- **THEN** Stage 2 bridges both cut pieces with the coarser whole box into one
  uncut final detection without merging distinct whole finer-level objects

#### Scenario: Guarded diagonal cut absorption preserves nearby small cut teeth
- **WHEN** a small cut detection inside a giant diagonal object's bounding box
  touches the same tile border as the diagonal object but spans only a small
  fraction of the diagonal's cut-axis extent inside that tile
- **THEN** `cut_axis_1d_iou` rejects the false merge while still absorbing a
  true tight diagonal half spanning the diagonal's cut-axis extent

### Requirement: Covisibility-fusion class voting and score aggregation
Under `method: covis`, class assignment SHALL follow `cross_level.class_voting`
(`whole_weighted`, `all_weighted`, or `max_score`) weighted by
`score * (level_scale ** cross_level.class_resolution_power)`, and final
confidence SHALL follow `cross_level.score_aggregation`
(`max_whole_preferred`, `max`, or `consensus_boost`), recording all distinct
cluster classes on `merged_class_ids` with the resolved class first.

#### Scenario: Cut fragment class flip does not override a whole detection
- **WHEN** a tile-cut detection is misclassified with higher raw score than an
  overlapping whole detection of the true class under
  `class_voting: whole_weighted`
- **THEN** the merged detection carries the whole detection's class and records
  the losing cut class in `merged_class_ids`

### Requirement: Exact spatial candidate indexing for covisibility-fusion
Covisibility-fusion candidate generation SHALL prune non-overlapping pairs
(tile-grid neighbor windows and overlap-strip filtering in Stage 1;
`x1`-sorted sweep-and-prune in Stage 2) while producing output identical to an
unpruned all-pairs evaluation.

#### Scenario: Indexed and unpruned outputs agree exactly
- **WHEN** the same frame predictions are recombined with spatial candidate
  indexing versus exhaustive all-pairs candidate generation
- **THEN** the resulting detections, bounding boxes, scores, and classes are
  identical

### Requirement: Strict schema invariants for covisibility-fusion
Configuration validation SHALL reject contradictory `covis` settings at load
time, enforcing ordered tolerance bounds (`cut_tolerance_px <= seam_tolerance.min_px <= max_px`),
consistent stage thresholds (`slice_verify_covis_iou <= covis_iou_threshold <= same_slice_iou_threshold`,
`level_verify_covis_iou <= cross_level.iou_threshold`, `corner_min_1d_iou <= perp_axis_1d_iou`),
and `diagonal_cut_absorption.enabled` requiring `allow_cut_bridging`.

#### Scenario: Contradictory consistency threshold rejected
- **WHEN** `recombination.within_level.slice_verify_covis_iou` exceeds
  `recombination.within_level.covis_iou_threshold`
- **THEN** configuration validation fails before inference or evaluation starts

#### Scenario: Diagonal absorption without cut bridging rejected
- **WHEN** `recombination.cross_level.diagonal_cut_absorption.enabled` is true
  and `recombination.cross_level.allow_cut_bridging` is false
- **THEN** configuration validation fails before inference or evaluation starts

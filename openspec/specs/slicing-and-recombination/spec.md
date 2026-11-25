# Slicing and Recombination Specification

## Purpose

Current multi-resolution frame planning, slice emission, affine provenance,
target projection, and two-stage detection recombination.

## Requirements

### Requirement: Resolution stack policies
The system SHALL support `auto` and `start_then_geometric` level policies, and
level index zero SHALL mean full resolution whenever full resolution is
present. The level policy SHALL be evaluated per command from that command's
resolved configuration, and SHALL NOT be fixed by the checkpoint for commands
that build their pyramid at runtime.

#### Scenario: Stack starts below full resolution
- **WHEN** `start_then_geometric.start_scale` is less than one
- **THEN** the first emitted level is numbered one

#### Scenario: Runtime policy differs from the trained policy
- **WHEN** an infer or eval command resolves a level policy differing from the one
  recorded in the checkpoint contract
- **THEN** the pyramid is planned from the resolved policy, and emitted slices
  retain the emitted size fixed by the contract

### Requirement: Complete deterministic tiling
Every planned level SHALL be fully covered by deterministic overlapping
windows, with the last window on each non-short axis clamped to the far edge.

#### Scenario: Axis shorter than nominal
- **WHEN** one level axis is shorter than the nominal slice size
- **THEN** one span covers that axis and the emitted pixels are stretched to
  nominal size

### Requirement: Invertible slice provenance
Every emitted slice SHALL record per-axis affine transforms from emitted-slice
coordinates to level and full-resolution coordinates.

#### Scenario: Round-trip box
- **WHEN** a full-resolution box is projected into a retained slice and mapped
  back through the recorded affine
- **THEN** the coordinates agree within floating-point tolerance

### Requirement: Sharp-source stretch
The system SHALL source stretched windows from the finest available level
whose mapped window is at least the emitted size on both axes, falling back to
the full-resolution frame.

#### Scenario: Whole coarse level is stretched
- **WHEN** a coarse whole-level window is smaller than nominal
- **THEN** the emitted slice is not upscaled from that coarse level's pixels

### Requirement: Two-stage recombination strategies
The system SHALL confidence-filter detections, match them within each level, then
map winners to full resolution and match across levels. Each stage SHALL select
cluster winners by score with a deterministic tie-break, and SHALL either
discard the non-winning members (`nms`) or replace the winner's box with the
axis-aligned envelope of the whole cluster (`greedy_nmm`), keeping the winner's
score and class in both modes. The default method SHALL be `nms`; merging SHALL be
available as a selectable option.

#### Scenario: Fragment outranks whole detection
- **WHEN** a slice-clipped fragment and the whole detection of the same object
  match, and the fragment carries the higher score
- **THEN** under `greedy_nmm` the merged box covers the whole object regardless of
  which member won

#### Scenario: Default suppression mode
- **WHEN** no method is configured
- **THEN** each surviving detection's box is exactly one input box

#### Scenario: Final detection
- **WHEN** a detection survives cross-level matching
- **THEN** its final box is in full-frame full-resolution coordinates and records
  its contributing source levels

### Requirement: Bounded merge growth
A merge SHALL replace the winner's box with the cluster envelope only when the
envelope's area is at most a configured multiple of the winner's own area;
otherwise the winner SHALL retain its own box. Matched members SHALL be consumed
either way, so the bound never changes how many detections survive — only their
geometry. The bound SHALL be recorded in the recombination identity regardless of
the selected method.

#### Scenario: Large false positive contains a small true detection
- **WHEN** a small high-scoring detection matches a much larger low-scoring box
  whose envelope would exceed the bound
- **THEN** the surviving detection keeps its own box and the larger box is still
  removed as a duplicate

#### Scenario: Bound does not change detection count
- **WHEN** the same input is recombined at two different growth bounds
- **THEN** the number of surviving detections is equal

### Requirement: Configurable match metric
Cluster membership SHALL be decided by a configurable metric —
intersection-over-union or intersection-over-smaller — compared strictly greater
than the stage threshold. The default SHALL be intersection-over-smaller, because
a slice-clipped fragment is a strict subset of its whole detection and therefore
cannot exceed any usable intersection-over-union threshold.

#### Scenario: Nested fragment
- **WHEN** one detection is wholly contained in another
- **THEN** intersection-over-smaller matches them and
  intersection-over-union equals their area ratio

#### Scenario: Threshold boundary
- **WHEN** the metric equals the threshold exactly
- **THEN** the pair does not match

### Requirement: Class-agnostic matching by default
Matching SHALL ignore class by default, so that one object cannot retain two
detections that differ only in class, and the highest-scoring member's class
SHALL become the merged detection's class. Class-aware matching SHALL remain
selectable.

#### Scenario: Duplicate with disagreeing class
- **WHEN** two detections of the same object carry different classes and match
- **THEN** one detection survives, carrying the higher-scoring member's class

#### Scenario: Class-aware ablation
- **WHEN** class-agnostic matching is disabled
- **THEN** a detection only matches detections of its own class

### Requirement: Whole boxes outrank tile-cut boxes
When `recombination.prefer_whole_boxes` is enabled, a cluster whose top-scoring
member ends on an interior border of its own slice SHALL take the box of its
highest-scoring member that was seen whole, else the cluster envelope under the
merge-growth bound, keeping the top-scoring member's score and class. Borders
on the level's own edge SHALL NOT count as cuts. The option SHALL default to off.

#### Scenario: Cut half outscores the whole object
- **WHEN** a box cut by one slice's border outscores the matching whole box from
  an overlapping slice
- **THEN** the merged detection has the whole box and the cut box's score

#### Scenario: No slice saw the object whole
- **WHEN** an object wider than the overlap is cut by both slices that see it
- **THEN** the merged detection is the envelope of the cut pieces

#### Scenario: Option off
- **WHEN** `prefer_whole_boxes` is not enabled
- **THEN** recombination output is unchanged (no whole-box promotion occurs),
  while the boolean flag is still hashed unconditionally in
  `recombination_hash` (`level_merge` and `final_merge`, version 5) and
  `config_hash`

### Requirement: Optional removal of tile-cut final boxes
When `recombination.drop_tile_edge_boxes` is enabled, final detections whose box
is still cut by tiling SHALL be removed after cross-level matching. A box is still
cut when it is a single slice's box ending on that slice's interior border, or a
stitched envelope with a side that no contributing slice extends past. Enabling
it SHALL require `prefer_whole_boxes`, and the boolean flag SHALL be hashed
unconditionally in the `final_merge` `recombination_hash` (version 5) and
`config_hash`.

#### Scenario: Lone sliver at a tile border
- **WHEN** a final detection is a single slice's box ending on that slice's
  interior border and no slice saw the object whole
- **THEN** it is removed

#### Scenario: Object split across tiles
- **WHEN** a stitched envelope's sides are each seen past by some contributing
  slice
- **THEN** it is kept

#### Scenario: Removal without whole-box preference
- **WHEN** `drop_tile_edge_boxes` is enabled without `prefer_whole_boxes`
- **THEN** configuration validation fails

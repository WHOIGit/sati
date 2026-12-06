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

### Requirement: Class-agnostic matching by default
Each stage SHALL default to `class_agnostic=true`. A class-aware stage SHALL admit edges only between members with equal input classes. Stage 2 SHALL use the resolved class of each level detection.

#### Scenario: Class-aware ablation
- **WHEN** only the cross-level stage enables class-aware matching
- **THEN** intra-level clusters and their classes stay fixed and two differently classified level detections cannot match.

#### Scenario: Duplicate with disagreeing class
- **WHEN** a class-agnostic stage merges observations with different classes
- **THEN** one detection survives with the class resolved by that stage's voting policy.

### Requirement: Two-stage covisibility fusion
SATI SHALL use only `covis_fusion`. Its strict recombination config SHALL contain only `intra_level` and `cross_level`, both enabled by default. Each stage SHALL read only its own settings and input observations. Bypass SHALL preserve one output per accepted input, transform coordinates, retain provenance and skip all child operations. The prediction confidence cutoff SHALL apply before either stage.

#### Scenario: Bypass both stages
- **WHEN** both stages set `enable_merge=false`
- **THEN** each accepted slice prediction produces one level detection and one full-resolution final detection with its original class, score and contributing slice and level.

#### Scenario: Retired flat settings
- **WHEN** an authored or replayed config supplies `recombination.method` or a legacy growth bound
- **THEN** strict validation rejects the obsolete fields.

### Requirement: Stage controls and disabling values
Each stage SHALL support the following controls in deterministic comparisons on the same inputs. Matching, seam rescue, transitive stitching, exclusivity, verification and whole-geometry preference are built into each applicable stage.

#### Scenario: Select a stage control
- **WHEN** a stage uses a setting in the table
- **THEN** its behavior follows the corresponding row.

| Scope | Setting | Effect |
|---|---|---|
| Both | `enable_merge=false` | Bypass the stage and preserve each accepted observation. |
| Both | `class_agnostic=false` | Only equal input classes can match. |
| Intra | `same_slice_iou_threshold=1.0` | Only identical boxes can match within a slice. |
| Both | `edge_fusion_mode=best_single` | Select the highest-weight eligible coordinate for each edge. |
| Intra | `cut_only_perp_mode=fuse_uncut` | Apply ordinary per-side fusion on the perpendicular axis of a cut-only cluster. |
| Both | `class_voting_mode=max_score` | Use the highest-scoring member's class. |
| Both | `score_aggregation_mode=max` | Use the maximum score across all members. |
| Cross | `resolution_weight_power=0` | Give geometry weights no resolution factor. |
| Cross | `enable_unresolved_cut_removal=false` | Keep strictly cut finals. |

#### Scenario: Disable resolution weighting
- **WHEN** the cross-level stage uses weighted mean geometry and resolution power zero
- **THEN** the eligible coordinates are weighted by score alone.

### Requirement: Viewport matching and constrained stitching
Intra-level pairs SHALL match by same-slice IoU or viewport-clipped IoU with minimum visible dimensions, boundary consistency and sliver rescue. Cross-level pairs SHALL match by full-resolution IoU for whole pairs or co-visible overlap for cut pairs, with guarded diagonal absorption. Every path SHALL require positive intersection and inclusive thresholds. Exclusivity and verification checks SHALL guard every proposed union.

#### Scenario: Independent cluster verification
- **WHEN** a stage proposes a union, even with a zero matching threshold
- **THEN** each member must meet its fixed viewport-clipped verification IoU (0.40 intra-level, 0.30 cross-level) or qualify for a seam rescue.

#### Scenario: Candidate enumeration is exact
- **WHEN** spatial indexing and exhaustive enumeration process the same observations
- **THEN** they yield identical ordered outputs, including contributor provenance and ties.

#### Scenario: Three-tile spine
- **WHEN** consecutive clipped observations satisfy both minimum dimensions and match and verification thresholds, all four outer sides are observed, and stitching is enabled
- **THEN** the three observations form one uncut level detection. A seam narrower than the minimum cannot supply a co-visible edge.

#### Scenario: Cut bridge with a whole coarse view
- **WHEN** a coarser whole observation passes bridging and verification against two disconnected finer fragments
- **THEN** both can join the same cluster while exclusivity prevents joining two distinct whole observations from one level.

#### Scenario: Guarded diagonal absorption
- **WHEN** a fine seam-cut tip satisfies the diagonal IoS and outer-edge tests but spans less than the required fraction by cut-axis 1D IoU
- **THEN** the diagonal exception cannot supply an edge.

#### Scenario: Clipping creates an apparent outer edge
- **WHEN** a fine observation aligns only with the tile boundary introduced by clipping the coarse box
- **THEN** the outer-edge guard rejects diagonal absorption. IoS and cut-axis IoU still use the clipped coarse box.

#### Scenario: Verifying slivers observed at different scales
- **WHEN** a provisional cluster needs sliver rescue to retain a member
- **THEN** a contributing observation must verify that seam, and the proposed geometry must extend beyond it by more than both observations' seam tolerances.

### Requirement: Stage-local geometry, class and score resolution
Each stage SHALL resolve geometry, class and confidence independently using its own config. Seam cuts SHALL govern whole-preferred geometry, voting and scoring. Strict interior cuts SHALL govern final removal. The level-to-full-resolution lift SHALL use realized per-axis scale. Cross-level voting SHALL count each level detection once with its resolved class and score. Final provenance SHALL retain all contributing slice classes.

#### Scenario: Pulled-back misclassified tip
- **WHEN** an edge lies 8 level pixels from an interior border with strict tolerance 2.5 and seam tolerance 14, and the tip merges with a correctly classified whole view
- **THEN** the tip is seam-cut for whole preference, the whole view determines whole-preferred geometry, class and score, and the tip alone would survive strict-cut removal.

#### Scenario: Stage-local cut tolerance
- **WHEN** the cross-level tolerance changes
- **THEN** enabled final removal uses the new tolerance against contributor windows and reports the number removed. With removal disabled the complete result stays identical.

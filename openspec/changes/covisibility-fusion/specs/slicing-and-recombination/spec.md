## MODIFIED Requirements

### Requirement: Class-agnostic matching by default
Each stage SHALL default to `class_agnostic=true`. A class-aware stage SHALL admit edges only between members with equal input classes. Stage 2 SHALL use the resolved class of each level detection.

#### Scenario: Class-aware ablation
- **WHEN** only the cross-level stage enables class-aware matching
- **THEN** intra-level clusters and their classes stay fixed and two differently classified level detections cannot match.

#### Scenario: Duplicate with disagreeing class
- **WHEN** a class-agnostic stage merges observations with different classes
- **THEN** one detection survives with the class resolved by that stage's voting policy.

## REMOVED Requirements

### Requirement: Two-stage recombination strategies
**Reason**: The selectable greedy strategies are replaced by a single covisibility fusion algorithm.
**Migration**: Configure the two stages under recombination.intra_level and recombination.cross_level.

### Requirement: Bounded merge growth
**Reason**: Geometry is resolved per edge or from a selected observation.
**Migration**: Remove the legacy growth bound from authored configs.

### Requirement: Configurable match metric
**Reason**: Each matching rule defines its own metric and inclusive threshold.
**Migration**: Configure thresholds on the active stage.

### Requirement: Whole boxes outrank tile-cut boxes
**Reason**: Stage-local geometry preference, voting and scoring resolve these choices independently.
**Migration**: Remove the flat whole-box promotion flag.

### Requirement: Optional removal of tile-cut final boxes
**Reason**: Final removal uses the cross-level strict cut mask.
**Migration**: Use `cross_level.enable_unresolved_cut_removal`.

## ADDED Requirements

### Requirement: Two-stage covisibility fusion
SATI SHALL use only `covis_fusion`. Its strict recombination config SHALL contain only `intra_level` and `cross_level`, both enabled by default. Each stage SHALL read only its own settings and input observations. Bypass SHALL preserve one output per accepted input, transform coordinates, retain provenance and skip all child operations. The prediction confidence cutoff SHALL apply before either stage.

#### Scenario: Bypass both stages
- **WHEN** both stages set `enable_merge=false`
- **THEN** each accepted slice prediction produces one level detection and one full-resolution final detection with its original class, score and contributing slice and level.

#### Scenario: Retired flat settings
- **WHEN** an authored or replayed config supplies `recombination.method` or a legacy growth bound
- **THEN** strict validation rejects the obsolete fields.

### Requirement: Independent ablation switches
Each stage SHALL expose the following boolean controls, defaulting to true. Disabling one rule SHALL yield the behavior below. A disabled parent makes subordinate options inert. Comparing enabled rules against the same inputs SHALL use deterministic edge and member ordering.

#### Scenario: Isolate one substep
- **WHEN** the named control is disabled in the indicated stage with its parent active
- **THEN** that stage exhibits the corresponding behavior below.

| Scope | Control | Disabled behavior |
|---|---|---|
| Both | `enable_merge` | Pass through each accepted observation in the target coordinate space. |
| Intra | `enable_same_slice_matching` | Skip same-slice duplicate edges. |
| Intra | `enable_overlap_matching` | Skip edges between different slices. |
| Cross | `enable_whole_box_matching` | Skip whole-to-whole edges. |
| Cross | `enable_cut_bridging` | Skip edges involving a seam-cut member, including diagonal absorption. |
| Both | `enable_boundary_extension_check` | Omit the boundary-extension veto. Rescue still requires positive seam evidence. |
| Both | `enable_sliver_rescue` | Omit the sliver exception from matching and verification. |
| Cross | `enable_diagonal_cut_absorption` | Omit the diagonal exception from matching and verification. |
| Both | `enable_transitive_stitching` | Accept disjoint direct pairs only, in edge order. |
| Both | `enable_exclusivity_check` | Skip component conflict checks. Pair eligibility still applies. |
| Both | `enable_cluster_verification` | Skip the proposed cluster's member-by-member geometry check. |
| Both | `enable_edge_fusion` | Copy the highest-score geometry-eligible member's box, with stable ties. |
| Both | `enable_whole_geometry_preference` | Include cut members in the geometry pool. Per-side eligibility still applies during fusion. |
| Cross | `enable_resolution_weighting` | Use unit resolution factors for geometry. |
| Both | `enable_class_voting` | Select the highest-score member's class, with stable ties. |
| Both | `enable_score_aggregation` | Take the maximum input score in the cluster. |
| Cross | `enable_unresolved_cut_removal` | Emit strict-cut finals alongside whole finals. |

#### Scenario: Independent geometry and class
- **WHEN** edge fusion is disabled and voting is enabled
- **THEN** geometry comes from one eligible member and the voted class can differ from that member's class.

#### Scenario: Isolate transitive stitching
- **WHEN** edges link A to B and B to C, and transitive stitching is disabled
- **THEN** at most one pair merges and the third observation survives as a singleton before any final cut removal.

### Requirement: Viewport matching and constrained stitching
Intra-level pairs SHALL match by same-slice IoU or viewport-clipped IoU with minimum visible dimensions, boundary consistency and optional sliver rescue. Cross-level pairs SHALL match by full-resolution IoU for whole pairs or co-visible overlap for cut pairs, with optional guarded diagonal absorption. Every path SHALL require positive intersection and inclusive thresholds. Enabled exclusivity and verification checks SHALL guard every proposed union.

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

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

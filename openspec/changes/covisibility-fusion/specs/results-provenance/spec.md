## MODIFIED Requirements

### Requirement: Absorbed class provenance
Each merge row SHALL list every distinct contributing slice class in `merged_class_ids`, with the resolved class first and remaining IDs ascending. This SHALL hold for voting, fallback selection and bypasses.

#### Scenario: One level detection carries a disagreement
- **WHEN** a final cluster contains one level detection that absorbed two classes
- **THEN** the final list retains both even though the level detection supplied one vote. A single original slice prediction yields a one-element list.

#### Scenario: Agnostic merge over disagreeing classes
- **WHEN** a class-agnostic stage merges different input classes
- **THEN** the row records every contributing class with its resolved class first.

#### Scenario: No disagreement
- **WHEN** all original contributors have the same class
- **THEN** the list contains that class exactly once.

### Requirement: Result provenance
Each result row SHALL record applicable config, dataset, prepared dataset, target schema, class mapping, model config, trained and effective preprocessing, checkpoint and scoped recombination identities plus frame/split/run/schema context. Level hashes SHALL include the input cutoff and effective intra-level settings. Final hashes SHALL also include effective cross-level settings. Parameter activity SHALL depend only on configuration.

#### Scenario: Metric change moves identity
- **WHEN** an active cross-level parameter changes
- **THEN** the final merge and infer/eval config hashes change while the level merge hash, level detection values, and compatibility identities stay fixed.

#### Scenario: Re-sliced run is self-describing
- **WHEN** a result row is read without its run directory
- **THEN** the reader can compare its trained and effective preprocessing identities to establish whether the run re-sliced. Without overrides those identities are equal.

#### Scenario: Final merge provenance
- **WHEN** a final row is written
- **THEN** its merge identity includes the input cutoff and effective settings of both stages.

#### Scenario: Unoverridden run
- **WHEN** the runtime pyramid uses the checkpoint's preprocessing
- **THEN** the effective and trained preprocessing identities match.

### Requirement: Command-aware config identity
The pure command-scoped config hash SHALL cover active behavioral fields. Exclude output blocks, output and cache roots, experiment name, training device, rendering, backend NMS settings, generated runtime identities and inactive command branches. Infer and eval SHALL include the prediction confidence cutoff and effective fusion settings.

#### Scenario: Output directory changes
- **WHEN** only output placement, experiment name or training device changes
- **THEN** config hash and config ID stay equal.

### Requirement: Current config identity
Config identity SHALL use the bare config namespace, omit PortablePath fields including local weight URIs, include library weight asset names, and use the same effective fusion projection as the merge hash sources and hash inspection. Resolved configuration SHALL retain inactive fields. Initialization checkpoint bytes SHALL be recorded separately in Wave 2 init_checkpoint_hash.

#### Scenario: Inactive descendant
- **WHEN** cut bridging is disabled and only the diagonal switch or its axis threshold changes
- **THEN** both recombination digests, their sources and the infer/eval config hash are identical while resolved configs expose the difference.

#### Scenario: Shared threshold still in use
- **WHEN** intra-level same-slice matching is disabled, overlap matching and transitive stitching remain enabled, and exclusivity still checks same-slice conflicts
- **THEN** changing the same-slice threshold changes both merge hashes and infer/eval config identity.

#### Scenario: Strict tolerance with removal disabled
- **WHEN** strict-cut removal is disabled on an enabled cross-level stage
- **THEN** changing its strict tolerance leaves the complete recombination result and the final-merge and infer/eval config identities equal.

#### Scenario: Only direct pairs can merge
- **WHEN** a stage disables transitive stitching
- **THEN** toggling exclusivity has no effect on the stage's projection or dependent hashes.

#### Scenario: Idle fusion parameter
- **WHEN** cross-level resolution weighting is disabled and only its geometry exponent changes
- **THEN** the exponent is absent from effective hash sources; re-enabling the weighting makes it effective when geometry fusion uses it.

#### Scenario: Checkout relocation
- **WHEN** equivalent behavior resolves under two roots
- **THEN** config identity is equal

#### Scenario: Bare namespace
- **WHEN** a config-hash source is produced
- **THEN** its top-level keys are config field names, not a `config` wrapper

#### Scenario: Local initialization checkpoint recorded separately
- **WHEN** training runs with `model.weights.source=checkpoint`
- **THEN** `config_hash` stays pure (`reads_inputs=False`) and the checkpoint
  file's bytes are recorded in `init_checkpoint_hash` in `manifest.json`

### Requirement: Declared unhashed behavioral configuration
Per-slice backend NMS IoU and class policy SHALL be recorded in resolved configs and excluded from behavioral and compatibility hashes. The prediction confidence cutoff SHALL be recorded and hashed for infer/eval config and for both recombination scopes because it filters the inputs even to bypassed stages. It SHALL be excluded from compatibility identities.

#### Scenario: Recorded but not identity-bearing
- **WHEN** only prediction.iou or prediction.agnostic_nms changes
- **THEN** resolved configs show the difference and all hashes of configuration and recombination remain equal.

#### Scenario: Accidental inclusion is caught
- **WHEN** the infer/eval config projection includes the whole prediction block
- **THEN** the hash-source test detects the unintended inclusion of backend NMS settings.

#### Scenario: Cutoff changes with bypassed stages
- **WHEN** both stages are bypassed and the input confidence cutoff changes
- **THEN** both scoped merge hashes and the infer/eval config hash change.

## REMOVED Requirements

### Requirement: Per-strategy merge identity
**Reason**: SATI now has one versioned recombination algorithm.
**Migration**: Use the recorded covis_fusion identity for new runs.

## ADDED Requirements

### Requirement: Covisibility fusion identity
Merge rows SHALL identify `covis_fusion` in `merge_strategy_name`; both scoped hash sources SHALL carry the algorithm name and strategy version 2, including when stages pass observations through.

#### Scenario: No clustering enabled
- **WHEN** both stages are bypassed
- **THEN** the recorded identity still identifies the algorithm version, row scope, input cutoff and applicable stage bypasses.

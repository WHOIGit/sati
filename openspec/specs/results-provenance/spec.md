# Results and Provenance Specification

## Purpose

Current canonical results, compatibility identities, metadata, and inspection.

## Requirements

### Requirement: Tall detection results
The system SHALL write explicit-schema tables under the active `results/`
directory with `frame_metadata`, optional `slice_prediction`, `level_merge`,
and `final_merge`; eval uses `validation_results.parquet` and infer uses
`predictions.parquet`. The shared schema SHALL include the absorbed-class list
on merge rows.

#### Scenario: Stage-specific nulls
- **WHEN** a row type does not use a column
- **THEN** the shared schema writes a typed null

#### Scenario: Schema widened
- **WHEN** merge rows gain the absorbed-class column
- **THEN** the results and sidecar schema version increases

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

### Requirement: Shared canonical hash mechanics
Hash sources SHALL be declared in a Honbu `HashRegistry` using Honbu's
canonical-JSON encoder (`sha256:` prefix) and type-driven field exclusion via
Honbu markers (`PortablePath`, `DIRECTIVE`, `DERIVED`, `TEMPLATED`) rather
than custom marker walkers or hand-maintained key lists.

#### Scenario: Equal trees hash identically
- **WHEN** two source trees are structurally equal
- **THEN** they serialize to identical canonical bytes and the same digest

#### Scenario: New derived field
- **WHEN** a field marked `DERIVED` or `DIRECTIVE` is added to the schema
- **THEN** it is excluded from `config_hash` automatically without editing the
  hashing module

#### Scenario: Portable path only
- **WHEN** two configs differ only in `PortablePath`-marked fields
- **THEN** those fields are absent from behavioral sources and the digests are
  equal

### Requirement: Verifiable metadata sidecar
`_metadata.json` SHALL validate strictly, preserve ordered numeric class
mappings, pair hashes with exact sources carrying their `version` field in the
config's key namespace, and distinguish constants from row-varying recombination
identities. It SHALL record the effective preprocessing identity with its exact
source alongside the checkpoint's preprocessing identity. It SHALL NOT imply that
equal identities guarantee equal detections while any behavioral configuration is
declared unhashed.

#### Scenario: Hash version mismatch
- **WHEN** a stored source and its `version` disagree with the recorded digest
- **THEN** validation or verification fails

#### Scenario: Comparing two runs with equal identities
- **WHEN** a reader compares two runs whose compatibility identities are all equal
- **THEN** the declared unhashed prediction parameters must still be checked in the
  resolved configuration before concluding the runs are behaviorally identical

#### Scenario: Re-sliced run sidecar
- **WHEN** a run overrides slice geometry
- **THEN** the sidecar carries the effective preprocessing source describing the
  pyramid used, and it verifies against the recorded effective digest

### Requirement: Target schema compatibility identity
`target_schema_hash` SHALL describe the task type and the target/coordinate
convention (top-left, half-open `xyxy`), excluding labels. The coordinate
convention SHALL be a versioned constant of the source, not authored
configuration; authored `task` config SHALL carry only `type`.

#### Scenario: Label rename
- **WHEN** only a display name changes
- **THEN** target schema identity stays stable and class mapping identity changes

#### Scenario: Coordinate convention is not authored
- **WHEN** a config is authored
- **THEN** it exposes no box-format, bounds, or origin fields and the convention
  is fixed inside the target schema source

### Requirement: Prepared dataset identity provenance
Prepared identity SHALL be distinct from logical dataset and preprocessing
identity in products, checkpoints, lifecycle manifests, and results.

#### Scenario: Different target gates
- **WHEN** prepared variants share raw data
- **THEN** results share dataset identity but not prepared identity

### Requirement: Model artifact identity
`checkpoint_hash` SHALL identify canonical checkpoint bytes and `model_hash`
exported portable-model bytes; no checkpoint ID SHALL be generated.

#### Scenario: Exported model
- **WHEN** a model is exported
- **THEN** both byte identities are recorded without interchangeability

### Requirement: Command-aware config identity
The pure command-scoped config hash SHALL cover active behavioral fields. Exclude output blocks, output and cache roots, experiment name, training device, rendering, backend NMS settings, generated runtime identities and inactive command branches. Infer and eval SHALL include the prediction confidence cutoff and effective fusion settings.

#### Scenario: Output directory changes
- **WHEN** only output placement, experiment name or training device changes
- **THEN** config hash and config ID stay equal.

### Requirement: Current config identity
Config identity SHALL use the bare config namespace, omit PortablePath fields including local weight URIs, include library weight asset names, and use the same effective fusion projection as the merge hash sources and hash inspection. Resolved configuration SHALL retain inactive fields. Initialization checkpoint bytes SHALL be recorded separately in Wave 2 init_checkpoint_hash.

#### Scenario: Class-aware stage
- **WHEN** a stage requires equal input classes and only its voting mode changes
- **THEN** the merge hash sources and digests and infer/eval config hashes stay equal while resolved configs record the authored mode.

#### Scenario: Strict tolerance with removal disabled
- **WHEN** strict-cut removal is disabled on an enabled cross-level stage
- **THEN** changing its strict tolerance leaves the complete recombination result and the final-merge and infer/eval config identities equal.

#### Scenario: Stage bypass
- **WHEN** a stage is bypassed
- **THEN** its effective settings consist solely of `enable_merge=false`.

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

### Requirement: Model compatibility projection
`model_config_hash` SHALL cover buildable architecture, resolved input shape,
and output dimensions while excluding initialization, training,
recombination, and output policy.

#### Scenario: Different initialization
- **WHEN** identical architectures use different initialization checkpoints
- **THEN** model hashes match while config hashes may differ

### Requirement: Current model and compatibility identities
The Honbu `HashRegistry` SHALL declare pure `config_hash`, `target_schema_hash`,
`model_config_hash`, `preprocessing_hash`, `effective_preprocessing_hash`, and
fanned `recombination_hash` (`level_merge`, `final_merge`), plus Wave 2
`dataset_hash`, `prepared_dataset_hash`, `class_mapping_hash`,
`init_checkpoint_hash`, `checkpoint_hash`, and `model_hash`. Both preprocessing
hashes SHALL share one source definition and `version` (contract vs. runtime).

#### Scenario: Version update
- **WHEN** a source definition changes
- **THEN** its `version` and digest change

#### Scenario: Shared source definition
- **WHEN** the preprocessing source definition is revised
- **THEN** both the preprocessing and effective preprocessing identities change
  version and digest together

### Requirement: Read-only artifact inspection
`sati inspect` SHALL summarize configs, config drift, N-way comparisons,
products, slices, results (including Honbu `manifest.json`), and checkpoints or
exports (`inspect checkpoint`) without writes or a forward pass; JSON uses
`--format json`. `--level by_hash` SHALL attribute slice-geometry changes to
preprocessing hashes without moving `model_config_hash`, while pinned slice-size
changes move both.

#### Scenario: Results inspection
- **WHEN** a canonical results path or run is inspected
- **THEN** tables, identities, hash verification, metrics, and Honbu
  `manifest.json` lifecycle state are summarized

#### Scenario: Checkpoint inspection from run directory
- **WHEN** `sati inspect checkpoint <run_dir> --format json` runs
- **THEN** it resolves `best_checkpoint` / `checkpoint_metadata.json` (or
  `inference_config.yaml` for an export) without loading checkpoint tensors

#### Scenario: Comparing a re-sliced config against its baseline
- **WHEN** two configs differing only in overridable slice geometry (e.g.
  `slicing.overlap_ratio` or `slicing.level_policy`) are compared at
  `--level by_hash`
- **THEN** `effective_preprocessing_hash` reflects the change while
  `model_config_hash` remains equal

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

### Requirement: Covisibility fusion identity
Merge rows SHALL identify `covis_fusion` in `merge_strategy_name`; both scoped hash sources SHALL carry the algorithm name and strategy version 3, including when stages pass observations through.

#### Scenario: No clustering enabled
- **WHEN** both stages are bypassed
- **THEN** the recorded identity still identifies the algorithm version, row scope, input cutoff and applicable stage bypasses.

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
Merge rows SHALL record every distinct class present in the cluster that produced
them, the winner's class first and the remainder ascending, so that a
class-agnostic merge never makes a class disagreement unrecoverable. The column
SHALL be written in every method and matching mode, and a single-member cluster
SHALL write a one-element list rather than a null.

#### Scenario: Agnostic merge over disagreeing classes
- **WHEN** class-agnostic matching merges detections of different classes
- **THEN** the merge row's class is the winner's and its absorbed-class list
  contains every class in the cluster

#### Scenario: No disagreement
- **WHEN** a cluster has one member
- **THEN** the absorbed-class list has exactly that member's class

### Requirement: Result provenance
Every result row SHALL record applicable config, dataset, prepared dataset,
target schema, class mapping, model config, preprocessing, effective
preprocessing, checkpoint, and scoped recombination identities (method, metric,
mode, confidence filter, scoped thresholds) plus frame/split/run/schema context.
`preprocessing_hash` SHALL describe the trained pyramid and
`effective_preprocessing_hash` the runtime pyramid, equal unless re-sliced.

#### Scenario: Final merge provenance
- **WHEN** a final merge row is written
- **THEN** its recombination hash covers both merge scopes

#### Scenario: Metric change moves identity
- **WHEN** two runs differ only in match metric or merge method
- **THEN** their recombination identities differ and every compatibility identity
  is equal

#### Scenario: Re-sliced run is self-describing
- **WHEN** a result row is read without access to its run directory
- **THEN** comparing its effective preprocessing identity to its preprocessing
  identity establishes whether the run re-sliced, without consulting any other
  artifact

#### Scenario: Unoverridden run
- **WHEN** a run uses the checkpoint's own pyramid
- **THEN** its effective preprocessing identity equals its preprocessing identity

### Requirement: Per-strategy merge identity
Merge rows SHALL name the resolved merge method, and the strategy version carried
in the recombination identity SHALL be that strategy's own version, so adding or
revising one strategy does not appear to change another.

#### Scenario: Suppression baseline unchanged
- **WHEN** a run selects the suppression method
- **THEN** its merge rows name that method at its own unchanged version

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
`config_hash` SHALL be declared as a pure (`reads_inputs=False`) command-scoped
Honbu `FieldHash` covering only active-command behavioral fields, excluding
output blocks, `output_root`, `prepared_cache_root`, `experiment.name`,
`training.device`, `rendering`, `prediction`, generated runtime identities,
and inactive command branches.

#### Scenario: Output directory changes
- **WHEN** only output placement, `experiment.name`, or `training.device`
  changes
- **THEN** `config_hash` and `config_id` remain unchanged

### Requirement: Current config identity
`config_hash` SHALL project active-command fields in the config's bare key
namespace without synthetic wrappers, omit `PortablePath`-marked fields
(including local `model.weights.uri`), include library weight asset names when
`source=library`, and hash `recombination.prefer_whole_boxes` and
`recombination.drop_tile_edge_boxes` unconditionally. Initialization checkpoint
bytes SHALL be recorded separately in Wave 2 `init_checkpoint_hash`.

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
The per-slice prediction parameters SHALL be recorded in every run's resolved
configuration artifacts while remaining outside every compatibility identity. This
exclusion SHALL be intentional and guarded: the configuration block SHALL appear in
no command's hashed projection, and a test SHALL fail if it is ever added without a
deliberate identity version change.

#### Scenario: Recorded but not identity-bearing
- **WHEN** two runs differ only in a per-slice prediction parameter
- **THEN** the difference is visible in each run's resolved configuration while every
  compatibility identity is equal

#### Scenario: Accidental inclusion is caught
- **WHEN** the prediction block is added to a command's hashed projection
- **THEN** the guard test fails, forcing the identity version change to be deliberate

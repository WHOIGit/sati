## MODIFIED Requirements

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

### Requirement: Current model and compatibility identities
The Honbu `HashRegistry` SHALL declare pure `config_hash`,
`target_schema_hash`, `model_config_hash`, `preprocessing_hash`,
`effective_preprocessing_hash`, and fanned `recombination_hash`
(`level_merge`, `final_merge`), plus Wave 2 input-reading `dataset_hash`,
`prepared_dataset_hash`, `class_mapping_hash`, `init_checkpoint_hash`,
`checkpoint_hash`, and optional `model_hash`.

#### Scenario: Version update
- **WHEN** a source definition changes
- **THEN** its `version` and digest change

### Requirement: Read-only artifact inspection
`sati inspect` SHALL summarize configs, config drift, N-way config comparisons,
products, slices, results (reading Honbu's `manifest.json`), and checkpoints
or exports (`inspect checkpoint <path_or_run_dir>`, renamed from `inspect
model`) without a forward pass or write; JSON uses `--format json`.

#### Scenario: Results inspection
- **WHEN** a canonical results path or run is inspected
- **THEN** tables, identities, hash verification, metrics, and Honbu
  `manifest.json` lifecycle state are summarized

#### Scenario: Checkpoint inspection from run directory
- **WHEN** `sati inspect checkpoint <run_dir> --format json` runs
- **THEN** it resolves `best_checkpoint` / `checkpoint_metadata.json` (or
  `inference_config.yaml` for an export) without loading checkpoint tensors

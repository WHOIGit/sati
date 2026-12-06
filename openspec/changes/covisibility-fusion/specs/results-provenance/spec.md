## MODIFIED Requirements

### Requirement: Absorbed class provenance
Merge rows SHALL record every distinct class present in the cluster that produced
them, the resolved (winning or voted) class first and the remainder ascending,
so that a class-agnostic merge never makes a class disagreement unrecoverable.
The column SHALL be written in every method and matching mode, and a
single-member cluster SHALL write a one-element list rather than a null.

#### Scenario: Agnostic merge over disagreeing classes
- **WHEN** class-agnostic matching merges detections of different classes
- **THEN** the merge row's class is the resolved class (winner's under legacy
  strategies, voted class under `covis`) and its absorbed-class list contains
  every class in the cluster with the resolved class first

#### Scenario: No disagreement
- **WHEN** a cluster has one member
- **THEN** the absorbed-class list has exactly that member's class

### Requirement: Result provenance
Every result row SHALL record applicable config, dataset, prepared dataset,
target schema, class mapping, model config, preprocessing, effective
preprocessing, checkpoint, and scoped recombination identities (covering the
active strategy's shared and scope-applicable parameters: within-level only for
`level_merge`, both within-level and cross-level for `final_merge`) plus
frame/split/run/schema context. `preprocessing_hash` SHALL describe the trained
pyramid and `effective_preprocessing_hash` the runtime pyramid, equal unless
re-sliced.

#### Scenario: Final merge provenance
- **WHEN** a final merge row is written
- **THEN** its recombination hash covers both merge scopes (shared +
  `within_level` + `cross_level` under `covis`, or legacy within/cross params
  under `nms` / `greedy_nmm`)

#### Scenario: Metric change moves identity
- **WHEN** two runs differ only in recombination method, match metric, or
  strategy parameters
- **THEN** their recombination identities differ and every compatibility
  identity is equal

#### Scenario: Cross-level change leaves level_merge identity unchanged
- **WHEN** two `covis` runs differ only in a `cross_level` parameter (such as
  `cross_level.resolution_weight_power` or `cross_level.drop_unresolved_cut_boxes`)
- **THEN** their `level_merge` recombination identities are equal and their
  `final_merge` recombination identities differ

#### Scenario: Re-sliced run is self-describing
- **WHEN** a result row is read without access to its run directory
- **THEN** comparing its effective preprocessing identity to its preprocessing
  identity establishes whether the run re-sliced, without consulting any other
  artifact

#### Scenario: Unoverridden run
- **WHEN** a run uses the checkpoint's own pyramid
- **THEN** its effective preprocessing identity equals its preprocessing identity

### Requirement: Per-strategy merge identity
Merge rows SHALL name the resolved merge method (`covis`, `nms`, or
`greedy_nmm`), and the strategy version carried in the recombination identity
SHALL be that strategy's own version, so adding or revising one strategy does
not appear to change another. Adding `covis` at version 1 SHALL leave the
`recombination_hash` sources and digests for `nms` (version 1) and `greedy_nmm`
(version 1) unchanged.

#### Scenario: Suppression baseline unchanged
- **WHEN** a run selects `method: nms`
- **THEN** its merge rows name `nms` at version 1 and produce the same
  recombination hash source and digest as prior to adding `covis`

#### Scenario: Covisibility-fusion merge rows self-identify
- **WHEN** a run selects `method: covis`
- **THEN** its merge rows record `merge_strategy_name = "covis"` and
  `recombination_hash` carries `strategy = "covis"` and `strategy_version = 1`

### Requirement: Current config identity
`config_hash` SHALL project active-command fields in the config's bare key
namespace without synthetic wrappers, omit `PortablePath`-marked fields
(including local `model.weights.uri`), include library weight asset names when
`source=library`, and hash the active `recombination` union branch
unconditionally (`covis` shared/`within_level`/`cross_level` fields, or legacy
`nms`/`greedy_nmm` fields including `prefer_whole_boxes` and
`drop_tile_edge_boxes`). Initialization checkpoint bytes SHALL be recorded
separately in Wave 2 `init_checkpoint_hash`.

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

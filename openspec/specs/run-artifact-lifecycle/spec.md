# Run and Artifact Lifecycle Specification

## Purpose

Current invocation/product identities, output resolution, provenance bundles,
collision safety, and lifecycle state.

## Requirements

### Requirement: Distinct content and invocation identities
`runtime.run_id` (`{:coolname}`) SHALL identify an invocation, while
`runtime.config_id` (`{runtime.config_hash:coolname}`) and
`data.prepared.prepared_dataset_id` derive from their hashes; there SHALL be no
`run_hash`.

#### Scenario: Repeat an experiment
- **WHEN** equivalent behavior runs twice
- **THEN** content identities match and default run IDs differ

### Requirement: Dojo-style template rendering
Output and runtime paths SHALL use Honbu's strict template grammar
(`{:timestamp}`, `{:coolname}`, `{<dotted.path>:coolname}`), retiring
`{timestamp}`, `{coolname:noseed}`, `{coolname:<src>}`, and `{source_run_dir}`.
Path resolution SHALL follow Honbu's `PortablePath` semantics (absolute,
CWD-relative `./`, and parent-relative bare paths).

#### Scenario: Training template
- **WHEN** `training_outputs.dir_template` uses
  `{experiment.name}/{:timestamp}_{runtime.run_id}`
- **THEN** it renders under `output_root` and refuses unknown or null tokens

### Requirement: Active command output
A producing command SHALL resolve its declared `TargetSpec` output block and
leave inactive blocks unresolved; augmenting commands (`eval`, `infer`,
`export` with `[RUN_DIR]`) SHALL write strictly into their declared named
sub-leaf inside the existing run directory.

#### Scenario: Training resolution
- **WHEN** `sati train` resolves
- **THEN** only `training_outputs` paths are writable

### Requirement: Config provenance bundle
Before work, a mutating command SHALL atomically write Honbu's configuration
bundle under `config/`: `composed.yaml`, portable `resolved.yaml`,
`hashes/<name>.json`, plus `cli.txt` via Honbu's opt-in when invoked via CLI.
Legacy `config/resolved.json` and `config/overrides.txt` SHALL be retired.

#### Scenario: Inline override
- **WHEN** an override is supplied
- **THEN** `config/composed.yaml`, `config/resolved.yaml`, `config/cli.txt`,
  and `manifest.json` preserve both effective config and CLI invocation argv

### Requirement: Authoritative resolved configuration
`config/resolved.yaml` SHALL be the immutable, portable, fully validated
configuration persisted by Honbu; hash artifacts SHALL live beside it under
`config/hashes/*.json`.

#### Scenario: Instantiated run
- **WHEN** a run completes or fails
- **THEN** its `config/resolved.yaml` remains unchanged

### Requirement: Lifecycle manifest
Every command (`prepare`, `convert`, `train`, `eval`, `infer`, `export`) SHALL
use Honbu's single atomic `manifest.json` tracking command, derived state,
timeline, invocations, identities, hashes, registered artifacts, best,
progress, lineage, and failures, retiring `run_manifest.json`,
`prepare_manifest.json`, and `export_manifest.json`.

#### Scenario: Failed invocation
- **WHEN** work raises after initialization
- **THEN** `manifest.json` derives state `failed` with failure details while
  preserving provenance

#### Scenario: Overlays written alongside results
- **WHEN** inference writes both its results table and its overlay tree
- **THEN** `manifest.json` registers both artifact leaves under the same
  clobber scope

### Requirement: Collision safety
Mutations SHALL enforce Honbu's scope-confined collision safety, refusing
non-empty targets or augmenting leaves by default. `--clobber` SHALL clear only
the command's declared write scope strictly within its containment root.

#### Scenario: Existing run
- **WHEN** a non-empty output exists without `--clobber`
- **THEN** the command fails before modifying it

### Requirement: Exact resolved replay
`--resolved` (accepting a run directory or `resolved.yaml`, replacing
`--resolved-config`) SHALL replay a prior run's resolved configuration via
Honbu `load_config("resolved", ...)`; branching with a fresh run directory
SHALL use `--fork-from` or `-c <run>/config/composed.yaml`.

#### Scenario: Relocated worker
- **WHEN** a training bundle is moved and resumed through its current directory or bundled resolved YAML
- **THEN** training writes to the supplied bundle and rebases contained output leaves

#### Scenario: Replay path
- **WHEN** training resumes via `sati train --resolved <run_dir> --resume`
- **THEN** it targets the same run directory and preserves recorded identities

### Requirement: Training-only resume
`--resume` SHALL continue an unfinished training run in place via Honbu's
resume lifecycle, skipping satisfied steps, enforcing `config_hash` stability,
continuing `fit` from `run.artifact("last_checkpoint")`, and refusing completed
or non-training runs.

#### Scenario: Resume failed training
- **WHEN** a failed or interrupted training run has a valid `last_checkpoint`
  and `sati train --resolved <run_dir> --resume` runs
- **THEN** satisfied steps are skipped and `fit` resumes without clobbering
  provenance or checkpoints

### Requirement: Training fork lineage and weight initialization
`sati train --fork-from <run_dir> [--fork-artifact best_checkpoint|last_checkpoint]`
SHALL create a fresh run inheriting the parent run's configuration plus CLI
overrides, record parent lineage in `manifest.json`, and auto-wire
`model.weights` to `source: checkpoint` pointing at the selected parent
artifact (`best_checkpoint` by default) unless overridden on the CLI.

#### Scenario: Transfer learning fork from best checkpoint
- **WHEN** `sati train --fork-from <run_dir> training.epochs=20` runs
- **THEN** a new run directory is created with `parent` lineage in
  `manifest.json` and `model.weights` wired to `<run_dir>`'s `best_checkpoint`

#### Scenario: Fork from last checkpoint or explicit weights override
- **WHEN** `--fork-artifact last_checkpoint` is passed, or
  `model.weights.uri=<path>` is explicitly overridden
- **THEN** `last_checkpoint` is selected in the first case and the explicit
  `model.weights.uri` wins in the second

### Requirement: Prepared cache containment root
`RootConfig` SHALL declare `prepared_cache_root: PortablePath` (default
`./.cache/prepared_datasets`, excluded from behavioral sources via
`PortablePath`) as the Honbu `TargetSpec` containment root for `sati prepare`,
with `prepare_outputs.dir_template` simplified to
`"{data.prepared.prepared_dataset_id}"`.

#### Scenario: Prepared product resolves inside prepared_cache_root
- **WHEN** `sati prepare` resolves its output target
- **THEN** the target resolves under `prepared_cache_root` and `--clobber` is
  confined strictly within `prepared_cache_root`

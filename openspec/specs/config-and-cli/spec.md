# Configuration and CLI Specification

## Purpose

Current Hydra composition, strict configuration, command-aware resolution, and
the installed `sati` command surface.

## Requirements

### Requirement: Strict composed configuration
The system SHALL compose through `honbu.flow` (`ProjectSpec`) anchored by a
runnable packaged `config.yaml` (without OmegaConf `???` placeholders or
`experiment/example.yaml`), validate against `honbu.StrictModel` `RootConfig`,
and default `model.imgsz` to `slicing.nominal_slice_size` inside `RootConfig`'s
`@model_validator(mode="after")`.

#### Scenario: Unsupported key
- **WHEN** authored YAML or an inline override contains an unsupported key
- **THEN** configuration fails before pipeline work begins

#### Scenario: Runnable packaged default without placeholders
- **WHEN** `sati inspect config` runs with no arguments or overrides
- **THEN** packaged `config.yaml` composes and validates cleanly without
  `MissingMandatoryValue` errors

### Requirement: Current config search precedence
The system SHALL search repeatable explicit `--config-dir` entries, then
project-local `./configs`, then packaged `sati/config_defaults` via
`honbu.flow.build_search_path`, with standalone file roots searching
`[target.parent, *extra_dirs, ./configs, packaged]`.

#### Scenario: Local group shadows packaged group
- **WHEN** a local and packaged group option have the same name
- **THEN** the local option is selected and omitted local groups fall through
  to packaged defaults

### Requirement: Authored root file
Config-aware commands SHALL accept `-c` / `--config FILE` as an exact
filesystem path to an authored Hydra root (no extension guessing), compose its
defaults against `[FILE.parent, *extra_dirs, ./configs, packaged]`, and apply
ordinary inline overrides afterward.

#### Scenario: External authored root
- **WHEN** a YAML file outside every search directory is passed with `-c` /
  `--config`
- **THEN** its parent becomes primary while local and packaged group fallbacks
  remain available

### Requirement: Exclusive root sources
Positional `[CONFIG]` (or `[RUN_DIR]`), `-c` / `--config`, `--resolved`, and
`--fork-from` SHALL be mutually exclusive configuration sources enforced via
`honbu.cli.select_config_source`.

#### Scenario: Conflicting roots
- **WHEN** a caller supplies more than one configuration source
- **THEN** composition fails naming the conflict

### Requirement: Inline override dash rule
Every Hydra-accepting command SHALL use `honbu.cli.presets.HYDRA_CONTEXT_SETTINGS`
and `honbu.cli.split_dash_rule` so dash-free `key=value` / `+group=name` /
`~key` tokens route to Hydra while unknown dash-prefixed tokens refuse cleanly.

#### Scenario: Mixed options and overrides
- **WHEN** a caller supplies `training.epochs=10 --checkpoint ./best.pt`
- **THEN** only the override token reaches Hydra and unknown dash-prefixed
  tokens are refused cleanly

### Requirement: Command I/O is not experiment policy
The CLI SHALL represent completed checkpoints (`--checkpoint`), ad-hoc
inference inputs (`--input`), conversion targets (`--output`, `--to`), and
export formats (`--format`) as Typer options rather than experiment config.

#### Scenario: Evaluate a checkpoint
- **WHEN** `sati eval --checkpoint ./best.pt` runs (or `sati eval <run_dir>`)
- **THEN** the checkpoint does not mutate model initialization config

### Requirement: Current root schema
The strict `honbu.StrictModel` root SHALL contain `experiment`, `task`,
`runtime` (`HashedRuntimeConfig` with `config_id`, omitting `runtime.command`),
`data`, `slicing`, `model`, `training`, `recombination`, `prediction`,
`evaluation`, `results`, `rendering`, `output_root`, `prepared_cache_root`, and
the five `honbu.OutputBlock` output blocks. `rendering.style_config` SHALL be
a `PortablePath` whose TOML contents SATI does not re-validate.

#### Scenario: Legacy output key
- **WHEN** an authored config contains `output.run_dir` or `runtime.command`
- **THEN** strict validation fails

#### Scenario: Style configuration contents
- **WHEN** a config points at a rendering style file
- **THEN** the root schema validates only that it is a `PortablePath`, leaving
  its keys to the rendering library

### Requirement: Resolved config artifact
Resolution SHALL run through pure `honbu.flow.resolve` without side effects
or raw-dataset ingestion during inspection. Persisted `config/resolved.yaml`
SHALL be the authoritative portable worker config, accompanied by
`config/composed.yaml`, `config/hashes/*.json`, optional `config/cli.txt`, and
`manifest.json` (retiring `resolved.json` and `overrides.txt`).

#### Scenario: Read-only config inspection
- **WHEN** `sati inspect config [CONFIG]` resolves a config
- **THEN** it reports command-scoped identities and paths without creating
  directories

#### Scenario: Inspection without the dataset
- **WHEN** `sati inspect config` runs and the raw dataset is absent
- **THEN** it still reports `config_hash` / `config_id` and active output paths
  while reporting dataset-derived identities as deferred

### Requirement: Config comparison
`sati inspect config-compare LEFT RIGHT [MORE...]` SHALL perform N-way
comparison powered by `honbu.compare` across `--level literal|authored|behavioral|by_hash`,
`--command`, `--config-dir`, and `--format text|json`, accepting run dirs,
forgiving config names/paths, `@default`, `@packaged`, and `@packaged:<name>`.
Pure hashes evaluate from config; input-reading hashes report honestly as
opaque on authored inputs and compare on run dirs.

#### Scenario: Path-only difference
- **WHEN** configs differ only by hash-excluded `PortablePath` fields
- **THEN** the difference is residual (`other` / `literal`) and behavioral
  hashes remain equal

#### Scenario: Behavioral difference is not residual
- **WHEN** configs differ in a field a behavioral hash reads
- **THEN** the difference is attributed to that hash at `by_hash` and is not
  residual

#### Scenario: Shared field
- **WHEN** a difference is read by more than one pure hash source
- **THEN** it is attributed to every hash that reads it

#### Scenario: Authored comparison with packaged designator
- **WHEN** `sati inspect config-compare @packaged configs/experiment/v1/manual/baseline.yaml --level by_hash --command train`
  runs
- **THEN** pure hashes evaluate and compare while input-reading hashes are
  reported as opaque

### Requirement: Current command surface
The CLI SHALL expose `init`, `prepare`, `convert`, `train`, `eval`, `infer`,
`export`, and `inspect config|config-compare|config-drift|dataset|slices|results|checkpoint`
via Typer backed by `honbu.cli.presets`.

#### Scenario: Inspect help
- **WHEN** `sati inspect` is invoked without a subcommand
- **THEN** help lists all seven inspection commands including `config-drift`
  and `checkpoint`

### Requirement: Positional config resolution and exact config flag
Config-consuming commands (`prepare`, `convert`, `train`, `inspect config`,
`inspect config-drift`) SHALL parse trailing tokens via Honbu's
`split_dash_rule` and accept an optional forgiving positional `[CONFIG]` or an
exact `-c` / `--config <path>` option. Positional lookup SHALL deduplicate
direct filesystem matches and the highest-precedence search-path match
(`--config-dir` → `./configs/` → packaged defaults), refusing zero or multiple
unique matches.

#### Scenario: Forgiving positional matches shadowed config
- **WHEN** `./configs/experiment/v1/manual/baseline.yaml` exists and the user
  runs `sati train experiment/v1/manual/baseline training.epochs=5`
- **THEN** that file is composed as a standalone root with search-path fallback
  `[target.parent, *search_path]` and the override applies

#### Scenario: Ambiguous positional refuses with candidates
- **WHEN** both `./configA.yaml` and `./configs/configA.yaml` exist and the
  user runs `sati train configA`
- **THEN** the command refuses listing both paths and prompting `-c` / `--config`

#### Scenario: Run directory passed positionally to train
- **WHEN** an existing run directory is passed positionally to `sati train`
- **THEN** the command refuses hinting `--resolved` for replay or
  `--fork-from` for forking

### Requirement: sati init config materialization
`sati init [PROJECT_DIR]` SHALL materialize under `PROJECT_DIR/configs` (default project: current directory) with mutually exclusive `--minimal`, `--all`, and `--from` modes via
`honbu.materialize` (excluding `AGENTS.md` and Python plumbing), supporting
`minimal` (default: `config.yaml` closure plus verbatim `rendering/style.toml`),
`--all`, `--from <file>` transitive closure pulling, `--clobber`, and
`--dry-run`.

#### Scenario: Named project
- **WHEN** an operator runs `sati init survey --minimal`
- **THEN** the starter files are created under `survey/configs`

#### Scenario: Fresh project default minimal scope
- **WHEN** `sati init` runs in an empty directory
- **THEN** the `minimal` YAML closure anchored by `config.yaml` and
  `./configs/rendering/style.toml` are created under `./configs`

#### Scenario: Transitive pull from edited local config
- **WHEN** a user edits a materialized config to reference an unmaterialized
  packaged group and runs `sati init --from configs/config.yaml`
- **THEN** existing materialized files are skipped, local-only files stay
  untouched, and only the newly referenced packaged YAML(s) are copied

### Requirement: sati inspect config-drift
`sati inspect config-drift [CONFIG] [--scope ...] [--config-dir ...] [--format text|json]`
SHALL audit a local `./configs` tree against packaged defaults by reporting
file-level drift (`modified`, `local_only`, `packaged_only`, `unchanged`,
including `rendering/style.toml`, optionally filtered by `--scope`) alongside
the composed semantic diff for `config.yaml` or `[CONFIG]`.

#### Scenario: Style or YAML drift detected
- **WHEN** a user edits `./configs/rendering/style.toml` or
  `./configs/slicing/default.yaml` and runs `sati inspect config-drift`
- **THEN** the edited files appear under `modified` and any composed YAML
  differences appear in the semantic diff

### Requirement: Dataset inspection operands
`sati inspect dataset` SHALL read canonical manifests from a positional product directory or from the product selected by the standard positional config, exact config, default or resolved source.

#### Scenario: Config-selected prepared dataset
- **WHEN** a prepared product is selected through an authored training config
- **THEN** inspection reports the same counts and hashes as inspection of the product directory

### Requirement: Unified refusal handling and exit code
All CLI commands SHALL translate `SatiError(HonbuError)` and Honbu refusal
errors through `honbu.cli.exit_on_refusal` exiting with code `1`, preserving
tracebacks on unexpected defects and emitting structured JSON errors when
`--format json` is active.

#### Scenario: Refusal exits cleanly with code 1
- **WHEN** a command encounters a `SatiError` or Honbu `RefusalError`
- **THEN** it prints a concise refusal message (or JSON error under
  `--format json`) and exits with code `1` without a traceback

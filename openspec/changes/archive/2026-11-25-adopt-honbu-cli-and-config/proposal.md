## Why

SATI and its sibling application `image-classifier-dojo` share the same
configuration, identity, provenance, and run-lifecycle architecture, which now
lives in the shared `honbu` framework. Today SATI still carries its own bespoke
Hydra compositor (`_split_experiment_selector`), template renderer, hashing
module, lifecycle manager (`run_manifest.json`, `prepare_manifest.json`,
`export_manifest.json`), resolved-only `inspect config-compare`, and lacks a
config materialization command (`sati init`).

Adopting `honbu` retires this duplicated plumbing and harmonizes SATI's CLI,
configuration, hashing, materialization, and run lifecycle directly with `dojo`:

- Eliminates the custom `experiment=` root-rewriting hack in favor of standalone
  root configs with forgiving positional `[CONFIG]` and exact `-c`/`--config`
  (keeping existing `configs/experiment/v1/...` roots valid untouched).
- Adds `sati init` (including verbatim `rendering/style.toml` materialization)
  and Option C `inspect config-drift` + N-way `inspect config-compare`.
- Brings `prepare`, `convert`, `train`, `eval`, `infer`, and `export` onto
  Honbu's single `manifest.json` + `config/` lifecycle with dual-mode
  run-augmenting `[RUN_DIR]` and standalone `--checkpoint` execution, plus
  `train --fork-from` / `--fork-artifact`.
- Fixes `experiment.name` and `training.device` leaking into `config_hash` and
  makes `config_hash` strictly pure (`reads_inputs=False`), moving
  initialization-checkpoint byte hashing to Wave 2 `init_checkpoint_hash`.

## What Changes

### Breaking CLI, Config, Hash, and Artifact Changes

- **BREAKING (CLI flags & selectors)**:
  - Rename `--resolved-config` → `--resolved` across all commands.
  - Remove the custom `experiment=<name>` root-rewriting selector in favor of
    forgiving positional `[CONFIG]` + exact `-c` / `--config <path>` (standard
    Hydra `# @package _global_` overlays like `+group=name` remain available).
  - Rename `sati inspect model` → `sati inspect checkpoint <path_or_run_dir>`.
  - Unify `SatiError(HonbuError)` refusal exit code from `2` to `1` via
    `honbu.cli.exit_on_refusal` (with structured JSON errors under `--format json`).
  - Upgrade `sati inspect config-compare` from binary resolved-only to N-way
    Option C (`honbu.compare`, `--level`, `--command`, `@default`, `@packaged`,
    `@packaged:<name>`, forgiving config resolution).
- **BREAKING (Config schema & defaults)**:
  - Migrate `RootConfig` onto `honbu.StrictModel`, `PortablePath`,
    `HashedRuntimeConfig`, `DIRECTIVE`, `RESOLVED_ONLY`, `DERIVED`,
    `OutputBlock`, and `OutputLeaf`.
  - Clean break to Honbu's strict template grammar (`{:coolname}`,
    `{:timestamp}`, `{runtime.config_hash:coolname}`), removing `{coolname:noseed}`,
    `{timestamp}`, and `{source_run_dir}`.
  - Drop `runtime.command` from `RuntimeConfig` (matching `dojo`; `manifest.json`
    owns `command`) while retaining `runtime.config_id`.
  - Drop OmegaConf `???` placeholders from group files (`data/coco.yaml`,
    `data/yolo.yaml`, `model/yolo26n.yaml`), drop `experiment/example.yaml`,
    and make packaged `config.yaml` runnable with starter defaults.
  - Add `prepared_cache_root: PortablePath = Path("./.cache/prepared_datasets")`
    and simplify `prepare_outputs.dir_template` to `"{data.prepared.prepared_dataset_id}"`.
  - Rename `src/sati/config_defaults/rendering/style-example.toml` →
    `src/sati/config_defaults/rendering/style.toml` for materialization into
    `./configs/rendering/style.toml`.
  - Change standalone `export_outputs.dir_template` to
    `"{experiment.name}/{:timestamp}_{runtime.run_id}_export"` under `output_root`.
- **BREAKING (Hashes)**:
  - Mark `experiment.name` and `training.device` as `DIRECTIVE` (excluded
    from `config_hash` and behavioral comparison).
  - Make `config_hash` strictly pure (`reads_inputs=False`), omitting local
    `model.weights.uri` as a `PortablePath` when `source="checkpoint"` and
    recording the initialization checkpoint's byte digest in a separate Wave 2
    `ByteHash` (`init_checkpoint_hash`).
  - Hash `recombination.prefer_whole_boxes` and
    `recombination.drop_tile_edge_boxes` unconditionally (dropping the
    omit-when-`False` `.pop` rule).
- **BREAKING (Run manifests & config bundle)**:
  - Retire `run_manifest.json`, `prepare_manifest.json`, `export_manifest.json`,
    `config/resolved.json`, and `config/overrides.txt` in favor of Honbu's single
    `manifest.json` + `config/{composed.yaml, resolved.yaml, hashes/*.json}` +
    optional `config/cli.txt` via Honbu's CLI opt-in.

### Additions & Harmonized Workflows

- Add **`sati init`** backed by `honbu.materialize` (`minimal` default +
  `--all`, `--from <file>`, `--clobber`, `--dry-run`, excluding `AGENTS.md` and
  Python plumbing) copying YAML closures plus verbatim `rendering/style.toml`.
- Add **`sati inspect config-drift [CONFIG] [--scope ...] [--format text|json]`**
  auditing `./configs/` (including `rendering/style.toml`) against packaged
  defaults (file-level drift + composed semantic diff).
- Add **dual-mode Option A** (`[RUN_DIR]` aliasing `--resolved` vs. standalone
  `--checkpoint`) to `sati eval`, `sati infer`, and `sati export`, writing
  augmenting runs into named sub-leaves (`<run_dir>/eval/<name>/`,
  `<run_dir>/infer/<name>/`, `<run_dir>/exports/<name>/`) and retiring
  `_checkpoint_source_run()` path guessing.
- Add declared Honbu steps (`gate`, `fit`, `metrics`, `figures`) and
  `--fork-from <run_dir> [--fork-artifact best_checkpoint|last_checkpoint]`
  (auto-wiring `model.weights`) to `sati train`.
- Move `model.imgsz` defaulting (`slicing.nominal_slice_size` when `None`) into
  a `RootConfig` `@model_validator(mode="after")` and isolate `prepare`'s
  pre-resolve dataset-identity + reuse check cleanly outside pure Honbu
  `resolve()`.

### Non-Goals & Preserved Seams

- **Deferred — Sweeps (`DESIGN-DOC-v2.md`)**: `sati sweep prepare|run|status|compare`
  is staged for the follow-up change immediately after core Honbu adoption.
- **Preserved seams for `DESIGN-DOC-v2.md` & `DESIGN-DOC-SYNTH.md`**:
  - `prepared_cache_root` + two-step `prepare` pre-resolve seam cleanly
    accommodates future zarr-based pyramid preparation and streaming training.
  - `sati-synth` (`synth_dataset_builder`), tall detection Parquet schemas,
    `manifests/_metadata.json`, `results/_metadata.json`,
    `checkpoint_metadata.json`, `inference_config.yaml`, `rendering` /
    `prediction` unhashed guards, and `effective_preprocessing_hash`
    (`infer-time-slicing-overrides`) remain intact.

## Capabilities

### New Capabilities

- *(none — all behavior updates existing baseline specs cleanly)*

### Modified Capabilities

- `config-and-cli`: Honbu `ProjectSpec`, standalone roots, forgiving positional
  `[CONFIG]` + `-c`/`--config`, `--resolved`, `sati init` (with `style.toml`),
  Option C `inspect config-drift` & N-way `inspect config-compare`,
  `inspect checkpoint`, `HYDRA_CONTEXT_SETTINGS` + `split_dash_rule`, and exit
  code `1` refusal handling.
- `run-artifact-lifecycle`: Single Honbu `manifest.json` + `config/` bundle
  (+ `cli.txt`), Honbu strict templates, `prepared_cache_root` containment,
  `train` declared steps and `--fork-from`/`--fork-artifact`, and augmenting
  mode for `eval`/`infer`/`export`.
- `results-provenance`: Honbu `HashRegistry`, pure `config_hash` excluding
  `experiment.name`/`training.device` and local `model.weights.uri`, Wave 2
  `init_checkpoint_hash`, unconditional recombination booleans, preserved
  `rendering`/`prediction` guards and `effective_preprocessing_hash`, and
  `inspect results` reading `manifest.json`.
- `dataset-preparation`: `prepare` pre-resolve identity + Honbu `manifest.json`
  reuse check under `prepared_cache_root`, and `sati convert` updated flags.
- `model-training`: Honbu `Run` lifecycle for `sati train` (`gate`/`fit`/`metrics`/`figures`),
  registered `best_checkpoint`/`last_checkpoint`, live `best`/`progress`, and
  `--fork-from` weight auto-wiring.
- `inference-evaluation-export`: Dual-mode augmenting (`[RUN_DIR]` under
  `<run_dir>/{eval,infer,exports}/<name>/`) and standalone (`--checkpoint`)
  execution for `eval`, `infer`, and `export`, retiring `_checkpoint_source_run`.

## Impact

- **Honbu dependency (`https://github.com/WHOIGit/honbu`)**:
  - All five prerequisite Honbu polish items (`polish-cli-and-materialization`)
    have landed and been published on `WHOIGit/honbu` (file-root search-path
    inheritance, `from_file` transitive local shadow & local-only skip +
    `build_materialize_command --clobber`, `resolve_positional_config` + `-c`,
    `@default`/`@packaged`/`@packaged:<name>` compare operands, and optional
    `write_cli_txt`).
- **SATI code & config modules**:
  - `pyproject.toml`: add `"honbu @ git+https://github.com/WHOIGit/honbu.git"`
    to base `dependencies` (`allow-direct-references = true` and
    `requires-python = ">=3.12"` are already set).
  - `flake.nix`: add `pkgs.git` to `devShells.default.packages` so `pip` can
    fetch the public HTTPS git dependency in clean Nix shells, and check
    `import sati, honbu` in the shellHook install guard so existing `.venv`s
    pick up `honbu`.
  - `src/sati/project.py` (new): `SatiError(HonbuError)`, `SATI_PROJECT`
    (`ProjectSpec` with `write_cli_txt=True`), `HASH_REGISTRY`,
    `COMMAND_REGISTRY`, `MATERIALIZATION_SCOPES`.
  - `src/sati/config_schemas/root.py`, `src/sati/hashing.py`: migrate markers,
    `OutputBlock`/`OutputLeaf`, `PortablePath`, `HashedRuntimeConfig`,
    `prepared_cache_root`, `model.imgsz` validator, Honbu `HashSpec`s.
  - `src/sati/config_defaults/`: runnable `config.yaml`, drop `???` and
    `experiment/example.yaml`, migrate templates in `base/default.yaml`, rename
    `rendering/style-example.toml` → `rendering/style.toml`.
  - `src/sati/config_loader/` & `src/sati/lifecycle.py`: retire bespoke
    compositor, template renderer, config bundle writer, and `RunLifecycle` in
    favor of thin Honbu adapters plus `prepare`'s pre-resolve helper.
  - `src/sati/cli.py`, `src/sati/inspect.py`, `src/sati/train.py`,
    `src/sati/materialize.py`, `src/sati/evaluation.py`, `src/sati/infer.py`,
    `src/sati/export.py`, `src/sati/convert.py`: adopt Honbu `Run`, presets,
    `init`, Option A dual-mode `eval`/`infer`/`export`, Option C `inspect`.
  - `configs/experiment/v1/combo1b/{default,greedy_nmm}.yaml`: update
    `style-example.toml` reference to `style.toml`.
  - `tests/`: update and expand full test suite cleanly (no backward-compat
    shims for retired development-stage interfaces).

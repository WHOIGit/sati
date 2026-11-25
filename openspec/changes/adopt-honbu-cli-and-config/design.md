## Context

### Shipped Behavior
SATI currently owns a custom Hydra compositor (`src/sati/config_loader/compositor.py`
with `_split_experiment_selector`), resolver (`resolver.py` ingesting raw dataset
identities inline during resolution), custom markers (`SatiPathMarker`,
`HashDerivedMarker`, `ResolvedOnlyMarker`), custom hashing (`src/sati/hashing.py`),
custom lifecycle (`src/sati/lifecycle.py` writing `run_manifest.json`,
`prepare_manifest.json`, and `export_manifest.json` plus `config/{composed.yaml,
resolved.yaml, resolved.json, cli.txt, overrides.txt}`), and a resolved-only
`sati inspect config-compare` with no `sati init` or `config-drift`.
`infer-time-slicing-overrides` (`effective_preprocessing_hash`,
`PINNED_SLICING_FIELDS` vs. `GEOMETRY_SLICING_FIELDS`) is already implemented in
source and tests.

### Proposed Behavior
Adopt `honbu` (`ProjectSpec`, `StrictModel`, `PortablePath`, `HashedRuntimeConfig`,
`OutputBlock`/`OutputLeaf`, `HashRegistry`, `CommandRegistry`, `Run`,
`honbu.materialize`, `honbu.compare`, `honbu.cli`) while harmonizing CLI
selectors, commands, manifests, and exit codes with `image-classifier-dojo`.

### Deferred Behavior (Preserved Seams)
- `sati sweep prepare|run|status|compare` (`DESIGN-DOC-v2.md`) — staged right
  after core Honbu adoption completes.
- Zarr-pyramid preparation and streaming training (`DESIGN-DOC-v2.md`) — the
  new `prepared_cache_root` containment root and two-step `prepare` pre-resolve
  seam preserve a clean drop-in slot.
- `sati-synth` (`DESIGN-DOC-SYNTH.md`) — remains an independent utility.

## Goals / Non-Goals

**Goals**
- Replace bespoke composition, templating, hashing, comparison, and run
  lifecycle code with Honbu via a single passive `SATI_PROJECT: ProjectSpec`.
- Harmonize CLI conventions with `dojo`: Style 2 standalone roots, forgiving
  positional `[CONFIG]` + exact `-c`/`--config`, `--resolved`, Option A
  positional `[RUN_DIR]` for `eval`/`infer`/`export`, `sati init --clobber` +
  `--from <file>`, Option C `inspect config-drift` & N-way `config-compare`,
  `inspect checkpoint`, and exit code `1` refusals.
- Preserve every domain invariant: tall detection Parquet schemas, `_metadata.json`
  sidecars, `checkpoint_metadata.json`, `inference_config.yaml`, `rendering` /
  `prediction` unhashed guards, `effective_preprocessing_hash`, and `prepare`'s
  verified product reuse.

**Non-Goals**
- Implementing v2 sweeps, zarr pyramids, or streaming training in this change.
- Migrating existing development-stage `runs/` or `.cache/prepared_datasets/`
  directories written under legacy manifest schemas.

## Decisions

### 1. Passive Project Declaration (`src/sati/project.py`)
Define `SATI_PROJECT = ProjectSpec(...)` with:
- `root_type = RootConfig`
- `compose_spec = ComposeSpec(packaged="sati.config_defaults", local="configs", config_name="config")`
- `hashes = HASH_REGISTRY`
- `write_cli_txt = True` (persisting `config/cli.txt` when CLI `argv_text` is
  non-empty under Honbu's single-writer rule).

`SatiError` subclasses `honbu.HonbuError`, and every Typer command wraps
execution in `honbu.cli.exit_on_refusal` (exit code `1`, structured JSON errors
when `--format json`, preserving tracebacks on unexpected defects).

### 2. Config Tree, Standalone Roots & `sati init`
- **No `_split_experiment_selector`, no `???`, no `experiment/example.yaml`**:
  Omit user-supplied fields (`data.source.uri`, `model.num_classes`) from
  reusable group files (`data/coco.yaml`, `data/yolo.yaml`, `model/yolo26n.yaml`,
  enforced by Pydantic) and supply runnable starter defaults in `config.yaml`
  so bare `sati inspect config` and `sati inspect config-compare @packaged ...`
  validate out of the box. Existing standalone roots under
  `configs/experiment/v1/...` remain valid via positional `[CONFIG]` or `-c`.
- **Materialization (`sati init`)**:
  Rename `src/sati/config_defaults/rendering/style-example.toml` →
  `src/sati/config_defaults/rendering/style.toml`. Define `MATERIALIZATION_SCOPES`:
  - `minimal` (default): `roots=("config",)`, `files=("rendering/style.toml",)`,
    `exclude=("AGENTS.md",)`
  - `all` (`--all`): `files=(".",)` (all packaged YAML defaults +
    `rendering/style.toml`), `exclude=("AGENTS.md",)`
  Support `--from <file>` (transitive closure pulling for edited local configs),
  `--clobber`, and `--dry-run`.

### 3. Schema Migration, `RuntimeConfig`, `prepared_cache_root`, & `model.imgsz`
- Replace `SatiPathMarker` → `PortablePath`, `HashDerivedMarker` → `DERIVED` /
  `DIRECTIVE`, `ResolvedOnlyMarker` → `RESOLVED_ONLY`, `OutputBlockConfig`
  → `honbu.OutputBlock`, `OutputLeafConfig` → `honbu.OutputLeaf`.
- `SatiRuntimeConfig(HashedRuntimeConfig)`:
  - `seed: int = 0`
  - `run_id: str = "{:coolname}"` (inherited)
  - `config_hash` (inherited `RESOLVED_ONLY, DERIVED`)
  - `config_id: Annotated[str | None, RESOLVED_ONLY, DERIVED] = "{runtime.config_hash:coolname}"`
  - Drop `runtime.command` (`manifest.json` owns command identity; detached
    `resolved.yaml` inspection uses `--command`).
- Add `prepared_cache_root: PortablePath = Path("./.cache/prepared_datasets")`
  on `RootConfig` (excluded from behavioral sources by `PortablePath`),
  simplify `prepare_outputs.dir_template` to
  `"{data.prepared.prepared_dataset_id}"`, and wire `prepare`'s `TargetSpec`
  containment root to `prepared_cache_root`.
- Move `model.imgsz` defaulting (`if self.model.imgsz is None: self.model.imgsz = self.slicing.nominal_slice_size`)
  into `RootConfig`'s `@model_validator(mode="after")` (not marked `DERIVED`,
  so it feeds `model_config_hash` and `config_hash` uniformly).
- Migrate templates in `base/default.yaml` and `root.py` to `{:timestamp}` and
  `{:coolname}`. Set standalone `export_outputs.dir_template` to
  `"{experiment.name}/{:timestamp}_{runtime.run_id}_export"`, retiring
  `{source_run_dir}` and `_checkpoint_source_run()`.

### 4. Hash Inclusions, Exclusions & `HashRegistry`

#### `config_hash` (`FieldHash`, command-scoped, `reads_inputs=False`)
- **Active top-level blocks per command**:
  - `prepare`: `task`, `runtime`, `data`, `slicing`
  - `convert`: `task`, `runtime`, `data`
  - `train`: `task`, `runtime`, `data`, `slicing`, `model`, `training`
  - `eval`: `task`, `runtime`, `data`, `slicing`, `recombination`, `evaluation`, `results`
  - `infer`: `task`, `runtime`, `slicing`, `recombination`, `results`
  - `export`: `task`, `runtime`
- **Explicit exclusions (`PortablePath`, `DIRECTIVE`, `DERIVED`, `TEMPLATED`)**:
  - `experiment.name` (`DIRECTIVE`, matching `dojo`)
  - `training.device` (`DIRECTIVE`, hardware placement)
  - `rendering` (absent from every command; guarded by test)
  - `prediction` (absent from every command; guarded by test per
    `results-provenance` spec)
  - `output_root`, `prepared_cache_root`, and all 5 output blocks
  - `runtime.{run_id, config_hash, config_id}`
  - All `PortablePath` fields (`data.source.{uri, split_file, image_root}`,
    `data.prepared.uri`, `rendering.style_config`, and `model.weights.uri` when
    local checkpoint)
  - `data.prepared.{dataset_hash, prepared_dataset_hash, prepared_dataset_id}`
    (`RESOLVED_ONLY, DERIVED`)
- **Explicit inclusions**:
  - `model.weights.source` and library asset name when `source="library"`
    (local checkpoint bytes are no longer hashed inside pure `config_hash`; see
    `init_checkpoint_hash` below)
  - `recombination.prefer_whole_boxes` and `recombination.drop_tile_edge_boxes`
    unconditionally (`.pop` special case removed)
  - All remaining fields inside each command's active blocks (`runtime.seed`,
    `data.source.{format, dataset_id}`, `slicing.*`, `model.{architecture,
    num_classes, imgsz}`, `training.{epochs, batch, lr, patience, yolo_augment}`,
    `recombination.*`, `evaluation.*`, `results.*`).

#### Other Declared Hashes in `HASH_REGISTRY`
- **Pure (`reads_inputs=False`)**:
  - `target_schema_hash` (`SourceHash`): task type + fixed top-left half-open
    `xyxy` coordinate convention constant.
  - `model_config_hash` (`SourceHash`): `model.architecture`, `[model.imgsz, model.imgsz]`,
    `model.num_classes`.
  - `preprocessing_hash` (`SourceHash`): pinned + trained pyramid slicing recipe
    (`nominal_slice_size`, `overlap_ratio`, `level_policy`, `max_levels`,
    `stretch_policy`, `image_format`, optional `level_stack`).
  - `effective_preprocessing_hash` (`SourceHash`): runtime slicing recipe (equal
    to `preprocessing_hash` unless infer/eval overrides `GEOMETRY_SLICING_FIELDS`).
  - `recombination_hash` (`FannedHash` over `level_merge` and `final_merge`):
    strategy name, per-strategy version, scope, and unconditional recombination
    parameters in scope.
- **Input-reading (`reads_inputs=True`, Wave 2)**:
  - `dataset_hash` (`SourceHash`): logical fullframes + annotations + class indices.
  - `prepared_dataset_hash` (`SourceHash`): `dataset_hash` + preprocessing +
    target gates + materialization schema.
  - `class_mapping_hash` (`SourceHash`): ordered `(index, name)` class table.
  - `init_checkpoint_hash` (`ByteHash`): byte digest of `model.weights.uri` when
    `model.weights.source == "checkpoint"`.
  - `checkpoint_hash` (`ByteHash`): post-embedding canonical checkpoint bytes.
  - `model_hash` (`ByteHash`): exported portable model bytes (on `export`).

### 5. Two-Step `prepare` Pre-Resolve Seam & Single `manifest.json`
- Because `prepare_outputs.dir_template` (`{data.prepared.prepared_dataset_id}`)
  requires `prepared_dataset_id` before `open_run()` can target or reuse that
  directory, `sati` keeps a pre-resolve helper invoked by `prepare` (and by
  `train`/`eval` when `data.prepared.uri` is omitted, never by `inspect config`):
  1. Compute `dataset_hash`, `prepared_dataset_hash`, and `prepared_dataset_id`
     from raw source (or read them from `<data.prepared.uri>/manifests/_metadata.json`
     when `data.prepared.uri` is supplied).
  2. For `prepare` without `--clobber`, inspect `<prepared_cache_root>/<id>/manifest.json`
     (`state == "completed"`, matching `prepared_dataset_hash`, required files
     present); if reusable, report reuse and exit without opening a new run.
  3. Otherwise pass the populated mapping into pure Honbu `resolve()` +
     `open_run()`, recording `slices_by_level` via `run.record_progress(...)`
     and completing Wave 2 `dataset_hash`, `prepared_dataset_hash`, and
     `class_mapping_hash`.
- All commands (`prepare`, `convert`, `train`, `eval`, `infer`, `export`) write
  Honbu's single `manifest.json` + `config/{composed.yaml, resolved.yaml,
  hashes/*.json, cli.txt}`, retiring `run_manifest.json`, `prepare_manifest.json`,
  `export_manifest.json`, `config/resolved.json`, and `config/overrides.txt`.

### 6. Command Lifecycles (`train`, `convert`, Dual-Mode `eval`/`infer`/`export`)
- **`sati train [CONFIG]`** (`mode="produce"`, `fork_artifact="best_checkpoint"`):
  - Declared steps (`completion=None`):
    1. `gate` (`()`, `restart`): verify prepared `data.yaml` hashes.
    2. `fit` (`("training_outputs.backend.dir", "training_outputs.checkpoints.dir")`,
       `continue`): run Ultralytics (passing `resume_from=run.artifact("last_checkpoint")`
       on `--resume`), finalize `best.<hash>.pt` / `last.<hash>.pt` +
       `checkpoint_metadata.json`, register `best_checkpoint` and
       `last_checkpoint`, record `best` and `progress`, complete `checkpoint_hash`
       and `init_checkpoint_hash`.
    3. `metrics` (`("training_outputs.metrics.dir",)`, `restart`): write
       normalized `metrics/metrics.csv`.
    4. `figures` (`("training_outputs.figures.dir",)`, `restart`): copy native
       Ultralytics figures (`mark_inapplicable` when `figures.enabled=False`).
  - `--fork-from <run_dir> [--fork-artifact best_checkpoint|last_checkpoint]`:
    auto-wires `model.weights` (`source: checkpoint`, `uri: <parent_artifact>`)
    unless explicitly overridden via CLI overrides.
- **`sati convert [CONFIG] --output <dir> [--to manifests|coco|yolo]`**:
  Honbu `produce` command accepting positional `[CONFIG]`, `-c`, `--resolved`,
  `--config-dir`, `--clobber`, `--output`, and `--to`.
- **Dual-mode Option A `sati eval [RUN_DIR]`, `sati infer [RUN_DIR] --input <path>`,
  `sati export [RUN_DIR] [--format onnx]`**:
  - **Augmenting mode** (`[RUN_DIR]` or `--resolved <run_dir>`): defaults
    checkpoint to `run.artifact("best_checkpoint")` (overridable via
    `--checkpoint`), writes into named sub-leaves (`<run_dir>/eval/<name>/`,
    `<run_dir>/infer/<name>/`, `<run_dir>/exports/<name>/`, default `eval`,
    `infer`, `<format>`), records an augmenting invocation in
    `<run_dir>/manifest.json` (`mode="augment"`, `advances_run=False`), and
    scopes `--clobber` strictly to that leaf.
  - **Standalone mode** (`--checkpoint <path>` without `[RUN_DIR]`):
    `mode="produce"` into `eval_outputs.dir`, `infer_outputs.dir`, or
    `export_outputs.dir`.
  - Guardrails match `dojo` (authored YAML passed positionally hints
    `-c <path> --checkpoint <ckpt>`; non-run dir names missing
    `config/resolved.yaml`).

### 7. Option C `sati inspect`
- `inspect config [CONFIG]` (`-c`, `--resolved`, `--config-dir`, `--command`, `--format text|json`)
- `inspect config-compare LEFT RIGHT [MORE...]` (N-way `honbu.compare`, `--level`, `--command`, `@default`/`@packaged`/`@packaged:<name>`, forgiving config lookup)
- `inspect config-drift [CONFIG] [--scope ...] [--config-dir ...] [--format text|json]` (file drift including `rendering/style.toml` + composed semantic diff)
- `inspect checkpoint <path_or_run_dir>` (renamed from `inspect model`; accepts `.pt`, training run dir, or export dir)
- `inspect dataset|slices|results` (preserved; `inspect results` reads `manifest.json`).

## Open Questions

None remaining for core Honbu adoption. Future zarr-based dataset preparation
will plug directly into `prepared_cache_root` and the `prepare` pre-resolve
seam in a subsequent change.

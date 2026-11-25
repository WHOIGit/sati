## 1. Dependencies & Honbu Project Spine

- [ ] 1.1 Add `"honbu @ git+https://github.com/WHOIGit/honbu.git"` to
  `pyproject.toml` base `dependencies`, add `pkgs.git` and an `import honbu`
  guard in `flake.nix`, install into `.venv`, and verify the landed Honbu
  polish APIs (`load_config("file", ...)` search-path inheritance, `from_file`
  transitive local shadow & local-only skip, `build_materialize_command --clobber`,
  `resolve_positional_config` + `-c`, `@default`/`@packaged`/`@packaged:<name>`
  compare operands, `write_cli_txt`)
- [ ] 1.2 Create `src/sati/project.py` declaring `SatiError(HonbuError)`,
  `SATI_PROJECT` (`ProjectSpec` with `write_cli_txt=True`), `HASH_REGISTRY`,
  `COMMAND_REGISTRY`, and `MATERIALIZATION_SCOPES`
- [ ] 1.3 Verify: `pytest tests/test_config_loader.py` passes import-time
  `ProjectSpec` / `validate_root_contract` / `validate_identity_fields` checks

## 2. Schema, Defaults, Templates & Hashing

- [ ] 2.1 Migrate `src/sati/config_schemas/root.py` onto `honbu.StrictModel`,
  `PortablePath` (including `output_root` and `prepared_cache_root`),
  `HashedRuntimeConfig` (`run_id="{:coolname}"`,
  `config_id="{runtime.config_hash:coolname}"`, removing `runtime.command`),
  `DIRECTIVE` (`experiment.name`, `training.device`, `rendering`,
  `prediction`), `OutputBlock`, and `OutputLeaf`; add `prepared_cache_root`
  and move `model.imgsz` defaulting into `RootConfig`
  `@model_validator(mode="after")`
- [ ] 2.2 Update `src/sati/config_defaults/`: make `config.yaml` runnable with
  starter defaults, drop `???` from `data/{coco,yolo}.yaml` and
  `model/yolo26n.yaml`, remove `experiment/example.yaml`, migrate templates in
  `base/default.yaml` to `{:timestamp}` / `{:coolname}` /
  `{data.prepared.prepared_dataset_id}` /
  `{experiment.name}/{:timestamp}_{runtime.run_id}_export`, rename
  `rendering/style-example.toml` → `rendering/style.toml`, and update
  `configs/experiment/v1/combo1b/{default,greedy_nmm}.yaml` style paths
- [ ] 2.3 Rewrite `src/sati/hashing.py` onto Honbu `HashSpec` declarations:
  command-scoped pure `config_hash` (`FieldHash`, unconditional `recombination`
  booleans, local `model.weights.uri` omitted as `PortablePath`), pure
  `target_schema_hash` / `model_config_hash` / `preprocessing_hash` /
  `effective_preprocessing_hash` / fanned `recombination_hash`, and Wave 2
  `dataset_hash` / `prepared_dataset_hash` / `class_mapping_hash` /
  `init_checkpoint_hash` / `checkpoint_hash` / `model_hash`
- [ ] 2.4 Remove superseded development-stage marker walkers, custom template
  renderer, `_split_experiment_selector`, and bespoke `src/sati/config_loader/`
  / `src/sati/lifecycle.py` code in favor of thin Honbu adapters plus
  `prepare`'s pre-resolve identity & reuse helper
- [ ] 2.5 Verify: `pytest tests/test_hashing.py tests/test_config_loader.py tests/test_render.py`
  including `rendering`/`prediction` unhashed guard tests, `experiment.name` /
  `training.device` exclusion, and `init_checkpoint_hash`

## 3. Lifecycle: `prepare`, `convert`, & `train`

- [ ] 3.1 Wire `sati prepare` (`src/sati/materialize.py`, `src/sati/cli.py`)
  onto pre-resolve reuse check (reading Honbu `manifest.json` state &
  `prepared_dataset_hash`) + Honbu `open_run` targeting `prepared_cache_root`,
  recording `slices_by_level` progress and Wave 2 dataset hashes
- [ ] 3.2 Wire `sati convert` onto Honbu `produce` lifecycle accepting
  positional `[CONFIG]`, `-c`/`--config`, `--resolved`, `--config-dir`,
  `--output`, `--to`, and `--clobber`
- [ ] 3.3 Wire `sati train` (`src/sati/train.py`, `src/sati/cli.py`) onto
  Honbu `open_run` with declared steps (`gate`, `fit`, `metrics`, `figures`),
  registered `best_checkpoint` & `last_checkpoint`, live `best`/`progress`,
  Wave 2 `checkpoint_hash`/`init_checkpoint_hash`, `--resolved`, `--resume`,
  `--clobber`, and `--fork-from` / `--fork-artifact` auto-wiring `model.weights`
- [ ] 3.4 Verify: `pytest tests/test_materialize.py tests/test_backends_train.py tests/test_checkpoints_lifecycle.py tests/test_export_convert.py`
  covering single `manifest.json`, `cli.txt`, reuse, collision refusal,
  `--clobber`, `--resume`, and `--fork-from` (`best_checkpoint`, `last_checkpoint`,
  and explicit `model.weights.uri`)

## 4. Dual-Mode `eval`, `infer`, & `export`

- [ ] 4.1 Update `src/sati/evaluation.py`, `src/sati/infer.py`,
  `src/sati/export.py`, and `src/sati/cli.py` for Option A dual-mode execution:
  optional positional `[RUN_DIR]` (aliasing `--resolved`) augmenting
  `<run_dir>/{eval,infer,exports}/<name>/` using `run.artifact("best_checkpoint")`
  unless `--checkpoint` overrides, and standalone `--checkpoint` producing into
  `{eval,infer,export}_outputs.dir`; remove `_checkpoint_source_run()`
- [ ] 4.2 Add `HYDRA_CONTEXT_SETTINGS`, `split_dash_rule`, authored-YAML /
  non-run-dir guardrails, and `honbu.cli.exit_on_refusal` (exit code `1`) across
  all commands in `src/sati/cli.py`
- [ ] 4.3 Verify: `pytest tests/test_evaluation.py tests/test_infer.py tests/test_infer_slicing_overrides.py tests/test_export_convert.py tests/test_cli.py`

## 5. `sati init` & Option C `sati inspect`

- [ ] 5.1 Add `sati init` command backed by `honbu.materialize` (`minimal`
  default + `--all`, `--from <file>`, `--clobber`, `--dry-run`, excluding
  `AGENTS.md`, copying `rendering/style.toml` verbatim)
- [ ] 5.2 Update `src/sati/inspect.py`:
  - Rename `inspect model` → `inspect checkpoint <path_or_run_dir>` (accepting
    `.pt`, training run dir, or export dir)
  - Upgrade `inspect config [CONFIG]` (`-c`, `--resolved`, `--config-dir`,
    `--command`, `split_dash_rule`)
  - Upgrade `inspect config-compare LEFT RIGHT [MORE...]` to N-way
    `honbu.compare` (`--level`, `--command`, `@default`/`@packaged`/`@packaged:<name>`,
    forgiving config lookup)
  - Add `inspect config-drift [CONFIG] [--scope ...] [--config-dir ...] [--format text|json]`
    including `rendering/style.toml`
  - Update `inspect results` to read Honbu `manifest.json` instead of
    `run_manifest.json`
  - Wrap all `inspect` commands in `exit_on_refusal` with JSON error output
    under `--format json`
- [ ] 5.3 Verify: `pytest tests/test_inspect.py tests/test_cli.py` plus new tests
  for `sati init`, `init --from`, `inspect config-drift`, N-way
  `inspect config-compare`, and `inspect checkpoint`

## 6. Spec Sync, Documentation & Full Verification

- [ ] 6.1 Update `src/sati/AGENTS.md`, `src/sati/config_loader/AGENTS.md`, and
  `DESIGN-DOC-v1.md` references to `--resolved`, `manifest.json`, `sati init`,
  `rendering/style.toml`, and `inspect checkpoint`
- [ ] 6.2 Verify: `openspec validate adopt-honbu-cli-and-config --strict`,
  `ruff check`, and full `pytest` suite pass cleanly

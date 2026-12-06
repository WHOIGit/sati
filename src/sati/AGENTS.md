# src/sati

## Purpose

The SATI package: Honbu-backed slice-aware prepare/convert/train/eval/infer/export, `sati init`, and a read-only `inspect` sub-app, per `DESIGN-DOC-v1.md` (v2 delta comes later).

## Ownership

Owns all `sati.*` modules, including the Honbu project spine (`sati.project`), strict schemas/config defaults, thin Honbu config/resolution adapters, Honbu-registered command-aware hashing and dataset identity, checkpoint contracts, canonical manifests/results, slicing/recombination, stock-Ultralytics backends, command workers, inspection, and CLI.

## Local Contracts

- Honbu (`honbu`) owns configuration composition, 8-phase resolution, marker-driven canonical hashing, run-directory lifecycle (`manifest.json`, `config/{composed.yaml,resolved.yaml,cli.txt,hashes/*.json}`), config materialization (`sati init`), drift auditing (`inspect config-drift`), and N-way config comparison (`inspect config-compare`).
- `sati.project` declares `SATI_PROJECT` (`write_cli_txt=True`), `HASH_REGISTRY`, `COMMAND_REGISTRY` (`prepare`, `convert`, `train`, `eval`, `infer`, `export`), `AUGMENT_COMMAND_REGISTRY` (`EVAL_AUGMENT`, `INFER_AUGMENT`, `EXPORT_AUGMENT`), and `MATERIALIZATION_SCOPES` (`minimal` + `all`, copying `rendering/style.toml` verbatim and excluding `AGENTS.md`).
- All user-facing SATI errors inherit `SatiError(HonbuError)` and exit with code `1` via `honbu.cli.exit_on_refusal` (structured JSON under `--format json` on `inspect`).
- Pydantic v2 schemas (`honbu.StrictModel`, `extra="forbid"`) are the single source of truth; absent = unsupported. Validation happens once at the boundary; downstream code takes typed models, never `DictConfig`.
- All path-typed schema fields use `honbu.PortablePath` (or `Annotated[..., PORTABLE_PATH]` on `ModelWeightsConfig.uri`) — bare `pathlib.Path` in a schema is rejected at import time by `validate_root_contract(RootConfig)`. Non-behavioral directives (`experiment.name`, `training.device`, `rendering`, `prediction.iou`, `prediction.agnostic_nms`, and redeclared `dir_template` fields) carry `DIRECTIVE`. `model.imgsz` defaults to `slicing.nominal_slice_size` in `RootConfig`'s `@model_validator(mode="after")`.
- Slicing supports `level_policy.kind=auto` and `start_then_geometric`; **each policy owns its own factor** (`level_policy.downsample_factor` / `.subsequent_downsample_factor` — no shared top-level knob). Level index 0 ⇔ full-res always; below-full-res stacks number from 1, so pyramids are keyed by level index (`LevelPyramid`), never list position.
- Stretched slice windows are emitted via the sharp-source rule (finest sufficient level, else full-res; §6.1) — never upscaled from their own level's pixels.
- Split TOML entries may name source image filenames, source image stems, or SATI fullframe ids; aliases must resolve unambiguously.
- `training.yolo_augment.*` fields default to off (`0.0`/`0`, with classification-only `auto_augment: null`) for deterministic training; setting a field to `null` defers to Ultralytics' own default, and `augmentation/ultralytics` reproduces stock Ultralytics augmentation.
- Packaged defaults live in `src/sati/config_defaults/` (with `__init__.py` so `importlib.resources.files("sati.config_defaults")` resolves to a real directory; `rendering/style.toml` is the packaged overlay style file). Config search is repeatable `--config-dir` → automatic `./configs` → packaged defaults.
- `sati init [PROJECT_DIR]` materializes into `PROJECT_DIR/configs`; `--minimal` (default), `--all`, and `--from FILE` are exclusive. `inspect dataset` accepts a config selector or a positional prepared-product directory.
- Explicit `training.lr` uses AdamW. During fit the manifest tracks complete epochs from the Ultralytics CSV. Exports stage native intermediates under the models leaf.
- Positional `[CONFIG]`, `-c`/`--config`, `--resolved`, and `--fork-from` (with `--fork-artifact`) are exclusive config roots on `prepare`/`convert`/`train`. `train --fork-from` auto-wires `model.weights` to the parent artifact unless explicitly overridden.
- `eval`, `infer`, and `export` follow Option A dual-mode execution: optional positional `[RUN_DIR]` (or `--resolved`) augments `<run_dir>/{eval,infer,exports}/<name>/` using `run.artifact("best_checkpoint")` unless `--checkpoint` overrides, leaving the training run's `state` and index-1 `config/resolved.yaml` untouched; standalone `--checkpoint` produces a new run directory under `output_root`. Passing an authored YAML or non-run directory positionally to `eval`/`infer`/`export` refuses cleanly.
- `config/resolved.yaml` is the immutable worker source of truth. Mutating commands persist the Honbu bundle and `manifest.json` only after collision/scope checks; read-only inspection never writes.
- Completed checkpoints are explicit command inputs (or resolved from `run.artifact("best_checkpoint")` in augmenting mode). Canonical training artifacts live in `checkpoints/`, `metrics/`, and `figures/ultralytics/`; framework-native output stays in `backend/ultralytics/`.
- `apply_inference_contract` restores only the model-coupled subset (`checkpoints.PINNED_SLICING_FIELDS`: `nominal_slice_size`, `image_format`); a divergence there raises `PreprocessingOverrideRefused`. `checkpoints.GEOMETRY_SLICING_FIELDS` (`level_policy`, `overlap_ratio`, `max_levels`) stay at their resolved values so infer/eval can re-slice an existing checkpoint. `export` passes `pin_geometry=True` and warns that a geometry override is inert. No slicing override may be silently discarded.
- Two preprocessing identities: `preprocessing_hash` is the trained pyramid, carried in the contract; `effective_preprocessing_hash` is the same source and version applied to the runtime slicing. They are equal unless geometry was overridden, and both ride every results row and the sidecar.
- Contract verification hashes a `SlicingConfig`/`ModelConfig` rebuilt from the contract, never the just-assigned `cfg` — self-comparison is a tautology that cannot fail.
- PyArrow schemas are always explicit and hand-written, built column-by-column; Arrow type inference is forbidden.
- Ultralytics is used stock (no dataset/trainer subclassing) and imported only behind the `Backend` protocol; core modules must import without the `[ultralytics]` extra installed.
- `sati eval` COCO metrics use `evaluation.max_detections_per_frame` (default 1000) as the COCOeval `maxDets` cap and compute summary APs from `ev.eval["precision"]`, never `COCOeval.summarize()` (hard-wired to 100). The `evaluation` block is in the eval `config_hash`.
- Recombination is `sati.recombination` (`covis_fusion` v3, `ALGORITHM_NAME`/`ALGORITHM_VERSION`; no method selector). `recombination` holds only strict `intra_level` (8 fields) and `cross_level` (10 fields) blocks (`config_schemas/recombination.py`); redundant boolean wrappers are omitted (feature-disabling values are documented in `config_defaults/recombination/default.yaml` and `config_schemas/recombination.py`), while dormant/flat guards (seam tolerance, sliver rescue, diagonal cut absorption, boundary extension check, cluster verification IoU (0.40 intra, 0.30 cross), exclusivity, whole-geometry preference) remain active via fixed internal constants in `sati.recombination`. The inclusive input cutoff is `prediction.confidence_threshold` (backend `conf`, Stage-1 inputs, raw overlays); `prediction.iou`/`agnostic_nms` are `DIRECTIVE` and declared unhashed.
- `effective_stage_settings` / `effective_recombination_settings` are the single config-only projection of active fusion settings: schema validation (`cross_level.cut_tolerance_px <= INTERNAL_SEAM_MIN_PX` when active), both `recombination_hash` scopes (`RECOMBINATION_HASH_VERSION = "7"`, cutoff + effective `intra_level`, plus `cross_level` on `final_merge`), infer/eval `config_hash` (a versionless `SourceHash` that substitutes the projection for `recombination` and adds `prediction.confidence_threshold`), and hash inspection all read it. A bypassed stage projects to `{"enable_merge": False}`; disabling `cross_level.enable_unresolved_cut_removal` omits `cut_tolerance_px`. Class-aware stages omit `class_voting_mode`. Resolved configs keep every authored value.
- Fusion candidate enumeration is a spatial sweep with an exhaustive oracle (`exhaustive=True`); tests compare complete ordered outputs. Stage 2 recomputes cut flags from lifted boxes and enclosing viewports with internal seam tolerances; strict-cut classification and its tolerance enter execution and identity only when final removal is enabled.
- Overlay annotations carry `det_id` (reading-order rank, `render.reading_order_ids`) and `category_initial` for numbered label templates.
- Coordinates: half-open `xyxy`, top-left origin, everywhere.
- Image decoding ignores EXIF orientation; pixels, header dimensions, and annotations use the stored image orientation.
- Export `model_hash` uses version 2 canonical sources: single-file byte digest, or sorted POSIX relative file paths with byte digests for directory artifacts. Root names, timestamps, permissions, and empty directories are excluded; the sidecar and Honbu registry use the same recipe.

## Work Guidance

- Follow DESIGN-DOC-v1 section order; remaining open items are its `> [!NOTE]` callouts — route non-blocking ones to `QUESTIONS-FOR-SIDNEY.md`.
- Keep SATI aligned with Honbu's shared conventions (project spine in `sati.project`, `config_schemas/root.py`, thin Honbu adapters in `config_loader/conductor.py`).

## Verification

- `nix develop -c .venv/bin/python -m pytest tests/`.
- `SATI_RUN_TRIPWIRE=1 nix develop -c .venv/bin/python -m pytest tests/test_backends_train.py::test_ultralytics_coordinate_tripwire tests/test_checkpoints_lifecycle.py::test_real_ultralytics_finalized_checkpoint_round_trip`.
- `nix develop -c ruff check src tests`.

## Child DOX Index

- `config_loader/AGENTS.md` — thin Honbu config/resolution adapter and `prepare` pre-resolve identity seam

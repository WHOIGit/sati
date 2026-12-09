## Context

SATI composes training jobs through Honbu (`sati.project`, `honbu.flow`) and runs stock Ultralytics behind `sati.backends.Backend`. Honbu (`14fdbfd`) already publishes sweep planning, relocatable child indices, output-overlap checks, and sequential execution; dojo implements the shared operator grammar (`train --plan/--init/--yes`, `--resolved <sweep_dir>`, `inspect sweep --compare`, `.dojo-locks`).

## Goals / Non-Goals

- **Shipped baseline:** Single-run `sati train`, `sati eval`, `sati infer`, `sati inspect`, Honbu composition/resolution, and worker-startup prepared-product resolution in `sati.config_loader.conductor`.
- **Proposed in this change:** Config-driven training sweeps via `sati train` / `sati inspect`, clean group-axis support for `model.ultralytics` and `training.yolo_augment`, per-epoch full-frame evaluation callback + configurable `checkpointing` + post-fit canonical `eval` in `sati train`, per-target advisory run locks, and nullable `sweep_id`/`sweep_hash` provenance (resetting `schema_version` to `1`).
- **Deferred:** `sati render sweep` and automated sweep summary tables/figures (reserved on `sweep.outputs` for a later change once dojo's figure design stabilizes), cached post-hoc recombination sweeps (v2 §6), and Zarr streaming training (v2 §1–2).

## Decisions

### 1. Sweep block, Honbu pin, and group axes
- Pin `honbu @ git+https://github.com/WHOIGit/honbu.git@14fdbfd173e174d3a10e65b78bdb834d566cda3e` in `pyproject.toml`.
- Add `SatiSweepBlock(SweepBlock)` marked `DIRECTIVE` on `RootConfig` with `enabled` (default `true`), `name` (required when active), `gate` (default `runtime.config_id`), `axes`, `covariant_axes`, `execution.on_error` (`stop` | `continue`, default `continue`), and `outputs: SatiSweepOutputsConfig` (`dir_template="{experiment.name}/sweeps/{sweep.name}"`, `metrics`/`figures` leaves reserved for future rendering).
- Move `architecture` and `weights` into `ModelConfig.ultralytics` while keeping `num_classes` and `imgsz` on `ModelConfig`; package `model/yolo26{n,s,m}.yaml` at `# @package model.ultralytics`. Remove inline `yolo_augment` from `training/default.yaml` and include `- augmentation: default` in root defaults. Set `group_paths={"model.ultralytics": "model", "training.yolo_augment": "augmentation"}` on `SATI_PROJECT.compose_spec` so both work as group sweep axes without tripping Honbu's group-shadow refusal.

### 2. Pure staged child bundles with upfront prepared-product validation (Option 3)
- Preview (`sati train --plan` and `sati inspect config --command train`) stays strictly dataset-independent and reports that prepared-product verification is deferred to staging.
- Before `honbu.sweeps.prepare_sweep` writes any child, SATI resolves and validates each final child's prepared product (caching by equivalent `(data.source, data.prepared.uri, slicing)` so seed-only variants share one check) and refuses immediately if any product is missing or incompatible.
- `prepare_sweep` writes pure staged child bundles (`config/resolved.yaml` without mutating Honbu's output); each worker resolves its prepared product once at startup through the existing `pre_resolve_prepared_identity` seam in `conductor.py`. This keeps Honbu untouched (zero dojo impact) and ages cleanly into v2 Zarr pyramids and multi-node staging.

### 3. Checkpointing, per-epoch full-frame eval callback, and post-fit canonical eval
- Add `CheckpointingConfig` on `RootConfig`: `monitor` (default `fullframe.mAP50_95`), `mode` (`min` | `max`, default `max`), and `resume_from_last` (marked `DIRECTIVE`, default `true`).
- Hash inclusions/exclusions:
  - `train` `config_hash` includes `task`, `runtime` (excluding derived/templated identities), `data` (excluding `PortablePath` / `RESOLVED_ONLY`), `slicing`, `model` (including `model.ultralytics.architecture` and `model.ultralytics.weights.library_name`, excluding local checkpoint `PortablePath` `uri`), `training` (excluding `DIRECTIVE` `device`), and `checkpointing` (`monitor`, `mode`; excluding `DIRECTIVE` `resume_from_last`).
  - Excluded from `train` `config_hash`: `sweep` (`DIRECTIVE`), `recombination`, `prediction`, `evaluation`, `results`, `rendering`, output blocks, roots, `experiment.name`, and `runtime.sweep_id`.
  - `TRAIN.hashes` records `recombination_hash` and `effective_preprocessing_hash` alongside the existing training hashes so post-fit full-frame provenance is verifiable without invalidating `train`'s `config_hash`.
- Inside single-process `UltralyticsBackend.train`, pass `save_json=True`, `iou=cfg.prediction.iou`, and `agnostic_nms=cfg.prediction.agnostic_nms` (keeping Ultralytics's low val `conf=0.001` so tile mAP is undisturbed). An `on_val_end` callback (guarded by `validator.training`) reads `validator.jdict` slice detections in memory, filters at `cfg.prediction.confidence_threshold`, runs `recombine` + `coco_map_scores` against `slices.parquet`/`annotations.parquet` with zero image I/O or extra GPU forward passes, persists per-epoch full-frame metrics (`backend/ultralytics/fullframe_results.csv` for resume continuity), and flags best-epoch improvements. An `on_model_save` callback copies `weights/last.pt` to `weights/best_fullframe.pt` and `weights/best_monitored.pt` atomically.
- Under multi-GPU DDP (where Ultralytics spawns a separate script without Python callbacks), per-epoch full-frame callback is skipped with a warning and falls back to Ultralytics's `best.pt` + post-fit canonical `eval`.
- Canonical checkpoints finalized after `fit`: `best_checkpoint` (from `best_monitored.pt`, defaulting to `best_fullframe.pt`, falling back to Ultralytics `best.pt`), `best_tile_checkpoint` (Ultralytics `best.pt`), `best_fullframe_checkpoint` (when produced), and `last_checkpoint`.
- `sati train` adds a declared `eval` step (`gate` → `fit` → `metrics` → `eval` → `figures`) governed by `training_outputs.results.enabled` (default `true`): runs exact canonical `execute_eval` on `best_checkpoint`, writes `results/validation_results.parquet`, `results/_metadata.json`, and `metrics/eval_metrics.json`, records `fullframe.*` metrics in `manifest.json` `best.metrics` alongside tile `validation.*` metrics, and records callback-vs-canonical delta for observability.

### 4. Provenance, locking, output validation, and sweep comparison
- Reset `SCHEMA_VERSION = 1` (`manifests.py`) and `InferenceContract.schema_version = 1` (`checkpoints.py`). Add nullable `sweep_id` and `sweep_hash` columns to `VALIDATION_RESULTS_SCHEMA` and optional top-level fields on `ManifestMetadata` (outside `hashes`) and `InferenceContract`. Populate from `<run_dir>/config/sweep.json` in `train`/`eval`/`infer` augmenting paths, and from `InferenceContract` in standalone `eval`/`infer`.
- Port dojo's advisory file locking (`src/sati/lock.py`, `.sati-locks`) into `sati train` and the sweep runner; busy children are skipped, reported, and cause non-zero exit while outstanding.
- Validate child and sweep destinations (`check_prepared_sweep_outputs` + `reserved_outputs` for `.sati-locks` and sweep metadata) at plan, staging, continuation, and child-replay time.
- `sati inspect sweep <sweep_dir> --compare` ranks active children read-only via `honbu.compare.compare_sweep(..., refresh=False)` using `checkpointing.monitor`/`mode` by default (`fullframe.mAP50_95` descending), overridable with `--objective`/`--direction`. Compatibility gating checks `dataset_hash`, `target_schema_hash`, and `class_mapping_hash` so sweeps comparing different `slicing.*` or `recombination.*` settings remain directly comparable on full-frame GT.

## Risks / Trade-offs

- Ultralytics's validation loop runs NMS with `multi_label=True` under AMP FP16, whereas `execute_eval` runs `model.predict()` (`multi_label=False`, FP32). Running the final canonical `eval` step on `best_checkpoint` eliminates any drift in persisted results and metrics; we will explicitly measure and report callback-vs-standalone parity during verification.
- Upfront prepared-product validation adds one cached raw-dataset metadata read per unique `(data.source, slicing)` at staging time (and once at worker startup when `data.prepared.uri` is omitted), trading minor metadata I/O for pure staged bundles and fail-fast staging.

## Open Questions

None — all design points for this change are settled; `sati render sweep` will be designed in a separate change once dojo's figure contract stabilizes.

# training-sweeps Specification

## Purpose

Current config-driven training sweep authoring, planning, upfront
prepared-product validation, staging, locked sequential execution, per-epoch
full-frame checkpointing, continuation, provenance, and read-only sweep
inspection and comparison.

## Requirements

### Requirement: Compose sweeps through train

SATI SHALL accept a named, enabled Honbu `SweepBlock` (`SatiSweepBlock`, marked `DIRECTIVE`) in an ordinary training config with `execution.on_error` defaulting to `continue` and `gate` defaulting to `runtime.config_id`. The block SHALL be excluded from child behavioral identity.

#### Scenario: Authored roots and scalar axes
- **WHEN** the same root is selected by positional config or exact `-c FILE`
- **THEN** both forms produce identical children whose `config_hash` and `config_id` match equivalent single runs

#### Scenario: Inactive block
- **WHEN** the sweep block is disabled (`sweep.enabled=false`) or declares no axes
- **THEN** `sati train` runs the base experiment once and warns about any disabled axes

### Requirement: Group sweep axes without root shadowing

`ModelConfig` SHALL group Ultralytics architecture and weights under `model.ultralytics` while keeping `num_classes` and `imgsz` on `model`, and `training/default.yaml` SHALL not inline `yolo_augment`. `ComposeSpec.group_paths` SHALL map `model.ultralytics` to `model` and `training.yolo_augment` to `augmentation`.

#### Scenario: Model and augmentation group sweeps
- **WHEN** a sweep selects `model.ultralytics` or `training.yolo_augment` as a group axis on an experiment setting `model.num_classes`
- **THEN** planning succeeds without group-shadow refusals and each child matches its equivalent single run

### Requirement: Preview and stage runnable children

`sati train` SHALL preview sweeps before writing, require confirmation or `--yes`/`-y` for outstanding work, accept mutually exclusive `--plan` and `--init`, and refuse `--plan`/`--init` on non-sweep configs. `sati inspect config [CONFIG] --command train` SHALL preview an active sweep without touching datasets or disk.

#### Scenario: Preview and stage
- **WHEN** two rates and two seeds are selected
- **THEN** `--plan` lists four child IDs, destinations, and dispositions without writes or training imports, and confirmed staging writes four worker bundles plus shell-quoted `commands.txt`

#### Scenario: Invalid selection
- **WHEN** axes collide at the gate, sweep-owned child paths are overridden, output destinations overlap reserved paths, or `--clobber` is requested on a sweep
- **THEN** the command refuses before writing

### Requirement: Upfront prepared-product validation with pure staged bundles

Before staging writes any child, SATI SHALL validate a compatible prepared product for every unique `(data.source, data.prepared.uri, slicing)` combination and refuse missing or incompatible products. Staged child `config/resolved.yaml` SHALL remain pure and resolve omitted `data.prepared.uri` at worker startup.

#### Scenario: Geometry changes
- **WHEN** children select distinct slicing or dataset configurations
- **THEN** staging verifies each unique final product before writing any child and refuses missing or incompatible products; seed-only variants share one cached check

### Requirement: Locked sequential execution and continuation

SATI SHALL hold a per-target advisory lock (`.sati-locks`) around every training run and execute sweep children sequentially via `sati train --resolved <child> --resume`, skipping locked children and exiting non-zero when any child fails or remains busy. `--resolved <sweep_dir>` SHALL continue without recomposition and refuse overrides.

#### Scenario: Resume and grow
- **WHEN** an interrupted sweep is continued by directory and later expanded through its authored config
- **THEN** completed children are preserved, interrupted children resume, only new work is staged, and overrides against `--resolved <sweep_dir>` refuse

#### Scenario: Concurrent busy child
- **WHEN** a sweep is continued while another process holds a child's lock
- **THEN** that child is skipped untouched, remaining children run, and the command exits non-zero reporting the busy child

#### Scenario: Forked sweep lineage
- **WHEN** a sweep runs with `--fork-from <run_dir>`
- **THEN** each child's `model.ultralytics.weights` points at the parent artifact and its `manifest.parent` records `<run_dir>`

### Requirement: Checkpointing policy and per-epoch full-frame eval

`RootConfig` SHALL declare `checkpointing` (`monitor` default `fullframe.mAP50_95`, `mode` default `max`, `resume_from_last` `DIRECTIVE` default `true`) and `training.val_rect_pad` / `training.val_amp` (both default `false`). Single-process Ultralytics training SHALL disable validation `pad=0.5` border (`val_rect_pad=false`) and FP16 val autocast (`val_amp=false`), run full-frame eval in `on_val_end` (`save_json=True`), and snapshot checkpoints in `on_model_save`.

#### Scenario: Monitored full-frame checkpoint selection
- **WHEN** training runs with default `checkpointing.monitor=fullframe.mAP50_95` and `checkpointing.mode=max`
- **THEN** `best_checkpoint` reflects the best full-frame epoch, `best_tile_checkpoint` retains Ultralytics's best tile checkpoint, and `metrics/metrics.csv` merges tile and full-frame epoch rows

#### Scenario: Configurable tile or loss monitor
- **WHEN** `checkpointing.monitor=validation.box_loss` and `checkpointing.mode=min` are configured
- **THEN** `best_checkpoint` selects the epoch minimizing `validation.box_loss` while all tile and full-frame metrics are captured

#### Scenario: Resume from last policy
- **WHEN** `sati train --resolved <run_dir> --resume` runs with `last.pt` available
- **THEN** fit resumes from `last.pt` and restores full-frame best tracking when `resume_from_last=true`, or restarts from initial weights when `resume_from_last=false`

### Requirement: Canonical post-fit eval in train

`sati train` SHALL execute a declared post-fit `eval` step (governed by `training_outputs.results.enabled`, default `true`) on `best_checkpoint`, writing `results/validation_results.parquet`, `results/_metadata.json`, and `metrics/eval_metrics.json`, and recording canonical `fullframe.*` metrics in `manifest.json` `best.metrics`.

#### Scenario: Canonical post-fit evaluation
- **WHEN** training completes with `training_outputs.results.enabled=true`
- **THEN** canonical full-frame results and `eval_metrics.json` are written and `manifest.json` records `fullframe.mAP50_95` alongside tile metrics

### Requirement: Read-only sweep inspection and full-frame comparison

`sati inspect sweep <sweep_dir> [--compare] [--objective ...] [--direction ...] [--format text|json]` SHALL inspect a sweep read-only and rank active children by `checkpointing.monitor` / `checkpointing.mode` by default (`fullframe.mAP50_95` descending). Full-frame compatibility gating SHALL check `dataset_hash`, `target_schema_hash`, and `class_mapping_hash` so varying `slicing.*` or `recombination.*` remain comparable.

#### Scenario: Inspect and compare
- **WHEN** `sati inspect sweep DIR --compare` runs on a sweep (including one varying slicing or recombination)
- **THEN** it returns a read-only ranking (text or JSON), lists incomplete or missing-score children as unranked, and supports explicit `--objective` and `--direction`

### Requirement: Sweep provenance and schema reset

Result tables and `_metadata.json` (`schema_version=1`) plus `InferenceContract` (`schema_version=1`) SHALL carry nullable `sweep_id` and `sweep_hash`, populated for sweep children and null for single runs.

#### Scenario: Result provenance
- **WHEN** a sweep child writes post-fit `train` results or is evaluated/inferred (augmenting or standalone via its checkpoint)
- **THEN** result rows, `_metadata.json`, and `InferenceContract` carry the child's `sweep_id` and `sweep_hash`, while single runs carry nulls

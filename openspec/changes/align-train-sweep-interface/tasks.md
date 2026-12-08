## 1. Schema, defaults, and Honbu pin
- [x] 1.1 Pin `honbu @ git+https://github.com/WHOIGit/honbu.git@14fdbfd173e174d3a10e65b78bdb834d566cda3e` in `pyproject.toml`, add `SatiSweepBlock` (`DIRECTIVE`), `CheckpointingConfig`, and `training_outputs.results` to `RootConfig`, and add packaged sweep/checkpointing defaults.
- [x] 1.2 Restructure `ModelConfig` to group `architecture` + `weights` under `model.ultralytics` (`# @package model.ultralytics`), remove inline `yolo_augment` from `training/default.yaml`, wire `ComposeSpec.group_paths` for `model.ultralytics` and `training.yolo_augment`, and update authored configs, callers, and tests.

## 2. Checkpointing, per-epoch full-frame eval callback, and provenance
- [x] 2.1 Implement per-epoch full-frame validation callback (`on_val_end` reusing `validator.jdict` via `save_json=True`, `on_model_save` snapshotting `best_fullframe.pt`/`best_monitored.pt`, resume persistence) and `checkpointing.resume_from_last` / `monitor` / `mode` handling in `sati.backends` and `sati.train`.
- [x] 2.2 Add the declared post-fit canonical `eval` step to `sati train`, register `best_checkpoint`, `best_tile_checkpoint`, `best_fullframe_checkpoint`, and `last_checkpoint`, merge tile + full-frame rows into `metrics/metrics.csv`, and record `fullframe.*` + tile metrics in `manifest.json`.
- [x] 2.3 Reset `SCHEMA_VERSION = 1` and `InferenceContract.schema_version = 1`; add nullable `sweep_id` / `sweep_hash` to `VALIDATION_RESULTS_SCHEMA`, `ManifestMetadata`, and `InferenceContract`, wiring `train`, `eval`, and `infer` (augmenting and standalone).

## 3. Sweep planning, upfront product validation, locking, and CLI
- [x] 3.1 Implement `src/sati/lock.py` (`.sati-locks`) and `src/sati/sweeps/orchestrate.py` (preview, upfront cached prepared-product validation, pure staging + `commands.txt`, destination/output overlap checks, locked sequential subprocess execution, continuation, and growth/retirement/reactivation).
- [x] 3.2 Wire sweep dispatch (`--plan`, `--init`, `--yes`/`-y`, `--resolved <sweep_dir>`, `--fork-from` lineage) into `sati train`, read-only sweep preview into `sati inspect config`, and `sati inspect sweep [--compare] [--objective] [--direction] [--format]` into `sati.inspect`.

## 4. Verification, parity measurement, and DOX closeout
- [x] 4.1 Add unit and integration tests covering group axes (`model.ultralytics`, `training.yolo_augment`), upfront prepared-product validation, staging, locking/busy children, interruption/resume, growth/retirement/reactivation, fork lineage, per-epoch full-frame callback + checkpointing configs, `inspect sweep --compare`, and provenance.
- [x] 4.2 Run a real Ultralytics training smoke test comparing during-training callback full-frame metrics vs. standalone `sati eval` on the same checkpoint and report exact parity/differences.
- [x] 4.3 Run full pytest + ruff + tripwire checks, update DOX (`AGENTS.md`) and `REPORTS/` with a timestamped report entry, and validate OpenSpec artifacts.

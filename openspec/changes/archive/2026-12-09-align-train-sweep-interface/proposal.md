## Why

SATI's v2 sweep design invents a second configuration and dispatch interface. Operators already compose training jobs through Honbu and use dojo to plan, resume, and compare sweeps. Meanwhile, training runs only compute tile-level Ultralytics metrics unless an operator manually runs `sati eval`, leaving full-frame detection quality out of checkpoint selection and sweep ranking.

## What Changes

- Replace the unshipped standalone sweep CLI with config-driven training sweeps through `sati train` and `sati inspect`, sharing Honbu's sweep lifecycle and dojo's operator grammar.
- **Breaking config change:** Move Ultralytics architecture and weight initialization under `model.ultralytics` (`group_paths={"model.ultralytics": "model", "training.yolo_augment": "augmentation"}`) and remove inline `yolo_augment` from `training/default.yaml` so both `model.ultralytics` and `training.yolo_augment` work cleanly as Hydra group sweep axes without shadowing `model.num_classes` or `training`.
- **Breaking schema/artifact change:** Add a `checkpointing` config block (`monitor`, `mode`, `resume_from_last`), per-epoch full-frame validation callback inside `sati train` (reusing Ultralytics validation slice predictions via `save_json=True`), dual best-checkpoint tracking (`best_checkpoint` driven by `checkpointing.monitor`/`mode`, defaulting to `fullframe.mAP50_95`, plus `best_tile_checkpoint`, `best_fullframe_checkpoint`, and `last_checkpoint`), and a post-fit canonical `eval` step in `sati train`.
- **Breaking manifest/sidecar change:** Reset `SCHEMA_VERSION` and `InferenceContract.schema_version` to `1` and add nullable `sweep_id` and `sweep_hash` provenance columns/fields to detection result tables, `_metadata.json`, and `InferenceContract`.
- Add per-target advisory run locks (`.sati-locks`) and output-destination overlap checks matching dojo's hardened sweep execution.
- Defer `sati render sweep` and sweep summary figures to a follow-up change while dojo's figure design is still active.

## Capabilities

### New Capabilities

- `training-sweeps` covers sweep authoring, planning, upfront prepared-product validation, staging, locked sequential execution, continuation, and read-only full-frame/tile sweep inspection and comparison.

### Modified Capabilities

None. (Breaking schema, training, CLI, and provenance updates are specified in `training-sweeps` and synced to shipped specs on closeout.)

## Non-Goals

- `sati render sweep` and automated sweep report/figure generation (deferred until dojo's single-run/sweep figure design settles; `sweep.outputs` reserves the layout).
- Cached post-hoc recombination sweeps (`sati recombine`, DESIGN-DOC-v2 §6) remain a separate workflow.
- Zarr pyramids and custom streaming `DetectionTrainer` (DESIGN-DOC-v2 §1–2) remain future work; staging keeps child `resolved.yaml` pure so worker-startup dataset/pyramid resolution carries forward cleanly.

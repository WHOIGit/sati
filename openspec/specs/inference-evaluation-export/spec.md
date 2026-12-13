# Inference, Evaluation, and Export Specification

## Purpose

Current checkpoint-backed inference, evaluation, and model export.

## Requirements

### Requirement: Explicit consumed artifact options
`sati eval [RUN_DIR]`, `sati infer [RUN_DIR] -i/--input <path>`, and
`sati export [RUN_DIR] [--format onnx]` SHALL support augmenting an existing
run via `[RUN_DIR]`/`--resolved` (defaulting to `best_checkpoint`) or standalone
execution via `--checkpoint <path>` (`-m/--model` + optional `-o/--output` on
`infer`). Passing an authored YAML or non-run directory positionally SHALL
refuse with a clear hint.

#### Scenario: Ad-hoc inference
- **WHEN** `sati infer -m best.pt -i images -o out` or
  `sati infer <run_dir> -i images` runs
- **THEN** command provenance records the inputs while experiment policy is
  unchanged

#### Scenario: Standalone inference with direct output directory
- **WHEN** `sati infer -m best.pt -i images -o out` runs without a project config
- **THEN** outputs land directly in `out/` with safety checks preventing unsafe
  targets or overwriting `--input`

#### Scenario: Guardrail on authored YAML passed positionally
- **WHEN** an authored YAML path is passed positionally to `sati eval`,
  `sati infer`, or `sati export`
- **THEN** the command refuses and hints `-c <path>` with the model/checkpoint flag

### Requirement: Config-sourced model input
Model initialization SHALL remain config, but a completed model consumed by
infer/eval/export SHALL come only from `--checkpoint`; eval SHALL use
`data.prepared.uri` and infer imagery SHALL come only from `--input`.

#### Scenario: Initialization checkpoint is configured
- **WHEN** eval receives a different explicit checkpoint
- **THEN** eval consumes the explicit completed artifact

### Requirement: Checkpoint contract reconstruction
Eval and export SHALL require a valid `sati_inference_contract` and fail before
a forward pass when absent or invalid. Standalone `sati infer` SHALL inherit
model, class, slicing, and recombination baselines from a SATI checkpoint or
export `inference_config.yaml` sidecar (enforcing model-coupled slicing fields),
and SHALL accept external Ultralytics models lacking a SATI contract with an
audible warning using default inference settings (plus optional lightweight
inference YAML).

#### Scenario: Legacy checkpoint on eval or export
- **WHEN** `eval` or `export` receives a checkpoint lacking `sati_inference_contract`
- **THEN** the command refuses and requests a canonical SATI checkpoint

#### Scenario: External Ultralytics model on infer
- **WHEN** `sati infer -m plain_yolo.pt -i images -o out` runs on a model lacking
  a SATI contract
- **THEN** the command warns that it is running in external Ultralytics mode,
  uses model metadata when available alongside default inference settings, and
  completes normally

#### Scenario: Exported model directory on infer
- **WHEN** `sati infer -m <export_dir> -i images -o out` receives a SATI export
  directory containing `inference_config.yaml`
- **THEN** it loads the sibling artifact and reconstructs the contract without
  requiring a training run directory

#### Scenario: Inconsistent contract
- **WHEN** a contract's stored `preprocessing_hash` disagrees with its own stored
  preprocessing fields
- **THEN** verification fails before a forward pass

### Requirement: Recombination override precedence
Infer and eval SHALL accept stage-local recombination and result policy overrides and runtime slice geometry overrides (level policy, overlap ratio, maximum level count). They SHALL refuse changes to model architecture, class mapping, target schema or model-coupled preprocessing naming the offending field. No slicing override SHALL be silently discarded.

#### Scenario: Post-hoc threshold choice
- **WHEN** an active cross-level IoU threshold is overridden
- **THEN** the final merge identity changes and level merge and compatibility identities stay fixed.

#### Scenario: Post-hoc strategy choice
- **WHEN** an infer/eval override selects a removed strategy
- **THEN** configuration resolution rejects the override before prediction.

#### Scenario: Post-hoc ablation
- **WHEN** a compatible resolved training run is evaluated with `recombination.cross_level.enable_merge=false`
- **THEN** its level detections are lifted individually and the training checkpoint and its compatibility identities stay fixed.

#### Scenario: Post-hoc pyramid choice
- **WHEN** the level policy, overlap ratio, or maximum level count is overridden at
  infer/eval time
- **THEN** the runtime pyramid is built from the overridden values, the effective
  preprocessing identity on the result rows differs from the checkpoint's
  `preprocessing_hash`, and the checkpoint's `preprocessing_hash` is unchanged

#### Scenario: Model-coupled preprocessing override refused
- **WHEN** the resolved emitted slice size or slice image format differs from the
  checkpoint contract's
- **THEN** the command raises a refusal naming that field before a forward pass

### Requirement: Sliced inference
Inference SHALL use the preparation pixel path, predict slices, recombine, and
write full-resolution detections.

#### Scenario: Slice cache disabled
- **WHEN** slice-prediction caching is false
- **THEN** tall results omit raw slice rows and retain merged/frame rows

### Requirement: Inference output envelope
Standalone `sati infer` SHALL produce into `infer_outputs.dir` (or `-o/--output`)
with `manifest.json`, `config/`, `results/predictions.parquet`, `_metadata.json`,
and opt-in leaves (all disabled by default): `artifacts/` (`--render-preview`),
`localisations/` (`--render-localisations [PADDING]`), `exports/coco/`
(`--export coco`), and `exports/yolo/` (`--export yolo`). Augmenting
`sati infer [RUN_DIR]` SHALL write into `<run_dir>/infer/<name>/` with
leaf-scoped `--clobber`.

#### Scenario: Inference completes
- **WHEN** ad-hoc inference succeeds
- **THEN** it writes `results/predictions.parquet` and registers enabled
  artifacts in `manifest.json` rather than using the validation-table filename

#### Scenario: COCO and YOLO prediction exports
- **WHEN** `sati infer` enables `infer_outputs.coco` and/or `infer_outputs.yolo`
  (via YAML, override, or `--export coco,yolo`)
- **THEN** full-shape COCO JSON (`predictions.json`, bare image filenames, scores
  included) and/or a YOLO tree (6-column labels with confidence, symlinked images,
  `data.yaml`) are written from `frame_metadata` + `final_merge` without changing
  any hash

#### Scenario: Uncombined overlays without slice caching
- **WHEN** slice-prediction caching is false and `--render-preview` or
  `infer_outputs.artifacts.enabled=true` is set
- **THEN** the uncombined per-level overlays are still written from in-memory
  predictions

#### Scenario: Evaluation over a split
- **WHEN** evaluation runs without explicitly enabling rendering
- **THEN** no overlay artifacts are written

#### Scenario: Augmenting a run with named inference leaf
- **WHEN** `sati infer <run_dir> --input images --name survey_a` runs
- **THEN** outputs land in `<run_dir>/infer/survey_a/` and an augmenting
  invocation is recorded in `<run_dir>/manifest.json` without changing the
  training run's state

### Requirement: Full-frame evaluation
Evaluation SHALL score full-resolution `final_merge` rows over a prepared split,
writing `results/validation_results.parquet`, `results/_metadata.json`, and
`metrics/metrics.json` into `eval_outputs.dir` (standalone, with `manifest.json`)
or `<run_dir>/eval/<name>/` (augmenting, default `eval`, leaf-scoped `--clobber`).
Ground truth, splits, and classes SHALL come from the prepared product while
slicing runs at runtime without re-preparation.

#### Scenario: Evaluation completes
- **WHEN** evaluation succeeds
- **THEN** `manifest.json`, config, results, and metrics are discoverable from
  the eval root or augmented training run

#### Scenario: Augmenting a training run with multiple evaluations
- **WHEN** `sati eval <run_dir> --name no_res_weight recombination.cross_level.resolution_weight_power=0`
  runs
- **THEN** outputs land in `<run_dir>/eval/no_res_weight/` without touching training
  artifacts or prior eval leaves

#### Scenario: Re-sliced evaluation without re-preparation
- **WHEN** eval runs with an overridden level policy against an existing prepared
  product
- **THEN** scoring proceeds against the same ground truth, and the prepared dataset
  identity on the result rows is unchanged while the effective preprocessing
  identity differs

### Requirement: Scale diagnostics
Evaluation SHALL report overall/per-class COCO metrics, per-contributing-level
statistics, and recall binned by object long side.

#### Scenario: Multi-level source
- **WHEN** a final detection records multiple source levels
- **THEN** it contributes to each corresponding diagnostic count

#### Scenario: Dense frames
- **WHEN** a frame has more than 100 ground-truth boxes or detections
- **THEN** COCO metrics count up to `evaluation.max_detections_per_frame`
  detections per frame (default 1000), and `metrics.json` records that cap

### Requirement: Exported model identity
Export SHALL compute `model_hash` from exported bytes, retain `checkpoint_hash`,
and write the model and portable `inference_config.yaml` under `models/` in
`<run_dir>/exports/<name>/` (augmenting, default `<format>`) or
`export_outputs.dir` under `output_root` (standalone, retiring
`export_manifest.json`). Export SHALL always source slice geometry from the
checkpoint contract and emit a warning naming any ignored geometry override
fields.

#### Scenario: Native exporter writes beside its input
- **WHEN** the backend creates intermediates and a model beside the staged checkpoint
- **THEN** all those writes stay within the selected models leaf and a same-stem file beside the source checkpoint keeps its original contents

#### Scenario: Two export formats
- **WHEN** one run or checkpoint is exported to two formats (e.g. `onnx` and
  `torchscript`)
- **THEN** each lands in its own named leaf or standalone directory, shares
  `checkpoint_hash`, and records an independent `model_hash` in `manifest.json`

#### Scenario: Geometry override is inert but audible
- **WHEN** `export` resolves a level policy, overlap ratio, or maximum level count
  differing from the checkpoint contract's
- **THEN** the exported inference config records the contract's geometry and the
  command warns that the override was not applied

### Requirement: Model export sidecar
The sidecar SHALL contain the portable contract, format, artifact filename, checkpoint hash and the manifest's model hash. The versioned model hash source SHALL include the file byte hash for a single file, or all recursive POSIX relative file paths and byte hashes sorted by path for a directory. It SHALL exclude root names, timestamps, permissions and empty directories.

#### Scenario: Directory model export
- **WHEN** a backend exports a directory containing multiple model files
- **THEN** export completes with a portable sidecar and a model hash that changes
  when a file is added, removed, renamed, or its contents change
- **AND** relocating the artifact does not change its hash

#### Scenario: Detached source checkpoint
- **WHEN** a canonical checkpoint is outside its old run
- **THEN** explicit export output resolution is sufficient

### Requirement: Pyramid divergence warning
Infer and eval SHALL compare the frame's planned runtime level scales against
those planned by the checkpoint contract's preprocessing and SHALL emit a
non-fatal warning naming both stacks whenever they differ, even with partial
overlap. Divergence SHALL be evaluated on planned level scales rather than
policy fields and SHALL never refuse a run.

#### Scenario: Distant pyramid
- **WHEN** the runtime level stack shares no level scale with the trained stack
- **THEN** the command warns naming both stacks and proceeds to inference

#### Scenario: Partially overlapping pyramid
- **WHEN** a runtime stack shares one or more level scales with the trained stack
  but is not equal to it
- **THEN** the command warns naming both stacks and proceeds to inference

#### Scenario: Policy change that plans the same stack
- **WHEN** the runtime level policy differs from the trained one but plans an
  identical level stack for the frame
- **THEN** no divergence warning is emitted

#### Scenario: Divergence never refuses
- **WHEN** a runtime stack diverges from the trained stack by any amount
- **THEN** the run proceeds and writes results

### Requirement: Per-slice prediction policy
SATI SHALL pass `prediction.iou`, `prediction.agnostic_nms`, and optional
`prediction.device` to the per-slice prediction backend, and use
`prediction.batch` (falling back to `training.batch`) for slice batching; all
four SHALL be unhashed `DIRECTIVE` fields. It SHALL source the hashed confidence
cutoff from `prediction.confidence_threshold` for backend prediction, direct
slice-prediction inputs to recombination, and raw overlays.

#### Scenario: Bypassing fusion keeps detector policy
- **WHEN** both merge stages are disabled
- **THEN** the backend receives the same prediction arguments, and a supplied
  slice prediction below the cutoff is excluded while one at the cutoff is
  eligible

#### Scenario: Inference batch and device directives
- **WHEN** `prediction.batch` or `prediction.device` is changed
- **THEN** the backend uses the configured slice batch size and device while
  every compatibility and behavioral hash remains unchanged

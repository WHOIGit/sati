# Inference, Evaluation, and Export Specification

## Purpose

Current checkpoint-backed inference, evaluation, and model export.

## Requirements

### Requirement: Explicit consumed artifact options
`sati eval [RUN_DIR]`, `sati infer [RUN_DIR] --input <path>`, and
`sati export [RUN_DIR] [--format onnx]` SHALL support augmenting an existing
run via optional positional `[RUN_DIR]` (aliasing `--resolved`, defaulting
checkpoint to `run.artifact("best_checkpoint")` unless `--checkpoint` overrides)
or standalone execution via explicit `--checkpoint <path>` (+ optional `-c`).
Passing an authored YAML or non-run directory positionally SHALL refuse with a
clear hint.

#### Scenario: Ad-hoc inference
- **WHEN** `sati infer --checkpoint best.pt --input images` or
  `sati infer <run_dir> --input images` runs
- **THEN** command provenance records the inputs while experiment policy is
  unchanged

#### Scenario: Guardrail on authored YAML passed positionally
- **WHEN** an authored YAML path is passed positionally to `sati eval`,
  `sati infer`, or `sati export`
- **THEN** the command refuses and hints `-c <path> --checkpoint <ckpt>`

### Requirement: Config-sourced model input
Model initialization SHALL remain config, but a completed model consumed by
infer/eval/export SHALL come only from `--checkpoint`; eval SHALL use
`data.prepared.uri` and infer imagery SHALL come only from `--input`.

#### Scenario: Initialization checkpoint is configured
- **WHEN** eval receives a different explicit checkpoint
- **THEN** eval consumes the explicit completed artifact

### Requirement: Checkpoint contract reconstruction
Infer, eval, and export SHALL reconstruct model, class, target, and
preprocessing defaults from `sati_inference_contract`, failing before a
forward pass when absent or invalid.

#### Scenario: Legacy checkpoint
- **WHEN** a checkpoint lacks the contract
- **THEN** the command requests a new canonical SATI checkpoint

### Requirement: Recombination override precedence
Infer/eval SHALL accept changes to recombination and result policy, including the
merge method, the match metric, the matching mode, and either stage threshold,
and SHALL reject changes to model architecture, class mapping, target schema, or
preprocessing.

#### Scenario: Post-hoc threshold choice
- **WHEN** the cross-level threshold is overridden
- **THEN** final recombination identity changes while compatibility identities
  remain fixed

#### Scenario: Post-hoc strategy choice
- **WHEN** the merge method or match metric is overridden at infer/eval time
- **THEN** the override is accepted, recorded on merge rows, and moves only the
  recombination identity

### Requirement: Sliced inference
Inference SHALL use the preparation pixel path, predict slices, recombine, and
write full-resolution detections.

#### Scenario: Slice cache disabled
- **WHEN** slice-prediction caching is false
- **THEN** tall results omit raw slice rows and retain merged/frame rows

### Requirement: Inference output envelope
Standalone `sati infer` SHALL produce into `infer_outputs.dir` with
`manifest.json`, `config/`, `results/predictions.parquet`, `_metadata.json`,
and optional `artifacts/` overlays (default enabled for infer, disabled for
eval). Augmenting `sati infer [RUN_DIR]` SHALL write into `<run_dir>/infer/<name>/`
(default `infer`) with `--clobber` scoped strictly to that leaf.

#### Scenario: Inference completes
- **WHEN** ad-hoc inference succeeds
- **THEN** it writes `results/predictions.parquet` and registers artifacts in
  `manifest.json` rather than using the validation-table filename

#### Scenario: Uncombined overlays without slice caching
- **WHEN** slice-prediction caching is false and rendering is enabled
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
Evaluation SHALL infer over a prepared split, score full-resolution
`final_merge` rows, and write `results/validation_results.parquet`,
`results/_metadata.json`, and `metrics/metrics.json`. Standalone `sati eval`
SHALL produce into `eval_outputs.dir` with `manifest.json`; augmenting
`sati eval [RUN_DIR]` SHALL write into `<run_dir>/eval/<name>/` (default
`eval`) with `--clobber` scoped strictly to that leaf.

#### Scenario: Evaluation completes
- **WHEN** evaluation succeeds
- **THEN** `manifest.json`, config, results, and metrics are discoverable from
  the eval root or augmented training run

#### Scenario: Augmenting a training run with multiple evaluations
- **WHEN** `sati eval <run_dir> --name iou50 recombination.match_metric=intersection_over_union`
  runs
- **THEN** outputs land in `<run_dir>/eval/iou50/` without touching training
  artifacts or prior eval leaves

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
Export SHALL compute `model_hash` from exported bytes, retain
`checkpoint_hash`, and write the model and portable `inference_config.yaml`
under `models/`. Augmenting `sati export [RUN_DIR]` SHALL write into
`<run_dir>/exports/<name>/` (default `<format>`), while standalone
`sati export --checkpoint <ckpt>` SHALL produce into `export_outputs.dir`
under `output_root`, retiring `export_manifest.json` and path-guessing from
checkpoint directories.

#### Scenario: Two export formats
- **WHEN** one run or checkpoint is exported to two formats (e.g. `onnx` and
  `torchscript`)
- **THEN** each lands in its own named leaf or standalone directory, shares
  `checkpoint_hash`, and records an independent `model_hash` in `manifest.json`

### Requirement: Model export sidecar
The sidecar SHALL contain the complete portable contract plus format, artifact
filename, source checkpoint hash, and exported model hash.

#### Scenario: Detached source checkpoint
- **WHEN** a canonical checkpoint is outside its old run
- **THEN** explicit export output resolution is sufficient

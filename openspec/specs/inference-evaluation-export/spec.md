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
model-coupled preprocessing defaults from `sati_inference_contract`, failing
before a forward pass when absent or invalid. Model-coupled preprocessing SHALL
mean the emitted slice size and the slice image format; the remaining slice
geometry SHALL be taken from the resolved configuration rather than the
contract. Verification of the contract's own `preprocessing_hash` SHALL be
performed against preprocessing reconstructed from the contract, so that a
corrupt or inconsistent contract fails rather than verifying against values the
command just assigned.

#### Scenario: Legacy checkpoint
- **WHEN** a checkpoint lacks the contract
- **THEN** the command requests a new canonical SATI checkpoint

#### Scenario: Inconsistent contract
- **WHEN** a contract's stored `preprocessing_hash` disagrees with its own stored
  preprocessing fields
- **THEN** verification fails before a forward pass

### Requirement: Recombination override precedence
Infer/eval SHALL accept changes to recombination and result policy, including the
merge method, the match metric, the matching mode, and either stage threshold,
and SHALL accept changes to runtime slice geometry, meaning the level policy, the
overlap ratio, and the maximum level count. Infer/eval SHALL reject changes to
model architecture, class mapping, target schema, and model-coupled
preprocessing. A rejected change SHALL raise a refusal naming the offending
field; no override of any slicing field SHALL be discarded without either taking
effect or raising.

#### Scenario: Post-hoc threshold choice
- **WHEN** the cross-level threshold is overridden
- **THEN** final recombination identity changes while compatibility identities
  remain fixed

#### Scenario: Post-hoc strategy choice
- **WHEN** the merge method or match metric is overridden at infer/eval time
- **THEN** the override is accepted, recorded on merge rows, and moves only the
  recombination identity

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
`eval`) with `--clobber` scoped strictly to that leaf. Evaluation SHALL source
split membership, ground truth, and class mapping from the prepared product,
and SHALL build its slice pyramid at runtime from the resolved configuration
rather than from prepared slice artifacts. A slice-geometry override SHALL
therefore require no re-preparation of the dataset.

#### Scenario: Evaluation completes
- **WHEN** evaluation succeeds
- **THEN** `manifest.json`, config, results, and metrics are discoverable from
  the eval root or augmented training run

#### Scenario: Augmenting a training run with multiple evaluations
- **WHEN** `sati eval <run_dir> --name iou50 recombination.match_metric=intersection_over_union`
  runs
- **THEN** outputs land in `<run_dir>/eval/iou50/` without touching training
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
Export SHALL compute `model_hash` from exported bytes, retain
`checkpoint_hash`, and write the model and portable `inference_config.yaml`
under `models/`. Augmenting `sati export [RUN_DIR]` SHALL write into
`<run_dir>/exports/<name>/` (default `<format>`), while standalone
`sati export --checkpoint <ckpt>` SHALL produce into `export_outputs.dir`
under `output_root`, retiring `export_manifest.json` and path-guessing from
checkpoint directories. Export SHALL source slice geometry from the
checkpoint contract regardless of the resolved configuration, so that exported
preprocessing metadata always describes the trained pyramid. A slice-geometry
override supplied to `export` SHALL emit a warning naming the ignored fields.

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
The sidecar SHALL contain the complete portable contract plus format, artifact
filename, source checkpoint hash, and exported model hash.

#### Scenario: Detached source checkpoint
- **WHEN** a canonical checkpoint is outside its old run
- **THEN** explicit export output resolution is sufficient

### Requirement: Pyramid divergence warning
Infer and eval SHALL compare the planned runtime level stack against the level
stack the checkpoint contract's preprocessing plans for the same frame, and SHALL
emit a warning naming both stacks whenever the two are not equal. Partial overlap
between the stacks SHALL NOT suppress the warning. The warning SHALL NOT stop the
run, and no divergence SHALL be grounds for refusal. Divergence SHALL be evaluated
on planned level scales rather than on level-policy fields, because distinct
policies can plan identical stacks and identical policies can plan distinct stacks
across differently-sized frames.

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

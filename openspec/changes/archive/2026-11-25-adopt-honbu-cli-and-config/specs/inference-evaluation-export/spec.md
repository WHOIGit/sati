## MODIFIED Requirements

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

## MODIFIED Requirements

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

## ADDED Requirements

### Requirement: Per-slice prediction policy
SATI SHALL pass prediction.iou and prediction.agnostic_nms to the per-slice prediction backend. It SHALL source the confidence cutoff from prediction.confidence_threshold for backend prediction, direct slice-prediction inputs to recombination and raw prediction overlays. Fusion switches SHALL operate after this cutoff and SHALL NOT modify backend training or validation parameters.

#### Scenario: Bypassing fusion keeps detector policy
- **WHEN** both merge stages are disabled
- **THEN** the backend receives the same prediction arguments, and a supplied slice prediction below the cutoff is excluded while one at the cutoff is eligible.

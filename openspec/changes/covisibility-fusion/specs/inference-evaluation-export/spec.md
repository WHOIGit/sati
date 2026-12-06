## MODIFIED Requirements

### Requirement: Recombination override precedence
Infer and eval SHALL accept overrides to recombination/result policy — including
switching between recombination config groups (`recombination=covis`,
`recombination=nms`, `recombination=greedy_nmm`) and overriding per-level
(`recombination.within_level.*`) or cross-level (`recombination.cross_level.*`)
parameters — and runtime slice geometry (level policy, overlap ratio, maximum
level count), and SHALL refuse changes to model architecture, class mapping,
target schema, or model-coupled preprocessing naming the offending field. No
slicing override SHALL be silently discarded.

#### Scenario: Post-hoc threshold choice
- **WHEN** a cross-level recombination threshold (such as
  `recombination.cross_level.iou_threshold` under `covis`, or
  `recombination.cross_level_threshold` under legacy `nms`) is overridden
- **THEN** final recombination identity changes while `level_merge`
  recombination identity and all compatibility identities remain fixed

#### Scenario: Post-hoc strategy choice
- **WHEN** the recombination strategy or match metric is overridden at infer or
  eval time (for example `recombination=nms` versus the default
  `recombination=covis`)
- **THEN** the override is accepted, recorded on merge rows, and moves only the
  recombination and config identities while compatibility identities stay equal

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

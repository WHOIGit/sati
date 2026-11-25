## MODIFIED Requirements

### Requirement: Stock materialized training
`sati train [CONFIG]` SHALL run as a Honbu `produce` command with declared
steps `gate` (`restart`), `fit` (`continue`), `metrics` (`restart`), and
`figures` (`restart`, inapplicable when disabled), verifying prepared
identities, registering `best_checkpoint` and `last_checkpoint`, recording live
`best` and `progress`, completing `checkpoint_hash` and optional
`init_checkpoint_hash`, and deactivating Ultralytics augmentation by default.

#### Scenario: Default seed
- **WHEN** no seed override is authored
- **THEN** `runtime.seed` is passed and recorded in `manifest.json` and
  `config/resolved.yaml`

#### Scenario: Default augmentation
- **WHEN** no augmentation is authored
- **THEN** every knob is passed to Ultralytics at its off-value and no run
  inherits Ultralytics' stock augmentation

#### Scenario: Opt into stock augmentation
- **WHEN** the `augmentation/ultralytics` group is composed
- **THEN** Ultralytics' stock augmentation values are forwarded

### Requirement: Current training location
Ultralytics SHALL train under `<training_outputs.dir>/backend/ultralytics/`;
canonical artifacts SHALL be exposed through `manifest.json`, `config/`,
`checkpoints/`, `metrics/`, and `figures/ultralytics/`.

#### Scenario: Training completes
- **WHEN** training succeeds
- **THEN** `manifest.json` reaches `completed` with `best_checkpoint` and
  `last_checkpoint` registered and no public `<run>/train/weights/best.pt`
  contract is created

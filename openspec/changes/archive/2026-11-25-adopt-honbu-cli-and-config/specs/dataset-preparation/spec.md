## MODIFIED Requirements

### Requirement: Materialized prepared dataset
`sati prepare` SHALL compute logical and prepared identities in a pre-resolve
step before pure Honbu `resolve()` + `open_run()`, writing to
`prepare_outputs.dir` inside `prepared_cache_root` with `manifest.json`,
`config/`, `manifests/`, and the derived `yolo/` tree.

#### Scenario: Default prepared output
- **WHEN** no concrete prepare directory is authored
- **THEN** it renders to `<prepared_cache_root>/<prepared_dataset_id>`
  (default `./.cache/prepared_datasets/<prepared_dataset_id>`)

#### Scenario: Negative slice
- **WHEN** a training slice has no retained target
- **THEN** its image and an empty YOLO label file are written

### Requirement: Prepared product completion manifest
A prepared product SHALL use Honbu's atomic `manifest.json` tracking lifecycle
state, identities, Wave 2 hashes (`dataset_hash`, `prepared_dataset_hash`,
`class_mapping_hash`), artifacts, and `slices_by_level` progress; only
`completed` is reusable. Legacy `prepare_manifest.json` SHALL be retired.

#### Scenario: Interrupted preparation
- **WHEN** preparation fails or is interrupted before completion
- **THEN** `manifest.json` does not reach `completed` and consumers refuse the
  product

### Requirement: Verified prepared product reuse
Before opening a run, `sati prepare` without `--clobber` SHALL reuse an
existing product whose `manifest.json` is `completed` with a matching
`prepared_dataset_hash` and required manifest/YOLO/config files; any mismatch
or incomplete target SHALL refuse unless `--clobber` is supplied.

#### Scenario: Repeat preparation
- **WHEN** the same product already exists `completed`
- **THEN** preparation reuses it without re-emitting pixels or opening a new
  run

### Requirement: Format conversion
`sati convert [CONFIG] --output <dir> [--to manifests|coco|yolo]` SHALL run as
a Honbu `produce` command accepting positional `[CONFIG]`, `-c`/`--config`,
`--resolved`, `--config-dir`, and `--clobber` to translate COCO/YOLO and
canonical manifests without slicing.

#### Scenario: Conversion to YOLO
- **WHEN** manifests are converted to YOLO
- **THEN** labels derive from canonical boxes, source images are linked, and
  `manifest.json` + `config/` are written under the output directory

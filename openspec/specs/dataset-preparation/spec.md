# Dataset Preparation Specification

## Purpose

Current raw ingestion, reusable prepared products, canonical manifests, and
format conversion.

## Requirements

### Requirement: COCO and YOLO ingestion
The system SHALL ingest COCO or YOLO into canonical full-frame and annotation
records using top-left-origin, half-open `xyxy`.

#### Scenario: COCO sparse category IDs
- **WHEN** COCO uses sparse category identifiers
- **THEN** they are remapped to contiguous zero-based indices by source ID

### Requirement: User-authored splits
The system SHALL preserve source splits and support an optional TOML override
addressing frames by filename, unique stem, or canonical ID.

#### Scenario: Ambiguous split alias
- **WHEN** an entry resolves to multiple frames
- **THEN** preparation fails

### Requirement: Distinct raw and prepared data references
Config SHALL represent ingestible input under `data.source` and a reusable SATI
product under `data.prepared`; prepare/convert consume the former and
train/eval consume the latter.

#### Scenario: One experiment prepares and trains
- **WHEN** `data.prepared.uri` is omitted
- **THEN** it resolves to `prepare_outputs.dir`

### Requirement: Logical dataset identity
Preparation SHALL compute `dataset_hash` from canonical frame, annotation,
split, class-index, and source-identity information, excluding slicing,
emitted files, and pixels.

#### Scenario: Slicing changes
- **WHEN** only slicing policy changes
- **THEN** `dataset_hash` remains stable

### Requirement: Prepared dataset identity
Preparation SHALL compute `prepared_dataset_hash` from `dataset_hash` and the
complete versioned preparation recipe, deriving `prepared_dataset_id` from it.

#### Scenario: Target gate changes
- **WHEN** a preparation target gate changes
- **THEN** prepared identity changes while logical dataset identity does not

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

### Requirement: Explicit-schema manifests
Preparation SHALL write canonical Parquet manifests column-by-column against
hand-written schemas plus a strict `_metadata.json`.

#### Scenario: Dropped projected annotation
- **WHEN** a projected annotation fails a target gate
- **THEN** its manifest row records the drop and it is omitted from labels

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

### Requirement: Prepared-tree compatibility gate
Prepared metadata and `data.yaml` SHALL carry logical, prepared, and
preprocessing identities; training SHALL report expected and observed values
for any mismatch before loading a model.

#### Scenario: Wrong prepared product
- **WHEN** selected and expected identities differ
- **THEN** training refuses before model load

### Requirement: Format conversion
`sati convert [CONFIG] --output <dir> [--to manifests|coco|yolo]` SHALL run as
a Honbu `produce` command accepting positional `[CONFIG]`, `-c`/`--config`,
`--resolved`, `--config-dir`, and `--clobber` to translate COCO/YOLO and
canonical manifests without slicing.

#### Scenario: Conversion to YOLO
- **WHEN** manifests are converted to YOLO
- **THEN** labels derive from canonical boxes, source images are linked, and
  `manifest.json` + `config/` are written under the output directory

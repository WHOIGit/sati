# SATI v1 — Scale-Aware Training and Inference (Minimum Viable Path)

**Status:** Design draft · **Last updated:** 2026-07-02
**Scope:** v1 is the smallest coherent system that proves SATI's core idea end-to-end.
Everything deliberately deferred is listed in §14 and specified in `DESIGN-DOC-v2.md`.

SATI is a package for object detection training and inference over **large, medium, and
small pixel-size objects inside very large images**. It applies one nominal slice size
(e.g. 1024×1024) against the full-resolution image **and against a stack of downsampled
full-frames**, so a single sampling window covers many object scales: small objects are
caught in full-res slices, large objects in slices taken from coarse levels. Inspired by
[SAHI](https://github.com/obss/sahi), generalized to multi-resolution and to **training**,
not just inference.

## 1. v1 Design Stance

v1 trades options for simplicity while keeping every *structural* decision that would be
expensive to retrofit:

| kept in v1 (structural) | simplified in v1 (behavioral) |
|---|---|
| Pydantic schemas + Hydra Compose + Typer CLI | one resolution-stack mode (automatic factor) |
| Parquet manifests, full backtraceability | no zarr — levels built in memory, slices **materialized to disk** |
| Tall `validation_results.parquet` + `record_type` | one recombination algorithm (`covis_fusion`), no sweeps |
| Compatibility-hash family | every slice is exactly nominal×nominal via **stretch**, never rectangular |
| Two-stage recombination with provenance | stock ultralytics — zero custom datasets/trainers/losses |
| Invertible per-axis affine per slice | no sampling knobs (all slices used once; all negatives kept) |

The load-bearing invariant carried from v1 into v2: **every emitted slice records an
invertible per-axis scale+translate affine to full-res coordinates.** v1's stretch and
v2's native rectangular slices are both just values of that affine, so manifests,
recombination, and results schemas survive the upgrade unchanged.

### Non-goals for v1
- Zarr / on-the-fly slicing, custom dataloaders or trainers, custom loss.
- Explicit scale lists, short-side floors, sampling weights, `negative_sample_ratio`.
- LSNMS / favorability scoring / edge penalties in recombination; mask/OBB fusion.
- Parameter sweeps. Segmentation/keypoints. mmdetection.

---

## 2. Core Concepts & Glossary

- **Full-frame / full-res:** the original source image at native resolution; the unit input
  annotations describe and that final predictions/metrics are reported against.
- **Resolution level:** one entry in the downsample stack, with dims computed from full-res
  directly (floor, min 1 px) at the policy-defined scale. **Level index 0 always means
  full-res (scale 1.0)** — a policy whose stack starts below full-res (e.g.
  `start_then_geometric` with `start_scale < 1`) emits no level 0 and numbers its levels
  from 1, so the index keeps its meaning even when full-res isn't a slicing target.
- **Nominal slice size:** the configured square sampling window (`nominal_slice_size`, e.g.
  1024). In v1 **every emitted slice is exactly nominal×nominal** (see stretch rule, §6.1).
- **Overlap ratio:** fractional slice-to-slice overlap (e.g. 0.10), as in SAHI.
- **Stretch rule (v1):** an axis smaller than the nominal slice is resized (stretched) up to
  nominal length at slice emission; the anisotropic scale is recorded in the slice affine.
- **Recombination:** merging per-slice, per-level predictions into one set of full-frame
  full-res predictions (§6.2).
- **Manifest tables:** the Parquet ledger linking every slice/resize/annotation back to the
  full-frame source via invertible transforms (§4).
- **Bounding box convention:** internal boxes are top-left-origin, half-open `xyxy`:
  `[x1, y1, x2, y2)`; width `x2 − x1`, height `y2 − y1`.
- **Authored vs. resolved config:** *authored* is what a human writes (relative paths, `auto`
  sentinels); `<output>/config/resolved.yaml` is the immutable, fully rendered source of truth
  actually passed to the worker. `composed.yaml` is branchable provenance, `cli.txt` records the
  invoking command, and `hashes/*.json` records hash sources and digests.
- **Compatibility hash:** SHA-256 over canonical JSON of a chosen slice of the resolved
  config/dataset, giving every result row content-addressed provenance (§4.7).
- **Inference config:** the YAML exported alongside a checkpoint describing slice size,
  resolution stack, and recombination settings to reproduce at deployment (§10).

---

## 3. Configuration — Hydra ↔ Pydantic

**Pydantic schemas in `sati.config_schemas` are the single source of truth** for valid
options and function I/O typing. Hydra YAML fragments packaged in `sati/config_defaults/`
compose runtime configuration, validated against the schemas before use. If they disagree,
the schema wins.

### 3.1 Principles

- **Schemas are the contract; YAML only fills them in.** Validation happens once, at the
  boundary; everything downstream takes a typed model, never a raw dict/`DictConfig`.
- **Strict by default.** `extra="forbid"`: a typo'd YAML key is an error. **Absent =
  unsupported** — v2 features have no v1 schema fields, so configuring them fails validation
  instead of hitting a stub.
- **Compose small fragments.** One config group per subdirectory (`data/`, `model/`,
  `slicing/`, `recombination/`, `training/`, `rendering/`, `prediction/`), one option per file,
  plus local authored roots under `./configs` (for example `configs/experiment/...`). Authored
  experiment files are **full config roots** (`# @package _global_` with their own defaults list),
  selected via positional `[CONFIG]` or `-c`/`--config`; without a selector the packaged
  `config.yaml` remains a runnable starter root. Run `sati init [PROJECT_DIR] [--minimal]` to materialize editable local
  copies (including `rendering/style.toml`) into `PROJECT_DIR/configs`. The default project is the current directory.
- **Exclusive config roots.** Use positional `[CONFIG]`, `-c`/`--config <path>`, `--resolved
  <run_dir_or_yaml>`, or `--fork-from <run_dir>` (on `train`); never combine them.
- **Authored vs. resolved.** Resolution is command-aware and side-effect-free via Honbu. After
  collision/scope checks, a mutating command atomically writes the Honbu `config/` bundle and
  `manifest.json` before work begins.
- **One entry point.** CLI, tests, and orchestrators all go through Honbu's `load_config` /
  `resolve` (wrapped by `sati.config_loader` and `sati.project`).
- **Deterministic identity.** The resolved config hashes to a stable `config_hash` (§4.7).

### 3.2 Modules

- `sati.project` — Honbu `ProjectSpec` (`SATI_PROJECT`), `HASH_REGISTRY`, `COMMAND_REGISTRY` /
  `AUGMENT_COMMAND_REGISTRY`, and `MATERIALIZATION_SCOPES` (`sati init`).
- `sati.config_schemas` — Pydantic models (`honbu.StrictModel`, `PortablePath`,
  `HashedRuntimeConfig`, `OutputBlock`, `OutputLeaf`): `RootConfig` + sub-models, `Literal[...]`
  enums, `Field(ge=/le=)` bounds, `model_validator`s for cross-field invariants. Zero Hydra imports.
- `sati/config_defaults/` — immutable packaged Hydra YAML tree (plus `rendering/style.toml`),
  loaded via `importlib.resources`. Search precedence is repeatable explicit `--config-dir`,
  automatic project `./configs`, then packaged defaults. Local groups shadow matching packaged
  groups while omitted groups fall through.
- `sati.config_loader` — thin Honbu adapter (`conductor.py`) plus `prepare`'s two-step
  dataset-identity pre-resolve and cache-reuse seam. All Hydra composition (Compose API only,
  never `@hydra.main` or multirun) and 8-phase resolution are owned by `honbu.flow`.

**Decided (2026-07-02):** packaged defaults are located by resolving
`importlib.resources.files("sati") / "config_defaults"` to a concrete filesystem path
handed to `initialize_config_dir`. If the resolved traversable is not a real directory
(zip-imported install), `compose_and_resolve` raises immediately with a clear error —
SATI does not support zipped installs. No `SearchPathPlugin`.

### 3.3 v1 config surface (complete)

The entire v1 option set — anything not listed has no schema field:

| key | type / default | meaning |
|---|---|---|
| `experiment.name` | string | mandatory for named experiment roots |
| `task.type` | `object_detection` | task selector; the coordinate convention (top-left, half-open `xyxy`) is a fixed `target_schema_hash` constant, not config |
| `runtime.*` | command/seed plus derived run/config identity | invocation context |
| `data.source.*` | format, URI, optional split/image roots, optional `dataset_id` | ingestible raw dataset |
| `data.prepared.*` | URI plus derived dataset/prepared identities | reusable prepared product |
| `slicing.nominal_slice_size` | int, `1024` | square sampling window |
| `slicing.overlap_ratio` | float `[0,1)`, `0.10` | applied on both axes |
| `slicing.level_policy.kind` | `auto` \| `start_then_geometric`, `auto` | level-stack policy |
| `slicing.level_policy.downsample_factor` | number > 1, `2` | pyramid factor for `auto` (each policy owns its own factor) |
| `slicing.level_policy.start_scale` | float `(0,1]` | first level scale for `start_then_geometric` |
| `slicing.level_policy.subsequent_downsample_factor` | number > 1 | next-level factor for `start_then_geometric` |
| `slicing.level_policy.stop_when_long_side_lte_nominal` | bool, `true` | terminal condition for `start_then_geometric` |
| `slicing.max_levels` | int, optional | hard cap on stack depth |
| `slicing.min_area_ratio` | float `[0,1]`, `0.20` | training-target visibility gate |
| `slicing.size_gate_px` | int, `16` | min shorter side at level, post-downscale (§6.1) |
| `slicing.image_format` | `png` \| `jpeg`, `png` | materialized slice codec |
| `model.architecture.*` | source/name plus resolved shape | buildable architecture |
| `model.weights.*` | `none` \| `library` \| `checkpoint`, optional URI | training initialization only |
| `model.num_classes` | int ≥ 1 | detector output classes |
| `model.imgsz` | int, optional (defaults to `slicing.nominal_slice_size`) | model input size |
| `training.*` | epochs, batch, lr, device | passed through to backend |
| `training.yolo_augment.*` | YOLO train augment kwargs, **off by default** | schema defaults deactivate every knob; compose `augmentation/ultralytics` for stock behavior; per-knob `null` defers that one knob to Ultralytics |
| `recombination.intra_level.*` | strict stage block, all `enable_*` `true` | Stage 1 `covis_fusion` (§6.2): stage bypass, matching thresholds and resolution modes |
| `recombination.cross_level.*` | strict stage block, all `enable_*` `true` | Stage 2 `covis_fusion` (§6.2): stage bypass, matching, resolution and strict-cut removal |
| `prediction.confidence_threshold` | float, `0.05` | inclusive input cutoff: backend `conf`, raw inputs to Stage 1, raw overlays; **hashed** for infer/eval and both merge scopes |
| `prediction.iou` | float, `0.7` | per-slice NMS IoU inside the backend; **unhashed** (§4.7) |
| `prediction.agnostic_nms` | bool, `false` | per-slice class-agnostic NMS; **unhashed** (§4.7) |
| `prediction.batch` | int \| `null`, `null` | inference/eval slice batch size (falls back to `training.batch`); **unhashed** (`DIRECTIVE`) |
| `prediction.device` | str \| `null`, `null` | inference/eval backend device (`null`/`auto` lets Ultralytics choose); **unhashed** (`DIRECTIVE`) |
| `results.cache_slice_predictions` | bool, `false` | persist `slice_prediction` rows (§4.5) |
| `rendering.enabled` | bool, `true` | global overlay switch; per-command `artifacts` leaf defaults `false` for both `infer` and `eval` (§9.1). **Unhashed** — the whole block is |
| `rendering.kinds.*` | 5 bools, all `true` | which pipeline states to draw: `raw_level`, `level`, `raw_levels_stacked`, `levels_stacked`, `final` |
| `rendering.style_config` | path \| `null` | coconut-crab render TOML; a **portable path**, excluded from hashing (§9.2) |
| `rendering.localisations.*` | `padding` (int px or float fraction, `0`), `image_format` (`png`) | ROI chip cropping around `final_merge` detections under `infer_outputs.localisations` (disabled by default; core OpenCV only) |
| `output_root` | path | parent for bare relative output templates |
| `prepare_outputs.*` | dir/template and artifact leaves | reusable product envelope |
| `training_outputs.*` | dir/template and backend/checkpoint/metric/figure leaves | training envelope |
| `eval_outputs.*`, `infer_outputs.*`, `export_outputs.*` | command-specific envelopes | active command output |

---

## 4. Data Model

Source of truth: **Parquet manifests + materialized slice images on disk**. COCO and YOLO
are import/export adapters only.

### Coordinate conventions

One internal geometry convention everywhere:

- origin at the top-left pixel corner; `x` right, `y` down;
- coordinate domains continuous and half-open: `[0, width) × [0, height)`;
- boxes half-open `xyxy`; width `x2 − x1`, height `y2 − y1`, area `w·h`;
- transformed boxes stored as floats; image sizes, slice origins, slice dims as ints.

COCO `xywh` and YOLO normalized `cxcywh` exist only in adapters (plus convenience export
columns); `xyxy` is authoritative for clipping, affines, IoU, and recombination.

### 4.1 `fullframes.parquet`

Source of truth for image membership, dimensions, and split — including zero-annotation frames.

| column | type | notes |
|---|---|---|
| `fullframe_id` | str | canonicalized to string at ingest |
| `source_uri` | str | path/URI of the source image |
| `dataset_split` | str | `training` \| `validation` \| `holdout` |
| `fullres_wh` | int×2 | native width, height |
| `color_mode` | str | `RGB` or `grayscale` |

### 4.2 `annotations.parquet`

Canonical **full-frame, full-res** ground truth; no slice semantics.

| column | type | notes |
|---|---|---|
| `fullframe_id` | str | |
| `ann_id` | int | |
| `class_id` / `class_name` | int / str | |
| `bbox_xyxy` | float×4 | authoritative `[x1, y1, x2, y2)` |
| `bbox_w` / `bbox_h` | float | derived |
| `bbox_rel_cxcywh` | float×4 | YOLO-style convenience, normalized to full-frame |

### 4.3 `slices.parquet`

One row per emitted slice, partitioned by `fullframe_id` / `level`. **`slice_id` is unique
across all levels of a `fullframe_id`**, so `(fullframe_id, slice_id)` identifies a slice;
`level` is redundant-but-stored for queries.

| column | type | notes |
|---|---|---|
| `fullframe_id`, `level`, `slice_id` | str, int, int | level 0 = full-res |
| `dataset_split` | str | copied from `fullframes.parquet` |
| `scale`, `level_wh` | float, int×2 | requested scale; realized level dims |
| `slice_xy`, `slice_wh` | int×2, int×2 | window origin/size **in level coords** (pre-stretch) |
| `emitted_wh` | int×2 | always `(nominal, nominal)` in v1 |
| `is_whole_level` | bool | entire level covered by this one slice |
| `stretched_axes` | list[str] | `x`/`y` axes that were stretched to nominal |
| `slice_uri` | str | materialized image path, relative to the dataset root |
| `affine_slice_to_level` | float×4 | `[sx, sy, tx, ty]`: emitted-pixel → level coords |
| `affine_slice_to_fullres` | float×4 | `[sx, sy, tx, ty]`: emitted-pixel → full-res coords |

Both affines map **emitted-slice pixels** (post-stretch) outward:
`x_level = sx·x_slice + tx`. For an unstretched axis `sx = 1`; for a stretched axis
`sx = slice_w / emitted_w < 1`. `affine_slice_to_fullres` composes the level→fullres scale
(`fullres_w / level_w` per axis) on top. Every transform SATI ever applies to pixels is
captured by these two rows, so predictions and annotations round-trip exactly.

### 4.4 `slice_annotations.parquet`

Derived projections; rows link to `annotations.parquet` via `parent_ann_id`.

| column | notes |
|---|---|
| `slice_ann_id`, `parent_ann_id`, `fullframe_id`, `level`, `slice_id` | keys |
| `bbox_fullres_xyxy` | canonical box, copied for traceability |
| `bbox_level_xyxy` | box mapped to the level |
| `bbox_slice_xyxy` | clipped box in **emitted** (post-stretch) slice pixels |
| `visible_area_frac` | clipped area ÷ level-box area |
| `truncated_edges` | subset of `top`/`bottom`/`left`/`right` |
| `dropped_by_size_gate`, `dropped_by_min_area_ratio` | why a target was excluded |

Dropped rows are **kept in the table** with their drop flags set — the training exporter
skips them, but the ledger stays complete for audits.

### 4.5 `validation_results.parquet`

Offline eval/inference artifacts in **one tall table discriminated by `record_type`**, with
an **explicit hand-written PyArrow schema** (never Arrow inference — it breaks on
null-leading and list columns). Build the table **column-by-column against the declared
schema**: a row-dict that omits a column yields a typed null; unknown keys are dropped.

`record_type` mirrors the pipeline stages:

- `slice_prediction` — one raw detection per row, `bbox_slice_xyxy` in emitted-slice pixels;
  written **only when `results.cache_slice_predictions` is on**.
- `level_merge` — one detection after Stage-1 merge; `bbox_level_xyxy` in level coords.
- `final_merge` — one detection in full-frame full-res coords (`bbox_fullres_xyxy`); the only
  kind scored against ground truth. Carries contributing `source_levels`.
- `frame_metadata` — one row per source frame (dims, split, `source_uri`).

Every row carries: `fullframe_id`, `dataset_split`, `run_id`, the hash family (§4.7),
`merge_strategy_name` + `recombination_hash` on merge rows, and `schema_version`.

A **`_metadata.json` sidecar** (validated by its own strict Pydantic model) holds
constant-for-the-table semantics: the class-index→name map, column descriptions,
`schema_version`, and each compatibility hash **paired with the `*_source` object it was
computed from** so every hash is independently verifiable. Do not `sort_keys` when dumping
the class map — numeric string keys (`"0"`, `"1"`, `"10"`) must keep insertion order. (This
is the opposite of the hash serializer's setting — see §4.7 — so the sidecar writer and the
hash function must not share a JSON-dump helper.)

### 4.6 Dataset splits

User-provided splits only. Resolved at `prepare`, stored in `fullframes.parquet`, copied
into `slices.parquet`.

- COCO inputs may provide separate train/val/holdout files; YOLO datasets their existing
  layout.
- An optional TOML file (`training = [...]`, `validation = [...]`, `holdout = [...]` lists of
  `fullframe_id`s) disambiguates or overrides. A TOML id missing from the source is an
  **error**; a source frame absent from the TOML is dropped with a **warning**.

### 4.7 Compatibility hashes

All hashes are **SHA-256 over canonical JSON** of a deliberately chosen source object,
using the same mechanics as the sibling `image-classifier-dojo` project so equal source
trees hash byte-identically in both tools: keys sorted, compact separators, floats
normalized through `%.12g` then rendered by `json.dumps` (so `2.0` serializes as `2.0`),
non-finite floats tokenized, `sha256:` prefix. Each source carries a `version` field (not
an inline recipe string); `config_hash` carries no version token — its identity is its
content. Sources project in the config's **own bare key namespace** (field names, no
`recipe`/`command`/`config` wrapper). What each hash *excludes* matters as much as what it
includes.

**Gates** — hard preconditions; a mismatch refuses the operation, no model load needed:

| hash | digests | gates |
|---|---|---|
| `class_mapping_hash` | ordered class-index→name map | comparing **or** ensembling |
| `target_schema_hash` | task `type` plus the target/coordinate convention (top-left, half-open `xyxy`) as a versioned constant, excluding labels | target compatibility |
| `dataset_hash` | logical frames, annotations, splits, classes, source identity; no pixels/slices | metric comparison |
| `prepared_dataset_hash` | logical dataset plus complete preparation recipe | product compatibility |
| `preprocessing_hash` | nominal slice, stack, overlap, stretch policy | ensembling raw predictions |

**Provenance / group-by axes** — identifiers, not gates:

| hash | digests |
|---|---|
| `config_hash` | active-command behavior; no outputs, generated IDs, completed command inputs, or inactive fields |
| `model_config_hash` | buildable architecture/input/output shape; no initialization weights |
| `checkpoint_hash` | canonical `.pt` bytes after embedding the inference contract |
| `model_hash` | versioned exported model content (file or directory tree) |
| `recombination_hash` | source version `7`: algorithm `covis_fusion`, strategy version `3`, row scope, `prediction.confidence_threshold`, and the **effective** stage settings (§6.2): `intra_level` on `level_merge`; `intra_level` **+** `cross_level` on `final_merge`. Both scopes' sources are stored in the `_metadata.json` sidecar so a row's value is independently verifiable. |

**`rendering` is also outside this family, for the opposite reason.** It contributes to no
hash because it *cannot* change a detection, a metric, or a result row — rendering is
downstream observation (§9.1). That includes `rendering.enabled`: an overlay-producing run
and an overlay-free run must be identity-equal, or restyling an image would invalidate a
result. So unlike `prediction` below, this omission is not a deferred gap; it is the
guarantee. A guard test asserts it (`rendering` is marked `DIRECTIVE`), and `style_config`
would additionally drop out as a `PortablePath` even if the block were listed.

**Two behavioral fields are deliberately outside this family: backend NMS.**
`prediction.iou` and `prediction.agnostic_nms` (§7) are marked `DIRECTIVE` and contribute to
no hash. The consequence, stated plainly because the rest of this section implies the
opposite: **equal identities do not guarantee equal detections.** Two runs differing only in
those fields carry identical digests and produce different output, so any cross-run
comparison must read them out of `config/resolved.yaml`, where they are recorded every run.
A guard test asserts the omission. `prediction.confidence_threshold` is different: it is the
inclusive input cutoff for both fusion stages, so infer/eval `config_hash` and both
`recombination_hash` scopes include it — even when both stages are bypassed — while
compatibility identities exclude it.

**Effective settings, not authored settings.** `config_hash` for infer/eval replaces the
verbatim `recombination` block with the same configuration-only projection that feeds
`recombination_hash` and hash inspection: a bypassed stage is `{"enable_merge": false}`;
reachable switches carry their state; settings with no enabled consumer are omitted. An
inert descendant (say, the voting mode in a class-aware stage) therefore moves no
digest, while `config/resolved.yaml` still records every authored value for replay and
comparison. `config_hash` stays versionless and bare-namespaced.

**Decided (2026-08-03, updated for Honbu):** field exclusion is type-driven, never a
hand-maintained list. Every path-typed schema field uses Honbu's `PortablePath` (or
`PORTABLE_PATH`), generated/derived identities use `RESOLVED_ONLY` / `IDENTITY` / `DERIVED`,
and non-behavioral directives (`experiment.name`, `training.device`, `rendering`, `prediction`,
`dir_template`) use `DIRECTIVE`. Honbu's `FieldHash` projects `RootConfig` and **pops** marked
fields before canonical serialization (so a portable-path-only difference never moves a
behavioral hash, and `config_hash` is independent of generated identities — including dataset
identities, which lets `sati inspect config` resolve without ingesting the dataset). A plain
`Path` holding a path in a schema fails `validate_root_contract(RootConfig)` at import time.

**Initialization weights:** a local initialization checkpoint (`source="checkpoint"`) omits its
`PortablePath` `uri` from pure `config_hash` and records its byte digest separately as Wave 2
`init_checkpoint_hash`; a stable library asset (`source="library"`) contributes its literal
asset name to `config_hash`. Initialization is excluded from `model_config_hash`.

### 4.8 Materialized slice store (on-disk layout)

`prepare` writes a reusable product under `prepared_cache_root` (default
`./.cache/prepared_datasets/<prepared_dataset_id>`):

```
<prepared_product>/
  config/               composed.yaml, resolved.yaml, cli.txt, hashes/*.json
  manifest.json
  manifests/            fullframes.parquet, annotations.parquet,
                        slices.parquet, slice_annotations.parquet, _metadata.json
  yolo/
    data.yaml           generated; consumed verbatim by ultralytics
    images/{training,validation}/   <fullframe_id>_L<level>_S<slice_id>.png
    labels/{training,validation}/   matching .txt, YOLO cxcywh in emitted-slice pixels
```

**Pixel-source seam (settled 2026-07-03):** inside `sati.materialize`, pixels flow only
through `build_level_pyramid(frame) → levels` and `emit_slice(level_pixels, slice_spec)`.
Emission, labels, and manifests consume those two functions and nothing else, so v2 can
swap the in-memory pyramid for a zarr-backed one without touching them.

The YOLO tree is a **derived artifact** of the manifests (regenerable), but v1 writes it
during `prepare` so `train` is a pure stock-ultralytics call. Holdout frames get manifests
and slices but are excluded from `data.yaml`. Zero-target slices are written with empty
label files (ultralytics treats them as negatives); v1 keeps **all** of them.

---

## 5. Pipeline

```
prepare  →  train  →  eval  →  export
prepare  →  infer  →  (results)
```

- **prepare** — ingest COCO/YOLO, resolve splits, build levels in memory per frame, emit
  slices to disk, write manifests + the YOLO training tree (§4.8).
- **train** — stock ultralytics over the materialized YOLO tree (§8).
- **eval** — run sliced inference over a split, recombine, score vs full-frame full-res GT (§9, §11).
- **infer** — SAHI-like sliced inference on new imagery; slices held in memory only (§9).
- **export** — checkpoint + inference-config sidecar (§10).
- **convert** — standalone utility (not a stage): format translation between COCO/YOLO and
  the canonical manifests, both directions. No slicing, no level building, no YOLO training
  tree — use `prepare` to start a run, `convert` for interchange.
- **inspect** — standalone **read-only** utility (not a stage): summarize any SATI artifact
  from its manifest/sidecar without loading a model or touching pixels (§5.1).

Memory note: `prepare` and `infer` hold **one frame plus its level stack** in memory at a
time (a 7680×4320 RGB frame with factor-2 levels ≈ 130 MB — fine). Frames are processed
sequentially; no whole-dataset buffering.

### 5.1 `inspect` (read-only introspection, `sati.inspect`)

A Typer sub-app with one subcommand per artifact, each reading only manifests, sidecars, and
file headers — never a model forward pass, never a pixel decode (except an opt-in thumbnail).
It **never writes** to the inspected store. Every subcommand prints `rich` tables to stdout
and accepts `--format text|json`.

| subcommand | reads | reports |
|---|---|---|
| `inspect config [CONFIG\|-c …\|--resolved …]` | authored/composed/resolved config | validation, derived values, IDs, hashes, active output, and resolved tree |
| `inspect config-compare LEFT RIGHT [MORE…]` | two or more configs/run dirs/`@default`/`@packaged` | N-way differences at `--level literal\|authored\|behavioral\|by_hash` |
| `inspect config-drift [CONFIG]` | `./configs` vs packaged defaults | file-level drift (including `rendering/style.toml`) and semantic config diff |
| `inspect dataset [CONFIG or product directory]` | `fullframes` + `annotations` | frame & annotation counts, per-split counts, class map, per-class instance counts, image-dimension and box-size distributions, count of zero-annotation frames |
| `inspect slices <root>` | `slices` + `slice_annotations` | per-level slice & object counts, `dropped_by_size_gate` / `dropped_by_min_area_ratio` tallies, stretched-axis frequency, on-disk size of the materialized YOLO tree, and a spot-check that every `slice_uri` resolves |
| `inspect results <path>` | table + `_metadata.json` + `manifest.json` | `record_type` row breakdown, `run_id`s and hash families present, sidecar validation (schema_version, **each hash re-verified against its paired `*_source`**), scored metrics, and Honbu lifecycle state |
| `inspect checkpoint <path_or_run_dir>` | `.pt` metadata, training run dir, or export dir | portable contract and byte identities without loading tensor/model payloads |

`inspect config`'s hash preview and `inspect results`'s hash re-verification share one code
path with `sati.hashing`, so "what the hash *would* be" and "what the hash *was*" can never
drift. `inspect` is **retrospective** — it reports artifacts that already exist; contrast
`prepare --dry-run` (v2), which is **prospective** — it predicts slice counts *before*
building. Keep the two distinct so their outputs don't blur.

> [!NOTE]
> Undecided: whether `--json` emits a stable, versioned schema (so scripts/CI can depend on
> `inspect` output) or stays a best-effort dump. If artifacts are meant to be gated in CI
> ("fail if any level has zero slices", "fail if a results hash fails re-verification"),
> the JSON needs its own tiny Pydantic contract and a `--check <expr>` exit-code mode.
> Decide when the first automation consumer appears; ship the human tables first.

---

## 6. Tiling (`sati.tiling`)

SATI rolls its own slicing (SAHI is a design reference, not a dependency — its API can't
express multi-level slicing or our affine bookkeeping). SAHI's `overlap_ratio` and
`min_area_ratio` **semantics** are kept identical so migrating users get predictable
behavior. `shapely` is used for clipping/IoU, as SAHI itself does.

### 6.1 Slicing

**Level stack.** In `auto` mode, level 0 is full-res; each subsequent level divides both
dimensions by `level_policy.downsample_factor` (floor, min 1 px) until
`max(level_w, level_h) ≤ nominal_slice_size` — terminate on the *longer* side — or
`max_levels` is hit. In `start_then_geometric` mode, the stack starts at
`level_policy.start_scale` of full-res and each subsequent level divides by
`level_policy.subsequent_downsample_factor`; by default it uses the same longer-side
terminal condition, with `max_levels` still available as a hard cap. Level numbering
follows the §2 convention: index 0 ⇔ full-res, so a below-full-res stack is numbered
from 1. Both requested and realized (post-floor) scales are recorded. Downsampling uses
OpenCV `INTER_AREA`.

**Per-axis tiling with stretch.** For each level, per axis:

- axis `≥ nominal_slice_size` → overlapping tiles of nominal length. Stride is
  `nominal_slice_size · (1 − overlap_ratio)`. **Last-tile rule:** the final tile is clamped
  flush to the far edge (`origin = max(0, axis_len − nominal)`), so it keeps full nominal
  length and simply overlaps its neighbor more. No short tiles, no padding. Deterministic
  given `(axis_len, nominal, overlap_ratio)`.
- axis `< nominal_slice_size` → one span covering the axis, **stretched** to nominal length
  at emission (`cv2.resize`, per-axis). The terminal whole-frame level is the degenerate
  case: the entire level stretched to nominal×nominal.

**Sharp-source rule (settled 2026-07-03).** A stretched window is never upscaled from its
own (already-downsampled) level's pixels — that made whole-level slices visibly blurry.
Instead, emission maps the window to the smallest level whose mapped size is ≥ emitted
size on both axes (falling back to the full-res frame when none is) and resizes *down*
with `INTER_AREA`. Geometry, affines, and truth are unchanged — only pixel provenance
improves. Recorded in `preprocessing_hash` as `stretch_policy:
stretch-to-nominal-sharp-source/v2`.

Every emitted slice is therefore exactly nominal×nominal — square inputs, uniform batches,
zero letterbox logic — at the cost of anisotropic distortion on stretched axes, which is
(a) recorded in `stretched_axes` + the affines, and (b) bounded: a stretched axis is off by
at most `downsample_factor`× relative to isotropic. v2 replaces stretch with native
rectangular slices.

**Annotation projection.** Boxes map fullres → level (scale) → emitted slice (affine
inverse), clip to the slice, then:

- **Size gate:** drop as a training target any annotation whose shorter side, *evaluated at
  the level before stretch*, is `< size_gate_px` (default 16 px ≈ 2 cells of YOLO's stride-8
  P3 head; commonly raised to 32). Gated targets remain at finer levels and always count in
  final recombined metrics.
- **`min_area_ratio`:** keep as a training target iff
  `visible_area_frac = clipped_area / level_box_area ≥ min_area_ratio` (default 0.20; `0.0`
  keeps any overlap, `1.0` only fully contained objects).

Both exclusions are recorded per row in `slice_annotations.parquet` (§4.4), never silently.

### 6.2 Recombination — two-stage covisibility fusion (`covis_fusion` v3)

`sati.recombination` implements one versioned algorithm. Its name is provenance
(`merge_strategy_name`, `recombination_hash`), not a selector. Each stage reads only its own
strict block (`recombination.intra_level`, `recombination.cross_level`) and its own inputs;
numeric settings are authored per stage even where the field names match. The inclusive
`prediction.confidence_threshold` cutoff applies before Stage 1.

**Bypass.** `enable_merge: false` passes every accepted input through — transformed into the
stage's output space, with its class, score, source slices/levels and viewport — and skips
every child operation. Both bypasses compose: each accepted slice prediction then yields one
level detection and one final detection.

**Observations and cuts.** Stage 1 works in level pixels: each prediction carries its box,
slice window, score and class. Order sides left, top, right, bottom; a window side on the
frame border is never a cut. An interior side is **seam-cut** within
`clamp(seam_tolerance.rel_box_fraction × box_dimension, min_px, max_px)` (perpendicular box
dimension, native level px; defaults 0.15, 14, 32) and **strict-cut** within
`cross_level.cut_tolerance_px` (2.5). Seam flags drive matching, exclusivity, per-side edge
eligibility and every whole preference. Strict-cut classification runs only for enabled final removal. A level detection carries its resolved box, one class, one score, all
contributing classes, and the enclosing rectangle of its contributing windows — for an
L-shaped tile group this includes the missing corner, the chosen approximation for
cross-level clipping. Stage 2 lifts boxes and viewports by the realized per-axis scale and
uses **its own** tolerances at each observation's native level.

**Matching.** Every rule requires positive box intersection and uses inclusive thresholds;
`class_agnostic: false` admits edges only between equal (resolved) classes.

- Stage 1 same-slice pairs: plain IoU ≥ `same_slice_iou_threshold` (0.60).
- Stage 1 different slices and Stage 2 pairs involving a seam-cut member (**cut bridging**):
  clip both boxes to the shared viewport; both clipped widths and heights must reach
  `min_covis_dim_px` (3; across levels the finer observation's converted minimum per axis);
  clipped IoU ≥ `covis_iou_threshold` (0.50 intra, 0.35 cross).
- Stage 2 whole pairs from different levels: full-res IoU ≥ `iou_threshold` (0.45). Pairs
  within one level never match in Stage 2.
- **Boundary extension.** When one box extends beyond the other's window side by more than
  the larger of their adaptive tolerances, the local box must end within its own tolerance
  of that border (verified extension). The veto rejects a pair missing that
  endpoint, in either direction.
- **Sliver rescue** needs verified extension on its seam: clipped
  IoS ≥ `sliver_ios_threshold` (0.80) and perpendicular 1D IoU ≥ `perp_axis_1d_iou` (0.60);
  on a two-axis cut, min axis IoU ≥ `corner_min_1d_iou` (0.45).
- **Diagonal absorption** (Stage 2 cut-bridge alternative): a coarser whole member with
  verified extension beyond a finer cut member's border; compare the fine box with the
  coarse box clipped to the fine viewport: IoS ≥ `diagonal_ios_threshold` (0.85), cut-axis
  1D IoU ≥ `cut_axis_1d_iou` (0.70) and one perpendicular
  outer edge of the original coarse box aligned within the fine member's seam tolerance.

Edge score is the maximum over passing rules (plain/clipped IoU; sliver: mean of clipped
IoU and tested axis IoU; diagonal: mean of IoS and cut-axis IoU). Stable member IDs are
ranks of (level, slice, original prediction ordinal); a cluster's stable ID is its lowest
member ID. Edges sort by descending score, descending member-score sum, then ascending
member IDs; ties anywhere resolve by lowest ID. Candidates come from x-sweeps (same-slice
pairs, overlapping slice windows prefiltered to the shared strip, full-res boxes across
levels) — an exact optimization with an exhaustive test oracle; dense overlap can still be
quadratic.

**Constrained stitching.** Edges are accepted in order into clusters. Exclusivity rejects a union
holding two same-slice boxes below the same-slice threshold (Stage 1) or two whole
detections from one level (Stage 2). Verification resolves the proposed geometry, clips it
to each member's viewport and requires a fixed IoU ≥ 0.40 intra-level or ≥ 0.30 cross-level;
a sliver needs a contributing view that verifies its seam and a proposed box extending beyond
it by more than both tolerances. The diagonal exception needs a qualifying coarser whole member.

**Resolution (per stage, independent).**

- Prefer seam-whole members for geometry whenever available. Resolve each side using members uncut on that side, falling back to its outer extent. For intra-level cut-only clusters with a common cut axis, `cut_only_perp_mode=envelope` takes the perpendicular outer extent. Use `fuse_uncut` for ordinary per-side fusion. A degenerate fused axis falls back to the envelope.
- Geometry uses a weighted mean by default. The weighted median picks the first sorted coordinate to reach half the total weight. Single-coordinate selection picks the greatest weight, breaking ties by member ID. Weight by score (floor 0.0001). Cross-level geometry multiplies this weight by `(finest_scale / member_scale) ** resolution_weight_power` (default power 0.5). Each scale is full-resolution pixels per level pixel on the current axis.
- Class voting defaults to score-weighted votes from whole members when available. Other modes use all members or the highest-scoring member. Tied vote totals resolve to the lowest class ID. Each level detection votes once. Keep every contributing class in provenance.
- Score defaults to the highest whole-member score when available. Mode `max` takes the highest score over all members.
- `merged_class_ids`: the resolved class first, then every other contributing slice class
  ascending — for voting, fallback selection and bypasses alike.
- With final removal enabled, Stage 2 checks unresolved sides against contributor viewports.
  A frame edge or a viewport extending past the side by more than its strict tolerance clears
  that side. Stage 2 counts discarded detections in `cut_removed`.

**Controls.** Use `enable_merge=false` to bypass a stage. A same-slice IoU threshold of 1 admits only identical boxes. Set geometry mode to `best_single` for single-coordinate selection per edge, class mode to `max_score` for single-member voting, or cross-level resolution power to zero for score-only geometry weights. Set `cross_level.enable_unresolved_cut_removal=false` to keep strictly cut finals. Seam guards, exclusivity and cluster verification apply to every eligible union.

**Validation.** Matching thresholds lie in [0, 1]. Pixel distances and resolution power are nonnegative. Active strict-cut tolerance must be at most the internal minimum seam tolerance of 14 native pixels.

**Effective settings.** `sati.config_schemas.recombination.effective_stage_settings` is the
single configuration-only projection of what can influence a stage, shared by validation,
both `recombination_hash` scopes, infer/eval `config_hash` and hash inspection (§4.7).

**Class-agnostic by default — a deliberate mAP trade.** One object must not keep two
detections that differ only in class; `merged_class_ids` keeps the disagreement
recoverable. Agnostic matching absorbs cross-class true positives that extend the per-class
recall tail, so **mAP is not comparable across the `class_agnostic` setting**; set it to
`false` in a stage for an honest benchmark (`v1/combo1/default` does so in both).
Real-model evaluation and threshold tuning of the shipped defaults are separate work.

---

## 7. Backend (`sati.backends`)

A minimal `Backend` protocol — `train(data_yaml, cfg)`, `predict(batch, cfg)`,
`export(ckpt, cfg)` — with one implementation: **ultralytics, used stock**. v1 never
subclasses `DetectionTrainer`, never injects a dataset, never touches the loss. The
protocol exists so v2's custom-dataset backend and any later framework slot in without
touching callers.

`predict` receives nominal×nominal uint8 arrays. Because slice size equals the model
`imgsz`, ultralytics applies no letterbox and returned boxes are already in emitted-slice
pixels — no preprocessing inversion needed in v1.

**Per-slice NMS is supplied, not defaulted.** `predict` takes `iou` and `agnostic_nms`
from `config.prediction` and passes them through. Previously they were omitted, so
ultralytics applied its own defaults (`iou=0.7`, class-aware) to every slice ahead of
recombination — a behavioral input absent from every config, artifact, and hash, where a
library default change could move detections with every digest unchanged. SATI's defaults
reproduce those same values, so pinning them changes no behavior; it removes the drift
exposure and makes the values adjustable. **They are deliberately outside the hash family
— see §4.7.**

SATI supports Ultralytics `>=8.4.102,<9`. In this range SATI uses the native
`save_dir` resume override to anchor checkpoints and metrics to a relocated run.
The coordinate tripwire (`test_ultralytics_coordinate_tripwire`, enabled by
`SATI_RUN_TRIPWIRE=1`) checks that predictions stay within the nominal slice pixel grid.

---

## 8. Training

`sati train` verifies `data.prepared.uri` identities and runs stock Ultralytics over its
generated `yolo/data.yaml`. Native output stays under `backend/ultralytics/`. SATI embeds
the portable inference contract before hashing best/last checkpoints and exposes:

```
<training_run>/
  config/                       # composed.yaml, resolved.yaml, cli.txt, hashes/
  manifest.json                 # Honbu lifecycle manifest (steps, artifacts, hashes, invocations)
  checkpoints/{best,last}.<hash6>.pt
  checkpoints/checkpoint_metadata.json
  metrics/metrics.csv
  figures/ultralytics/          # native filenames, when enabled
  backend/ultralytics/          # non-contract native output
  eval/<name>/                  # optional augmenting `sati eval <run_dir>` leaves
  infer/<name>/                 # optional augmenting `sati infer <run_dir>` leaves
  exports/<name>/               # optional augmenting `sati export <run_dir>` leaves
```

Deliberately absent in v1: per-level sampling weights and `negative_sample_ratio`. Coarse
levels contribute few slices, so large-object scales may be under-represented — watch the
per-level counts `prepare` logs and the per-level eval breakdown (§11) to see whether v2's
sampling knobs are needed for your data.

An explicit `training.lr` selects AdamW and sets `lr0`; a null rate leaves optimizer selection to Ultralytics. While fitting, SATI publishes completed epochs and best tile-validation metrics from the native CSV.

Training-time augmentation is **deactivated by default** so a run is deterministic unless
augmentation is explicitly requested.

**Decided (2026-08-03):** SATI does not inherit Ultralytics' stock augmentation. Every
`training.yolo_augment.*` knob defaults (in the schema) to its off-value, so omitting the
block yields no augmentation — the opposite of Ultralytics' defaults. Two packaged config
groups make the choice explicit and swappable: `augmentation/default` (all off; also the
`sati init` template) and `augmentation/ultralytics` (stock 8.4.x values, mosaic included),
opted into from an experiment's defaults list as
`- /augmentation@training.yolo_augment: ultralytics`. A single knob set to `null` defers
just that knob to Ultralytics' own default. `auto_augment` is classification-only in
Ultralytics (a detection no-op), so it has no off-value and stays unset.

*(Superseded 2026-07-03's "pass augmentation through untouched" decision — mosaic mixing
slices across levels is now off unless explicitly enabled; revisit with v2's per-level
sampling if eval shows scale confusion.)*

---

## 9. Inference (`sati.infer`)

Input: augmenting `[RUN_DIR]` or standalone `-m/--model` (`--checkpoint` alias), `-i/--input`,
optional `-o/--output`, and optional `-c/--config` (full Hydra root or lightweight inference-only
YAML). Canonical SATI checkpoints (`.pt`) and SATI exports (artifact or directory with
`inference_config.yaml`) automatically supply their trained `model`, `class_mapping`, `slicing`,
and `recombination` as the standalone baseline (while enforcing model-coupled slicing fields).
External Ultralytics models lacking a SATI contract are accepted with an audible warning using
model metadata (`names`, `imgsz`) when available plus SATI's default inference settings.

Per frame: build the level stack in memory → emit nominal×nominal slices (same code path as
`prepare`, §6.1, minus disk writes) → `predict` per slice → recombine (§6.2) → append
`final_merge` (+ `frame_metadata`, + optional cached `slice_prediction`) rows to
`results/predictions.parquet` → optionally export final boxes as full-shape COCO JSON
(`infer_outputs.coco`, `--export coco`, bare image filenames + scores) and/or a YOLO
prediction tree (`infer_outputs.yolo`, `--export yolo`, 6-column labels with confidence +
symlinked images + `data.yaml`).

### 9.1 Detection overlays (`artifacts/`) and ROI localisation chips (`localisations/`)

SATI distinguishes **full-frame annotation overlays** (`artifacts/`, delegated to `coconut-crab`)
from **cropped ROI localisation chips** (`localisations/`, core OpenCV only, no `[render]` extra).
Both output leaves default to `enabled: false` so inference-only installs succeed without
`sati[render]`.

- **Preview overlays (`--render-preview` / `infer_outputs.artifacts.enabled=true`):** a **visual
  trace of the two-stage pipeline** — one image per pipeline state, `2N + 3` files for an `N`-level
  stack, under `artifacts/<image-stem>/fullframes/`:

```
   per level (level canvas)              stacked (full-res canvas)

   raw-level-N.jpg  ───────────────────▶ raw-levels-stacked.jpg
        │  Stage 1: within-level merge        │
        ▼                                     ▼
   level-N.jpg      ───────────────────▶ levels-stacked.jpg
                        lift + overlay        │
                                              ▼  Stage 2: cross-level merge
                                         final.jpg
```

Reading down either column attributes a box's appearance or disappearance to a
specific stage. `raw-level-N` shows slice predictions at or above
`prediction.confidence_threshold` — the filter is the first thing Stage 1 does, so
an unfiltered image would blame merging for the filter's removals. Level-indexed
images are drawn on that level's realized dimensions (the same
`build_level_pyramid` pixels the slicer saw) and the stacked and final images on the
full-res frame, so no artifact applies a scale factor to its geometry. Both stacked
images color by *contributing level* rather than by class; the per-level and final
images color by class.

- **ROI localisation chips (`--render-localisations [PADDING]` / `infer_outputs.localisations.enabled=true`):**
  crops each `final_merge` detection from the full-resolution frame into
  `localisations/<image-stem>/<det_id:04d>_<class>_<score:.2f>.png` using the same reading-order
  `det_id` numbering as `final.jpg`. `rendering.localisations.padding` preserves `int` vs `float`:
  `0` = tight crop, positive `int` = fixed pixels per side, positive `float` = fraction of box
  width/height added to each side (clamped to frame bounds).

Rendering is downstream observation only: it cannot change a detection, a metric, or
a result row, and `rendering` is absent from every `_ACTIVE_BLOCKS` entry so an
overlay or chip never invalidates a result (§4.7). Preview overlay drawing is an
optional install (`sati[render]`), delegated to **coconut-crab** — SATI owns which
images exist, their layout, canvas, and the confidence filter; coconut-crab owns
colors, line weight, label templating, and encoding, configured through its own TOML
at `rendering.style_config` (§9.2).

Per-slice overlays remain unimplemented; `artifacts/<image-stem>/slices/` is reserved
for them so adding them later needs no move.

### 9.2 Where to change a color versus which images exist

Two config systems meet here, and the split is deliberate:

| you want to change | you edit | hashed? |
| --- | --- | --- |
| which images exist, layout, naming, canvas, the confidence filter | SATI config (`rendering.*`, `prediction.confidence_threshold`) | only `confidence_threshold` |
| colors, `line_weight`, `text_size`, `text_align`, `opacity`, the label template, encoding | the coconut-crab TOML at `rendering.style_config` | no |

SATI does not re-validate the TOML — coconut-crab's `ConfigError` is the authority,
so an unknown style key surfaces as its error rather than a SATI one. SATI overrides
exactly three of its keys programmatically, because they are structural rather than
stylistic: `coco_file`, `image_root`, and `output`. The packaged default style file lives at
`src/sati/config_defaults/rendering/style.toml` and is materialized verbatim into
`./configs/rendering/style.toml` by `sati init` (and audited by `sati inspect config-drift`).

The consequence worth knowing: overlay colors live somewhere Hydra never sees and no
hash covers, and `sati inspect config` shows only the path. That is correct —
restyling an overlay must not invalidate a result — but it is a second place to look.

`eval` (§11) is `infer` over a prepared split plus scoring — one engine, two commands.

---

## 10. Export

`sati export --checkpoint ...` wraps Ultralytics export and writes the model plus a complete
**`inference_config.yaml`** under `export_outputs.models.dir`. It retains the source
`checkpoint_hash` and adds `model_hash` over a versioned canonical content source.
For a single file the source contains its byte hash; for a directory artifact it
contains sorted POSIX relative file paths paired with byte hashes recursively.
Artifact root names, timestamps, permissions, and empty directories are excluded.

v1's all-square-slices rule has a quiet payoff here: exported engines get one fixed input
shape (`nominal × nominal`), so ONNX/TensorRT static shapes just work. (v2's rectangular
slices reopen this — see v2 doc.)

---

## 11. Evaluation (`sati.evaluation`)

Metrics are computed on **`final_merge` predictions vs full-frame full-res ground truth** —
never per-slice. pycocotools-compatible mAP/PR, overall and per-class, is written to
`metrics/metrics.json` alongside `results/validation_results.parquet` (COCOeval
`maxDets` = `evaluation.max_detections_per_frame`, default 1000 — the stock 100 caps recall
on dense full frames); every score traces
to exact slices/levels via provenance
columns.

**Per-level breakdown (v1 = diagnostic, not mAP):** for each level, the count and
confidence distribution of `final_merge` predictions whose `source_levels` include it, plus
recall of GT boxes binned by size. This detects a starved scale without inventing new
metric semantics.

> [!NOTE]
> Full per-scale mAP needs an attribution rule — a `final_merge` prediction has
> `source_levels`, but a GT box has no level, so "per-level mAP" is ill-posed until you
> choose: (a) score predictions-from-level-L against all GT, (b) bin GT by the levels whose
> size gate admits them, or (c) both as separate views. Deferred to v2; v1 ships the
> diagnostic above.

Expected and documented: per-slice training loss and recombined-frame metrics will not
track one-to-one. That is intrinsic to SATI, not a bug.

---

## 12. Module Layout

| module | responsibility |
|---|---|
| `sati.project` | Honbu `ProjectSpec`, `HASH_REGISTRY`, command specs, materialization scopes |
| `sati.config_schemas` | Pydantic contract (`honbu.StrictModel`, `PortablePath`, `OutputBlock`) |
| `sati.config_loader` | thin Honbu compose/resolve adapter + `prepare` pre-resolve identity seam |
| `sati/config_defaults/` | packaged YAML fragment tree + `rendering/style.toml` |
| `sati.io` | image read/decode, COCO/YOLO adapters, path handling |
| `sati.manifests` | Parquet schemas + column-by-column writers + sidecar |
| `sati.hashing` | Honbu `HashSpec` declarations + canonical hash family (§4.7) |
| `sati.dataset_identity` | logical/prepared dataset projections |
| `sati.checkpoints` | embedded contracts and checkpoint finalization |
| `sati.tiling` | level stack, per-axis tiling + stretch, affines, annotation projection |
| `sati.recombination` | two-stage `covis_fusion` (§6.2) |
| `sati.materialize` | slice/label emission to disk + `data.yaml` generation |
| `sati.backends` | `Backend` protocol + stock-ultralytics impl |
| `sati.train` / `sati.infer` / `sati.evaluation` / `sati.export` | orchestration per command |
| `sati.inspect` | read-only artifact/config/drift/compare summaries (§5.1) |
| `sati.cli` | Typer entrypoints backed by `honbu.cli`, `honbu.flow`, `honbu.materialize` |

Testing spine (worth naming in the design): `sati.tiling` gets property-based tests —
random frame sizes/factors/overlaps → slice → project annotation → invert affine → assert
round-trip within float tolerance, and assert full coverage of every level by its tiles.
This module is pure geometry with no I/O, deliberately, so these tests are cheap.

---

## 13. CLI & Packaging

Typer, thin: each command parses args, calls `compose_and_resolve`, hands the typed
`RootConfig` to a CLI-free work function (`execute_train`, …). No logic in the CLI.

**The dash rule:** `--dashed` args are the limited Typer surface (`-c`/`--config`,
`--config-dir`, `--resolved`, `--fork-from`, `--fork-artifact`, command I/O, `--name`,
`--format`, `--resume`, `--clobber`); dash-free Hydra grammar reaches composition (enforced by
Honbu's `split_dash_rule`, exiting with code `1` on refusal).

**Console script:** `sati` → `init` · `prepare` · `convert` · `train` · `eval` · `infer` ·
`export` · `inspect` (a sub-app: `inspect config|config-compare|config-drift|dataset|slices|results|checkpoint`, §5.1).

**Core deps:** `honbu`, `pydantic`, `hydra-core`, `omegaconf`, `typer`, `pyarrow`, `numpy`,
`shapely`, `opencv-python`, `PyYAML`, `coolname`, `rich`. **Extras:** `[ultralytics]`, `[synth]`, `[render]`, `[dev]`. (No `zarr` in v1.)

---

## 14. Deferred to v2 (see `DESIGN-DOC-v2.md`)

Zarr pyramid store · on-the-fly slicing datasets · custom ultralytics dataset/trainer ·
native rectangular & whole-frame slices (stretch removed) + backend preprocessing capture ·
explicit scale lists + short-side floor · LSNMS, favorability scoring, edge
proximity/penalty · post-hoc recombination sweeps · per-level sampling weights ·
`negative_sample_ratio` · parameter-sweep config generation · per-scale mAP semantics ·
resolution-aware loss and beyond (v2 §11).

## 15. v1 Pitfalls & Mitigations

- **Stretch distortion at coarse levels.** Bounded by the configured level policy; recorded
  in affines; objects there are large in slice pixels, which tolerates distortion best.
  Still a known accuracy tax v2 removes.
- **Storage blow-up.** Materializing every slice of every level roughly doubles-plus the
  dataset on disk (overlap × levels). Accepted for v1 simplicity; PNG default keeps it
  lossless. v2's zarr + on-the-fly removes it.
- **Un-hashed per-slice NMS.** `prediction.iou` and `prediction.agnostic_nms` are pinned
  (§7) and recorded per run but **not hashed** (§4.7): equal identities do not guarantee
  equal detections for these two fields. The class-aware per-slice pass is what *emits* the
  cross-class duplicates §6.2 then collapses, so `prediction.agnostic_nms` and the stages'
  `class_agnostic` are two levers on one phenomenon.
- **Untuned fusion defaults.** `covis_fusion` thresholds come from synthetic D016A
  experiments; detector-output evaluation is deferred.
- **Scale starvation.** Few coarse slices per frame; no sampling knobs yet — monitor §11
  diagnostics.
- **Stale YOLO tree.** The materialized tree is derived from manifests; re-running `prepare`
  with changed slicing config must fully rebuild it. `data.yaml` embeds
  `preprocessing_hash`; `train` refuses on mismatch with the composed config.
- **Ultralytics API drift.** Version-pin + the §7 tripwire test.

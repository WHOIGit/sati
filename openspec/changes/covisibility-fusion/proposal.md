# Proposal

## Why

SATI's current default recombination (`nms` with class-agnostic `intersection_over_smaller > 0.8`, `prefer_whole_boxes`, and `drop_tile_edge_boxes`) relies on slice-blind containment matching and single-winner box selection. Benchmarking on dense ichthyolith full-frame ground truth (`D016A__ODP-1209__C_11H_3W_130-132cm__N1of2_Z200`, 19,321×15,948 px, 428 verified ROIs) plus synthetic noise and long thin spines exposed seven structural failure modes:

1. **Nested real objects collapse under blind IoS**: Giant diagonal tooth `#420` (2,646×1,177 px) encloses 8 smaller teeth (`IoS = 1.00`, `IoU = 0.002–0.017`). Even with zero noise, `IoS > 0.8` swallows either all 8 enclosed teeth or `#420` itself (0.49–0.76 nested recall).
2. **Objects wider than the tile overlap fail to stitch within a level**: Adjacent cut pieces share `< 80%` IoS, stay marked `cut`, and are deleted by `drop_tile_edge_boxes` (48% split recall at full-res `L0`, 0% recall on 3-tile thin spines that fall below `size_gate_px = 16` at coarser levels).
3. **Single-pass greedy clustering is non-transitive**: Multi-tile objects spanning 3+ tiles or 2×2 tile corners cannot chain across intermediate tiles.
4. **Raw-score cross-level ranking discards fine-level precision**: A slightly higher confidence score at `L2`/`L3` (4–9× coarser pixel grid) overrides a sharper `L1`/`L0` box.
5. **Single-winner NMS wastes multi-view observations**: Keeping one box preserves full per-slice jitter, while `greedy_nmm`'s envelope biases boxes outward.
6. **Hard 2 px cut tolerance breaks under detector pullback**: When YOLO stops 4–12 px short of a tile edge, `slice_cut` mislabels the fragment as whole, disabling both `prefer_whole_boxes` and edge cleanup.
7. **Cut winners dictate class labels**: `prefer_whole_boxes` replaces a cut winner's box geometry with a whole neighbor's box but retains the cut tip's misclassified `class_id` (e.g. a cut tooth tip called `fragment`).
8. **Brute-force `O(N² log N)` matching**: `match_clusters` tests every box against every surviving box across the entire frame and re-sorts `alive` inside the outer loop (~500 ms/frame on a 6-level 519-slice pyramid).

Replacing the default with **covisibility-fusion (`covis`)** — using each slice's known viewport window `W` to match in the shared overlap `V = W_a ∩ W_b`, constrained graph stitching, edge-aware inverse-variance fusion, whole-preferred class voting, and exact spatial indexing — eliminates nested-object collapse, stitches multi-tile objects/spines, cuts duplicate FPs by 44–85%, lifts realistic-noise `mAP50-95` by +6 to +34 AP across 1/3-step and 1/2-step pyramids, and runs ~5× faster.

## What Changes

- **NEW (algorithm & strategy)**: Add `covis` (covisibility-fusion) recombination strategy (`MERGE_STRATEGY_VERSIONS["covis"] = 1`) in `sati.tiling`:
  - Exact two-stage spatial candidate indexing (Stage 1: tile-grid neighbor index + overlap-strip `V` pre-filter + `x1` sweep; Stage 2: `x1` sweep-and-prune).
  - Stage 1 (per-coarseness-level): Co-Visible IoU `IoU(A|V, B|V)` + boundary-extension consistency + pullback-tolerant sliver rescue + constrained union-find graph stitching (same-slice exclusivity + `slice_verify_covis_iou` consistency check) + per-side edge-aware fusion.
  - Stage 2 (cross-coarseness-level): plain full-res IoU for whole-vs-whole pairs, Co-Visible IoU cut bridging (with guarded diagonal cut absorption), `level_verify_covis_iou` consistency check, inverse-variance resolution-weighted box fusion (`scale_L^p`), scale-neutral whole-preferred class voting, whole-preferred score aggregation, and optional unresolved-cut removal.
- **BREAKING (config schema & defaults)**: Convert `RecombinationConfig` into a Pydantic discriminated union keyed on `method`:
  - `CovisRecombinationConfig` (`method: Literal["covis"] = "covis"`) with dedicated `within_level: WithinLevelMergeConfig` and `cross_level: CrossLevelMergeConfig` sub-models, `seam_tolerance`, `cut_tolerance_px`, and cross-field validation invariants.
  - `LegacyRecombinationConfig` (`method: Literal["nms", "greedy_nmm"]`) retaining existing suppression and bounded-envelope options for ablation and historical configs.
  - **BREAKING (default)**: Set `method: covis` as the default in `RootConfig.recombination`, packaged `src/sati/config_defaults/recombination/default.yaml` (plus explicit `recombination/{covis,nms,greedy_nmm}.yaml` config groups), `configs/experiment/v1/coco_2026_11_18/standard.yaml`, and `ICHTHYOLITH-STANDARD.md`.
  - Pin existing historical experiment configs that inherited `/recombination: default` (`manual/baseline`, `sam2dirty/start_zoom`, `combo1/default`, `combo1b/default`, `combo1b/greedy_nmm`, `keila_2026_10_22/default`, `coco_2026_11_18/sati`) to `/recombination: nms` (or `greedy_nmm`) so their recorded behavior does not drift silently.
- **BREAKING (hash / provenance)**: Extend `recombination_hash_full_source` to hash `CovisRecombinationConfig` per scope (`level_merge` = shared + `within_level`; `final_merge` = shared + `within_level` + `cross_level`) under `strategy: "covis"`, `strategy_version: 1`, while keeping `nms` (v1) and `greedy_nmm` (v1) hash sources and digests unchanged. Update `config_hash` active-command projection naturally through the new `RecombinationConfig` union.
- **Documentation & DOX**: Update `ICHTHYOLITH-STANDARD.md`, `AGENTS.md`, `src/sati/AGENTS.md`, `DESIGN-DOC-v1.md` (§6.2 and config table), and `DESIGN-DOC-v2.md` (§5) to reflect `covis` as the shipped default recombination strategy.

## Capabilities

### New Capabilities
<!-- None: this change extends existing slicing/recombination, provenance, and infer/eval override capabilities. -->

### Modified Capabilities
- `slicing-and-recombination`: adds `covis` (covisibility-fusion) as a selectable and default two-stage recombination strategy with per-level (`within_level`) and cross-level (`cross_level`) parameter blocks, co-visible matching, constrained graph stitching, edge-aware resolution-weighted fusion, whole-preferred class voting, diagonal cut absorption, and exact spatial candidate indexing; retains `nms` and `greedy_nmm` as legacy union branches.
- `results-provenance`: defines scoped `recombination_hash` sources for `covis` (`level_merge` vs `final_merge`) under per-strategy versioning (`covis` v1) without altering `nms` (v1) or `greedy_nmm` (v1) hashes, and generalizes `merged_class_ids` wording from greedy-winner to resolved-class-first.
- `inference-evaluation-export`: updates the post-hoc recombination override surface to support switching strategies via Hydra config groups (`recombination=covis|nms|greedy_nmm`) and overriding `recombination.within_level.*` / `recombination.cross_level.*` parameters at infer/eval time.

## Non-Goals

- **Segmentation mask or oriented bounding box (OBB) covisibility fusion**: deferred until SATI supports mask/OBB targets; the `covis` viewport-clipping abstraction (`V = W_a ∩ W_b`) and `within_level` / `cross_level` schema boundaries are explicitly designed to generalize cleanly to mask IoU later.
- **Per-level heterogeneous `within_level` override maps (`level_overrides: dict[int, ...]`)**: omitted from v1 because level-pixel tolerances already scale proportionally across levels; can be added later without breaking the schema.
- **Retraining existing models**: recombination runs purely at infer/eval time; existing checkpoints (`sati-s_1-3`, etc.) are reused verbatim.
- **Recombination parameter sweeps (`SweepBlock`)** and **zarr/streaming pyramids**: remain owned by `DESIGN-DOC-v2.md` / `align-train-sweep-interface`; the strict Pydantic schema and scoped hashing preserve those seams.
- **Removing legacy `nms` / `greedy_nmm` strategies**: kept for ablation and reproducibility of historical v1 experiments; legacy `match_clusters` may optionally gain an `x1` sweep speedup in implementation without altering output.

## Impact

- `src/sati/config_schemas/root.py` & `__init__.py`: discriminated `RecombinationConfig` union (`CovisRecombinationConfig | LegacyRecombinationConfig`) and nested `SeamToleranceConfig`, `SliverRescueConfig`, `DiagonalCutAbsorptionConfig`, `WithinLevelMergeConfig`, `CrossLevelMergeConfig`.
- `src/sati/tiling.py`: `covis` Stage 1 & Stage 2 implementation, exact spatial candidate indexing, `MERGE_STRATEGY_VERSIONS["covis"] = 1`, dispatch in `merge_within_level_counted`, `merge_cross_level_counted`, and `recombine_counted` (carrying per-detection observed windows / cut masks between Stage 1 and Stage 2 on `LevelDetection`).
- `src/sati/hashing.py`: `recombination_hash_full_source` dispatch for `CovisRecombinationConfig` vs `LegacyRecombinationConfig`.
- `src/sati/config_defaults/recombination/`: `default.yaml` (now `covis`), `covis.yaml`, `nms.yaml`, `greedy_nmm.yaml`.
- `configs/experiment/v1/`: update `coco_2026_11_18/standard.yaml` to `covis`; pin legacy experiments explicitly to `/recombination: nms` or `greedy_nmm`.
- `src/sati/infer.py`, `src/sati/evaluation.py`, `src/sati/inspect.py`: verify compatibility with discriminated `RecombinationConfig` and `LevelDetection` window metadata (Parquet schema unchanged).
- Tests: `tests/test_recombination.py`, `tests/test_hashing.py`, `tests/test_config_loader.py`, `tests/test_infer.py`, `tests/test_evaluation.py`, `tests/test_inspect.py`, `tests/test_cli.py`.
- Docs: `ICHTHYOLITH-STANDARD.md`, `AGENTS.md`, `src/sati/AGENTS.md`, `DESIGN-DOC-v1.md`, `DESIGN-DOC-v2.md`.
- No new runtime dependencies.

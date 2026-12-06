# Design

## Context

See `proposal.md` for motivation and benchmark results on `D016A` (428 GT ROIs + synthetic spines).

### Shipped vs. Proposed vs. Deferred Behavior

- **Shipped today**:
  - `RecombinationConfig` is a single flat `StrictModel` supporting `method: "nms" | "greedy_nmm"` (default `"nms"`), `match_metric: "intersection_over_union" | "intersection_over_smaller"` (default `"intersection_over_smaller"`), `within_level_threshold = 0.8`, `cross_level_threshold = 0.8`, `prefer_whole_boxes = False`, `drop_tile_edge_boxes = False`.
  - Both stages in `src/sati/tiling.py` run brute-force single-pass greedy clustering (`match_clusters`, `O(N² log N)` because `sorted(alive)` runs inside the outer loop), a single boolean `cut` flag (`CUT_TOLERANCE_PX = 2.0`), winner-only box/score/class selection (or growth-bounded envelope), and `RECOMBINATION_HASH_VERSION = "5"` with `MERGE_STRATEGY_VERSIONS = {"nms": 1, "greedy_nmm": 1}`.
  - `configs/experiment/v1/coco_2026_11_18/standard.yaml` and `ICHTHYOLITH-STANDARD.md` configure `nms` + `intersection_over_smaller` `0.8` + `prefer_whole_boxes: true` + `drop_tile_edge_boxes: true`.
- **Proposed by this change**:
  - Add `covis` (`CovisRecombinationConfig`) as a discriminated union branch on `RecombinationConfig` and make `covis` the new default everywhere (`RootConfig`, `config_defaults/recombination/default.yaml`, `coco_2026_11_18/standard.yaml`, `ICHTHYOLITH-STANDARD.md`).
  - Implement Stage 1 (per-coarseness-level) and Stage 2 (cross-coarseness-level) covisibility-fusion with exact spatial candidate indexing, constrained graph stitching, per-side edge-aware fusion, inverse-variance cross-level box weighting, scale-neutral whole-preferred class voting, and guarded diagonal cut absorption.
  - Keep `nms` and `greedy_nmm` as `LegacyRecombinationConfig` (`recombination/{nms,greedy_nmm}.yaml`) with unchanged strategy version `1` and unchanged `recombination_hash` sources.
  - Keep the Parquet results schema (`VALIDATION_RESULTS_SCHEMA`) unchanged: `covis` metadata (observed window, per-side cut mask, per-class vote weights) stays in-memory on `LevelDetection` between Stage 1 and Stage 2 and does not widen Parquet columns.
- **Deferred (future deltas)**:
  - Segmentation mask / OBB covisibility matching (`Mask IoU(M_a|V, M_b|V)` — eliminates the AABB diagonal-truncation approximation entirely).
  - Optional per-level override map (`level_overrides: dict[int, ...]`) if any future dataset needs distinct thresholds per pyramid level.
  - Recombination sweeps (`SweepBlock`) and zarr/streaming pyramids (`DESIGN-DOC-v2.md`).

## Goals / Non-Goals

**Goals:**
- Exact reconstitution on noiseless multi-scale GT (0 FP, 0 FN, IoU = 1.00, 100% nested-object and multi-tile-spine recall).
- Strong robustness to inference jitter, detector cut-edge pullback, per-slice dropout, cut-tip class flips, and border slivers.
- Clean separation of per-level (`within_level`) and cross-level (`cross_level`) knobs with explicit permissible bounds and cross-field validation invariants.
- Exact spatial candidate indexing (`O(N)` local pairs rather than `O(N²)` all-pairs) with zero output divergence from exhaustive matching.
- Zero regression or hash drift on existing `nms` / `greedy_nmm` configs.

**Non-Goals:**
- Changing training-time slicing (`plan_frame`, `project_box`, `size_gate_px`, `min_area_ratio`) or checkpoint contracts.
- Widening the Parquet `validation_results` / `predictions` schema.
- Adding third-party geometry dependencies (everything stays pure-Python / stdlib in `sati.tiling`).

## Decisions

### D1. Discriminated Union for `RecombinationConfig` + Hydra Config Groups

- **Decision**: Replace the flat `RecombinationConfig` with a Pydantic discriminated union on `method`:
  ```python
  RecombinationConfig = Annotated[
      CovisRecombinationConfig | LegacyRecombinationConfig,
      Field(discriminator="method"),
  ]
  ```
  with `RootConfig.recombination` defaulting to `CovisRecombinationConfig()`. Ship four packaged Hydra group files under `src/sati/config_defaults/recombination/`:
  - `default.yaml` (identical to `covis.yaml`: `method: covis` with all defaults)
  - `covis.yaml`
  - `nms.yaml` (`method: nms`, legacy defaults)
  - `greedy_nmm.yaml` (`method: greedy_nmm`, legacy defaults)
- **Rationale**: Mirrors SATI's existing `LevelPolicyConfig` discriminated union (`kind: auto | start_then_geometric`). Putting `covis` fields (`within_level.*`, `cross_level.*`, `seam_tolerance.*`) on the flat legacy model would leave dozens of inert fields on `nms` runs and violate SATI's strict "absent = unsupported" contract. Switching strategies via CLI is clean in Hydra (`recombination=nms` or `recombination=covis`).
- **Alternative considered**: Adding optional `covis_*` fields onto the flat `RecombinationConfig`. Rejected because inert fields leak into hashes and mislead operators.

### D2. Distinct Consistency Threshold Names per Stage

- **Decision**: Name the post-merge cluster verification thresholds distinctly per stage:
  - `within_level.slice_verify_covis_iou` (default `0.40`, `<= covis_iou_threshold`)
  - `cross_level.level_verify_covis_iou` (default `0.35`, `<= iou_threshold`)
- **Rationale**: Prevents ambiguity when reading flat CLI overrides, diffs, or logs, and makes clear that Stage 1 verifies against *slice* windows while Stage 2 verifies against *level* observed windows.

### D3. Per-Side Cut Tracking & Two-Tolerance Design

- **Decision**: Track interior slice-border cuts as a 4-tuple `(cut_L, cut_T, cut_R, cut_B)` at two tolerances:
  - `cut_tolerance_px = 2.5` (level px): strict cut status used for `drop_unresolved_cut_boxes` and true single-slice whole detection.
  - `seam_tolerance`: adaptive `clamp(rel_box_fraction * dim_lvl, min_px, max_px)` (defaults `min_px=14.0`, `rel=0.15`, `max_px=32.0` level px) used for boundary-extension consistency, sliver rescue, and excluding pulled-back cut sides during edge fusion.
- **Rationale**: A single tight 2 px tolerance fails whenever YOLO pulls a cut edge 4–12 px inside a tile border, while a single loose 14 px tolerance would wrongly drop real interior objects sitting 10 px from a border when a neighbor tile misses them. Separating matching tolerance from edge-drop tolerance solves both.

### D4. Co-Visible Matching, Pullback Sliver Rescue, and Guarded Diagonal Cut Absorption

- **Stage 1 (within-level)**:
  - Same-slice pairs: plain `IoU >= within_level.same_slice_iou_threshold` (default `0.70`, `class_agnostic` respected).
  - Overlapping-slice pairs (`V = W_a ∩ W_b ≠ ∅`): clip `A|V`, `B|V`, require min width/height `>= min_covis_dim_px` (`3.0` level px), enforce boundary-extension consistency (if `B` extends past border `s` of `W_a` by `> ext_tol`, `A` must lie within `seam_tolerance` of border `s`, and symmetrically), then match if:
    1. `IoU(A|V, B|V) >= within_level.covis_iou_threshold` (`0.50`), OR
    2. `sliver_rescue.enabled` and a verified cut seam exists and `IoS(A|V, B|V) >= 0.80` and uncut perpendicular 1D IoU `>= 0.60` (or `min(iou_x, iou_y) >= 0.45` for a 2-axis corner cut).
- **Stage 2 (cross-level)**:
  - Whole-vs-whole pairs (neither seam-cut): plain full-res `IoU >= cross_level.iou_threshold` (`0.45`). Nested objects have IoU ~0.002–0.02 and never match.
  - At least one seam-cut & `allow_cut_bridging=True`: Co-Visible matching against the lifted Stage-1 observed windows `U_a`, `U_b`.
  - **Diagonal cut absorption** (`diagonal_cut_absorption.enabled=True`, default): When a finer-level seam-cut box `A` (in window `W_a`) meets a coarser-level whole box `B` that extends past `A`'s cut border `s`, also allow matching when:
    1. `IoS(A, B|W_a) >= 0.85`,
    2. **Cut-axis 1D IoU `(A, B|W_a) >= 0.70`** (blocks small cut teeth on the seam inside `#420`, whose cut-axis 1D IoU is ~0.05–0.15), and
    3. If `require_outer_perp_edge=True`, `A` touches at least one outer perpendicular edge of `B` within `seam_tolerance` (matching a diagonal tip).
- **Rationale**: Plain Co-Visible IoU handles axis-aligned and moderately angled splits directly, while tight AABBs of steep diagonal objects crossing a seam truncate their perpendicular axis. Guarded diagonal cut absorption lets coarser whole views cleanly absorb tight diagonal halves without re-introducing blind-IoS nested collapse.

### D5. Constrained Union-Find Graph Stitching & Edge-Aware Fusion

- **Clustering**: Sort candidate edges descending by `(match_score, score_sum, i, j)` for strict determinism. Union components `C_u`, `C_v` only if:
  1. **Exclusivity guard**: Stage 1 forbids merging two low-IoU (`< same_slice_iou_threshold`) boxes from the same `slice_id`. Stage 2 forbids merging two distinct *whole* detections (`not is_cut_seam`) from the same `level` (while permitting two still-cut fragments from the same level to be bridged by a coarser whole box).
  2. **Post-merge consistency guard**: Fuse `C_u ∪ C_v` and verify every member agrees with the candidate box clipped to its window at `>= slice_verify_covis_iou` (Stage 1) / `>= level_verify_covis_iou` (Stage 2) (or passes sliver rescue / diagonal cut absorption).
- **Geometry fusion**:
  - When `prefer_whole_geometry=True` and `>= 1` whole (uncut) member exists in the cluster, restrict coordinate fusion to whole members only (prevents diagonal cut fragments' truncated perpendicular edges from shrinking a whole box). Under `finest_whole_level_only=True` (Stage 2), restrict further to the finest level with a whole member.
  - Otherwise fuse each of the 4 sides independently using members uncut on that side (`weighted_mean`, `weighted_median`, or `best_single`). For cut-only clusters where all members are cut on one axis, `within_level.cut_only_perp_mode` selects `fuse_uncut` (average, best for axis-aligned objects/spines) vs `envelope` (outer extent, safer for steep cut-only diagonals).
  - Weights: `w_i = max(1e-4, score_i) * whole_factor_i * (level_scale_i ** resolution_weight_power)` (Stage 1 uses `level_scale = 1.0`).
- **Class voting & score aggregation**:
  - `class_voting="whole_weighted"` pools whole members (falling back to all members if none are whole) and sums `score_i * (level_scale_i ** class_resolution_power)` per class (default `0.0` = equal-scale multi-level ensemble voting). Ties break deterministically by ascending `class_id`. `merged_class_ids` records `(resolved_class, *sorted(all_member_classes - {resolved_class}))`.
  - `score_aggregation="max_whole_preferred"` takes `max(score)` over whole members when any exist (else over all members).

### D6. Exact Spatial Candidate Indexing

- **Stage 1**: Group predictions by `slice_id`, sort each slice's boxes by `x1`. Test same-slice pairs via `x1` sweep-and-prune (`break` when `b.x1 >= a.x2`). Sort slices by `win.x1`, find overlapping neighbor slice pairs `(W_a, W_b)` via `x1` sweep, pre-filter each slice's list to boxes touching `V = W_a ∩ W_b`, and test only overlapping boxes inside `V`.
- **Stage 2**: Sort lifted `LevelDetection`s by `x1` and sweep-and-prune (`break` when `b.x1 >= a.x2`), skipping same-level pairs (which are only bridged transitively through a coarser level).
- **Exactness**: Because every pruned pair has zero intersection (or empty `V`), output is mathematically bit-for-bit identical to exhaustive `O(N²)` matching while reducing candidate pairs ~490× on 6-level full-res frames (~94 ms vs ~498 ms for current `sati_standard`).

### D7. `LevelDetection` Inter-Stage Carrier & Unchanged Parquet Schema

- **Decision**: Extend the in-memory `LevelDetection` dataclass with optional/defaulted fields needed only by Stage 2:
  - `observed_window_level_xyxy: Box | None = None` (union of contributing slice windows in level coords)
  - `cut_sides_strict: tuple[bool, bool, bool, bool] = (False, False, False, False)`
  - `cut_sides_seam: tuple[bool, bool, bool, bool] = (False, False, False, False)`
  - `class_votes: tuple[tuple[int, float], ...] = ()`
  - `was_single_slice_whole: bool = False`
- **Rationale**: `VALIDATION_RESULTS_SCHEMA` (`predictions.parquet` / `validation_results.parquet`) already carries `bbox_level_xyxy`, `source_slice_ids`, `merged_class_ids`, `merge_strategy_name`, and `recombination_hash`. Keeping `covis`'s internal Stage-1→Stage-2 state in memory avoids an unnecessary Parquet schema version bump while keeping `merge_within_level_counted` and `merge_cross_level_counted` cleanly composable.

### D8. Hash Source Specification (`recombination_hash` & `config_hash`)

- **Strategy registry**: `MERGE_STRATEGY_VERSIONS = {"nms": 1, "greedy_nmm": 1, "covis": 1}`.
- **`RECOMBINATION_HASH_VERSION`**: remains `"5"` (the envelope `{"version", "strategy", "strategy_version", "scope", "params"}` is unchanged).
- **Legacy (`nms` / `greedy_nmm`)**: `recombination_hash_full_source` produces the **exact** existing v5 `params` dict (`confidence_threshold`, `class_agnostic`, `match_metric`, `max_merge_growth`, `within_level_threshold`, `prefer_whole_boxes`; plus `cross_level_threshold`, `drop_tile_edge_boxes` on `final_merge`). Zero hash drift for legacy runs.
- **`covis`**:
  - **Included in `level_merge` scope** (`strategy: "covis"`, `strategy_version: 1`):
    - `confidence_threshold`, `class_agnostic`, `cut_tolerance_px`
    - `seam_tolerance`: `{min_px, rel_box_fraction, max_px}`
    - `within_level`: `{covis_iou_threshold, same_slice_iou_threshold, slice_verify_covis_iou, min_covis_dim_px, edge_fusion, cut_only_perp_mode, prefer_whole_geometry, sliver_rescue: {enabled, ios_threshold, perp_axis_1d_iou, corner_min_1d_iou}}`
  - **Excluded from `level_merge` scope**: all `cross_level.*` fields (changing cross-level policy never invalidates `level_merge` identity).
  - **Included in `final_merge` scope**: all `level_merge` fields **plus**:
    - `cross_level`: `{iou_threshold, level_verify_covis_iou, resolution_weight_power, finest_whole_level_only, edge_fusion, prefer_whole_geometry, allow_cut_bridging, diagonal_cut_absorption: {enabled, ios_threshold, cut_axis_1d_iou, require_outer_perp_edge}, class_voting, class_resolution_power, score_aggregation, drop_unresolved_cut_boxes}`
  - **Excluded from both scopes**: internal execution strategy (spatial indexing is an exact equivalence optimization and is NOT a behavioral parameter, so it is excluded from config and hashes).
- **`config_hash`**: automatically projects `cfg.recombination` on `eval` and `infer` via Honbu `FieldHash` (still excluded from `prepare`, `convert`, `train`, `export`).

## Risks / Trade-offs

- **[Risk] Steep diagonal objects cut in every tile with NO coarser level (e.g., a 45° thin spine below `size_gate_px` at `L2`)** → Co-Visible AABB IoU drops because tight tile boxes truncate the perpendicular axis. Mitigation: `diagonal_cut_absorption` handles any diagonal visible whole at a coarser level; for mask targets in a future delta, Co-Visible Mask IoU solves arbitrary angles at all levels.
- **[Risk] Middle-tile dropout on a multi-tile object invisible at coarser levels** → Disjoint tile windows (`V = ∅`) cannot bridge without a redundant level. Mitigation: `auto_2x` / multi-scale stacks with ≥2 levels covering the object recover 100% under 10% dropout; single-level dropout remains an inherent detector limit.
- **[Risk] Severe coarse-level jitter on small boxes pushing full-res IoU below `0.45`** → Leaves an unmerged duplicate from the coarser level. Mitigation: `cross_level.iou_threshold` defaults to `0.45` (vs `0.50` in Stage 1) and is user-tunable at infer/eval time without retraining.
- **[Risk] Historical configs inheriting `/recombination: default` would silently switch to `covis`** → Mitigation: explicitly pin every existing pre-`covis` experiment config under `configs/experiment/v1/` to `/recombination: nms` or `/recombination: greedy_nmm` in the same change, leaving only `coco_2026_11_18/standard.yaml` (and new configs) on `/recombination: default` (`covis`).
- **[Risk] `sati.tiling.Recombination.within_level_capped` / `cross_level_capped` counts** → Under `covis`, growth-bound capping is replaced by cluster consistency verification, so `within_level_capped` and `cross_level_capped` report `0` for `covis` (unchanged for legacy `greedy_nmm`/`nms`).

## Migration Plan

1. No checkpoint or prepared-dataset migration is required — recombination is purely infer/eval-time policy.
2. Existing historical experiment YAMLs under `configs/experiment/v1/` are updated to inherit `/recombination: nms` (or `greedy_nmm`) so their hashes and outputs remain pinned; `coco_2026_11_18/standard.yaml` switches to `/recombination: default` (`covis`).
3. Rollback for any specific run is a single CLI override: `recombination=nms recombination.prefer_whole_boxes=true recombination.drop_tile_edge_boxes=true`.

## Open Questions

- **Real-model threshold tuning on the 43 validation frames**: Our defaults (`covis_iou_threshold=0.50`, `cross_level.iou_threshold=0.45`, `seam_tolerance.min_px=14.0`, `diagonal_cut_absorption.cut_axis_1d_iou=0.70`) were validated on task 4262 noiseless + synthetic-noise benchmarks. During implementation verification, running `sati eval` with `sati-s_1-3` on the 43 validation frames and `D016A` will confirm whether any default threshold benefits from minor tuning on real YOLO box distributions (especially `diagonal_cut_absorption` and `cut_only_perp_mode`).

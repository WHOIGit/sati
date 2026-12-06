# Tasks

## 1. Discriminated Recombination Schema & Packaged Defaults

- [ ] 1.1 Replace the flat `RecombinationConfig` in `src/sati/config_schemas/root.py` (and re-exports in `src/sati/config_schemas/__init__.py`) with a Pydantic discriminated union (`CovisRecombinationConfig | LegacyRecombinationConfig`, discriminated on `method`), including `SeamToleranceConfig`, `SliverRescueConfig`, `DiagonalCutAbsorptionConfig`, `WithinLevelMergeConfig` (`slice_verify_covis_iou`), `CrossLevelMergeConfig` (`level_verify_covis_iou`), and all cross-field validators; set `RootConfig.recombination` default to `CovisRecombinationConfig()`. Verify with unit tests in `tests/test_config_loader.py` covering defaults, union discrimination, and every invalid-invariant refusal.
- [ ] 1.2 Ship packaged Hydra recombination config groups under `src/sati/config_defaults/recombination/` (`default.yaml` = `covis`, `covis.yaml`, `nms.yaml`, `greedy_nmm.yaml`) and remove any superseded flat-default assumptions in `config_loader`. Verify composition via `sati inspect config` and `tests/test_config_loader.py` for default (`covis`), `recombination=nms`, `recombination=greedy_nmm`, and nested `recombination.within_level.*` / `recombination.cross_level.*` CLI overrides.

## 2. Covisibility-Fusion Engine (`sati.tiling`)

- [ ] 2.1 Implement Stage 1 (per-coarseness-level) covisibility-fusion in `src/sati/tiling.py`: per-side strict & adaptive seam cut flags, exact spatial candidate indexing (tile-grid neighbor lookup + overlap-strip `V` pre-filter + `x1` sweep), Co-Visible IoU + boundary-extension consistency + pullback sliver rescue, constrained union-find graph stitching (same-slice exclusivity + `slice_verify_covis_iou` consistency check), and edge-aware box fusion (`weighted_mean`, `weighted_median`, `best_single`, `prefer_whole_geometry`, `cut_only_perp_mode`). Extend `LevelDetection` with in-memory defaulted Stage-1→Stage-2 fields (`observed_window_level_xyxy`, `cut_sides_strict`, `cut_sides_seam`, `class_votes`, `was_single_slice_whole`) and add focused Stage-1 unit tests in `tests/test_recombination.py` (3-tile spine stitching, nested teeth preservation, pullback sliver rescue, same-slice must-not-link, and bit-for-bit equivalence between indexed and brute-force candidate generation).
- [ ] 2.2 Implement Stage 2 (cross-coarseness-level) covisibility-fusion in `src/sati/tiling.py`: `x1` sweep-and-prune spatial indexing, plain full-res IoU for whole-vs-whole pairs, Co-Visible IoU cut bridging, guarded diagonal cut absorption (`ios_threshold`, `cut_axis_1d_iou`, `require_outer_perp_edge`), same-level whole exclusivity + `level_verify_covis_iou` consistency check, resolution-weighted (`scale_L^p`) and `finest_whole_level_only` geometry fusion, whole-preferred scale-neutral class voting, score aggregation, unresolved-cut dropping, and `MERGE_STRATEGY_VERSIONS["covis"] = 1`. Wire dispatch cleanly into `merge_within_level_counted`, `merge_cross_level_counted`, and `recombine_counted`, and add focused Stage-2 unit tests in `tests/test_recombination.py` (cross-level nested teeth, diagonal cut absorption vs nearby small cut tooth guard, cut-tip class flip recovery, inverse-variance box precision, and `drop_unresolved_cut_boxes`).

## 3. Scoped Hashing & Provenance

- [ ] 3.1 Update `recombination_hash_full_source` in `src/sati/hashing.py` to hash `CovisRecombinationConfig` per scope (`level_merge` = shared + `within_level`; `final_merge` = shared + `within_level` + `cross_level`) under `strategy: "covis"`, `strategy_version: 1` while leaving `LegacyRecombinationConfig` (`nms` v1, `greedy_nmm` v1) sources and digests byte-for-byte unchanged; verify `src/sati/infer.py`, `src/sati/evaluation.py`, and `src/sati/inspect.py` handle both union branches seamlessly. Verify with focused tests in `tests/test_hashing.py`, `tests/test_infer.py`, `tests/test_evaluation.py`, and `tests/test_inspect.py` (including invariance of `level_merge` hash under `cross_level.*` changes and invariance of legacy `nms`/`greedy_nmm` digests).

## 4. Authored Experiment Configs & Ichthyolith Standard

- [ ] 4.1 Update `configs/experiment/v1/coco_2026_11_18/standard.yaml` to adopt the new `covis` default (`/recombination: default`) and pin all pre-`covis` historical experiment configs (`configs/experiment/v1/{manual/baseline,sam2dirty/start_zoom,combo1/default,combo1b/default,combo1b/greedy_nmm,keila_2026_10_22/default,coco_2026_11_18/sati}.yaml`) explicitly to `/recombination: nms` (or `greedy_nmm`). Verify every authored YAML composes and validates cleanly via `sati inspect config <path>`.
- [ ] 4.2 Update `ICHTHYOLITH-STANDARD.md`, `AGENTS.md`, `src/sati/AGENTS.md`, `DESIGN-DOC-v1.md` (§6.2 & config table), and `DESIGN-DOC-v2.md` (§5) to document `covis` as the default recombination strategy and record the DOX closeout.

## 5. End-to-End & Full Verification

- [ ] 5.1 Run full test suite (`nix develop -c .venv/bin/python -m pytest tests/`), linter (`nix develop -c ruff check src tests`), and OpenSpec strict validation (`openspec validate --all --strict`), confirming zero failures.
- [ ] 5.2 Run a real-model comparison (`sati eval` with `sati-s_1-3` on the validation split and/or `sati infer` on `D016A` comparing `recombination=covis` vs `recombination=nms` standard) and log the timestamped comparison in `REPORTS/`.

## Workflow follow-up

- Archive the change (`openspec-archive-change`) after implementation and review pass.
- Re-run `openspec validate --all --strict` on the archived result.

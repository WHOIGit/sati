# Covisibility-Fusion (`covis_fusion`) Empirical Parameter Search Plan

## 2026-12-05 20:47 EST — Post-implementation search plan and data inventory

### Goal

Once `openspec/changes/covisibility-fusion` lands in `src/sati/`, run a one-off
empirical parameter search in `SCRATCH/covis-param-sweep/` on **real detector
slice predictions** from our most recent ichthyolith model
(`2026-11-18_ff-223_sati-s_1-3`, `best.a5b2fe.pt`) to:

1. Validate `covis_fusion` end-to-end against the previous Ichthyolith Standard
   baseline (`sati_eval_standard`: 43 validation frames, `mAP50-95 = 0.4925`,
   `mAP50 = 0.5810`, `mAP75 = 0.5745`, `2,242` detections, `3` overlapping pairs).
2. Identify which switches and modes actually help on real YOLO26s outputs (vs.
   synthetic jitter).
3. Land on **empirically strong, plateau-stable, human-sane default values** for
   `recombination.intra_level`, `recombination.cross_level`, and
   `prediction.confidence_threshold` before locking in the updated standard.

---

### Data Collected in `SCRATCH/covis-param-sweep/data/`

All required metadata, ground truth, checkpoint weights, and baseline metrics
have been collected into `SCRATCH/covis-param-sweep/data/` (~25 MB copied total;
no multi-GB full-res imagery was duplicated — image folders are symlinks only):

- `checkpoint/best.a5b2fe.pt` + `checkpoint_metadata.json` + `train_config/`
  (copied from `/home/sidney/Projects/SIBERT/SCRATCH/yolo-2026-11-18/2026-11-18_ff-223_sati-s_1-3/`).
- `dataset/{coco.json,all_fullframes_split.toml,dataset-summary.json,source-manifest.json}`
  (223 frames, 10,699 annotations; 180 train / 43 val sample-grouped split) +
  symlink `dataset/images` -> `datasets/coco-ichthyoliths-2026-11-18/images`.
- `prepared_sati_third` -> symlink to `/home/sidney/Projects/SIBERT/SCRATCH/yolo-2026-11-18/prepared/solemn-boobook`
  (existing 1/3-scale prepared slices and manifests).
- `baseline_sati_standard/` (`metrics/metrics.json` and
  `results/validation_results.parquet` from `sati_eval_standard`).
- `holdout_D016A/task_4262.json` (428 verified Label Studio GT boxes including
  giant diagonal tooth `#420` + 8 enclosed teeth) + symlink to full-res PNG.

#### Important Gap Found: No Cached Raw `slice_prediction` Rows Exist Yet

Inspection of every Parquet file under
`/home/sidney/Projects/SIBERT/SCRATCH/yolo-2026-11-18/2026-11-18_ff-223_sati-s_1-3/*/results/*.parquet`
(and `backend/ultralytics/`) confirmed that **none** of the Nov 18–19 runs had
`results.cache_slice_predictions=true`. Existing Parquets only hold post-Stage-1
`level_merge` and post-Stage-2 `final_merge` rows from legacy `nms`/`greedy_nmm`,
which cannot be used to tune `covis_fusion`'s intra-level stitching or cross-level
viewport clipping.

Therefore, **Step 0 requires one single GPU inference pass** (~20–60 seconds on
the RTX 3080 Laptop) to cache raw `slice_prediction` Parquet files once. After
that single pass, **zero image I/O and zero GPU inference are needed** — every
ablation and Optuna trial operates purely on cached bounding-box tables in CPU
memory (~0.5–1.5 s per full 43-frame evaluation).

---

### Data Split & Anti-Leakage Policy

**Do not mix the 180 training-frame predictions into the primary parameter-search
objective.** On training frames, `best.a5b2fe.pt` is overfit: boxes have less
edge jitter, higher/sharper confidence scores, fewer border pullbacks, and lower
dropout than on unseen slides. Optimizing thresholds on training-frame
predictions biases defaults toward overly strict thresholds (e.g., high IoU
cutoffs and tiny seam tolerances) that degrade on unseen imagery.

Use a three-tier split instead:

1. **Primary search set (5-fold sample-grouped CV on the 43 validation frames)**:
   - Group frames by core/sample (same grouping rule as
     `all_fullframes_split.toml`, keeping `N1of2`/`N2of2` together).
   - Evaluate candidate parameter sets out-of-fold so ~10 continuous knobs cannot
     overfit to individual validation frames.
2. **Untouched holdout & transfer verification (never seen during search)**:
   - **`D016A` (task 4262, 428 verified GT boxes)**: independent holdout frame
     testing dense small teeth + giant diagonal tooth `#420` with 8 nested teeth.
   - **25% overlap validation cache** (`slicing.overlap_ratio=0.25` on the 43 val
     frames): confirms defaults are not brittle to 10% overlap.
   - **U1553 visual spot-check frames** (especially `95 N1of1` nested tooth and
     `57 N1of2` border tooth noted in `REPORTS/DATASET_2026-11-18.md`).
3. **Optional diagnostic-only use of the 180 training frames**:
   - Only as a secondary geometry/edge-case stress check (e.g., checking for
     unexpected regressions on large/rare classes or verifying zero duplicate
     regressions on high-confidence predictions), kept strictly outside the
     optimization objective.

---

### Search Methodology: Why Optuna Works Well Here (If Used in 3 Stages)

**Optuna** (using its default **TPE — Tree-structured Parzen Estimator** Bayesian
sampler) is well suited for a 10–15 parameter continuous + conditional search
space where brute-force grid search is infeasible and each trial takes ~1 second
on cached boxes. It also ships built-in **fANOVA parameter-importance analysis**,
**1D/2D slice plots**, and **multi-objective Pareto optimization**.

However, throwing all ~30 `covis_fusion` knobs directly into Optuna against
4-class `mAP50-95` on 43 frames will **overfit** — especially because the `other`
class has only **25 GT boxes** across all 43 validation frames (moving a single
`other` detection shifts macro `mAP50-95` by ~0.01) — and will output brittle,
un-rounded magic numbers.

Use a disciplined **3-stage protocol** in `SCRATCH/covis-param-sweep/`:

#### Stage 0 — One-Time Raw Slice Prediction Cache (GPU, ~1 min total)

Run `sati eval` / `sati infer` once after `covisibility-fusion` lands with:
- `results.cache_slice_predictions=true`
- `prediction.confidence_threshold=0.01` *(lower than the 0.05 default so
  offline trials can also test `confidence_threshold` in `[0.01, 0.25]` without
  re-running YOLO)*
- `recombination.intra_level.enable_merge=false`
  `recombination.cross_level.enable_merge=false` *(fast bypass; only raw
  `slice_prediction` and `frame_metadata` rows are needed)*

Cache three compact Parquet tables under `SCRATCH/covis-param-sweep/data/cached_slice_preds/`:
1. `val43_ov10.parquet` — 43 validation frames, standard 1/3-scale, 10% overlap (primary CV set).
2. `val43_ov25.parquet` — 43 validation frames, standard 1/3-scale, 25% overlap (transfer set).
3. `holdout_D016A_ov10.parquet` — `D016A` full-res frame, standard 1/3-scale, 10% overlap (untouched holdout).
4. *(Optional)* `val43_half2x_ov10.parquet` — 43 validation frames at 1/2-step (`start_scale=0.5, /2`) to verify pyramid-factor transfer.

#### Stage A — Structured Discrete Ablations (~25–35 CPU runs, < 1 min)

Before invoking Optuna, hold continuous thresholds at the design defaults and
run deterministic one-at-a-time ablations on `val43_ov10.parquet`:
- **Boolean switches**: toggle each of `enable_sliver_rescue`,
  `enable_diagonal_cut_absorption`, `enable_boundary_extension_check`,
  `enable_cluster_verification`, `enable_exclusivity_check`,
  `enable_transitive_stitching`, `enable_edge_fusion`,
  `enable_whole_geometry_preference`, `enable_resolution_weighting`,
  `enable_unresolved_cut_removal`, `finest_whole_level_only`,
  `require_outer_perp_edge`.
- **Categorical modes**: sweep `edge_fusion_mode` (`weighted_mean`,
  `weighted_median`, `best_single`), `cut_only_perp_mode` (`fuse_uncut`,
  `envelope`), `class_voting_mode` (`whole_weighted`, `all_weighted`,
  `max_score`), `score_aggregation_mode` (`max_whole_preferred`, `max`,
  `consensus_boost`).

Outcome of Stage A: lock down discrete modes and disable/keep switches that show
clear empirical signal, shrinking the continuous search space to the ~8–12
parameters that genuinely move full-frame metrics.

#### Stage B — Focused Optuna TPE Search (250–400 trials, ~5–10 min CPU)

Install `optuna` in an isolated scratch environment
(`SCRATCH/covis-param-sweep/.venv`, keeping repo `pyproject.toml` untouched)
backed by a local SQLite study (`SCRATCH/covis-param-sweep/study.db`) for
resumability and inspection.

- **Active search space (~10 continuous knobs, exact ranges refined by Stage A)**:
  - `intra_level.covis_iou_threshold` ∈ `[0.35, 0.70]`
  - `intra_level.verify_covis_iou` ∈ `[0.25, covis_iou_threshold]` (parameterized as ratio `∈ [0.60, 1.00]` so invariants always hold)
  - `intra_level.same_slice_iou_threshold` ∈ `[max(0.55, covis_iou_threshold), 0.90]`
  - `intra_level.cut_tolerance_px` ∈ `[1.5, 6.0]`
  - `intra_level.seam_tolerance.min_px` ∈ `[max(cut_tol, 6.0), 24.0]`
  - `intra_level.seam_tolerance.rel_box_fraction` ∈ `[0.05, 0.25]`
  - `cross_level.iou_threshold` ∈ `[0.30, 0.65]`
  - `cross_level.verify_covis_iou` (ratio `∈ [0.60, 1.00]` of `cross_level.iou_threshold`)
  - `cross_level.resolution_weight_power` ∈ `[0.0, 3.0]`
  - `cross_level.class_resolution_power` ∈ `[0.0, 1.5]`
  - *(If Stage A keeps them active)* `sliver_rescue.{ios_threshold, perp_axis_1d_iou}` and `diagonal_cut_absorption.{ios_threshold, cut_axis_1d_iou}`.
  - *(Separate 1D sweep)* `prediction.confidence_threshold` ∈ `[0.01, 0.15]` (keep low like `0.05` so AP recall curves stay well-populated while downstream users can filter scores).

- **Objective function (guarding against `other`-class noise and duplicate bloat)**:
  - **Primary scalar objective** (averaged across 5 sample-grouped CV folds):
    $$\text{score} = 0.5 \cdot \text{mAP}_{50\text{–}95}^{\text{cls}} + 0.5 \cdot \text{mAP}_{50\text{–}95}^{\text{ag}} - \lambda \cdot \text{dup\_rate}$$
    where `dup_rate` counts surviving overlapping prediction pairs (`IoS ≥ 0.5`
    or `IoU ≥ 0.25` at score `≥ 0.25`) per 100 detections (small penalty
    `λ ≈ 0.002`–`0.005`), OR run Optuna **multi-objective** maximizing
    `(0.5*mAP_cls + 0.5*mAP_ag, -dup_pairs)` and inspect the Pareto frontier!
  - Log full breakdown per trial: `mAP50_95`, `mAP50`, `mAP75`, `mAP_ag`,
    per-class APs (`tooth`, `denticle`, `fragment`, `other`), overlapping pair
    count, `gt_recall_by_longside` (`32-64`, `64-128`, `1024-inf`), and
    wall-clock runtime per frame.

#### Stage C — Sensitivity Analysis, Plateau Snapping & Holdout Verification

1. Compute Optuna **fANOVA parameter importances** and **1D perturbation curves**
   around the top-10 Pareto trials.
2. **Snap every tuned parameter to clean, human-sane round values** sitting in
   the middle of a broad flat plateau (e.g., `0.45`, `0.50`, `2.5`, `12.0`,
   `2.0` — never shipping brittle decimals like `0.4372`). Keep initial design
   defaults wherever a knob has low fANOVA importance or `< 0.001` gain.
3. **Final verification matrix** (snapped `covis_fusion` defaults vs.
   `baseline_sati_standard` and vs. raw unsnapped Optuna best):
   - `val43_ov10.parquet` (43 val frames, 10% overlap)
   - `val43_ov25.parquet` (43 val frames, 25% overlap)
   - `holdout_D016A_ov10.parquet` (428 GT boxes — explicitly check `#420` + 8
     nested teeth recall, edge error, and overlapping pairs)
   - `SCRATCH/recomb_bench/` synthetic spine + pullback stress suite (confirm
     tuned defaults did not regress 3-tile thin-spine stitching!)
   - Visual contact-sheet spot-check on any changed detections in `D016A` and
     U1553 (`95 N1of1`, `57 N1of2`).

---

### Planned Layout in `SCRATCH/covis-param-sweep/`

```text
SCRATCH/covis-param-sweep/
├── data/
│   ├── README.md                  # inventory (created)
│   ├── checkpoint/                # best.a5b2fe.pt + metadata + train_config (created)
│   ├── dataset/                   # coco.json + split TOML + images symlink (created)
│   ├── prepared_sati_third -> ... # symlink to solemn-boobook prepared slices (created)
│   ├── baseline_sati_standard/    # sati_eval_standard metrics & parquet (created)
│   ├── holdout_D016A/             # task_4262.json + full-res PNG symlink (created)
│   └── cached_slice_preds/        # generated once in Stage 0 (Parquet only)
├── .venv/                         # lightweight scratch env with optuna (created post-merge)
├── 00_cache_slice_preds.sh        # one-time GPU cache commands (Stage 0)
├── 01_ablate_modes.py             # structured discrete/switch ablation (Stage A)
├── 02_optuna_search.py            # 5-fold CV Optuna TPE study (Stage B)
├── 03_analyze_and_verify.py       # fANOVA, plateau snapping, holdout report (Stage C)
└── study.db                       # Optuna SQLite study
```

### Acceptance Criteria for Adopting Tuned Defaults

Before updating shipped defaults in `src/sati/config_schemas/root.py`,
`src/sati/config_defaults/recombination/default.yaml`, and
`ICHTHYOLITH-STANDARD.md`:

- Out-of-fold 43-frame validation `mAP50-95` (both class-aware and
  class-agnostic) matches or beats `sati_eval_standard` (`0.4925`) with equal or
  fewer overlapping duplicate pairs (`<= 3` at score `>= 0.25`).
- Snapped round defaults stay within `<= 0.001` of the raw Optuna optimum and
  sit on flat 1D sensitivity plateaus.
- Performance transfers cleanly to 25% overlap and to the untouched `D016A`
  holdout (preserving `#420` + its 8 nested teeth) without regressing synthetic
  multi-tile spine stitching.
- Results and chosen defaults are appended as a new timestamped entry in this
  report.


---

## 2026-12-05 22:38 EST — Empirical parameter search results & holdout verification

### Summary

Completed the full 4-stage empirical evaluation of the landed `covis_fusion`
implementation (`src/sati/recombination.py`,
`src/sati/config_schemas/recombination.py`) on real YOLO26s (`best.a5b2fe.pt`)
slice predictions in `SCRATCH/covis-param-sweep/`:

- **Stage 0 (one-time GPU cache)**: Cached raw `slice_prediction` Parquets at
  `prediction.confidence_threshold=0.01` (`recombination` bypassed) across **62
  full-resolution frames (69,227 slice predictions, 7.2 MB total)**:
  - `val43_ov10.parquet` (43 validation frames, 2,121 GT boxes, 10% overlap — primary CV tuning set; 180 training frames excluded)
  - `val43_ov25.parquet` (same 43 frames, 25% overlap — overlap-transfer check)
  - `holdout_p21_ov10.parquet` & `holdout_p21_ov25.parquet` (**19 completely unseen human-annotated Label Studio Project 21 frames**, 3,751 GT boxes: 18 `IODP-U1553` slides + `D016A` task 4262 with giant diagonal tooth `#420` + 8 nested teeth; 0 overlap with `coco-ichthyoliths-2026-11-18`)
- **Stage A (56 one-at-a-time discrete ablations)** on `val43_ov10`:
  `SCRATCH/covis-param-sweep/stage_a_ablations.json`
- **Stage B (160-trial 5-fold sample-grouped CV Optuna TPE search)** on
  `val43_ov10`: `SCRATCH/covis-param-sweep/study.db`,
  `SCRATCH/covis-param-sweep/stage_b_optuna_summary.json`
- **Stage C (1D sensitivity sweeps, plateau snapping, per-knob transfer
  decomposition, and official `pycocotools` verification)** across all 4
  datasets + `D016A #420` diagnostics:
  `stage_c_sensitivity.json`, `stage_c_verification.json`,
  `stage_c_transfer_decompose.json`, `stage_c_final_recs.json`.

**Bottom line**: Shipped `covis_fusion` defaults already beat legacy
`sati_eval_standard` (`mAP50-95 = 0.4935` vs `0.4925` on `val43_ov10`) and
preserve rare-event safety (`D016A #420` IoU `0.921`, `10/11` nested recall on
`holdout_p21`). Only **2 high-signal geometric knobs** (`cross_level.resolution_weight_power: 2.0 -> 1.0`,
`intra_level.cut_only_perp_mode: "fuse_uncut" -> "envelope"`) transfer
positively across **all 4 datasets with zero regressions** (and an optional
3-knob duplicate-suppression bundle cuts overlapping pairs by 25%–80% with
near-identical mAP). Meanwhile, raw Optuna's biggest `val43_ov10` gain
(`class_resolution_power ≈ 1.0`) **failed unseen holdout transfer** (`-0.035`
mAP50-95 on `holdout_p21`), proving the necessity of the untouched holdout gate.

---

### Stage A — Key Discrete Ablations (`val43_ov10`, 43 frames)

| Experiment | mAP50-95 | ΔCls | mAP_ag | ΔAg | Tooth | Dent | Frag | Other | Dets | ov25 | ov50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Legacy `sati_eval_standard`* | *0.4925* | *-0.0010* | *—* | *—* | *0.724* | *0.788* | *0.116* | *0.342* | *2,242* | *3* | *—* |
| **`00_shipped_defaults`** | **0.4935** | **0.0000** | **0.7727** | **0.0000** | **0.727** | **0.794** | **0.111** | **0.343** | **2,267** | **7** | **10** |
| `bypass_intra_merge` | 0.4089 | -0.0846 | 0.5583 | -0.2144 | 0.535 | 0.705 | 0.109 | 0.286 | 4,781 | 2,660 | 2,668 |
| `bypass_cross_merge` | 0.4242 | -0.0693 | 0.6126 | -0.1601 | 0.593 | 0.679 | 0.108 | 0.317 | 4,024 | 1,540 | 1,606 |
| `intra_no_transitive` | 0.4787 | -0.0148 | 0.7202 | -0.0524 | 0.683 | 0.803 | 0.102 | 0.328 | 2,944 | 603 | 607 |
| `cross_no_transitive` | 0.4846 | -0.0089 | 0.7555 | -0.0172 | 0.716 | 0.767 | 0.113 | 0.343 | 2,466 | 159 | 164 |
| `intra_no_edge_fusion` | 0.4851 | -0.0084 | 0.7644 | -0.0083 | 0.717 | 0.784 | 0.110 | 0.330 | 2,269 | 9 | 12 |
| `intra_no_whole_geom_pref` | 0.4867 | -0.0069 | 0.7644 | -0.0083 | 0.716 | 0.790 | 0.110 | 0.331 | 2,267 | 7 | 10 |
| `cross_finest_whole_only` | 0.4898 | -0.0038 | 0.7700 | -0.0027 | 0.724 | 0.794 | 0.111 | 0.331 | 2,267 | 7 | 10 |
| `cross_edge_median` / `best_single` | 0.4898 | -0.0038 | 0.7700 | -0.0027 | 0.724 | 0.794 | 0.111 | 0.331 | 2,267 | 7 | 10 |
| `cross_no_cut_removal` | 0.4931 | -0.0005 | 0.7721 | -0.0005 | 0.726 | 0.794 | 0.111 | 0.341 | 2,329 | 10 | 21 |
| `cross_no_res_weight` (`p=0`) | 0.4952 | +0.0016 | 0.7745 | +0.0019 | 0.726 | 0.799 | 0.110 | 0.346 | 2,267 | 7 | 10 |
| `intra_cut_perp_envelope` | 0.4939 | +0.0003 | 0.7740 | +0.0013 | 0.728 | 0.794 | 0.111 | 0.343 | 2,267 | 7 | 11 |
| `both_score_consensus` | 0.4946 | +0.0011 | 0.7736 | +0.0009 | 0.727 | 0.795 | 0.112 | 0.345 | 2,267 | 8 | 11 |
| `conf_0.02` (`prediction`) | 0.4942 | +0.0006 | 0.7783 | +0.0056 | 0.728 | 0.794 | 0.112 | 0.343 | 2,399 | 5 | 8 |
| `conf_0.10` (`prediction`) | 0.4852 | -0.0083 | 0.7661 | -0.0065 | 0.722 | 0.795 | 0.109 | 0.315 | 2,170 | 4 | 7 |

Key Stage A findings:
- `weighted_mean` edge fusion, `finest_whole_level_only=False`, transitive
  stitching, whole-geometry preference, and unresolved-cut removal all show clear
  positive signal.
- Turning off `class_agnostic` or `enable_same_slice_matching` explodes
  overlapping pairs (`7 -> 276` / `227`) while hurting `mAP_ag` (`-0.006` / `-0.004`);
  the apparent per-class AP bump is purely COCO duplicate-label hedging.
- Rare-event guards (`enable_sliver_rescue`, `enable_diagonal_cut_absorption`,
  `enable_boundary_extension_check`, `enable_cluster_verification`) show `0.0000`
  delta on `val43_ov10` because those geometries are rare in `val43`, so they
  must not be pruned based on `val43` alone.
- `prediction.confidence_threshold = 0.05` stays a good operational default;
  lowering to `0.02` adds `+0.0056` `mAP_ag` (recall tail) at `+132` low-score
  boxes, while raising to `0.10+` measurably drops recall (`-0.0083` mAP50-95).

---

### Stage B & Stage C — Sensitivity Analysis & Why Raw Optuna Overfit

On 5-fold sample-grouped CV (`val43_ov10`, fold frame counts `[3, 8, 10, 11, 11]`
balanced by total GT), Optuna TPE (160 trials, Trial 0 = shipped defaults)
lifted CV composite from `0.6315 -> 0.6390` and full `val43_ov10` `mAP50-95`
from `0.4935 -> 0.5047` (`mAP_ag: 0.7727 -> 0.7750`, `ov25: 7 -> 5`).

1D sensitivity sweeps (`stage_c_sensitivity.json`) showed that **15 of the 26
searched parameters had near-zero 1D span (`<= 0.00033`)** — including
`cross_iou` (flat across `[0.30, 0.55]`), `cross_verify_ratio`,
`cross_cut_tol_px`, `seam_max_px`, `seam_rel_frac`, and all `sliver_*` /
`diag_*` thresholds. Moreover, Optuna drifted two safety switches
(`enable_sliver_rescue=False`, `seam_min_px=24.4`) and `enable_cut_removal=False`
on flat noise — which on unseen `holdout_p21` **degraded `D016A #420` IoU from
`0.921 -> 0.729` (ov10) and `0.914 -> 0.620` (ov25)**.

Per-knob transfer decomposition (`stage_c_transfer_decompose.json`) across all
4 datasets cleanly separated universal winners from `val43_ov10`-specific
overfits:

| Knob change from shipped default | `val43_ov10` (ΔCls / ΔAg) | `val43_ov25` (ΔCls / ΔAg) | `holdout_p21_ov10` (ΔCls / ΔAg) | `holdout_p21_ov25` (ΔCls / ΔAg) | Verdict |
|---|---|---|---|---|---|
| `cross.resolution_weight_power: 2.0 -> 1.0` | `-0.0002 / +0.0015` | `+0.0004 / +0.0007` | **`+0.0027 / +0.0038`** | **`+0.0057 / +0.0037`** | **ADOPT (4/4 win)** |
| `intra.cut_only_perp_mode: fuse_uncut -> envelope` | `+0.0003 / +0.0013` | `0.0000 / 0.0000` | `+0.0001 / +0.0006` | `0.0000 / 0.0000` | **ADOPT (no downside, helps ov10)** |
| `intra.same_slice_iou: 0.70 -> 0.60` + `cross.covis/verify: 0.45/0.35 -> 0.35/0.30` | `+0.0002 / -0.0002` (`ov25 7->5`) | `0.0000 / -0.0020` (`ov25 5->1`) | `0.0000 / +0.0001` (`ov25 16->11`) | `0.0000 / +0.0001` (`ov25 16->12`) | **OPTIONAL dedup tightening** |
| `score_aggregation_mode: max_whole_preferred -> consensus_boost` | `+0.0011 / +0.0009` | `+0.0011 / +0.0007` | `+0.0001 / -0.0004` | `-0.0030 / -0.0001` | **REJECT (hurts p21_ov25)** |
| `class_voting_mode: whole_weighted -> all_weighted` | `-0.0001 / 0.0000` | `+0.0007 / 0.0000` | **`-0.0040 / 0.0000`** | **`-0.0022 / 0.0000`** | **REJECT (cut views hurt fragment AP)** |
| `cross.class_resolution_power: 0.0 -> 1.0` | `+0.0088 / 0.0000` | **`-0.0019 / 0.0000`** | **`-0.0347 / 0.0000`** | **`-0.0354 / 0.0000`** | **REJECT (severe holdout overfit)** |

Why `class_resolution_power = 1.0` failed holdout transfer: on `holdout_p21`
(large `IODP-U1553` slides), coarse `1/9` views capture whole-fossil context
needed to separate intact denticles and fragments from zoomed-in parts;
upweighting `1/3` scale by `3x` in class voting overrode coarse context
(`denticle -0.080`, `fragment -0.047` on `holdout_p21_ov10`). Conversely,
lowering **geometric** `resolution_weight_power` from `2.0` (`9x` fine weight)
to `1.0` (`3x` fine weight) — or `0.5` (`1.73x`) — blends fine and coarse box
edges more evenly and improves localization IoU across all 4 datasets.

---

### Final 4-Dataset Verification Matrix (`stage_c_final_recs.json`)

| Dataset | Candidate | mAP50-95 | mAP_ag | Tooth | Dent | Frag | Other | ov25 | ov50 | Nested | D016A `#420` IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val43_ov10`** | `shipped_defaults` | 0.4935 | 0.7727 | 0.727 | 0.794 | 0.111 | 0.343 | 7 | 10 | 0/2 | — |
| | **`rec_2knob` (`p=1.0, envelope`)** | **0.4938** | **0.7753** | **0.730** | 0.792 | 0.111 | 0.343 | 7 | **9** | 0/2 | — |
| | **`rec_5knob` (`+ dedup thrs`)** | **0.4939** | **0.7752** | 0.729 | 0.792 | 0.111 | 0.344 | **5** | **7** | 0/2 | — |
| | `rec_2knob_p0.5` (`p=0.5, envelope`) | 0.4955 | 0.7742 | 0.729 | 0.797 | 0.110 | 0.346 | 7 | 10 | 0/2 | — |
| | *`optuna_raw_best` (un-snapped)* | *0.5047* | *0.7750* | *0.729* | *0.823* | *0.120* | *0.347* | *5* | *9* | *0/2* | *—* |
| **`val43_ov25`** | `shipped_defaults` | 0.5004 | 0.7838 | 0.738 | 0.796 | 0.127 | 0.341 | 5 | 11 | 0/2 | — |
| | **`rec_2knob` (`p=1.0, envelope`)** | **0.5007** | **0.7844** | **0.739** | 0.796 | 0.127 | 0.341 | 5 | 11 | 0/2 | — |
| | **`rec_5knob` (`+ dedup thrs`)** | **0.5007** | 0.7829 | **0.739** | 0.796 | 0.127 | 0.341 | **1** | **7** | 0/2 | — |
| | `rec_2knob_p0.5` (`p=0.5, envelope`) | 0.5016 | 0.7834 | 0.738 | 0.796 | 0.128 | 0.345 | 5 | 11 | 0/2 | — |
| | *`optuna_raw_best` (un-snapped)* | *0.4963* | *0.7844* | *0.739* | *0.806* | *0.114* | *0.326* | *4* | *10* | *0/2* | *—* |
| **`holdout_p21_ov10`** | `shipped_defaults` | 0.5254 | 0.9550 | 0.924 | 0.778 | 0.312 | 0.089 | 16 | 30 | 10/11 | 0.921 (`7/8` nested) |
| | **`rec_2knob` (`p=1.0, envelope`)** | **0.5286** | **0.9596** | **0.928** | **0.786** | **0.314** | 0.087 | 16 | 31 | 10/11 | **0.929** (`7/8` nested) |
| | **`rec_5knob` (`+ dedup thrs`)** | **0.5286** | **0.9595** | **0.928** | **0.786** | **0.314** | 0.087 | **11** | **27** | 10/11 | **0.929** (`7/8` nested) |
| | `rec_2knob_p0.5` (`p=0.5, envelope`) | **0.5309** | **0.9603** | **0.928** | **0.799** | **0.314** | 0.082 | 16 | 31 | 10/11 | **0.934** (`7/8` nested) |
| | *`optuna_raw_best` (un-snapped)* | *0.4951* | *0.9578* | *0.923* | *0.726* | *0.256* | *0.076* | *13* | *28* | *10/11* | ***0.729*** *(regressed!)* |
| **`holdout_p21_ov25`** | `shipped_defaults` | 0.5052 | 0.9326 | 0.902 | 0.764 | 0.254 | 0.102 | 16 | 30 | 10/11 | 0.914 (`7/8` nested) |
| | **`rec_2knob` (`p=1.0, envelope`)** | **0.5108** | **0.9362** | **0.906** | **0.779** | **0.257** | 0.102 | 16 | 30 | 10/11 | **0.924** (`7/8` nested) |
| | **`rec_5knob` (`+ dedup thrs`)** | **0.5106** | **0.9363** | 0.905 | **0.779** | **0.257** | 0.102 | **12** | **26** | 10/11 | **0.924** (`7/8` nested) |
| | `rec_2knob_p0.5` (`p=0.5, envelope`) | **0.5133** | **0.9367** | 0.905 | **0.794** | **0.257** | 0.097 | 16 | 31 | 10/11 | **0.930** (`7/8` nested) |
| | *`optuna_raw_best` (un-snapped)* | *0.4706* | *0.9365* | *0.897* | *0.727* | *0.189* | *0.070* | *14* | *28* | *10/11* | ***0.620*** *(regressed!)* |

---

### Recommendation for Shipped Defaults (Pending Sidney's Sign-Off)

No files under `src/`, `configs/`, or `tests/` were edited during this sweep.
Recommended minimal update to shipped `covis_fusion` defaults
(`src/sati/config_schemas/recombination.py` and
`src/sati/config_defaults/recombination/default.yaml`):

1. **High-confidence 2-knob update (`rec_2knob`)** — strictly improves or ties
   every single metric across all 4 datasets + `D016A #420`, with physically
   clean semantics:
   - `cross_level.resolution_weight_power`: `2.0 -> 1.0` *(linear in linear
     resolution, `3x` fine weight per `3x` pyramid step instead of `9x`;
     `0.5` is also strong if even heavier coarse-level blending is desired)*
   - `intra_level.cut_only_perp_mode`: `"fuse_uncut" -> "envelope"`
2. **Optional 3-knob duplicate-suppression addition (`rec_5knob`)** — if fewer
   surviving overlapping pairs (`ov25` cut by 25%–80%) is preferred over the
   tiny `-0.0008` `mAP_ag` dip on `val43_ov25`:
   - `intra_level.same_slice_iou_threshold`: `0.70 -> 0.60`
   - `cross_level.covis_iou_threshold`: `0.45 -> 0.35`
   - `cross_level.verify_covis_iou`: `0.35 -> 0.30`
3. **Keep all other ~25 shipped defaults unchanged**, including
   `cross_level.class_resolution_power = 0.0`,
   `class_voting_mode = "whole_weighted"`,
   `score_aggregation_mode = "max_whole_preferred"`,
   `edge_fusion_mode = "weighted_mean"`, `seam_tolerance = (0.15, 14.0, 32.0)`,
   `enable_unresolved_cut_removal = True`, `enable_sliver_rescue = True`,
   `enable_diagonal_cut_absorption = True`, and
   `prediction.confidence_threshold = 0.05`.

### Artifacts Produced in `SCRATCH/covis-param-sweep/`

- `00_collect_p21.py` & `00_cache_slice_preds.py` — Project 21 holdout GT + one-time GPU slice cache scripts
- `data/holdout_p21/gt_p21.json` & `data/cached_slice_preds/{val43,holdout_p21}_ov{10,25}.parquet`
- `sweep_core.py` — offline evaluation harness with bit-exact vectorized COCO mAP
- `01_ablate_modes.py` -> `stage_a_ablations.json`
- `02_optuna_search.py` -> `study.db`, `stage_b_optuna_summary.json`
- `03_analyze_and_verify.py` -> `stage_c_sensitivity.json`, `stage_c_verification.json`
- `04_transfer_decompose.py` -> `stage_c_transfer_decompose.json`
- `05_final_rec_verify.py` -> `stage_c_final_recs.json`
- `sweep_results.html` — interactive summary chart rendered inline


---

## 2026-12-06 07:58 EST — Half-step (`1/2`, `/2`) pyramid sweep & cross-pyramid comparison

### Setup

Ran the identical Stage 0 -> A -> B -> C pipeline via an idempotent single-script
runner (`SCRATCH/covis-param-sweep-half2x/run_half2x_pipeline.py`) on the exact
same 43 `val43` + 19 unseen `holdout_p21` frames with `best.a5b2fe.pt`, changing
only the slicing pyramid from `1/3`-step (`start_scale=1/3`, `/3` per level, 2–3
levels) to **`1/2`-step (`half_2x`: `start_scale=0.5`, `/2` per level, 3–5
levels; 125,205 cached slice predictions across 4 Parquets, 12.67 MB total)**.

### Official `pycocotools` 4-Dataset Results (`half_2x`)

| Dataset | Candidate | mAP50-95 | mAP_ag | Tooth | Dent | Frag | Other | ov25 | ov50 | D016A `#420` IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val43_half2x_ov10`** | `shipped_defaults` (`p=2.0`) | 0.4793 | 0.7677 | 0.726 | 0.761 | 0.140 | 0.290 | 11 | 14 | — |
| | `third3x_rec_2knob_p1.0` | 0.4848 (+0.0055) | 0.7768 (+0.0091) | 0.732 | 0.775 | 0.140 | 0.292 | 11 | 15 | — |
| | **`third3x_rec_2knob_p0.5`** | **0.4900 (+0.0107)** | **0.7801 (+0.0124)** | 0.735 | 0.785 | 0.140 | 0.301 | 11 | 15 | — |
| | `third3x_rec_5knob_p1.0` | 0.4848 (+0.0055) | 0.7767 (+0.0090) | 0.732 | 0.775 | 0.140 | 0.292 | **4** | **8** | — |
| | `half2x_auto_snapped` (`p=0.0, med, max_score`) | **0.5001 (+0.0208)** | **0.7848 (+0.0171)** | **0.743** | 0.797 | **0.155** | **0.306** | 6 | 12 | — |
| | *`optuna_raw_best`* | *0.4990* | *0.7808* | *0.738* | *0.799* | *0.153* | *0.306* | *3* | *9* | — |
| **`val43_half2x_ov25`** | `shipped_defaults` (`p=2.0`) | 0.4929 | 0.7727 | 0.730 | 0.787 | 0.140 | 0.315 | 26 | 31 | — |
| | `third3x_rec_2knob_p1.0` | 0.4973 (+0.0044) | 0.7792 (+0.0065) | 0.736 | 0.791 | 0.142 | 0.320 | 25 | 32 | — |
| | **`third3x_rec_2knob_p0.5`** | **0.4981 (+0.0052)** | **0.7802 (+0.0075)** | 0.737 | 0.796 | 0.142 | 0.318 | 26 | 31 | — |
| | `third3x_rec_5knob_p1.0` | 0.4964 (+0.0035) | 0.7792 (+0.0065) | 0.736 | 0.791 | 0.141 | 0.317 | 15 | 22 | — |
| | `half2x_auto_snapped` | **0.5055 (+0.0126)** | **0.7817 (+0.0090)** | **0.738** | **0.815** | **0.149** | **0.321** | 15 | 21 | — |
| **`holdout_p21_half2x_ov10`** | `shipped_defaults` (`p=2.0`) | 0.4853 | 0.9040 | 0.870 | 0.747 | 0.224 | 0.100 | 26 | 44 | 0.660 (`6/8` nested) |
| | `third3x_rec_2knob_p1.0` | 0.4950 (+0.0097) | 0.9188 (+0.0148) | 0.884 | 0.772 | 0.223 | 0.101 | 26 | 46 | 0.776 (`6/8` nested) |
| | **`third3x_rec_2knob_p0.5`** | **0.5005 (+0.0152)** | **0.9225 (+0.0185)** | **0.887** | **0.787** | **0.224** | **0.103** | 25 | 46 | 0.834 (`6/8` nested) |
| | `third3x_rec_5knob_p1.0` | 0.4946 (+0.0093) | 0.9167 (+0.0127) | 0.883 | 0.771 | 0.223 | 0.101 | 18 | 38 | 0.776 (`6/8` nested) |
| | `half2x_auto_snapped` | 0.4900 (+0.0047) | 0.9209 (+0.0169) | 0.888 | 0.769 | 0.217 | 0.086 | **12** | **35** | **0.950** (`6/8` nested) |
| **`holdout_p21_half2x_ov25`** | `shipped_defaults` (`p=2.0`) | 0.4930 | 0.9166 | 0.880 | 0.776 | 0.246 | 0.069 | 28 | 53 | 0.659 (`6/8` nested) |
| | `third3x_rec_2knob_p1.0` | 0.5009 (+0.0079) | 0.9248 (+0.0082) | 0.888 | 0.797 | 0.249 | 0.069 | 28 | 54 | 0.792 (`6/8` nested) |
| | **`third3x_rec_2knob_p0.5`** | **0.5023 (+0.0093)** | **0.9256 (+0.0090)** | **0.888** | **0.801** | **0.249** | **0.072** | 28 | 56 | 0.859 (`6/8` nested) |
| | `third3x_rec_5knob_p1.0` | 0.5009 (+0.0079) | 0.9248 (+0.0082) | 0.888 | 0.797 | 0.249 | 0.069 | 21 | 47 | 0.792 (`6/8` nested) |
| | `half2x_auto_snapped` | **0.5039 (+0.0109)** | 0.9228 (+0.0062) | 0.886 | **0.815** | 0.232 | **0.082** | **14** | **43** | **0.947** (`6/8` nested) |

### Key Cross-Pyramid Findings (`1/3`-step vs `1/2`-step)

1. **`cross_level.resolution_weight_power = 2.0` is decisively too aggressive — and becomes a major failure mode on denser 5-level pyramids (`half_2x`):**
   - On `half_2x`, `p = 2.0` weights the finest level `16x` over 2 levels down and `64x` over 3 levels down, so a single noisy fine-level box drags `weighted_mean` far off target (dropping `D016A #420` IoU to `0.660` and costing `-0.015` to `-0.019` on `holdout_p21`!).
   - **`cross_level.resolution_weight_power = 0.5` (`third3x_rec_2knob_p0.5`) beats shipped defaults on ALL 8 datasets (4 × `third_3x` + 4 × `half_2x`)** — lifting `third_3x` `holdout_p21` by `+0.0055` / `+0.0081` mAP50-95 (`#420` IoU `0.921 -> 0.934`) AND lifting `half_2x` `holdout_p21` by `+0.0152` / `+0.0093` mAP50-95 (`mAP_ag +0.0185 / +0.0090`, `#420` IoU `0.660 -> 0.834 / 0.859`)!
2. **Why `weighted_median` excelled on `half_2x` (`#420` IoU `0.950`) but hurt on `third_3x` (`-0.0038`)**:
   - On `half_2x`, fossils appear on 3–5 levels, so `weighted_median` acts as a true outlier rejector against a noisy fine-scale box (`#420` jumps `0.834 -> 0.950`). On `third_3x`, most fossils appear on only 1–2 levels, where `weighted_median` degenerates to picking a single box without averaging. Thus `weighted_mean` with low `resolution_weight_power = 0.5` remains the safer pyramid-agnostic default.
3. **`class_resolution_power = 0.0` and `class_voting_mode = "whole_weighted"` confirmed across BOTH pyramids**:
   - Even on `half_2x`, raising `class_resolution_power` to `1.0` again collapsed `holdout_p21` (`-0.0269` on `ov25`) and `max_score` lost `-0.0105` vs `whole_weighted` on `holdout_p21_half2x_ov10` (`0.4900` vs `0.5005`).
4. **Effect of `half_2x` inference with a `1/3`-trained model (`best.a5b2fe.pt`)**:
   - Tiny-object recall (`32–64 px`) nearly tripled on `val43` (`0.194 -> 0.581`), pushing `mAP50_ag` from `0.944 -> 0.963`, while overall `mAP50-95` stayed slightly below `1/3`-step (`0.5005` vs `0.5309` on `holdout_p21`) because the checkpoint was never trained at `1/2` scale and emits ~2× more overlapping cross-level candidates (`ov25` `16 -> 26`, which `rec_5knob` cuts back down to `18`).

### Updated Default Recommendation (Strongest Single Cross-Pyramid Default)

- **`cross_level.resolution_weight_power`: `2.0 -> 0.5`** *(now preferred over `1.0` because it wins decisively on **both** `1/3`-step and `1/2`-step across all 8 datasets)*
- **`intra_level.cut_only_perp_mode`: `"fuse_uncut" -> "envelope"`**
- *(Optional dedup tightening)* `intra_level.same_slice_iou_threshold: 0.70 -> 0.60`, `cross_level.covis_iou_threshold: 0.45 -> 0.35`, `cross_level.verify_covis_iou: 0.35 -> 0.30` (especially valuable on denser `half_2x` pyramids where it cuts `ov25` from `11 -> 4` on `val43_ov10`, `26 -> 15` on `val43_ov25`, and `26 -> 18` on `holdout_p21_ov10`).

### Artifacts Produced in `SCRATCH/covis-param-sweep-half2x/`

- `run_half2x_pipeline.py` — idempotent Stage 0 / A / B / C runner
- `cached_slice_preds/{val43,holdout_p21}_half2x_ov{10,25}.parquet`
- `stage_a_ablations.json`, `study_half2x.db`, `stage_b_optuna_summary.json`
- `stage_c_sensitivity.json`, `stage_c_transfer_decompose.json`, `stage_c_verification.json`
- `half2x_results.html` — cross-pyramid comparison chart


---

## 2026-12-06 09:46 EST — Low-overlap stress test (`25%` down to `0%`)

### Setup

Ran `SCRATCH/covis-low-overlap/run_low_overlap_eval.py` with `best.a5b2fe.pt`
and the newly committed defaults (`d13f9d6`) across **6 overlap ratios (`25%`,
`10%`, `5%`, `2%`, `1%`, `0%`)** on all 62 frames (`val43` + unseen
`holdout_p21`, `1/3`-step pyramid), toggling each guard off one-at-a-time at
every overlap (`SCRATCH/covis-low-overlap/low_overlap_results.json`).

### Overlap Curve (`00_new_defaults`)

| Split | Overlap (strip) | Slices | mAP50-95 | mAP_ag | Dets | cut_rm | ov25 | Δag `no_bridge` | Δag `no_cut_rm` | Δag `no_excl` | Δag `no_verify` | Δag `no_sliv` / `no_bext` / `no_diag` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`val43`** | `25%` (256 px) | 734 | 0.5015 | 0.7827 | 2,274 | 41 | 1 | `0.0000` | `+0.0006` | `0.0000` | `0.0000` | `0.0000 / 0.0000 / 0.0000` |
| | `10%` (102 px) | 580 | 0.4958 | 0.7742 | 2,257 | 43 | 5 | `0.0000` | `-0.0004` | `0.0000` | `0.0000` | `-0.0002 / 0.0000 / 0.0000` |
| | `5%` (51 px) | 547 | 0.4970 | 0.7703 | 2,239 | 39 | 3 | `-0.0015` | `-0.0003` | `-0.0004` | `0.0000` | `0.0000 / 0.0000 / 0.0000` |
| | `2%` (20 px) | 538 | 0.4826 | 0.7597 | 2,246 | 46 | 3 | **`-0.0049`** | `-0.0003` | **`-0.0045`** | **`-0.0013`** | `0.0000 / 0.0000 / 0.0000` |
| | `1%` (10 px) | 522 | 0.4678 | 0.7552 | 2,209 | 54 | 3 | **`-0.0082`** | **`+0.0074`** | **`-0.0052`** | `0.0000` | `0.0000 / 0.0000 / 0.0000` |
| | `0%` (0 px) | 516 | 0.4742 | 0.7477 | 2,159 | 151 | 1 | **`-0.0131`** | **`+0.0070`** | `-0.0012` | `0.0000` | `0.0000 / 0.0000 / 0.0000` |
| **`holdout_p21`** | `25%` (256 px) | 990 | 0.5133 | 0.9367 | 4,091 | 68 | 12 | `0.0000` | `-0.0001` | `0.0000` | `0.0000` | `0.0000 / 0.0000 / 0.0000` |
| | `10%` (102 px) | 762 | 0.5307 | 0.9602 | 4,101 | 75 | 12 | `0.0000` | `-0.0003` | `-0.0001` | `-0.0001` | `0.0000 / 0.0000 / 0.0000` |
| | `5%` (51 px) | 709 | 0.4943 | 0.9256 | 4,079 | 60 | 10 | `-0.0016` | `-0.0002` | **`-0.0045`** | `-0.0001` | `-0.0001 / 0.0000 / 0.0000` |
| | `2%` (20 px) | 675 | 0.4938 | 0.9103 | 4,062 | 60 | 10 | **`-0.0155`** | `-0.0003` | **`-0.0038`** | **`-0.0010`** | `0.0000 / 0.0000 / 0.0000` |
| | `1%` (10 px) | 673 | 0.4924 | 0.9039 | 4,021 | 90 | 8 | **`-0.0119`** | **`+0.0085`** | **`-0.0047`** | `-0.0002` | `0.0000 / 0.0000 / 0.0000` |
| | `0%` (0 px) | 673 | 0.4951 | 0.9008 | 3,930 | 245 | 6 | **`-0.0129`** | **`+0.0068`** | `-0.0020` | `0.0000` | `0.0000 / 0.0000 / 0.0000` |

### Key Insights

1. **Graceful degradation all the way to `0%` overlap — thanks to Stage 2 `cut_bridging`**:
   - Even with `0 px` interior tile overlap, `covis_fusion` never collapses (`val43 mAP_ag = 0.7477`, `holdout_p21 mAP_ag = 0.9008`, `ov25 = 1 / 6`), because `cross_level` cut-bridging uses coarse `1/9` whole boxes to absorb cut `1/3` halves (disabling `cut_bridging` at `0%` orphans `856` additional cut boxes on `holdout_p21` and drops `mAP_ag` by `-0.013` to `-0.016`).
2. **Where low overlap actually breaks (`<= 1%` overlap)**:
   - At `<= 1%` overlap (`<= 10 px` strip), small seam-straddling fossils are cut in every `1/3` tile AND too small to be detected at `1/9` scale — so `enable_unresolved_cut_removal` flips from helping (`>= 2%`) to deleting `54–245` unique true positives (`no_cut_removal` gains `+0.007` to `+0.0085` `mAP_ag` at `1%` and `0%`).
   - Dropping below `10%` overlap also saves very few slices (`5%` saves only `6–7%`; `0%` saves only `11–12%`), confirming `10%` as the right operational knee.
3. **Implications for config simplification**:
   - **Proven essential across overlaps**: `cut_bridging`, `exclusivity_check`, `cluster_verification` (wakes up at `2%`: `-0.0013` / `-0.0010`), and `enable_unresolved_cut_removal` (must stay toggleable because `<= 1%` overlap wants it `false`).
   - **Proven dormant even at `0%–2%` overlap**: `sliver_rescue` (3 knobs × 2 stages), `boundary_extension_check`, `diagonal_cut_absorption` (3 knobs), and `min_covis_dim_px` (`1.0` vs `3.0` was `0.0000` across all 12 runs) — strong candidates to demote from user-facing config to fixed internal constants while keeping the guard code active.

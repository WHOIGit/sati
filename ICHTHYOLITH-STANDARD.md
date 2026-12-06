# Ichthyolith standard settings

Standard for future ichthyolith training and inference runs (Sidney,
2026-11-19). Chosen from the 2026-11-18/19 comparisons in
`REPORTS/DATASET_2026-11-18.md`.

## Settings

| | standard |
|---|---|
| model | yolo26s (batch 16 on the 16 GB RTX 3080 Laptop) |
| slicing | 1024 px slices, **10% overlap**, level 1 at **1/3 scale**, then ÷3 per level |
| labels | min_area_ratio 0.20, size gate 16 px |
| training | 100 epochs, patience 20, flips 0.5/0.5, HSV 0.01/0.2/0.2 |
| merging | `covis_fusion` with packaged defaults: class-agnostic intra- and cross-level fusion, whole-view geometry/class/score preference |
| after merging | **remove finals still strictly cut by an interior tile border** (`cross_level.enable_unresolved_cut_removal: true`) |

Config: `configs/experiment/v1/coco_2026_11_18/standard.yaml`. For a new
dataset, copy it to `configs/experiment/v1/<dataset>/` and change `data.source`.

## Why

- **yolo26s over yolo26m:** same full-frame mAP50-95 within noise, under half
  the training time.
- **1/3 over 1/4 start scale:** small objects pass the 16 px size gate down to
  48 px shorter side (64 px at 1/4); best tooth and small-object recall. The
  coarser levels keep large objects whole.
- **10% overlap:** 25% scored slightly higher on validation (0.499 vs 0.492
  mAP50-95) and recovers some position-dependent misses, but each overlap
  misses objects the other finds; 10% was chosen as standard.
- **Merging:** class-aware IoU 0.5 left one object with a box per class and
  cut-off pieces beside whole boxes. On 2026-11-19 the legacy suppressor with
  whole-box preference and edge removal scored best; `covis_fusion` (2026-12)
  replaces it, keeping the same intent: a view seen whole decides geometry, class
  and score over a higher-scoring view cut by another tile's border, and
  fragments are stitched across tile seams rather than suppressed. Its defaults
  come from synthetic experiments and still need detector-output evaluation.
- **Edge removal:** removing boxes still on an interior tile edge after merging
  cleared nearly all remaining duplicates at no mAP cost (legacy suppressor).

## Running inference

```bash
cd sati && nix develop
sati infer -c configs/experiment/v1/coco_2026_11_18/standard.yaml \
  output_root=<root> infer_outputs.dir=<out> infer_outputs.dir_template=null \
  --checkpoint <run>/checkpoints/best.<hash>.pt --input <images>
```

Results (under `<root>/<out>`, or `./runs/<out>` when `output_root` is omitted):

- `<out>/results/predictions.parquet`: the detected ROIs. `final_merge` rows
  are the standard result (tile-edge boxes already removed): full-res
  `bbox_fullres_xyxy`, `class_id` (0 tooth, 1 denticle, 2 fragment, 3 other),
  `score` (≥ 0.05; filter as needed). `level_merge` rows are the per-level
  intermediate state.
- `<out>/artifacts/<image>/fullframes/final.jpg`: overlay with labels
  `{det_id:03}{T|D|F|O}:{score}`. `det_id` is the reading-order rank of the
  box's top-left corner (rounded y1, then x1) among the frame's `final_merge`
  rows (`sati.render.reading_order_ids`).

Long runs: launch detached (`setsid nohup ...`) so they survive session ends.

## Open items

- Re-evaluate the standard on detector outputs with `covis_fusion` (the legacy
  intersection-over-smaller absorption of a small object inside a long diagonal
  box, seen in U1553 95 N1of1, is what its whole-box IoU matching and guarded
  diagonal absorption address).
- `sati eval` of an existing checkpoint under a different dataset or slicing
  config needs `data.prepared.uri=<existing prepared dir>`; `prepared_dataset_id`
  follows the dataset and slicing config (not `experiment.name`).
- Current reference model: `SCRATCH/yolo-2026-11-18/2026-11-18_ff-223_sati-s_1-3/
  checkpoints/best.a5b2fe.pt` (merging happens at inference, so the checkpoint is
  unaffected by recombination changes).

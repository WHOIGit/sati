# Covisibility fusion for SATI recombination

## Why

Detections of the same object can have very different boxes when adjacent tiles clip different sides. Conversely, a large diagonal object's box can completely enclose a separate tooth. Whole-box containment alone cannot distinguish these cases. The D016A experiments in `SCRATCH/recomb_bench/` explored matching inside the region both tiles observed, stitching consecutive fragments and using whole observations for geometry and class. Their saved results describe the prototype. Evaluation of the proposed defaults on detector outputs is deferred.

## What changes

- **Breaking configuration and CLI change.** Replace SATI's NMS and greedy NMM post-processing with a single versioned algorithm, `covis_fusion`. Remove the method selector, legacy options and strategy groups. Expose two independent strict blocks, `recombination.intra_level` and `recombination.cross_level`. Each stage supports bypass and stage-local matching thresholds and resolution modes.
- **Detector boundary.** Keep Ultralytics per-slice suppression under `prediction.iou` and `prediction.agnostic_nms`. Move the input confidence cutoff to `prediction.confidence_threshold`. Backend training and validation remain separately owned.
- **Breaking identity change.** Hash effective parameters according to their stage and enabled consumers. Preserve the complete resolved config for replay and comparison. Merge rows identify the algorithm and its version through existing provenance fields.
- Update packaged defaults, supported authored experiment configs, inspect/render paths, tests and the ichthyolith standard at implementation. Retire experiments whose sole purpose was comparing removed strategies. Prior configs, hashes and output artifacts require no compatibility layer.

## Capabilities

### Modified capabilities

- `slicing-and-recombination` owns matching, fusion, stage bypasses and cut handling.
- `inference-evaluation-export` owns detector input policy and infer/eval overrides.
- `results-provenance` owns resolved-class provenance and effective-settings identities.
- `detection-rendering` owns overlays of the two stages' resolved detections.

## Non-goals

Training-time slicing changes, mask/OBB fusion, recombination sweeps, streaming pyramids, new Parquet columns and real-model threshold tuning are outside this change.

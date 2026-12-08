"""``sati eval`` (v1 §11): infer over a prepared split + scoring.

Metrics are computed on **final_merge predictions vs full-frame full-res
ground truth** — never per-slice. pycocotools mAP/PR overall and per-class,
written alongside ``validation_results.parquet``. The per-level breakdown is a
*diagnostic* (counts + confidence distribution per contributing level, GT
recall binned by long side), not a per-level mAP — that attribution problem is
deferred to v2.

v1 evaluates the ``validation`` split, fixed (no eval split knob in §3.3;
absent = unsupported).
"""

from __future__ import annotations

import contextlib
import io as _io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from sati.backends import Backend, UltralyticsBackend
from sati.config_schemas import RootConfig
from sati.errors import CheckpointContractError, MissingDependencyError
from sati.hashing import class_mapping_hash

if TYPE_CHECKING:
    from sati.checkpoints import InferenceContract
from sati.infer import (
    infer_frame,
    rows_for_frame,
    run_hashes_for,
    trained_preprocessing_of,
    warn_on_pyramid_divergence,
    write_results_sidecar,
)
from sati.io import IngestError, read_image
from sati.manifests import (
    ANNOTATIONS_SCHEMA,
    FULLFRAMES_SCHEMA,
    SLICES_SCHEMA,
    VALIDATION_RESULTS_SCHEMA,
    HashWithSource,
    build_table,
    read_manifest,
    read_metadata_sidecar,
    write_manifest,
)
from sati.recombination import SlicePrediction, recombine
from sati.render import artifacts_enabled, render_frame
from sati.tiling import FramePlan, box_iou, plan_frame

EVAL_SPLIT = "validation"

# GT long-side bins (px) for the recall diagnostic — log2 ladder, SATI's scale axis
LONGSIDE_BIN_EDGES = (0, 16, 32, 64, 128, 256, 512, 1024, float("inf"))


def _longside_bin(box: list[float]) -> str:
    long_side = max(box[2] - box[0], box[3] - box[1])
    for lo, hi in zip(LONGSIDE_BIN_EDGES, LONGSIDE_BIN_EDGES[1:]):
        if lo <= long_side < hi:
            return f"{lo}-{'inf' if hi == float('inf') else int(hi)}"
    raise AssertionError("unreachable")


def coco_map_scores(
    gt_by_frame: dict[str, list[dict]],
    dt_by_frame: dict[str, list[dict]],
    class_map: dict[int, str],
    *,
    max_detections: int = 1000,
) -> dict:
    """pycocotools mAP on in-memory GT/DT. GT/DT boxes arrive as xyxy full-res.

    ``max_detections`` is the per-frame ``maxDets`` cap for every AP (stock
    pycocotools uses 100, which caps recall on dense full frames). The summary
    APs are read from ``ev.eval["precision"]`` directly, the same reduction as
    ``COCOeval.summarize()``, because ``summarize()`` hard-wires its AP lines
    to ``maxDets=100``.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise MissingDependencyError(
            "COCO mAP scoring requires pycocotools; install pycocotools>=2.0.8"
        ) from exc

    frame_ids = {fid: i + 1 for i, fid in enumerate(sorted(gt_by_frame))}
    images = [{"id": i} for i in frame_ids.values()]
    categories = [{"id": cid, "name": name} for cid, name in class_map.items()]
    gt_anns = []
    for fid, anns in gt_by_frame.items():
        for ann in anns:
            x1, y1, x2, y2 = ann["bbox_xyxy"]
            gt_anns.append(
                {
                    "id": len(gt_anns) + 1,
                    "image_id": frame_ids[fid],
                    "category_id": ann["class_id"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
    detections = []
    for fid, dets in dt_by_frame.items():
        for det in dets:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            detections.append(
                {
                    "image_id": frame_ids[fid],
                    "category_id": det["class_id"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": det["score"],
                }
            )

    empty = {
        "mAP50_95": 0.0,
        "mAP50": 0.0,
        "mAP75": 0.0,
        "per_class_ap50_95": {name: 0.0 for name in class_map.values()},
        "max_detections_per_frame": max_detections,
    }
    if not gt_anns or not detections:
        return empty

    with contextlib.redirect_stdout(_io.StringIO()):  # pycocotools prints unconditionally
        gt = COCO()
        gt.dataset = {"images": images, "annotations": gt_anns, "categories": categories}
        gt.createIndex()
        dt = gt.loadRes(detections)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.params.maxDets = [1, 10, max_detections]
        ev.evaluate()
        ev.accumulate()

    # [iou_thrs, recall, class, area, max_dets]; area 0 = all, max_dets -1 = the cap
    precision = ev.eval["precision"][:, :, :, 0, -1]
    iou_thrs = list(np.round(ev.params.iouThrs, 2))

    def _mean(p: np.ndarray) -> float:
        valid = p[p > -1]
        return float(valid.mean()) if valid.size else -1.0

    per_class = {}
    for k, (cid, name) in enumerate(sorted(class_map.items())):
        per_class[name] = max(_mean(precision[:, :, k]), 0.0)
    return {
        "mAP50_95": _mean(precision),
        "mAP50": _mean(precision[iou_thrs.index(0.5)]),
        "mAP75": _mean(precision[iou_thrs.index(0.75)]),
        "per_class_ap50_95": per_class,
        "max_detections_per_frame": max_detections,
    }


def per_level_diagnostic(final_rows: list[dict]) -> dict[str, dict]:
    """§11: per level, count + confidence distribution of final_merge rows whose
    source_levels include it.

    A detection is counted under *every* contributing level, so these counts sum
    to more than the detection count whenever clusters span levels. That is the
    intended semantic, not double counting — but note it gets more pronounced
    under class-agnostic matching at intersection-over-smaller, which forms
    larger clusters than class-aware IoU did.
    """
    by_level: dict[int, list[float]] = {}
    for row in final_rows:
        for level in row["source_levels"]:
            by_level.setdefault(level, []).append(row["score"])
    return {
        str(level): {
            "final_merge_count": len(scores),
            "confidence_mean": float(np.mean(scores)),
            "confidence_p50": float(np.median(scores)),
        }
        for level, scores in sorted(by_level.items())
    }


def gt_recall_by_size(
    gt_by_frame: dict[str, list[dict]],
    dt_by_frame: dict[str, list[dict]],
    iou_threshold: float = 0.5,
) -> dict[str, dict]:
    """§11: recall of GT boxes binned by long side (greedy class-aware IoU match)."""
    bins: dict[str, dict[str, int]] = {}
    for fid, gt_anns in gt_by_frame.items():
        dets = sorted(dt_by_frame.get(fid, []), key=lambda d: -d["score"])
        matched_gt: set[int] = set()
        for det in dets:
            best, best_iou = None, iou_threshold
            for gi, ann in enumerate(gt_anns):
                if gi in matched_gt or ann["class_id"] != det["class_id"]:
                    continue
                iou = box_iou(tuple(det["bbox_xyxy"]), tuple(ann["bbox_xyxy"]))
                if iou >= best_iou:
                    best, best_iou = gi, iou
            if best is not None:
                matched_gt.add(best)
        for gi, ann in enumerate(gt_anns):
            key = _longside_bin(ann["bbox_xyxy"])
            entry = bins.setdefault(key, {"n_gt": 0, "n_matched": 0})
            entry["n_gt"] += 1
            entry["n_matched"] += gi in matched_gt
    return {
        key: {
            "n_gt": entry["n_gt"],
            "recall50": entry["n_matched"] / entry["n_gt"],
        }
        for key, entry in sorted(bins.items(), key=lambda kv: float(kv[0].split("-")[0]))
    }


def flatten_fullframe_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Flatten canonical full-frame evaluation metrics under the ``fullframe.*`` namespace."""
    flat: dict[str, float] = {}
    for key in ("mAP50_95", "mAP50", "mAP75", "n_frames", "n_final_merge"):
        val = metrics.get(key)
        if val is not None and not isinstance(val, bool):
            flat[f"fullframe.{key}"] = float(val)
    per_class = metrics.get("per_class_ap50_95")
    if isinstance(per_class, Mapping):
        for name, val in per_class.items():
            if val is not None and not isinstance(val, bool):
                flat[f"fullframe.per_class_ap50_95.{name}"] = float(val)
    return flat


class EpochFullframeEvaluator:
    """Zero-I/O per-epoch full-frame evaluator reusing Ultralytics validation ``jdict``.

    Preloads validation full-frame GT and slice plans once at training start.
    On each validation epoch, converts ``validator.jdict`` slice detections back
    into ``SlicePrediction``s, filters at ``cfg.prediction.confidence_threshold``,
    runs SATI two-stage recombination, and scores full-frame COCO mAP in memory.
    """

    def __init__(
        self,
        *,
        cfg: RootConfig,
        class_mapping: dict[int, str],
        gt_by_frame: dict[str, list[dict]],
        plans_by_frame: dict[str, FramePlan],
        slice_lookup: dict[str, tuple[str, int, int]],
    ) -> None:
        self.cfg = cfg
        self.class_mapping = class_mapping
        self.gt_by_frame = gt_by_frame
        self.plans_by_frame = plans_by_frame
        self.slice_lookup = slice_lookup

    @classmethod
    def from_prepared(
        cls, prepared_root: Path, cfg: RootConfig
    ) -> "EpochFullframeEvaluator | None":
        manifests_dir = Path(prepared_root) / "manifests"
        if not (manifests_dir / "fullframes.parquet").is_file():
            return None
        fullframes = read_manifest(manifests_dir / "fullframes.parquet", FULLFRAMES_SCHEMA)
        annotations = read_manifest(manifests_dir / "annotations.parquet", ANNOTATIONS_SCHEMA)
        slices = read_manifest(manifests_dir / "slices.parquet", SLICES_SCHEMA)
        prepared_meta = read_metadata_sidecar(manifests_dir)
        class_mapping = {int(k): v for k, v in prepared_meta.class_mapping.items()}

        val_frames = [r for r in fullframes.to_pylist() if r["dataset_split"] == EVAL_SPLIT]
        if not val_frames:
            return None

        gt_by_frame: dict[str, list[dict]] = {r["fullframe_id"]: [] for r in val_frames}
        for ann in annotations.to_pylist():
            if ann["fullframe_id"] in gt_by_frame:
                gt_by_frame[ann["fullframe_id"]].append(
                    {"class_id": ann["class_id"], "bbox_xyxy": ann["bbox_xyxy"]}
                )

        plans_by_frame = {
            r["fullframe_id"]: plan_frame(
                (int(r["fullres_wh"][0]), int(r["fullres_wh"][1])), cfg.slicing
            )
            for r in val_frames
        }
        slice_lookup: dict[str, tuple[str, int, int]] = {}
        for row in slices.to_pylist():
            if row["dataset_split"] != EVAL_SPLIT:
                continue
            entry = (row["fullframe_id"], int(row["level"]), int(row["slice_id"]))
            name = Path(row["slice_uri"]).name
            slice_lookup[name] = entry
            slice_lookup[Path(name).stem] = entry
        if not slice_lookup:
            return None
        return cls(
            cfg=cfg,
            class_mapping=class_mapping,
            gt_by_frame=gt_by_frame,
            plans_by_frame=plans_by_frame,
            slice_lookup=slice_lookup,
        )

    def evaluate_jdict(
        self,
        jdict: Sequence[Mapping[str, Any]],
        *,
        class_map: Sequence[int] | None = None,
    ) -> dict[str, float]:
        threshold = self.cfg.prediction.confidence_threshold
        cat_to_cls = (
            {int(cid): idx for idx, cid in enumerate(class_map)}
            if class_map is not None
            else None
        )
        preds_by_frame: dict[str, list[SlicePrediction]] = {
            fid: [] for fid in self.plans_by_frame
        }
        for det in jdict:
            score = float(det["score"])
            if score < threshold:
                continue
            raw_name = det.get("file_name")
            key = Path(str(raw_name)).name if raw_name is not None else str(det.get("image_id"))
            loc = self.slice_lookup.get(key) or self.slice_lookup.get(Path(key).stem)
            if loc is None:
                continue
            fid, level, slice_id = loc
            x, y, w, h = det["bbox"]
            raw_cat = int(det["category_id"])
            class_id = cat_to_cls.get(raw_cat, raw_cat - 1) if cat_to_cls is not None else raw_cat - 1
            preds_by_frame[fid].append(
                SlicePrediction(
                    slice_id=slice_id,
                    level=level,
                    bbox_slice_xyxy=(float(x), float(y), float(x + w), float(y + h)),
                    score=score,
                    class_id=class_id,
                )
            )

        dt_by_frame: dict[str, list[dict]] = {}
        n_final_merge = 0
        for fid, plan in self.plans_by_frame.items():
            _, final_dets = recombine(
                preds_by_frame[fid],
                plan,
                self.cfg.recombination,
                confidence_threshold=threshold,
            )
            n_final_merge += len(final_dets)
            dt_by_frame[fid] = [
                {
                    "bbox_xyxy": list(d.bbox_fullres_xyxy),
                    "score": d.score,
                    "class_id": d.class_id,
                }
                for d in final_dets
            ]
        scores = coco_map_scores(
            self.gt_by_frame,
            dt_by_frame,
            self.class_mapping,
            max_detections=self.cfg.evaluation.max_detections_per_frame,
        )
        return flatten_fullframe_metrics(
            {**scores, "n_frames": len(self.plans_by_frame), "n_final_merge": n_final_merge}
        )


def execute_eval(
    cfg: RootConfig,
    *,
    checkpoint: Path,
    backend: Backend | None = None,
    contract: "InferenceContract | None" = None,
    sweep_id: str | None = None,
    sweep_hash: str | None = None,
    results_dir: Path | None = None,
    metrics_dir: Path | None = None,
    metrics_filename: str = "metrics.json",
    render_artifacts: bool | None = None,
) -> tuple[Path, dict]:
    """Infer over the prepared validation split + score."""
    root = cfg.data.prepared.uri
    if root is None:
        raise IngestError("data.prepared.uri was not resolved")
    manifests_dir = root / "manifests"
    if not manifests_dir.is_dir():
        raise IngestError(f"no prepared dataset at {root} (run `sati prepare` first)")

    fullframes = read_manifest(manifests_dir / "fullframes.parquet", FULLFRAMES_SCHEMA)
    annotations = read_manifest(manifests_dir / "annotations.parquet", ANNOTATIONS_SCHEMA)
    prepared_meta = read_metadata_sidecar(manifests_dir)
    class_mapping = {int(k): v for k, v in prepared_meta.class_mapping.items()}

    if contract is not None:
        prepared_cm_hash = class_mapping_hash(class_mapping)
        contract_cm_hash = contract.hashes["class_mapping_hash"]
        if prepared_cm_hash != contract_cm_hash:
            raise CheckpointContractError(
                "checkpoint class_mapping_hash does not match prepared dataset class mapping: "
                f"checkpoint has {contract.class_mapping!r} ({contract_cm_hash}), "
                f"prepared dataset has {prepared_meta.class_mapping!r} ({prepared_cm_hash})"
            )

    frames = [r for r in fullframes.to_pylist() if r["dataset_split"] == EVAL_SPLIT]
    if not frames:
        raise IngestError(f"prepared dataset has no '{EVAL_SPLIT}' frames")

    gt_by_frame: dict[str, list[dict]] = {r["fullframe_id"]: [] for r in frames}
    for ann in annotations.to_pylist():
        if ann["fullframe_id"] in gt_by_frame:
            gt_by_frame[ann["fullframe_id"]].append(
                {"class_id": ann["class_id"], "bbox_xyxy": ann["bbox_xyxy"]}
            )

    backend = backend or UltralyticsBackend()
    backend.load(checkpoint)
    trained = trained_preprocessing_of(contract)
    divergence = warn_on_pyramid_divergence(cfg, contract)
    eff_sweep_id = sweep_id if sweep_id is not None else (contract.sweep_id if contract else None)
    eff_sweep_hash = (
        sweep_hash if sweep_hash is not None else (contract.sweep_hash if contract else None)
    )
    hashes = run_hashes_for(
        cfg,
        command="eval",
        checkpoint=checkpoint,
        dataset_hash_value=prepared_meta.hashes["dataset_hash"].value,
        prepared_dataset_hash_value=prepared_meta.hashes["prepared_dataset_hash"].value,
        class_mapping=class_mapping,
        trained_preprocessing_hash=trained.value if trained else None,
    )

    render = artifacts_enabled(cfg, "eval") if render_artifacts is None else render_artifacts
    artifacts_dir = cfg.eval_outputs.artifacts.dir

    rows: list[dict] = []
    dt_by_frame: dict[str, list[dict]] = {}
    for frame in frames:  # sequential: one frame + stack in memory
        pixels = read_image(frame["source_uri"])
        inference = infer_frame(frame["fullframe_id"], pixels, cfg, backend)
        divergence.check(inference.plan)
        rows.extend(
            rows_for_frame(
                inference,
                cfg=cfg,
                hashes=hashes,
                dataset_split=EVAL_SPLIT,
                source_uri=frame["source_uri"],
                sweep_id=eff_sweep_id,
                sweep_hash=eff_sweep_hash,
            )
        )
        if render and artifacts_dir is not None:
            render_frame(
                inference,
                pixels,
                cfg=cfg,
                class_names=class_mapping,
                artifacts_dir=artifacts_dir,
                pyramid=inference.pyramid,
            )
        dt_by_frame[frame["fullframe_id"]] = [
            {"bbox_xyxy": list(d.bbox_fullres_xyxy), "score": d.score, "class_id": d.class_id}
            for d in inference.final_detections
        ]

    out_results_dir = results_dir if results_dir is not None else cfg.eval_outputs.results.dir
    out_metrics_dir = metrics_dir if metrics_dir is not None else cfg.eval_outputs.metrics.dir
    if out_results_dir is None or out_metrics_dir is None:
        raise IngestError("eval output directories were not resolved")
    results_path = out_results_dir / "validation_results.parquet"
    write_manifest(build_table(VALIDATION_RESULTS_SCHEMA, rows), results_path)
    write_results_sidecar(
        cfg,
        class_mapping=prepared_meta.class_mapping,
        checkpoint=checkpoint,
        directory=out_results_dir,
        command="eval",
        trained_preprocessing=trained,
        sweep_id=eff_sweep_id,
        sweep_hash=eff_sweep_hash,
        extra_hashes={
            "dataset_hash": HashWithSource(
                value=prepared_meta.hashes["dataset_hash"].value,
                source=prepared_meta.hashes["dataset_hash"].source,
            ),
            "prepared_dataset_hash": HashWithSource(
                value=prepared_meta.hashes["prepared_dataset_hash"].value,
                source=prepared_meta.hashes["prepared_dataset_hash"].source,
            ),
        },
    )

    final_rows = [r for r in rows if r["record_type"] == "final_merge"]
    metrics = {
        **coco_map_scores(
            gt_by_frame,
            dt_by_frame,
            class_mapping,
            max_detections=cfg.evaluation.max_detections_per_frame,
        ),
        "per_level": per_level_diagnostic(final_rows),
        "gt_recall_by_longside": gt_recall_by_size(gt_by_frame, dt_by_frame),
        "n_frames": len(frames),
        "n_final_merge": len(final_rows),
    }
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    (out_metrics_dir / metrics_filename).write_text(
        json.dumps(metrics, indent=2, sort_keys=False)
    )
    return results_path, metrics

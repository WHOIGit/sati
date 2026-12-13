"""Sliced inference engine (v1 §9). ``eval`` is this plus scoring.

Per frame: build the level stack in memory → emit nominal×nominal slices (the
same `materialize` pixel seam, minus disk writes) → ``predict`` per slice →
recombine (§6.2) → ``validation_results`` rows: ``final_merge`` +
``frame_metadata`` + ``level_merge``, plus ``slice_prediction`` only when
``results.cache_slice_predictions`` is on.

When ``rendering`` is on, each frame also gets its overlay tree written under the
``artifacts`` leaf (:mod:`sati.render`) from the same in-memory state — strictly
after its rows, and feeding nothing back into them.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from sati.backends import Backend, UltralyticsBackend
from sati.config_schemas import CommandName, RootConfig

if TYPE_CHECKING:
    from sati.checkpoints import InferenceContract
from sati.hashing import (
    CHECKPOINT_HASH_VERSION,
    checkpoint_hash,
    class_mapping_hash,
    class_mapping_hash_full_source,
    config_hash,
    config_hash_full_source,
    model_config_hash,
    model_config_hash_full_source,
    model_hash,
    model_hash_full_source,
    preprocessing_hash,
    preprocessing_hash_full_source,
    recombination_hash,
    recombination_hash_full_source,
    target_schema_hash,
    target_schema_hash_full_source,
)
from sati.io import IngestError, read_image
from sati.manifests import (
    SCHEMA_VERSION,
    VALIDATION_RESULTS_SCHEMA,
    HashWithSource,
    ManifestMetadata,
    build_table,
    write_manifest,
    write_metadata_sidecar,
)
from sati.materialize import LevelPyramid, build_level_pyramid, emit_slice
from sati.render import (
    artifacts_enabled,
    localisations_enabled,
    render_frame,
    render_localisations,
)
from sati.recombination import (
    ALGORITHM_NAME,
    FinalDetection,
    LevelDetection,
    SlicePrediction,
    recombine,
)
from sati.tiling import FramePlan, plan_frame

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class FrameInference:
    fullframe_id: str
    fullres_wh: tuple[int, int]
    plan: FramePlan
    slice_predictions: tuple[SlicePrediction, ...]
    level_detections: tuple[LevelDetection, ...]
    final_detections: tuple[FinalDetection, ...]
    # The level stack this frame was sliced from, carried so overlay rendering
    # draws on the exact pixels the slicer saw instead of resizing every level a
    # second time. Excluded from comparison and repr: it holds the frame's whole
    # pyramid, and arrays do not compare elementwise-to-bool.
    pyramid: LevelPyramid | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class RunHashes:
    """The per-run constant hash family carried on every results row (§4.5)."""

    config_hash: str
    model_config_hash: str
    checkpoint_hash: str | None = None
    dataset_hash: str | None = None
    prepared_dataset_hash: str | None = None
    target_schema_hash: str | None = None
    class_mapping_hash: str | None = None
    #: The pyramid the checkpoint was trained on, taken from its inference contract.
    preprocessing_hash: str | None = None
    #: The pyramid this run sliced with. Equal to ``preprocessing_hash`` unless slice
    #: geometry was overridden at infer/eval time.
    effective_preprocessing_hash: str | None = None


def _model_artifact_hash(path: Path) -> str:
    return model_hash(path) if path.is_dir() else checkpoint_hash(path)


def _model_artifact_hash_entry(path: Path) -> HashWithSource:
    if path.is_dir():
        return HashWithSource(value=model_hash(path), source=model_hash_full_source(path))
    digest = checkpoint_hash(path)
    return HashWithSource(
        value=digest,
        source={"version": CHECKPOINT_HASH_VERSION, "byte_hash": digest},
    )


def run_hashes_for(
    cfg: RootConfig,
    *,
    command: CommandName = "infer",
    checkpoint: Path | None = None,
    dataset_hash_value: str | None = None,
    prepared_dataset_hash_value: str | None = None,
    class_mapping: dict[int, str] | None = None,
    trained_preprocessing_hash: str | None = None,
) -> RunHashes:
    # Same source and same version as the trained hash (D3) — only the slicing it is
    # built from differs. ``cfg.slicing`` now holds the runtime geometry, so this is
    # the effective value; the trained one comes from the contract. With no contract
    # to hand (callers without a checkpoint) the two coincide by definition.
    effective = preprocessing_hash(cfg.slicing)
    return RunHashes(
        config_hash=config_hash(cfg, command),
        model_config_hash=model_config_hash(cfg.model),
        checkpoint_hash=_model_artifact_hash(checkpoint) if checkpoint else None,
        dataset_hash=dataset_hash_value,
        prepared_dataset_hash=prepared_dataset_hash_value,
        target_schema_hash=target_schema_hash(cfg),
        class_mapping_hash=(
            class_mapping_hash(class_mapping) if class_mapping is not None else None
        ),
        preprocessing_hash=trained_preprocessing_hash or effective,
        effective_preprocessing_hash=effective,
    )


def trained_preprocessing_of(
    contract: "InferenceContract | None",
) -> HashWithSource | None:
    """The checkpoint's own preprocessing hash paired with its stored source."""
    if contract is None:
        return None
    return HashWithSource(
        value=contract.hashes["preprocessing_hash"],
        source=contract.hash_sources["preprocessing_source"],
    )


def _level_scales(plan: FramePlan) -> tuple[float, ...]:
    """Each planned level's linear scale against full resolution."""
    full_w = plan.fullres_wh[0]
    # rounded so two stacks that agree to within float noise still compare equal
    return tuple(round(level.width / full_w, 6) for level in plan.levels)


class PyramidDivergenceWarner:
    """Warns once per command when the runtime pyramid differs from the trained one.

    Compared on planned level *scales* rather than on policy fields: two different
    policies can plan the same stack, and one policy plans different stacks on
    differently-sized frames. So the trained policy is re-planned against the same
    frame the runtime policy just planned, and the two ordered stacks are compared.

    Any difference warns. Partial overlap is not a reason to stay quiet — a stack
    can share several scales and still be materially different, and the shared
    levels say nothing about the ones that differ. ``1.0/2.0`` and ``0.5/2.0``
    share three scales while the first carries a full-resolution level the second
    has no equivalent for. This never refuses: re-slicing is a question the
    operator is entitled to ask, and the warning only states what changed.
    """

    def __init__(self, cfg: RootConfig, contract: "InferenceContract | None") -> None:
        self._cfg = cfg
        self._contract = contract
        self._checked = contract is None

    def check(self, plan: FramePlan) -> None:
        if self._checked:
            return
        self._checked = True  # once per command, not once per frame
        from sati.config_schemas import SlicingConfig

        trained_slicing = SlicingConfig.model_validate(self._contract.slicing)
        runtime = _level_scales(plan)
        trained = _level_scales(plan_frame(plan.fullres_wh, trained_slicing))
        if runtime == trained:
            return
        warnings.warn(
            f"runtime level stack {runtime} differs from training stack {trained}",
            stacklevel=2,
        )


def warn_on_pyramid_divergence(
    cfg: RootConfig,
    contract: "InferenceContract | None",
) -> PyramidDivergenceWarner:
    """A once-per-command divergence warner, armed for the first frame planned."""
    return PyramidDivergenceWarner(cfg, contract)


def infer_frame(
    fullframe_id: str,
    pixels: np.ndarray,
    cfg: RootConfig,
    backend: Backend,
) -> FrameInference:
    """One frame through slice → predict → recombine. Pixels stay in memory."""
    fullres_wh = (pixels.shape[1], pixels.shape[0])
    plan = plan_frame(fullres_wh, cfg.slicing)
    pyramid = build_level_pyramid(pixels, plan.levels)

    predictions: list[SlicePrediction] = []
    batch = max(
        1,
        cfg.prediction.batch if cfg.prediction.batch is not None else cfg.training.batch,
    )
    predict_device = cfg.prediction.device
    specs = list(plan.slices)
    for start in range(0, len(specs), batch):
        chunk = specs[start : start + batch]
        emitted = [emit_slice(s, pyramid) for s in chunk]
        predict_kwargs: dict[str, Any] = {
            "imgsz": cfg.model.imgsz,
            "confidence_threshold": cfg.prediction.confidence_threshold,
            "iou": cfg.prediction.iou,
            "agnostic_nms": cfg.prediction.agnostic_nms,
        }
        if predict_device is not None and predict_device != "auto":
            predict_kwargs["device"] = predict_device
        per_slice = backend.predict(emitted, **predict_kwargs)
        if len(per_slice) != len(chunk):
            raise ValueError(
                f"backend.predict returned {len(per_slice)} result(s) for a batch of {len(chunk)} slice(s)"
            )
        for spec, detections in zip(chunk, per_slice, strict=True):
            predictions.extend(
                SlicePrediction(
                    slice_id=spec.slice_id,
                    level=spec.level,
                    bbox_slice_xyxy=det.bbox_xyxy,
                    score=det.score,
                    class_id=det.class_id,
                )
                for det in detections
            )

    level_detections, final_detections = recombine(
        predictions,
        plan,
        cfg.recombination,
        confidence_threshold=cfg.prediction.confidence_threshold,
    )
    return FrameInference(
        fullframe_id=fullframe_id,
        fullres_wh=fullres_wh,
        plan=plan,
        slice_predictions=tuple(predictions),
        level_detections=level_detections,
        final_detections=final_detections,
        pyramid=pyramid,
    )


def rows_for_frame(
    inference: FrameInference,
    *,
    cfg: RootConfig,
    hashes: RunHashes,
    dataset_split: str,
    source_uri: str,
    sweep_id: str | None = None,
    sweep_hash: str | None = None,
) -> list[dict]:
    """``validation_results`` rows for one frame, ready for ``build_table``."""
    base = {
        "fullframe_id": inference.fullframe_id,
        "dataset_split": dataset_split,
        "run_id": cfg.runtime.run_id,
        "sweep_id": sweep_id,
        "sweep_hash": sweep_hash,
        "schema_version": SCHEMA_VERSION,
        "config_hash": hashes.config_hash,
        "model_config_hash": hashes.model_config_hash,
        "checkpoint_hash": hashes.checkpoint_hash,
        "dataset_hash": hashes.dataset_hash,
        "prepared_dataset_hash": hashes.prepared_dataset_hash,
        "target_schema_hash": hashes.target_schema_hash,
        "class_mapping_hash": hashes.class_mapping_hash,
        "preprocessing_hash": hashes.preprocessing_hash,
        "effective_preprocessing_hash": hashes.effective_preprocessing_hash,
    }
    level_hash = recombination_hash(cfg, "level_merge")
    final_hash = recombination_hash(cfg, "final_merge")
    # the version lives in the scoped hash source, alongside the row scope
    strategy_name = ALGORITHM_NAME

    rows: list[dict] = [
        {
            **base,
            "record_type": "frame_metadata",
            "source_uri": source_uri,
            "fullres_wh": list(inference.fullres_wh),
        }
    ]
    if cfg.results.cache_slice_predictions:
        rows.extend(
            {
                **base,
                "record_type": "slice_prediction",
                "level": p.level,
                "slice_id": p.slice_id,
                "bbox_slice_xyxy": list(p.bbox_slice_xyxy),
                "score": p.score,
                "class_id": p.class_id,
            }
            for p in inference.slice_predictions
        )
    rows.extend(
        {
            **base,
            "record_type": "level_merge",
            "level": d.level,
            "bbox_level_xyxy": list(d.bbox_level_xyxy),
            "score": d.score,
            "class_id": d.class_id,
            "source_slice_ids": list(d.source_slice_ids),
            "merged_class_ids": list(d.merged_class_ids),
            "merge_strategy_name": strategy_name,
            "recombination_hash": level_hash,
        }
        for d in inference.level_detections
    )
    rows.extend(
        {
            **base,
            "record_type": "final_merge",
            "bbox_fullres_xyxy": list(d.bbox_fullres_xyxy),
            "score": d.score,
            "class_id": d.class_id,
            "source_levels": list(d.source_levels),
            "merged_class_ids": list(d.merged_class_ids),
            "merge_strategy_name": strategy_name,
            "recombination_hash": final_hash,
        }
        for d in inference.final_detections
    )
    return rows


def _discover_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        images = sorted(
            p for p in source.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES
        )
        if images:
            _reject_stem_collisions(images)
            return images
    raise IngestError(f"no input imagery at {source}")


def _reject_stem_collisions(images: list[Path]) -> None:
    """Refuse two inputs whose stems collide.

    The stem is the ``fullframe_id`` on every results row *and* the artifact
    directory name, so a collision silently merges two frames' rows under one ID
    and lets one frame's overlays overwrite the other's. Discovery is
    non-recursive, so the only reachable case is two files in one directory
    differing solely by extension (``a.tif`` and ``a.png``) — narrow enough to
    refuse outright rather than mangle either identifier.
    """
    seen: dict[str, Path] = {}
    for path in images:
        first = seen.setdefault(path.stem, path)
        if first is not path:
            raise IngestError(
                f"input imagery has colliding stems: {first.name} and {path.name} "
                f"both become fullframe_id {path.stem!r}"
            )


_SPLIT_TO_YOLO_KEY = {"training": "train", "validation": "val", "holdout": "test"}


def _normalized_class_mapping(
    class_mapping: Mapping[int, str] | Mapping[str, str] | None,
    observed_class_ids: Sequence[int],
) -> dict[int, str]:
    out: dict[int, str] = {}
    if class_mapping:
        for k, v in class_mapping.items():
            out[int(k)] = str(v)
    for cid in sorted(set(observed_class_ids)):
        if cid not in out:
            out[cid] = f"class-{cid}"
    return out


def export_predictions_coco(
    rows: Sequence[Mapping[str, Any]],
    class_mapping: Mapping[int, str] | Mapping[str, str] | None,
    out_dir: Path,
) -> Path:
    """Export full-resolution ``final_merge`` predictions as full-shape COCO JSON.

    Reads only ``frame_metadata`` and ``final_merge`` rows. Image ``file_name``
    entries store bare filenames without directory paths (e.g. ``slide.png``),
    and zero-detection frames remain included in ``images``.
    """
    frames = [row for row in rows if row.get("record_type") == "frame_metadata"]
    finals = [row for row in rows if row.get("record_type") == "final_merge"]
    classes = _normalized_class_mapping(
        class_mapping, [int(row["class_id"]) for row in finals]
    )

    frame_to_image_id: dict[str, int] = {}
    images: list[dict[str, Any]] = []
    for image_id, frame in enumerate(frames, start=1):
        fid = str(frame["fullframe_id"])
        frame_to_image_id[fid] = image_id
        source_uri = frame.get("source_uri")
        file_name = Path(str(source_uri)).name if source_uri else f"{fid}.png"
        width, height = int(frame["fullres_wh"][0]), int(frame["fullres_wh"][1])
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
            }
        )

    annotations: list[dict[str, Any]] = []
    for ann_id, det in enumerate(finals, start=1):
        fid = str(det["fullframe_id"])
        if fid not in frame_to_image_id:
            continue
        x1, y1, x2, y2 = (float(v) for v in det["bbox_fullres_xyxy"])
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        ann: dict[str, Any] = {
            "id": ann_id,
            "image_id": frame_to_image_id[fid],
            "category_id": int(det["class_id"]),
            "bbox": [x1, y1, bw, bh],
            "area": bw * bh,
            "iscrowd": 0,
        }
        if det.get("score") is not None:
            ann["score"] = float(det["score"])
        annotations.append(ann)

    categories = [{"id": cid, "name": name} for cid, name in classes.items()]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.json"
    path.write_text(
        json.dumps(
            {"images": images, "annotations": annotations, "categories": categories},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def export_predictions_yolo(
    rows: Sequence[Mapping[str, Any]],
    class_mapping: Mapping[int, str] | Mapping[str, str] | None,
    out_dir: Path,
) -> Path:
    """Export full-resolution ``final_merge`` predictions as a YOLO tree.

    Writes symlinked images, 6-column normalized labels
    (``class_id cx cy w h conf``; 5-column when confidence is absent; empty
    ``.txt`` for zero-detection frames), and ``data.yaml``.
    """
    frames = [row for row in rows if row.get("record_type") == "frame_metadata"]
    finals = [row for row in rows if row.get("record_type") == "final_merge"]
    classes = _normalized_class_mapping(
        class_mapping, [int(row["class_id"]) for row in finals]
    )

    dets_by_frame: dict[str, list[Mapping[str, Any]]] = {}
    for det in finals:
        dets_by_frame.setdefault(str(det["fullframe_id"]), []).append(det)

    out_dir.mkdir(parents=True, exist_ok=True)
    splits_present: set[str] = set()
    for frame in frames:
        fid = str(frame["fullframe_id"])
        split = str(frame.get("dataset_split") or "holdout")
        splits_present.add(split)
        images_dir = out_dir / "images" / split
        labels_dir = out_dir / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        source_uri = frame.get("source_uri")
        if source_uri:
            source = Path(str(source_uri))
            if source.exists():
                link = images_dir / f"{fid}{source.suffix}"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(source.resolve())

        width = float(frame["fullres_wh"][0])
        height = float(frame["fullres_wh"][1])
        lines: list[str] = []
        for det in dets_by_frame.get(fid, []):
            x1, y1, x2, y2 = (float(v) for v in det["bbox_fullres_xyxy"])
            cx = min(1.0, max(0.0, (x1 + x2) / 2.0 / width))
            cy = min(1.0, max(0.0, (y1 + y2) / 2.0 / height))
            bw = min(1.0, max(0.0, (x2 - x1) / width))
            bh = min(1.0, max(0.0, (y2 - y1) / height))
            line = f"{int(det['class_id'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            if det.get("score") is not None:
                line = f"{line} {float(det['score']):.6f}"
            lines.append(line)
        (labels_dir / f"{fid}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )

    spec: dict[str, Any] = {"path": str(out_dir)}
    for split in ("training", "validation", "holdout"):
        if split in splits_present:
            spec[_SPLIT_TO_YOLO_KEY[split]] = f"images/{split}"
    spec["names"] = {cid: name for cid, name in classes.items()}
    (out_dir / "data.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return out_dir


def execute_infer(
    cfg: RootConfig,
    *,
    checkpoint: Path,
    input_path: Path,
    backend: Backend | None = None,
    class_mapping: dict[int, str] | None = None,
    contract: "InferenceContract | None" = None,
    sweep_id: str | None = None,
    sweep_hash: str | None = None,
) -> Path:
    """Sliced inference over explicit ad-hoc imagery and model/checkpoint inputs."""
    backend = backend or UltralyticsBackend()
    backend.load(checkpoint)
    resolved_classes = dict(class_mapping) if class_mapping else {}
    if not resolved_classes and hasattr(backend, "class_names"):
        try:
            resolved_classes = dict(backend.class_names())  # type: ignore[attr-defined]
        except Exception:
            resolved_classes = {}
    trained = trained_preprocessing_of(contract)
    divergence = warn_on_pyramid_divergence(cfg, contract)
    eff_sweep_id = sweep_id if sweep_id is not None else (contract.sweep_id if contract else None)
    eff_sweep_hash = (
        sweep_hash if sweep_hash is not None else (contract.sweep_hash if contract else None)
    )
    hashes = run_hashes_for(
        cfg,
        checkpoint=checkpoint,
        class_mapping=resolved_classes,
        trained_preprocessing_hash=trained.value if trained else None,
    )

    render_overlays = artifacts_enabled(cfg, "infer")
    artifacts_dir = cfg.infer_outputs.artifacts.dir
    render_chips = localisations_enabled(cfg, "infer")
    localisations_dir = cfg.infer_outputs.localisations.dir

    rows: list[dict] = []
    for image_path in _discover_images(input_path):
        pixels = read_image(image_path)  # one frame + stack in memory at a time
        inference = infer_frame(image_path.stem, pixels, cfg, backend)
        divergence.check(inference.plan)
        rows.extend(
            rows_for_frame(
                inference,
                cfg=cfg,
                hashes=hashes,
                dataset_split="holdout",  # new imagery has no split; scored never
                source_uri=str(image_path.resolve()),
                sweep_id=eff_sweep_id,
                sweep_hash=eff_sweep_hash,
            )
        )
        # After recombination, from in-memory state. Rendering feeds nothing
        # downstream, so a frame's rows are already final at this point.
        if render_overlays and artifacts_dir is not None:
            render_frame(
                inference,
                pixels,
                cfg=cfg,
                class_names=resolved_classes,
                artifacts_dir=artifacts_dir,
                pyramid=inference.pyramid,
            )
        if render_chips and localisations_dir is not None:
            render_localisations(
                inference,
                pixels,
                cfg=cfg,
                class_names=resolved_classes,
                localisations_dir=localisations_dir,
            )

    if cfg.infer_outputs.results.dir is None:
        raise IngestError("infer_outputs.results.dir was not resolved")
    out = cfg.infer_outputs.results.dir / "predictions.parquet"
    write_manifest(build_table(VALIDATION_RESULTS_SCHEMA, rows), out)
    write_results_sidecar(
        cfg,
        class_mapping=resolved_classes,
        checkpoint=checkpoint,
        directory=out.parent,
        trained_preprocessing=trained,
        sweep_id=eff_sweep_id,
        sweep_hash=eff_sweep_hash,
    )
    if cfg.infer_outputs.coco.enabled and cfg.infer_outputs.coco.dir is not None:
        export_predictions_coco(rows, resolved_classes, cfg.infer_outputs.coco.dir)
    if cfg.infer_outputs.yolo.enabled and cfg.infer_outputs.yolo.dir is not None:
        export_predictions_yolo(rows, resolved_classes, cfg.infer_outputs.yolo.dir)
    return out


def write_results_sidecar(
    cfg: RootConfig,
    *,
    class_mapping: dict[int, str] | dict[str, str],
    checkpoint: Path,
    directory: Path,
    command: CommandName = "infer",
    extra_hashes: dict[str, HashWithSource] | None = None,
    trained_preprocessing: HashWithSource | None = None,
    sweep_id: str | None = None,
    sweep_hash: str | None = None,
) -> Path:
    """§4.5 sidecar for a results table: class map + each hash paired with its
    verifiable source. Infer passes the checkpoint contract's class mapping
    (falling back to ``{}`` only when invoked without a contract); eval over a
    prepared split passes the prepared manifest's.

    ``trained_preprocessing`` is the checkpoint contract's own preprocessing hash
    and source. ``cfg.slicing`` holds the *runtime* pyramid, which may have been
    re-sliced, so the effective hash is derived from it and the trained one must be
    supplied rather than recomputed. Omitted, the two coincide.
    """
    effective_preprocessing = HashWithSource(
        value=preprocessing_hash(cfg.slicing),
        source=preprocessing_hash_full_source(cfg.slicing),
    )
    return write_metadata_sidecar(
        ManifestMetadata(
            schema_version=SCHEMA_VERSION,
            class_mapping={str(key): value for key, value in class_mapping.items()},
            sweep_id=sweep_id,
            sweep_hash=sweep_hash,
            hashes={
                "config_hash": HashWithSource(
                    value=config_hash(cfg, command),
                    source=config_hash_full_source(cfg, command),
                ),
                "model_config_hash": HashWithSource(
                    value=model_config_hash(cfg.model),
                    source=model_config_hash_full_source(cfg.model),
                ),
                "preprocessing_hash": trained_preprocessing or effective_preprocessing,
                "effective_preprocessing_hash": effective_preprocessing,
                "target_schema_hash": HashWithSource(
                    value=target_schema_hash(cfg),
                    source=target_schema_hash_full_source(cfg),
                ),
                "class_mapping_hash": HashWithSource(
                    value=class_mapping_hash(
                        {int(key): value for key, value in class_mapping.items()}
                    ),
                    source=class_mapping_hash_full_source(
                        {int(key): value for key, value in class_mapping.items()}
                    ),
                ),
                "checkpoint_hash": _model_artifact_hash_entry(checkpoint),
                # Both recombination scopes. These vary by *row type*, not by row,
                # and are constant for the run — so pairing each with its source
                # here is what makes the value stamped on a merge row
                # independently verifiable, as §4.7 requires of every hash in the
                # family. Without them the row value cannot be recomputed.
                **{
                    f"recombination_hash_{scope}": HashWithSource(
                        value=recombination_hash(cfg, scope),
                        source=recombination_hash_full_source(cfg, scope),
                    )
                    for scope in ("level_merge", "final_merge")
                },
                **(extra_hashes or {}),
            },
        ),
        directory,
    )

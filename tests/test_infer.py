"""Sliced inference engine and results rows (DESIGN-DOC-v1 §9, §4.5)."""

import cv2
import numpy as np
import pytest

from sati.backends import SliceDetection
from sati.config_loader import compose_and_resolve
from sati.hashing import recombination_hash
from sati.infer import execute_infer, infer_frame, rows_for_frame, run_hashes_for
from sati.io import IngestError
from sati.manifests import VALIDATION_RESULTS_SCHEMA, read_manifest
from sati.tiling import plan_frame


def _cfg(tmp_path, overrides=()):
    return compose_and_resolve(
        [
            f"data.source.uri={tmp_path}/unused.json",
            "model.num_classes=2",
            "slicing.nominal_slice_size=128",
            f"output_root={tmp_path}",
            "infer_outputs.dir=run",
            "infer_outputs.dir_template=null",
            *overrides,
        ],
        command="infer",
        base_dir=tmp_path,
    )


class EchoBackend:
    """Reports one fixed detection in every slice it is shown."""

    def __init__(self, box=(10.0, 10.0, 60.0, 60.0), score=0.9, class_id=1):
        self.det = SliceDetection(bbox_xyxy=box, score=score, class_id=class_id)
        self.loaded = None
        self.batches = []
        self.nms_kwargs = []  # what SATI passed for per-slice NMS, per batch
        self.conf = []

    def train(self, data_yaml, cfg, *, resume_from=None):
        raise NotImplementedError

    def load(self, model_ref):
        self.loaded = model_ref

    def predict(self, slices, *, imgsz, confidence_threshold, iou, agnostic_nms):
        self.batches.append(len(slices))
        self.nms_kwargs.append({"iou": iou, "agnostic_nms": agnostic_nms})
        self.conf.append(confidence_threshold)
        return [[self.det] for _ in slices]


def test_infer_frame_full_pipeline(tmp_path):
    cfg = _cfg(tmp_path)
    pixels = np.zeros((200, 300, 3), np.uint8)
    backend = EchoBackend()
    result = infer_frame("f1", pixels, cfg, backend)
    plan = plan_frame((300, 200), cfg.slicing)
    assert len(result.slice_predictions) == len(plan.slices)  # one det per slice
    assert result.final_detections  # recombined output exists
    for det in result.final_detections:
        x1, y1, x2, y2 = det.bbox_fullres_xyxy
        assert 0 <= x1 < x2 <= 300 and 0 <= y1 < y2 <= 200  # full-res coords


def test_infer_frame_batching(tmp_path):
    cfg = _cfg(tmp_path, ["training.batch=2"])
    backend = EchoBackend()
    infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, backend)
    assert all(b <= 2 for b in backend.batches)
    assert sum(backend.batches) == len(plan_frame((300, 200), cfg.slicing).slices)


def test_rows_for_frame_record_types_and_provenance(tmp_path):
    cfg = _cfg(tmp_path)
    backend = EchoBackend()
    inference = infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, backend)
    hashes = run_hashes_for(cfg)
    rows = rows_for_frame(
        inference, cfg=cfg, hashes=hashes, dataset_split="validation", source_uri="x.png"
    )
    by_type = {}
    for row in rows:
        by_type.setdefault(row["record_type"], []).append(row)
    # slice_prediction off by default
    assert set(by_type) == {"frame_metadata", "level_merge", "final_merge"}
    (meta,) = by_type["frame_metadata"]
    assert meta["fullres_wh"] == [300, 200]
    for row in by_type["level_merge"]:
        assert row["recombination_hash"] == recombination_hash(cfg, "level_merge")
        assert row["merge_strategy_name"] == "covis_fusion"
        assert row["merged_class_ids"] and row["merged_class_ids"][0] == row["class_id"]
    for row in by_type["final_merge"]:
        assert row["recombination_hash"] == recombination_hash(cfg, "final_merge")
        assert row["merge_strategy_name"] == "covis_fusion"
        assert row["source_levels"]
        assert row["merged_class_ids"] and row["merged_class_ids"][0] == row["class_id"]
    # merge rows always carry the absorbed-class list; a frame_metadata row omits
    # the key entirely, which build_table turns into the typed null
    for row in by_type["frame_metadata"]:
        assert row.get("merged_class_ids") is None
    assert all(r["config_hash"] == hashes.config_hash for r in rows)
    assert all(r["run_id"] == cfg.runtime.run_id for r in rows)


def test_cache_slice_predictions_toggle(tmp_path):
    cfg = _cfg(tmp_path, ["results.cache_slice_predictions=true"])
    backend = EchoBackend()
    inference = infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, backend)
    rows = rows_for_frame(
        inference, cfg=cfg, hashes=run_hashes_for(cfg), dataset_split="holdout", source_uri="x"
    )
    kinds = {r["record_type"] for r in rows}
    assert "slice_prediction" in kinds
    n_sp = sum(1 for r in rows if r["record_type"] == "slice_prediction")
    assert n_sp == len(inference.slice_predictions)


def test_execute_infer_end_to_end(tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for name in ("a", "b"):
        cv2.imwrite(str(imgs / f"{name}.png"), np.zeros((150, 250, 3), np.uint8))
    # Rendering off: this test is about the results table and its sidecar, and
    # overlays are an optional extra that must not gate the core path (D7).
    cfg = _cfg(tmp_path, ["rendering.enabled=false"])
    backend = EchoBackend()
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"checkpoint")
    out = execute_infer(
        cfg,
        checkpoint=checkpoint,
        input_path=imgs,
        backend=backend,
        class_mapping={0: "a", 1: "b"},
    )
    assert backend.loaded == checkpoint
    table = read_manifest(out, VALIDATION_RESULTS_SCHEMA)
    frames = {r["fullframe_id"] for r in table.to_pylist()}
    assert frames == {"a", "b"}
    metas = [r for r in table.to_pylist() if r["record_type"] == "frame_metadata"]
    assert len(metas) == 2 and all(r["source_uri"].endswith(".png") for r in metas)
    # §4.5 sidecar exists and re-verifies
    from sati.manifests import read_metadata_sidecar, verify_metadata_hashes

    meta = read_metadata_sidecar(out.parent)
    assert all(verify_metadata_hashes(meta).values())


def test_execute_infer_requires_imagery(tmp_path):
    (tmp_path / "imgs").mkdir()
    cfg = _cfg(tmp_path)
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"checkpoint")
    with pytest.raises(IngestError, match="no input imagery"):
        execute_infer(
            cfg,
            checkpoint=checkpoint,
            input_path=tmp_path / "missing",
            backend=EchoBackend(),
        )


def test_execute_infer_writes_the_overlay_tree_per_frame(tmp_path):
    """Overlays land beside results, one tree per frame, without touching rows."""
    pytest.importorskip("coconut_crab", reason="needs the render extra")
    from sati.render import FULLFRAME_SUBDIR

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for name in ("a", "b"):
        cv2.imwrite(str(imgs / f"{name}.png"), np.zeros((150, 250, 3), np.uint8))
    cfg = _cfg(tmp_path, ["infer_outputs.artifacts.enabled=true"])
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"checkpoint")
    out = execute_infer(
        cfg,
        checkpoint=checkpoint,
        input_path=imgs,
        backend=EchoBackend(),
        class_mapping={0: "a", 1: "b"},
    )
    artifacts = cfg.infer_outputs.artifacts.dir
    assert artifacts is not None and artifacts.is_dir()
    # keyed by image stem, one `fullframes/` tree each, 2N + 3 files
    assert {p.name for p in artifacts.iterdir()} == {"a", "b"}
    for stem in ("a", "b"):
        files = {p.name for p in (artifacts / stem / FULLFRAME_SUBDIR).iterdir()}
        levels = len(plan_frame((250, 150), cfg.slicing).levels)
        assert len(files) == 2 * levels + 3
        assert {"final.jpg", "levels-stacked.jpg", "raw-levels-stacked.jpg"} <= files
    # and the results table is untouched by any of it
    table = read_manifest(out, VALIDATION_RESULTS_SCHEMA)
    assert {r["fullframe_id"] for r in table.to_pylist()} == {"a", "b"}


def test_colliding_input_stems_are_refused(tmp_path):
    """The stem is both the fullframe_id and the artifact directory name.

    Two inputs sharing a stem would silently merge two frames' rows under one ID
    and let one frame's overlays overwrite the other's, so discovery refuses it
    rather than mangle either identifier.
    """
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for suffix in (".png", ".tif"):
        cv2.imwrite(str(imgs / f"same{suffix}"), np.zeros((40, 60, 3), np.uint8))
    cfg = _cfg(tmp_path, ["rendering.enabled=false"])
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"checkpoint")
    with pytest.raises(IngestError, match="colliding stems"):
        execute_infer(
            cfg, checkpoint=checkpoint, input_path=imgs, backend=EchoBackend()
        )


def test_prediction_nms_params_reach_the_backend(tmp_path):
    """SATI supplies per-slice NMS rather than letting the library default (4.3)."""
    cfg = _cfg(tmp_path, ["prediction.iou=0.35", "prediction.agnostic_nms=true"])
    backend = EchoBackend()
    infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, backend)
    assert backend.nms_kwargs
    assert all(k == {"iou": 0.35, "agnostic_nms": True} for k in backend.nms_kwargs)


def test_prediction_defaults_mirror_the_library(tmp_path):
    """Defaults reproduce Ultralytics' own values, so adopting the block is a no-op.

    Detections are identical to what the pre-change code path produced, because
    that path relied on exactly these values implicitly (design D4).
    """
    cfg = _cfg(tmp_path)
    assert (cfg.prediction.iou, cfg.prediction.agnostic_nms) == (0.7, False)
    backend = EchoBackend()
    result = infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, backend)
    assert all(k == {"iou": 0.7, "agnostic_nms": False} for k in backend.nms_kwargs)
    assert result.final_detections  # pipeline still produces output unchanged


BYPASS = ["recombination.intra_level.enable_merge=false", "recombination.cross_level.enable_merge=false"]


def test_backend_receives_the_prediction_policy_whatever_fusion_does(tmp_path):
    pixels = np.zeros((200, 300, 3), np.uint8)
    policy = ["prediction.confidence_threshold=0.3", "prediction.iou=0.4", "prediction.agnostic_nms=true"]
    fused, bypassed = EchoBackend(), EchoBackend()
    infer_frame("f1", pixels, _cfg(tmp_path, policy), fused)
    infer_frame("f1", pixels, _cfg(tmp_path, [*policy, *BYPASS]), bypassed)
    assert fused.conf == bypassed.conf and set(fused.conf) == {0.3}
    assert fused.nms_kwargs == bypassed.nms_kwargs
    assert fused.nms_kwargs[0] == {"iou": 0.4, "agnostic_nms": True}


def test_bypassed_stages_emit_lifted_rows_with_provenance(tmp_path):
    cfg = _cfg(tmp_path, BYPASS)
    inference = infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, EchoBackend())
    rows = rows_for_frame(
        inference, cfg=cfg, hashes=run_hashes_for(cfg), dataset_split="holdout", source_uri="x"
    )
    levels = [r for r in rows if r["record_type"] == "level_merge"]
    finals = [r for r in rows if r["record_type"] == "final_merge"]
    assert len(levels) == len(inference.slice_predictions) == len(finals)
    plan = inference.plan
    for pred, level_row, final_row in zip(inference.slice_predictions, levels, finals):
        spec = next(s for s in plan.slices if s.slice_id == pred.slice_id)
        lvl_box = spec.affine_slice_to_level.apply_box(pred.bbox_slice_xyxy)
        full_box = spec.affine_slice_to_fullres.apply_box(pred.bbox_slice_xyxy)
        assert level_row["source_slice_ids"] == [pred.slice_id]
        assert level_row["bbox_level_xyxy"] == pytest.approx(list(lvl_box))
        assert final_row["source_levels"] == [pred.level]
        assert final_row["bbox_fullres_xyxy"] == pytest.approx(list(full_box))
        assert final_row["merged_class_ids"] == [pred.class_id]


def test_results_parquet_column_layout_is_unchanged():
    assert VALIDATION_RESULTS_SCHEMA.names == [
        "record_type", "fullframe_id", "dataset_split", "run_id", "sweep_id", "sweep_hash",
        "schema_version",
        "level", "slice_id", "bbox_slice_xyxy", "bbox_level_xyxy", "bbox_fullres_xyxy",
        "score", "class_id", "source_slice_ids", "source_levels", "merged_class_ids",
        "merge_strategy_name", "recombination_hash", "source_uri", "fullres_wh",
        "config_hash", "model_config_hash", "checkpoint_hash", "dataset_hash",
        "prepared_dataset_hash", "target_schema_hash", "class_mapping_hash",
        "preprocessing_hash", "effective_preprocessing_hash",
    ]


def test_execute_infer_bypass_is_inspectable(tmp_path):
    from sati.inspect import summarize_results

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "a.png"), np.zeros((150, 250, 3), np.uint8))
    cfg = _cfg(tmp_path, ["rendering.enabled=false", *BYPASS])
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"checkpoint")
    out = execute_infer(cfg, checkpoint=checkpoint, input_path=imgs, backend=EchoBackend())
    summary = summarize_results(out.parent)
    assert summary["merge_strategies"] == ["covis_fusion"]
    assert summary["record_types"]["level_merge"] == summary["record_types"]["final_merge"]
    assert all(summary["hash_verification"].values())


def test_infer_frame_rejects_backend_batch_cardinality_mismatch(tmp_path):
    class ShortBackend(EchoBackend):
        def predict(self, slices, **kwargs):
            results = super().predict(slices, **kwargs)
            return results[:-1]

    cfg = _cfg(tmp_path, ["training.batch=4"])
    with pytest.raises(ValueError, match="returned .* for a batch of"):
        infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, ShortBackend())


def test_prediction_batch_and_device_reach_backend(tmp_path):
    class DeviceAwareBackend(EchoBackend):
        def __init__(self):
            super().__init__()
            self.devices = []

        def predict(self, slices, *, imgsz, confidence_threshold, iou, agnostic_nms, device=None):
            self.devices.append(device)
            return super().predict(
                slices,
                imgsz=imgsz,
                confidence_threshold=confidence_threshold,
                iou=iou,
                agnostic_nms=agnostic_nms,
            )

    cfg = _cfg(tmp_path, ["training.batch=16", "prediction.batch=2", "prediction.device=cpu"])
    backend = DeviceAwareBackend()
    infer_frame("f1", np.zeros((200, 300, 3), np.uint8), cfg, backend)
    assert all(b <= 2 for b in backend.batches)
    assert backend.devices and all(d == "cpu" for d in backend.devices)


def test_export_predictions_coco_and_yolo_with_zero_det_frame_and_roundtrip(tmp_path):
    import json
    import yaml

    from sati.io import ingest_coco, ingest_yolo

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "has_det.png"), np.zeros((150, 250, 3), np.uint8))
    cv2.imwrite(str(imgs / "empty.png"), np.zeros((150, 250, 3), np.uint8))

    class SelectiveBackend(EchoBackend):
        """Detects on the first image, returns nothing on the second."""

        def __init__(self):
            super().__init__(box=(10.0, 20.0, 70.0, 80.0), score=0.87, class_id=1)
            self.call_idx = 0

        def predict(self, slices, *, imgsz, confidence_threshold, iou, agnostic_nms):
            self.call_idx += 1
            if self.call_idx > 1:
                return [[] for _ in slices]
            return super().predict(
                slices,
                imgsz=imgsz,
                confidence_threshold=confidence_threshold,
                iou=iou,
                agnostic_nms=agnostic_nms,
            )

    cfg = _cfg(
        tmp_path,
        [
            "infer_outputs.coco.enabled=true",
            "infer_outputs.yolo.enabled=true",
            "infer_outputs.localisations.enabled=true",
            "rendering.localisations.padding=0.2",
        ],
    )
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"checkpoint")
    out = execute_infer(
        cfg,
        checkpoint=checkpoint,
        input_path=imgs,
        backend=SelectiveBackend(),
        class_mapping={0: "denticle", 1: "tooth"},
    )
    assert out.is_file()

    # 1. COCO full dataset JSON: bare filenames, 1-based ids, score included, zero-det frame present
    coco_path = cfg.infer_outputs.coco.dir / "predictions.json"
    assert coco_path.is_file()
    coco = json.loads(coco_path.read_text())
    assert set(coco) == {"images", "annotations", "categories"}
    assert [im["file_name"] for im in coco["images"]] == ["empty.png", "has_det.png"]
    assert all("/" not in im["file_name"] and "\\" not in im["file_name"] for im in coco["images"])
    assert [im["id"] for im in coco["images"]] == [1, 2]
    assert coco["categories"] == [{"id": 0, "name": "denticle"}, {"id": 1, "name": "tooth"}]
    assert coco["annotations"]
    for ann in coco["annotations"]:
        assert ann["image_id"] == 1  # sorted discovery: empty.png is first -> gets detections
        assert ann["category_id"] == 1
        assert ann["iscrowd"] == 0
        assert ann["score"] == pytest.approx(0.87)
        x, y, w, h = ann["bbox"]
        assert w > 0 and h > 0 and ann["area"] == pytest.approx(w * h)
    # Round-trips through sati.io.ingest_coco with image_root=imgs
    reingested_coco = ingest_coco(coco_path, image_root=imgs)
    assert len(reingested_coco.frames) == 2
    assert len(reingested_coco.annotations) == len(coco["annotations"])

    # 2. YOLO prediction tree: 6-col labels with confidence, empty .txt for zero-det, symlinks, data.yaml
    yolo_dir = cfg.infer_outputs.yolo.dir
    assert (yolo_dir / "data.yaml").is_file()
    spec = yaml.safe_load((yolo_dir / "data.yaml").read_text())
    assert spec["names"] == {0: "denticle", 1: "tooth"}
    assert spec["test"] == "images/holdout"
    assert (yolo_dir / "images" / "holdout" / "empty.png").is_symlink()
    assert (yolo_dir / "images" / "holdout" / "has_det.png").is_symlink()
    det_lines = (yolo_dir / "labels" / "holdout" / "empty.txt").read_text().splitlines()
    empty_lines = (yolo_dir / "labels" / "holdout" / "has_det.txt").read_text().splitlines()
    assert len(det_lines) == len(coco["annotations"])
    assert empty_lines == []
    for line in det_lines:
        parts = line.split()
        assert len(parts) == 6
        assert int(parts[0]) == 1
        assert float(parts[5]) == pytest.approx(0.87, abs=1e-5)
    # Round-trips through sati.io.ingest_yolo (ignores 6th confidence column)
    reingested_yolo = ingest_yolo(yolo_dir)
    assert len(reingested_yolo.frames) == 2
    assert len(reingested_yolo.annotations) == len(det_lines)

    # 3. ROI localisations chips written only for frame with detections
    loc_dir = cfg.infer_outputs.localisations.dir
    assert (loc_dir / "empty").is_dir()
    assert len(list((loc_dir / "empty").glob("*.png"))) == len(det_lines)
    assert not (loc_dir / "has_det").exists()

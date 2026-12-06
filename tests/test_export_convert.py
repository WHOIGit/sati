"""Portable export and no-slicing conversion contracts."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from sati.checkpoints import build_inference_contract
from sati.config_loader import compose_and_resolve
from sati.convert import execute_convert
from sati.export import execute_export
from sati.hashing import HASH_REGISTRY, hash_source, model_hash
from sati.io import IngestError
from sati.manifests import ANNOTATIONS_SCHEMA, FULLFRAMES_SCHEMA, read_manifest


def _cfg(tmp_path, *, command="export", overrides=()):
    output_overrides = (
        [f"output_root={tmp_path}", "export_outputs.dir=export", "export_outputs.dir_template=null"]
        if command == "export"
        else [
            f"output_root={tmp_path}",
            "prepare_outputs.dir=convert",
            "prepare_outputs.dir_template=null",
        ]
    )
    return compose_and_resolve(
        [
            f"data.source.uri={tmp_path}/anns.json",
            "model.num_classes=2",
            *output_overrides,
            *overrides,
        ],
        command=command,
        base_dir=tmp_path,
    )


class ExportBackend:
    def export(self, checkpoint, *, fmt, imgsz):
        artifact = Path(checkpoint).with_suffix(f".{fmt}")
        artifact.write_bytes(b"exported-" + fmt.encode())
        return artifact


def test_execute_export_and_portable_sidecar(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    sibling = checkpoint.with_suffix(".onnx")
    sibling.write_bytes(b"existing")
    cfg = _cfg(tmp_path)
    contract = build_inference_contract(cfg, class_mapping={0: "ring", 1: "spiral"})
    artifact, sidecar = execute_export(
        cfg,
        checkpoint=checkpoint,
        fmt="onnx",
        backend=ExportBackend(),
        contract=contract,
    )
    assert sibling.read_bytes() == b"existing"
    assert artifact.read_bytes() == b"exported-onnx"
    assert artifact.parent == cfg.export_outputs.models.dir
    spec = yaml.safe_load(sidecar.read_text())
    assert spec["class_mapping"] == {"0": "ring", "1": "spiral"}
    assert spec["export"]["format"] == "onnx"
    assert spec["export"]["checkpoint_hash"].startswith("sha256:")
    assert spec["export"]["model_hash"].startswith("sha256:")


def test_directory_export_and_registered_hash(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    cfg = _cfg(tmp_path)
    contract = build_inference_contract(cfg, class_mapping={0: "ring", 1: "spiral"})

    class DirectoryBackend:
        def export(self, checkpoint, *, fmt, imgsz):
            root = Path(checkpoint).parent / "best_openvino_model"
            (root / "nested").mkdir(parents=True)
            (root / "model.xml").write_bytes(b"model structure")
            (root / "nested" / "model.bin").write_bytes(b"model weights")
            return root

    artifact, sidecar = execute_export(
        cfg, checkpoint=checkpoint, fmt="openvino", backend=DirectoryBackend(), contract=contract
    )
    assert artifact.is_dir()
    assert (artifact / "nested" / "model.bin").read_bytes() == b"model weights"
    spec = yaml.safe_load(sidecar.read_text())
    assert spec["export"]["artifact"] == artifact.name
    result = HASH_REGISTRY.compute(
        {"config": cfg, "command": "export", "model": artifact},
        only=("model_hash",),
        input_reading=True,
    )
    entry = result.entries["model_hash"]
    assert entry.value == spec["export"]["model_hash"] == model_hash(artifact)
    assert hash_source(entry.source) == entry.value
    assert entry.version == "2"


def _tiny_coco(tmp_path):
    cv2.imwrite(str(tmp_path / "image.png"), np.zeros((50, 80, 3), np.uint8))
    (tmp_path / "anns.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "image.png", "width": 80, "height": 50}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [10, 10, 20, 15],
                    }
                ],
                "categories": [{"id": 1, "name": "ring"}],
            }
        )
    )


def test_convert_coco_manifests_and_yolo(tmp_path):
    _tiny_coco(tmp_path)
    to_manifests = _cfg(tmp_path, command="convert")
    manifests = execute_convert(to_manifests, to="manifests")
    assert (manifests / "fullframes.parquet").is_file()
    assert not (to_manifests.prepare_outputs.dir / "yolo" / "images").exists()

    to_yolo = _cfg(
        tmp_path,
        command="convert",
        overrides=[
            f"data.source.uri={to_manifests.prepare_outputs.dir}",
            "prepare_outputs.dir=yolo-convert",
            "prepare_outputs.dir_template=null",
        ],
    )
    yolo = execute_convert(to_yolo, to="yolo")
    spec = yaml.safe_load((yolo / "data.yaml").read_text())
    assert spec["names"] == {0: "ring"}
    assert list((yolo / "labels" / "training").glob("*.txt"))


def test_convert_unknown_target(tmp_path):
    _tiny_coco(tmp_path)
    with pytest.raises(IngestError, match="unknown convert target"):
        execute_convert(_cfg(tmp_path, command="convert"), to="bad")


def test_convert_to_manifests_respects_split_file(tmp_path):
    for i in (1, 2, 3):
        cv2.imwrite(str(tmp_path / f"img{i}.png"), np.zeros((50, 80, 3), np.uint8))
    (tmp_path / "anns.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": i, "file_name": f"img{i}.png", "width": 80, "height": 50}
                    for i in (1, 2, 3)
                ],
                "annotations": [
                    {
                        "id": 10 + i,
                        "image_id": i,
                        "category_id": 1,
                        "bbox": [10, 10, 20, 15],
                    }
                    for i in (1, 2, 3)
                ],
                "categories": [{"id": 1, "name": "ring"}],
            }
        )
    )
    splits = tmp_path / "splits.toml"
    splits.write_text('training = ["1"]\nvalidation = ["img2.png"]\n')

    cfg = _cfg(
        tmp_path,
        command="convert",
        overrides=[f"data.source.split_file={splits}"],
    )
    with pytest.warns(UserWarning, match="'3' absent from split file"):
        manifests = execute_convert(cfg, to="manifests")

    fullframes = read_manifest(manifests / "fullframes.parquet", FULLFRAMES_SCHEMA).to_pylist()
    annotations = read_manifest(manifests / "annotations.parquet", ANNOTATIONS_SCHEMA).to_pylist()
    assert {r["fullframe_id"]: r["dataset_split"] for r in fullframes} == {
        "1": "training",
        "2": "validation",
    }
    assert {r["fullframe_id"] for r in annotations} == {"1", "2"}

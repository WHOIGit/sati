"""Backend arguments, prepared gates, canonical training artifacts, Honbu steps, fork, and CLI."""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from honbu.flow import Manifest, initialize_run, open_run
from typer.testing import CliRunner

from sati.backends import BackendTrainingArtifacts, UltralyticsBackend
from sati.cli import app
from sati.config_loader import compose_and_resolve, resolve_configuration
from sati.hashing import (
    class_mapping_hash,
    class_mapping_hash_full_source,
    prepared_dataset_hash,
    preprocessing_hash,
)
from sati.manifests import (
    SCHEMA_VERSION,
    HashWithSource,
    ManifestMetadata,
    write_metadata_sidecar,
)
from sati.project import SATI_PROJECT
from sati.train import (
    TrainRefusedError,
    check_prepared_gate,
    copy_native_figures,
    execute_train,
    execute_train_run,
    locate_data_yaml,
    normalize_epoch_metrics,
    summarize_training_csv,
)


def _cfg(tmp_path, overrides=()):
    cfg = compose_and_resolve(
        [
            "data.source.uri=unused.json",
            f"data.prepared.uri={tmp_path}/prepared",
            "model.num_classes=2",
            f"output_root={tmp_path}",
            "training_outputs.dir=run",
            "training_outputs.dir_template=null",
            *overrides,
        ],
        command="train",
        base_dir=tmp_path,
    )
    dataset_digest = "sha256:" + "d" * 64
    cfg.data.prepared.dataset_hash = dataset_digest
    cfg.data.prepared.prepared_dataset_hash = prepared_dataset_hash(dataset_digest, cfg.slicing)
    cfg.data.prepared.prepared_dataset_id = "prepared-product"
    return cfg


def _fake_prepared_tree(tmp_path, cfg):
    root = tmp_path / "prepared"
    yolo = root / "yolo"
    yolo.mkdir(parents=True, exist_ok=True)
    dataset_digest = cfg.data.prepared.dataset_hash or ("sha256:" + "d" * 64)
    prepared_digest = cfg.data.prepared.prepared_dataset_hash or prepared_dataset_hash(
        dataset_digest, cfg.slicing
    )
    (yolo / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(yolo),
                "train": "images/training",
                "val": "images/validation",
                "names": {0: "ring", 1: "spiral"},
                "sati_dataset_hash": dataset_digest,
                "sati_prepared_dataset_hash": prepared_digest,
                "sati_preprocessing_hash": preprocessing_hash(cfg.slicing),
            }
        )
    )
    write_metadata_sidecar(
        ManifestMetadata(
            schema_version=SCHEMA_VERSION,
            class_mapping={"0": "ring", "1": "spiral"},
            hashes={
                "class_mapping_hash": HashWithSource(
                    value=class_mapping_hash({0: "ring", 1: "spiral"}),
                    source=class_mapping_hash_full_source({0: "ring", 1: "spiral"}),
                ),
                "dataset_hash": HashWithSource(
                    value=dataset_digest,
                    source={"version": "3", "stub": "dataset"},
                ),
                "prepared_dataset_hash": HashWithSource(
                    value=prepared_digest,
                    source={"version": "2", "stub": "prepared"},
                ),
            },
        ),
        root / "manifests",
    )
    return yolo / "data.yaml"


class FakeBackend:
    def __init__(self, root: Path | None = None):
        self.root = root
        self.calls = []

    def train(self, data_yaml, cfg, *, resume_from=None):
        self.calls.append(("train", data_yaml, resume_from, cfg.model.ultralytics.weights.model_dump()))
        root = self.root or (cfg.training_outputs.backend.dir / "ultralytics")
        weights = root / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        best, last = weights / "best.pt", weights / "last.pt"
        best.write_bytes(b"best")
        last.write_bytes(b"last")
        with (root / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["epoch", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "x"],
            )
            writer.writeheader()
            writer.writerow(
                {"epoch": 0, "metrics/mAP50(B)": 0.5, "metrics/mAP50-95(B)": 0.3, "x": 7}
            )
            writer.writerow(
                {"epoch": 1, "metrics/mAP50(B)": 0.7, "metrics/mAP50-95(B)": 0.45, "x": 8}
            )
        (root / "results.png").write_bytes(b"figure")
        return BackendTrainingArtifacts(root=root, best=best, last=last)

    def load(self, model_ref):
        self.calls.append(("load", model_ref))

    def predict(self, slices, *, imgsz, confidence_threshold, iou=0.7, agnostic_nms=False):
        return [[] for _ in slices]


def _fake_finalize(source, *, role, output_dir, contract):
    output_dir.mkdir(parents=True, exist_ok=True)
    digest = "sha256:" + (role[0] * 64)
    destination = output_dir / f"{role}.{digest[-6:]}.pt"
    shutil.copy2(source, destination)
    return destination, digest


def test_locate_data_yaml_and_prepared_gate(tmp_path):
    cfg = _cfg(tmp_path)
    data_yaml = _fake_prepared_tree(tmp_path, cfg)
    assert locate_data_yaml(cfg) == data_yaml
    check_prepared_gate(data_yaml, cfg)
    cfg.data.prepared.prepared_dataset_hash = "sha256:" + "x" * 64
    with pytest.raises(TrainRefusedError, match="expected.*observed"):
        check_prepared_gate(data_yaml, cfg)


@pytest.mark.parametrize(
    "override",
    ["slicing.min_area_ratio=0.75", "slicing.size_gate_px=32"],
)
def test_prepared_gate_rejects_slicing_target_gate_mismatch_with_explicit_uri(
    tmp_path, override
):
    base_cfg = _cfg(tmp_path)
    data_yaml = _fake_prepared_tree(tmp_path, base_cfg)

    # Resolve with explicit data.prepared.uri so pre_resolve_prepared_identity
    # populates cfg.data.prepared.* directly from manifests/_metadata.json.
    _, mismatched_res, _ = resolve_configuration(
        [
            "data.source.uri=unused.json",
            f"data.prepared.uri={tmp_path}/prepared",
            "model.num_classes=2",
            f"output_root={tmp_path}",
            "training_outputs.dir=run",
            "training_outputs.dir_template=null",
            override,
        ],
        command="train",
        base_dir=tmp_path,
    )
    # Even though cfg.data.prepared.prepared_dataset_hash matches data.yaml,
    # recomputing from cfg.slicing catches the min_area_ratio / size_gate_px drift.
    assert mismatched_res.config.data.prepared.prepared_dataset_hash == (
        base_cfg.data.prepared.prepared_dataset_hash
    )
    with pytest.raises(TrainRefusedError, match="prepared_dataset_hash.*expected.*observed"):
        check_prepared_gate(data_yaml, mismatched_res.config)


def test_summarize_training_csv_zero_map_beats_missing_row(tmp_path):
    csv_path = tmp_path / "results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "metrics/mAP50-95(B)"])
        writer.writeheader()
        writer.writerow({"epoch": 0, "metrics/mAP50-95(B)": ""})
        writer.writerow({"epoch": 1, "metrics/mAP50-95(B)": "0.0"})

    progress, best = summarize_training_csv(csv_path)
    assert progress == {"epoch": 1, "epochs_completed": 2}
    assert best is not None
    assert best["epoch"] == 1
    assert best["metrics"]["validation.map50_95"] == 0.0


def test_training_normalization_helpers(tmp_path):
    native = tmp_path / "backend"
    native.mkdir()
    with (native / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "metrics/mAP50(B)", "extra"])
        writer.writeheader()
        writer.writerow({"epoch": 0, "metrics/mAP50(B)": 0.4, "extra": 9})
    (native / "results.png").write_bytes(b"png")
    metrics = normalize_epoch_metrics(native / "results.csv", tmp_path / "metrics/metrics.csv")
    assert metrics.read_text().splitlines()[0] == (
        "epoch,validation.map50,ultralytics.extra"
    )
    figures = copy_native_figures(native, tmp_path / "figures")
    assert figures == [tmp_path / "figures" / "ultralytics" / "results.png"]


@pytest.mark.parametrize("figures_enabled", [True, False])
def test_execute_train_run_honbu_steps_best_progress_and_artifacts(
    tmp_path, monkeypatch, figures_enabled
):
    cfg_probe = _cfg(
        tmp_path,
        [f"training_outputs.figures.enabled={str(figures_enabled).lower()}"],
    )
    _fake_prepared_tree(tmp_path, cfg_probe)
    loaded, res, _ = resolve_configuration(
        [
            "data.source.uri=unused.json",
            f"data.prepared.uri={tmp_path}/prepared",
            "model.num_classes=2",
            f"output_root={tmp_path}",
            "training_outputs.dir=run",
            "training_outputs.dir_template=null",
            f"training_outputs.figures.enabled={str(figures_enabled).lower()}",
        ],
        command="train",
        base_dir=tmp_path,
    )
    backend = FakeBackend()
    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)

    with open_run(res, composed=loaded.composed, project=SATI_PROJECT, argv_text="train") as run:
        checkpoint, digest = execute_train_run(run, backend=backend)

    run_dir = tmp_path / "run"
    manifest = Manifest.load(run_dir)
    assert manifest.state == "completed"
    assert (run_dir / "manifest.json").is_file()
    assert not (run_dir / "run_manifest.json").exists()
    assert (run_dir / "config" / "cli.txt").read_text().strip() == "train"
    assert (run_dir / "config" / "resolved.yaml").is_file()
    assert (run_dir / "config" / "composed.yaml").is_file()
    assert not (run_dir / "config" / "resolved.json").exists()
    assert not (run_dir / "config" / "overrides.txt").exists()

    assert checkpoint.parent == run_dir / "checkpoints"
    assert digest.startswith("sha256:")
    assert manifest.data["artifacts"]["best_checkpoint"] == f"checkpoints/{checkpoint.name}"
    assert manifest.data["artifacts"]["last_checkpoint"].startswith("checkpoints/last.")
    assert manifest.data["hashes"]["checkpoint_hash"]["value"].startswith("sha256:")
    assert manifest.data["best"]["epoch"] == 1
    assert manifest.data["best"]["metrics"]["validation.map50_95"] == pytest.approx(0.45)
    assert manifest.data["progress"]["epoch"] == 1
    assert manifest.data["progress"]["epochs_completed"] == 2
    assert manifest.satisfied_steps() == frozenset({"gate", "fit", "metrics", "eval", "figures"})
    events = [entry["event"] for entry in manifest.data["timeline"]]
    if figures_enabled:
        assert "step:figures:completed" in events
        assert (run_dir / "figures" / "ultralytics" / "results.png").is_file()
    else:
        assert "step:figures:not_applicable" in events
        assert not (run_dir / "figures" / "ultralytics" / "results.png").exists()


@pytest.mark.parametrize("figures_enabled", [True, False])
def test_execute_train_canonicalizes_artifacts(tmp_path, monkeypatch, figures_enabled):
    cfg = _cfg(
        tmp_path,
        [f"training_outputs.figures.enabled={str(figures_enabled).lower()}"],
    )
    _fake_prepared_tree(tmp_path, cfg)
    native = cfg.training_outputs.backend.dir / "ultralytics"
    backend = FakeBackend(native)
    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)
    checkpoint, digest = execute_train(cfg, backend=backend)
    assert checkpoint.parent == cfg.training_outputs.checkpoints.dir
    assert digest.startswith("sha256:")
    assert (cfg.training_outputs.checkpoints.dir / "checkpoint_metadata.json").is_file()
    assert (cfg.training_outputs.metrics.dir / "metrics.csv").is_file()
    figure = cfg.training_outputs.figures.dir / "ultralytics" / "results.png"
    assert figure.is_file() is figures_enabled
    assert native == cfg.training_outputs.dir / "backend" / "ultralytics"


@pytest.mark.parametrize("rate", [0.01, 0.001])
def test_ultralytics_backend_train_kwargs(tmp_path, monkeypatch, rate):
    captured = {}
    cfg = _cfg(
        tmp_path,
        [
            "training.epochs=3",
            f"training.lr={rate}",
            "training.device=cpu",
            "training.yolo_augment.fliplr=0.5",
        ],
    )

    class FakeYolo:
        def __init__(self, ref):
            captured["ref"] = ref

        def train(self, **kwargs):
            captured["kwargs"] = kwargs
            none_kwargs = [name for name, value in kwargs.items() if value is None]
            assert none_kwargs == [], f"None-valued kwargs reached Ultralytics: {none_kwargs}"
            weights = cfg.training_outputs.backend.dir / "ultralytics" / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"best")
            (weights / "last.pt").write_bytes(b"last")

    monkeypatch.setattr(UltralyticsBackend, "_yolo", staticmethod(FakeYolo))
    resume_from = tmp_path / "last.pt" if rate == 0.001 else None
    artifacts = UltralyticsBackend().train(tmp_path / "data.yaml", cfg, resume_from=resume_from)
    if resume_from:
        assert captured["ref"] == str(resume_from)
        assert captured["kwargs"]["save_dir"] == str(cfg.training_outputs.backend.dir / "ultralytics")
    else:
        assert captured["ref"] == "yolo26n.pt"
    assert captured["kwargs"]["optimizer"] == "AdamW"
    assert captured["kwargs"]["lr0"] == rate
    assert captured["kwargs"]["seed"] == cfg.runtime.seed
    assert captured["kwargs"]["project"] == str(cfg.training_outputs.backend.dir)
    assert captured["kwargs"]["name"] == "ultralytics"
    assert captured["kwargs"]["fliplr"] == 0.5
    for off in ("hsv_h", "hsv_s", "hsv_v", "translate", "scale", "flipud", "mosaic", "erasing"):
        assert captured["kwargs"][off] == 0.0
    assert captured["kwargs"]["close_mosaic"] == 0
    assert "auto_augment" not in captured["kwargs"]
    assert artifacts.best.is_file() and artifacts.last.is_file()


def test_backend_predict_requires_load():
    with pytest.raises(RuntimeError, match="call load"):
        UltralyticsBackend().predict(
            [np.zeros((8, 8, 3), np.uint8)],
            imgsz=8,
            confidence_threshold=0.1,
            iou=0.7,
            agnostic_nms=False,
        )


def _tiny_coco(tmp_path):
    image = np.zeros((96, 160, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "img1.png"), image)
    (tmp_path / "anns.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "img1.png", "width": 160, "height": 96}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [30, 20, 60, 40],
                    }
                ],
                "categories": [{"id": 1, "name": "ring"}],
            }
        )
    )


def test_cli_prepare_end_to_end_reuse_and_clobber(tmp_path, monkeypatch):
    _tiny_coco(tmp_path)
    monkeypatch.chdir(tmp_path)
    args = [
        "prepare",
        "data.source.uri=anns.json",
        "model.num_classes=1",
        "slicing.nominal_slice_size=64",
        "slicing.size_gate_px=4",
        f"prepared_cache_root={tmp_path}/cache",
    ]
    first = CliRunner().invoke(app, args)
    assert first.exit_code == 0, first.output
    products = list((tmp_path / "cache").iterdir())
    assert len(products) == 1
    root = products[0]
    assert (root / "config" / "resolved.yaml").is_file()
    assert (root / "config" / "cli.txt").is_file()
    assert not (root / "prepare_manifest.json").exists()
    manifest = Manifest.load(root)
    assert manifest.state == "completed"
    assert "prepared_dataset_hash" in manifest.data["hashes"]
    assert "dataset_hash" in manifest.data["hashes"]
    assert "class_mapping_hash" in manifest.data["hashes"]
    assert manifest.data["progress"]["slices_by_level"]
    assert manifest.data["identities"]["prepared_dataset_id"] == root.name

    # Second run reuses cleanly without opening a new invocation
    second = CliRunner().invoke(app, args)
    assert second.exit_code == 0, second.output
    assert "reused" in second.output
    assert len(Manifest.load(root).data["invocations"]) == 1

    for table in ("fullframes", "annotations", "slices", "slice_annotations"):
        path = root / "manifests" / f"{table}.parquet"
        hidden = path.with_suffix(".missing")
        path.rename(hidden)
        refused = CliRunner().invoke(app, args)
        assert refused.exit_code == 1
        hidden.rename(path)

    # Corrupting manifest state to incomplete refuses without --clobber
    raw_manifest = json.loads((root / "manifest.json").read_text())
    raw_manifest["timeline"].append({"event": "error", "at": "2026-01-01T00:00:00+00:00"})
    (root / "manifest.json").write_text(json.dumps(raw_manifest))
    refused = CliRunner().invoke(app, args)
    assert refused.exit_code == 1
    assert "not empty" in refused.output

    # --clobber rebuilds cleanly inside prepared_cache_root
    clobbered = CliRunner().invoke(app, ["prepare", "--clobber", *args[1:]])
    assert clobbered.exit_code == 0, clobbered.output
    assert Manifest.load(root).state == "completed"


def test_cli_train_fork_from_best_last_and_explicit_weights_override(tmp_path, monkeypatch):
    _tiny_coco(tmp_path)
    monkeypatch.chdir(tmp_path)
    # Prepare first so train has a real prepared product
    prep = CliRunner().invoke(
        app,
        [
            "prepare",
            "data.source.uri=anns.json",
            "model.num_classes=1",
            "slicing.nominal_slice_size=64",
            "slicing.size_gate_px=4",
            f"prepared_cache_root={tmp_path}/cache",
        ],
    )
    assert prep.exit_code == 0, prep.output
    prepared_dir = next((tmp_path / "cache").iterdir())

    fake_backend = FakeBackend()
    monkeypatch.setattr("sati.train.UltralyticsBackend", lambda: fake_backend)
    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)

    # 1. Parent training run
    parent_res = CliRunner().invoke(
        app,
        [
            "train",
            "data.source.uri=anns.json",
            f"data.prepared.uri={prepared_dir}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=64",
            "slicing.size_gate_px=4",
            f"output_root={tmp_path}/runs",
            "training_outputs.dir=parent_run",
            "training_outputs.dir_template=null",
        ],
    )
    assert parent_res.exit_code == 0, parent_res.output
    parent_dir = tmp_path / "runs" / "parent_run"
    parent_manifest = Manifest.load(parent_dir)
    assert parent_manifest.state == "completed"

    # 2. Fork defaulting to best_checkpoint
    fork_best = CliRunner().invoke(
        app,
        [
            "train",
            "--fork-from",
            str(parent_dir),
            "training.epochs=20",
            "training_outputs.dir=fork_best",
            "training_outputs.dir_template=null",
        ],
    )
    assert fork_best.exit_code == 0, fork_best.output
    fork_best_dir = tmp_path / "runs" / "fork_best"
    fb_manifest = Manifest.load(fork_best_dir)
    assert fb_manifest.state == "completed"
    assert fb_manifest.data["parent"]["run_dir"] == str(parent_dir.resolve())
    assert fb_manifest.data["parent"]["artifact_key"] == "best_checkpoint"
    assert "init_checkpoint_hash" in fb_manifest.data["hashes"]
    expected_best = (parent_dir / parent_manifest.data["artifacts"]["best_checkpoint"]).resolve()
    assert fake_backend.calls[-1][3]["source"] == "checkpoint"
    assert Path(fake_backend.calls[-1][3]["uri"]).resolve() == expected_best

    # 3. Fork selecting --fork-artifact last_checkpoint
    fork_last = CliRunner().invoke(
        app,
        [
            "train",
            "--fork-from",
            str(parent_dir),
            "--fork-artifact",
            "last_checkpoint",
            "training_outputs.dir=fork_last",
            "training_outputs.dir_template=null",
        ],
    )
    assert fork_last.exit_code == 0, fork_last.output
    fork_last_dir = tmp_path / "runs" / "fork_last"
    fl_manifest = Manifest.load(fork_last_dir)
    assert fl_manifest.data["parent"]["artifact_key"] == "last_checkpoint"
    expected_last = (parent_dir / parent_manifest.data["artifacts"]["last_checkpoint"]).resolve()
    assert Path(fake_backend.calls[-1][3]["uri"]).resolve() == expected_last

    # 4. Fork with explicit model.weights.uri override wins over parent artifact
    explicit_ckpt = tmp_path / "custom_init.pt"
    explicit_ckpt.write_bytes(b"custom-init")
    fork_explicit = CliRunner().invoke(
        app,
        [
            "train",
            "--fork-from",
            str(parent_dir),
            f"model.ultralytics.weights.uri={explicit_ckpt}",
            "training_outputs.dir=fork_explicit",
            "training_outputs.dir_template=null",
        ],
    )
    assert fork_explicit.exit_code == 0, fork_explicit.output
    assert Path(fake_backend.calls[-1][3]["uri"]).resolve() == explicit_ckpt.resolve()


@pytest.mark.skipif(
    not os.environ.get("SATI_RUN_TRIPWIRE"),
    reason="set SATI_RUN_TRIPWIRE=1 to run the real Ultralytics coordinate tripwire",
)
def test_ultralytics_coordinate_tripwire():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, (640, 640, 3), dtype=np.uint8)
    backend = UltralyticsBackend()
    backend.load("yolo26n.pt")
    (detections,) = backend.predict(
        [pixels], imgsz=640, confidence_threshold=0.001, iou=0.7, agnostic_nms=False
    )
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox_xyxy
        assert 0 <= x1 <= x2 <= 640 and 0 <= y1 <= y2 <= 640


def test_staged_training_children_replay_selected_products_after_move(tmp_path, monkeypatch):
    _tiny_coco(tmp_path)
    fake = FakeBackend()
    monkeypatch.setattr("sati.train.UltralyticsBackend", lambda: fake)
    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)
    for size in (64, 96):
        overrides = [
            f"data.source.uri={tmp_path}/anns.json",
            f"prepared_cache_root={tmp_path}/cache",
            f"slicing.nominal_slice_size={size}",
            "slicing.size_gate_px=4",
            f"output_root={tmp_path}/runs",
            f"training_outputs.dir_template=child-{size}",
        ]
        result = CliRunner().invoke(app, ["prepare", *overrides])
        assert result.exit_code == 0, result.output
        loaded, res, _ = resolve_configuration(overrides, for_inspection=True)
        assert res.config.data.prepared.uri is None
        initialize_run(res, composed=loaded.composed, project=SATI_PROJECT)
        moved = tmp_path / f"relocated-{size}"
        if size == 64:
            res.target.rename(moved)
            ref = moved
        else:
            shutil.copytree(res.target, moved)
            ref = moved / "config" / "resolved.yaml"
        monkeypatch.chdir(tmp_path)
        result = CliRunner().invoke(app, ["train", "--resolved", str(ref), "--resume"])
        assert result.exit_code == 0, result.output
        assert Manifest.load(moved).state == "completed"
        if size == 64:
            assert not res.target.exists()
        else:
            assert Manifest.load(res.target).state == "initialized"
    data_yamls = {call[1] for call in fake.calls}
    assert len(data_yamls) == 2
    assert all(path.is_relative_to(tmp_path / "cache") for path in data_yamls)


def test_training_kwargs_ignore_prediction_and_fusion_settings(tmp_path, monkeypatch):
    captured = []

    class FakeYolo:
        def __init__(self, ref):
            pass

        def train(self, **kwargs):
            captured.append(kwargs)
            weights = Path(kwargs["project"]) / "ultralytics" / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"best")
            (weights / "last.pt").write_bytes(b"last")

    monkeypatch.setattr(UltralyticsBackend, "_yolo", staticmethod(FakeYolo))
    base = _cfg(tmp_path / "a")
    changed = _cfg(
        tmp_path / "b",
        [
            "prediction.confidence_threshold=0.4",
            "prediction.iou=0.3",
            "prediction.agnostic_nms=true",
            "recombination.intra_level.enable_merge=false",
            "recombination.cross_level.enable_unresolved_cut_removal=false",
        ],
    )
    for cfg in (base, changed):
        UltralyticsBackend().train(tmp_path / "data.yaml", cfg)
    first, second = ({k: v for k, v in kw.items() if k != "project"} for kw in captured)
    assert first == second
    assert not {"conf", "iou", "agnostic_nms"} & set(first)

"""Config-driven training sweeps, locking, checkpointing, full-frame callback, and provenance."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from honbu.flow import Manifest, load_config
from honbu.sweeps import ChildFailed, scan_sweep
from typer.testing import CliRunner

from sati.backends import BackendTrainingArtifacts, SliceDetection, _EpochTracker
from sati.cli import app
from sati.config_loader import compose_and_resolve, resolve_configuration
from sati.evaluation import EpochFullframeEvaluator
from sati.hashing import config_hash
from sati.lock import open_training_run, run_is_locked, run_lock
from sati.manifests import (
    VALIDATION_RESULTS_SCHEMA,
    read_manifest,
    read_metadata_sidecar,
)
from sati.project import SATI_PROJECT, TRAIN
from sati.sweeps import (
    plan_sweep_run,
    stage_sweep,
    validate_sweep_prepared_products,
)
from sati.train import sweep_membership

runner = CliRunner()


# --------------------------------------------------------------------------- #
# fixtures & helpers
# --------------------------------------------------------------------------- #


def _make_coco_dataset(tmp_path: Path, name: str = "ds") -> Path:
    """Two-frame COCO dataset (1 training + 1 validation) with ground-truth boxes."""
    ds_dir = tmp_path / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    for idx in (1, 2):
        img = np.full((128, 128, 3), 20 * idx, dtype=np.uint8)
        cv2.imwrite(str(ds_dir / f"frame_{idx}.png"), img)
    anns = {
        "images": [
            {"id": 1, "file_name": "frame_1.png", "width": 128, "height": 128},
            {"id": 2, "file_name": "frame_2.png", "width": 128, "height": 128},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 20, 40, 40]},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [30, 30, 40, 40]},
        ],
        "categories": [{"id": 1, "name": "tooth"}],
    }
    anns_path = ds_dir / "annotations.json"
    anns_path.write_text(json.dumps(anns))
    split_path = ds_dir / "splits.toml"
    split_path.write_text('training = ["frame_1.png"]\nvalidation = ["frame_2.png"]\n')
    return anns_path


def _prepare_product(
    tmp_path: Path,
    anns_path: Path,
    *,
    extra_overrides: tuple[str, ...] = (),
) -> Path:
    split_path = anns_path.parent / "splits.toml"
    cache_root = tmp_path / "cache"
    res = runner.invoke(
        app,
        [
            "prepare",
            f"data.source.uri={anns_path}",
            f"data.source.split_file={split_path}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"prepared_cache_root={cache_root}",
            *extra_overrides,
        ],
    )
    assert res.exit_code == 0, res.output
    products = sorted(cache_root.iterdir())
    assert products
    return products[-1]


def _fake_finalize(source, *, role, output_dir, contract):
    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist JSON contract inside a fake checkpoint payload so extract_inference_contract can be mocked
    digest = "sha256:" + (role[0] * 64)
    destination = output_dir / f"{role}.{digest[-6:]}.pt"
    destination.write_text(json.dumps(contract.model_dump(mode="json")))
    return destination, digest


def _fake_extract(path):
    from sati.checkpoints import InferenceContract

    return InferenceContract.model_validate_json(Path(path).read_text())


class _SweepFakeBackend:
    """Fast deterministic backend supporting both fit (producing fullframe + tile CSVs)
    and canonical post-fit eval (returning boxes scaled by learning rate)."""

    def __init__(self, *, fail_lrs: set[float] | None = None):
        self.fail_lrs = fail_lrs or set()
        self.loaded: Path | None = None
        self.train_calls: list[dict] = []

    def train(self, data_yaml, cfg, *, resume_from=None):
        self.train_calls.append(
            {
                "data_yaml": data_yaml,
                "lr": cfg.training.lr,
                "seed": cfg.runtime.seed,
                "resume_from": resume_from,
                "weights": cfg.model.ultralytics.weights.model_dump(),
            }
        )
        if cfg.training.lr in self.fail_lrs:
            raise RuntimeError(f"simulated failure for lr={cfg.training.lr}")
        root = cfg.training_outputs.backend.dir / "ultralytics"
        weights = root / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        best_tile = weights / "best.pt"
        best_ff = weights / "best_fullframe.pt"
        last = weights / "last.pt"
        for p in (best_tile, best_ff, last):
            p.write_bytes(f"lr={cfg.training.lr}".encode())

        # Tile results CSV
        with (root / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "epoch",
                    "metrics/mAP50(B)",
                    "metrics/mAP50-95(B)",
                    "val/box_loss",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {"epoch": 1, "metrics/mAP50(B)": 0.8, "metrics/mAP50-95(B)": 0.6, "val/box_loss": 0.9}
            )
            writer.writerow(
                {"epoch": 2, "metrics/mAP50(B)": 0.7, "metrics/mAP50-95(B)": 0.5, "val/box_loss": 0.4}
            )

        # Full-frame callback CSV (epoch 2 beats epoch 1 on fullframe.mAP50_95)
        ff_csv = root / "fullframe_results.csv"
        with ff_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["epoch", "fullframe.mAP50_95", "fullframe.mAP50", "fullframe.mAP75"],
            )
            writer.writeheader()
            writer.writerow(
                {"epoch": 1, "fullframe.mAP50_95": 0.25, "fullframe.mAP50": 0.4, "fullframe.mAP75": 0.2}
            )
            writer.writerow(
                {"epoch": 2, "fullframe.mAP50_95": 0.85, "fullframe.mAP50": 0.9, "fullframe.mAP75": 0.8}
            )
        return BackendTrainingArtifacts(
            root=root,
            best=best_ff,
            last=last,
            best_tile=best_tile,
            best_fullframe=best_ff,
            fullframe_csv=ff_csv,
            best_monitored_epoch=2,
            best_fullframe_epoch=2,
            best_tile_epoch=1,
        )

    def load(self, model_ref):
        self.loaded = Path(model_ref)

    def predict(self, slices, *, imgsz, confidence_threshold, iou=0.7, agnostic_nms=False):
        # Emit an exact match to validation GT [30, 30, 70, 70] for high score,
        # or shifted box when checkpoint came from a lower-scoring lr.
        assert self.loaded is not None
        contract = _fake_extract(self.loaded)
        # Vary detection quality slightly by source_run_id or config_hash deterministically
        box = (30.0, 30.0, 70.0, 70.0)
        if contract.config_hash.endswith(("0", "1", "2", "3", "4", "5", "6", "7")):
            box = (30.0, 30.0, 70.0, 70.0)
        return [[SliceDetection(bbox_xyxy=box, score=0.95, class_id=0)] for _ in slices]


# --------------------------------------------------------------------------- #
# 1. Schema, identity, group axes, and inactive sweep handling
# --------------------------------------------------------------------------- #


def test_sweep_block_directive_and_checkpointing_hash_semantics(tmp_path):
    base = compose_and_resolve(
        ["data.source.uri=unused.json", "model.num_classes=2", "training.lr=0.001"],
        command="train",
        base_dir=tmp_path,
        for_inspection=True,
    )
    with_disabled_sweep = compose_and_resolve(
        [
            "data.source.uri=unused.json",
            "model.num_classes=2",
            "training.lr=0.001",
            "sweep.enabled=false",
            "sweep.name=demo",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
        command="train",
        base_dir=tmp_path,
        for_inspection=True,
    )
    assert config_hash(base, "train") == config_hash(with_disabled_sweep, "train")
    assert base.runtime.config_id == with_disabled_sweep.runtime.config_id
    assert base.checkpointing.monitor == "fullframe.mAP50_95"
    assert base.checkpointing.mode == "max"
    assert base.checkpointing.resume_from_last is True

    # resume_from_last is DIRECTIVE (does not move config_hash); monitor/mode ARE behavioral.
    no_resume = compose_and_resolve(
        [
            "data.source.uri=unused.json",
            "model.num_classes=2",
            "training.lr=0.001",
            "checkpointing.resume_from_last=false",
        ],
        command="train",
        base_dir=tmp_path,
        for_inspection=True,
    )
    assert config_hash(base, "train") == config_hash(no_resume, "train")

    tile_mon = compose_and_resolve(
        [
            "data.source.uri=unused.json",
            "model.num_classes=2",
            "training.lr=0.001",
            "checkpointing.monitor=validation.box_loss",
            "checkpointing.mode=min",
        ],
        command="train",
        base_dir=tmp_path,
        for_inspection=True,
    )
    assert config_hash(base, "train") != config_hash(tile_mon, "train")


def test_active_sweep_requires_name_and_rejects_unknown_keys(tmp_path):
    res = runner.invoke(
        app,
        [
            "train",
            "--plan",
            "data.source.uri=unused.json",
            "model.num_classes=1",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert res.exit_code == 1
    assert "sweep.name" in res.output

    bad = runner.invoke(
        app,
        [
            "train",
            "--plan",
            "data.source.uri=unused.json",
            "model.num_classes=1",
            "+sweep.mode=grid",
        ],
    )
    assert bad.exit_code == 1


def test_positional_and_exact_root_group_axes_match_single_runs(tmp_path, monkeypatch):
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    root_yaml = configs_dir / "exp.yaml"
    root_yaml.write_text(
        yaml.safe_dump(
            {
                "defaults": [
                    {"/base": "default"},
                    {"/data": "coco"},
                    {"/model": "yolo26n"},
                    {"/slicing": "default"},
                    {"/recombination": "default"},
                    {"/prediction": "default"},
                    {"/evaluation": "default"},
                    {"/rendering": "default"},
                    {"/training": "default"},
                    {"/augmentation": "default"},
                    {"/sweep": None},
                    "_self_",
                ],
                "experiment": {"name": "group-test"},
                "data": {"source": {"uri": "missing_on_purpose.json"}},
                "model": {"num_classes": 3},
                "output_root": str(tmp_path / "runs"),
                "sweep": {
                    "name": "models-and-augs",
                    "axes": {
                        "model.ultralytics": ["yolo26n", "yolo26s"],
                        "training.yolo_augment": ["default", "ultralytics"],
                    },
                },
            },
            sort_keys=False,
        )
    )
    monkeypatch.chdir(tmp_path)

    pos_res = runner.invoke(app, ["inspect", "config", "exp", "--command", "train", "--format", "json"])
    assert pos_res.exit_code == 0, pos_res.output
    exact_res = runner.invoke(
        app,
        ["inspect", "config", "-c", str(root_yaml), "--command", "train", "--format", "json"],
    )
    assert exact_res.exit_code == 0, exact_res.output

    pos_data = json.loads(pos_res.output)["sweep"]
    exact_data = json.loads(exact_res.output)["sweep"]
    assert pos_data["deferred_checks"] == ["prepared_product_validation"]
    assert [c["config_id"] for c in pos_data["children"]] == [
        c["config_id"] for c in exact_data["children"]
    ]
    assert len(pos_data["children"]) == 4

    # Every child's config_id matches its equivalent hand-invoked single run!
    for child in pos_data["children"]:
        model_opt = child["values"]["model.ultralytics"]
        aug_opt = child["values"]["training.yolo_augment"]
        single = compose_and_resolve(
            [f"model={model_opt}", f"augmentation={aug_opt}", "sweep.enabled=false"],
            command="train",
            config_file=root_yaml,
            base_dir=tmp_path,
            for_inspection=True,
        )
        assert child["config_id"] == single.runtime.config_id


def test_covariant_axes_and_invalid_selections_refused_before_writes(tmp_path):
    out_root = tmp_path / "runs"
    # Covariant axis produces 2 children (not 4)
    cov = runner.invoke(
        app,
        [
            "inspect",
            "config",
            "--command",
            "train",
            "--format",
            "json",
            "data.source.uri=unused.json",
            "model.num_classes=1",
            f"output_root={out_root}",
            "sweep.name=cov",
            "sweep.covariant_axes.schedule=[{training.lr:0.001,training.batch:8},{training.lr:0.01,training.batch:16}]",
        ],
    )
    assert cov.exit_code == 0, cov.output
    assert len(json.loads(cov.output)["sweep"]["children"]) == 2
    assert not out_root.exists()

    # Gate collision (training.device is DIRECTIVE -> identical config_id)
    collide = runner.invoke(
        app,
        [
            "train",
            "--plan",
            "data.source.uri=unused.json",
            "model.num_classes=1",
            f"output_root={out_root}",
            "sweep.name=bad-gate",
            "sweep.axes.training.device=[cpu,cuda]",
        ],
    )
    assert collide.exit_code == 1
    assert not out_root.exists()

    # Sweep-owned child path override refused
    owned = runner.invoke(
        app,
        [
            "train",
            "--plan",
            "data.source.uri=unused.json",
            "model.num_classes=1",
            f"output_root={out_root}",
            "training_outputs.dir=custom",
            "sweep.name=bad-path",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert owned.exit_code == 1
    assert not out_root.exists()

    # --clobber refused on sweep
    clobber = runner.invoke(
        app,
        [
            "train",
            "--clobber",
            "--yes",
            "data.source.uri=unused.json",
            "model.num_classes=1",
            f"output_root={out_root}",
            "sweep.name=no-clobber",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert clobber.exit_code == 1
    assert "clobber" in clobber.output.lower()

    # Overlapping sweep output destination refused before writes
    overlap = runner.invoke(
        app,
        [
            "train",
            "--plan",
            "data.source.uri=unused.json",
            "model.num_classes=1",
            f"output_root={out_root}",
            "sweep.name=bad-leaf",
            "sweep.outputs.metrics.dir=config",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert overlap.exit_code == 1
    assert "overlaps" in overlap.output.lower()
    assert not out_root.exists()

    # --plan and --init mutually exclusive; both refuse on non-sweep
    assert runner.invoke(app, ["train", "--plan", "--init"]).exit_code == 1
    non_sweep = runner.invoke(
        app,
        ["train", "--plan", "data.source.uri=unused.json", "model.num_classes=1"],
    )
    assert non_sweep.exit_code == 1
    assert "no active sweep" in non_sweep.output.lower()


def test_disabled_sweep_runs_base_once_with_warning(tmp_path, monkeypatch):
    anns = _make_coco_dataset(tmp_path)
    _prepare_product(tmp_path, anns)
    fake = _SweepFakeBackend()
    monkeypatch.setattr("sati.train.UltralyticsBackend", lambda: fake)
    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)
    monkeypatch.setattr("sati.train.extract_inference_contract", _fake_extract)

    res = runner.invoke(
        app,
        [
            "train",
            f"data.source.uri={anns}",
            f"data.source.split_file={anns.parent / 'splits.toml'}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={tmp_path / 'runs'}",
            "training_outputs.dir=single_run",
            "training_outputs.dir_template=null",
            "training.lr=0.005",
            "sweep.enabled=false",
            "sweep.name=ignored",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "sweep is disabled" in res.output.lower()
    assert len(fake.train_calls) == 1
    assert fake.train_calls[0]["lr"] == 0.005

    # Single run results carry null sweep provenance and schema_version == 1
    run_dir = tmp_path / "runs" / "single_run"
    table = read_manifest(run_dir / "results" / "validation_results.parquet", VALIDATION_RESULTS_SCHEMA)
    rows = table.to_pylist()
    assert rows
    assert all(r["sweep_id"] is None and r["sweep_hash"] is None for r in rows)
    assert all(r["schema_version"] == 1 for r in rows)
    meta = read_metadata_sidecar(run_dir / "results")
    assert meta.schema_version == 1
    assert meta.sweep_id is None
    assert meta.sweep_hash is None


# --------------------------------------------------------------------------- #
# 2. Upfront prepared-product validation & pure staged bundles
# --------------------------------------------------------------------------- #


def test_upfront_product_validation_caches_and_refuses_missing_geometry(tmp_path):
    anns = _make_coco_dataset(tmp_path)
    _prepare_product(tmp_path, anns, extra_overrides=("slicing.overlap_ratio=0.10",))
    split_path = anns.parent / "splits.toml"
    out_root = tmp_path / "runs"

    # Non-interactive without --yes refuses before writing
    no_yes = runner.invoke(
        app,
        [
            "train",
            "--init",
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "sweep.name=lr-seeds",
            "sweep.axes.training.lr=[0.001,0.01]",
            "sweep.axes.runtime.seed=[1,2]",
        ],
    )
    assert no_yes.exit_code == 1
    assert not out_root.exists()

    # Slicing axis with missing 0.25 product refuses BEFORE writing anything
    missing = runner.invoke(
        app,
        [
            "train",
            "--init",
            "--yes",
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "sweep.name=overlap-sweep",
            "sweep.axes.slicing.overlap_ratio=[0.10,0.25]",
            "sweep.axes.runtime.seed=[1,2]",
        ],
    )
    assert missing.exit_code == 1
    assert "prepared product validation failed" in missing.output.lower()
    assert not out_root.exists()

    # Prepare 0.25 product -> now 4 children validate only 2 unique products & stage cleanly!
    _prepare_product(tmp_path, anns, extra_overrides=("slicing.overlap_ratio=0.25",))
    loaded = load_config(
        "default",
        None,
        overrides=[
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "sweep.name=overlap-sweep",
            "sweep.axes.slicing.overlap_ratio=[0.10,0.25]",
            "sweep.axes.runtime.seed=[1,2]",
        ],
        project=SATI_PROJECT,
        command=TRAIN,
        cwd=tmp_path,
    )
    session = plan_sweep_run(loaded.composed, source="default", cwd=tmp_path)
    assert validate_sweep_prepared_products(session) == 2

    staged = stage_sweep(session)
    assert staged is not None
    assert len(staged.children) == 4
    assert (staged.sweep_dir / "commands.txt").is_file()
    cmd_lines = (staged.sweep_dir / "commands.txt").read_text().strip().splitlines()
    assert len(cmd_lines) == 4
    assert all(line.startswith("sati train --resolved ") and line.endswith(" --resume") for line in cmd_lines)

    # Pure staged bundle: resolved.yaml keeps data.prepared.uri null (Option 3)
    first_resolved = yaml.safe_load(
        (staged.children[0].run_dir / "config" / "resolved.yaml").read_text()
    )
    assert first_resolved["data"]["prepared"]["uri"] is None


# --------------------------------------------------------------------------- #
# 3. Execution, continuation, growth/retirement/reactivation, locks, fork, inspect sweep
# --------------------------------------------------------------------------- #


def _in_process_child_runner(monkeypatch, fake_backend):
    """Run staged children in-process via CliRunner so FakeBackend is active."""
    monkeypatch.setattr("sati.train.UltralyticsBackend", lambda: fake_backend)
    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)
    monkeypatch.setattr("sati.train.extract_inference_contract", _fake_extract)

    def _run(child):
        res = runner.invoke(app, ["train", "--resolved", str(child.run_dir), "--resume"])
        if res.exit_code != 0:
            raise ChildFailed(child, res.exit_code)
        return 0

    return _run


def test_sweep_end_to_end_provenance_compare_grow_retire_reactivate(tmp_path, monkeypatch):
    anns = _make_coco_dataset(tmp_path)
    _prepare_product(tmp_path, anns)
    split_path = anns.parent / "splits.toml"
    out_root = tmp_path / "runs"

    base_args = [
        f"data.source.uri={anns}",
        f"data.source.split_file={split_path}",
        f"prepared_cache_root={tmp_path / 'cache'}",
        "model.num_classes=1",
        "slicing.nominal_slice_size=128",
        "slicing.size_gate_px=4",
        f"output_root={out_root}",
        "sweep.name=lr-study",
    ]
    fake = _SweepFakeBackend()
    child_runner = _in_process_child_runner(monkeypatch, fake)
    monkeypatch.setattr(
        "sati.sweeps.orchestrate.subprocess_runner",
        lambda prefix, **kw: child_runner,
    )

    # 1. Stage via --init --yes
    init_res = runner.invoke(
        app,
        ["train", "--init", "--yes", *base_args, "sweep.axes.training.lr=[0.001,0.01]"],
    )
    assert init_res.exit_code == 0, init_res.output
    sweep_dir = out_root / "starter" / "sweeps" / "lr-study"
    assert (sweep_dir / "commands.txt").is_file()
    assert len(fake.train_calls) == 0

    # 2. Refusing overrides against --resolved <sweep_dir>
    bad_cont = runner.invoke(
        app,
        ["train", "--resolved", str(sweep_dir), "--yes", "training.epochs=5"],
    )
    assert bad_cont.exit_code == 1
    assert "continues a prepared sweep" in bad_cont.output.lower()

    # 3. Continue via --resolved <sweep_dir> --yes -> trains both children
    cont = runner.invoke(app, ["train", "--resolved", str(sweep_dir), "--yes"])
    assert cont.exit_code == 0, cont.output
    assert len(fake.train_calls) == 2
    status = scan_sweep(sweep_dir)
    assert len(status.completed) == 2

    # 4. Unchanged rerun reports nothing outstanding and runs 0 children
    noop = runner.invoke(app, ["train", "--resolved", str(sweep_dir)])
    assert noop.exit_code == 0, noop.output
    assert "nothing outstanding" in noop.output.lower()
    assert len(fake.train_calls) == 2

    # 5. Provenance on child post-fit results, sidecar, InferenceContract, and augmenting/standalone eval
    child0 = status.current[0]
    sid, shash = sweep_membership(child0.run_dir)
    assert sid == status.sweep_id
    assert shash == status.sweep_hash
    res_parquet = child0.run_dir / "results" / "validation_results.parquet"
    rows = read_manifest(res_parquet, VALIDATION_RESULTS_SCHEMA).to_pylist()
    assert rows and all(r["sweep_id"] == sid and r["sweep_hash"] == shash for r in rows)
    meta = read_metadata_sidecar(child0.run_dir / "results")
    assert meta.sweep_id == sid and meta.sweep_hash == shash and meta.schema_version == 1

    # Check best_checkpoint, best_tile_checkpoint, best_fullframe_checkpoint, last_checkpoint
    child0_manifest = Manifest.load(child0.run_dir)
    for key in (
        "best_checkpoint",
        "best_tile_checkpoint",
        "best_fullframe_checkpoint",
        "last_checkpoint",
        "results",
        "eval_metrics",
    ):
        assert key in child0_manifest.data["artifacts"]
    assert "fullframe.mAP50_95" in child0_manifest.data["best"]["metrics"]
    assert "validation.map50_95" in child0_manifest.data["best"]["metrics"]

    # Standalone eval from child checkpoint preserves sweep provenance via InferenceContract
    best_ckpt = child0.run_dir / child0_manifest.data["artifacts"]["best_checkpoint"]
    contract = _fake_extract(best_ckpt)
    assert contract.sweep_id == sid and contract.sweep_hash == shash and contract.schema_version == 1

    # 6. Read-only inspect sweep --compare (text and JSON, zero writes)
    before_files = {p: p.stat().st_mtime_ns for p in sweep_dir.rglob("*") if p.is_file()}
    insp_json = runner.invoke(
        app, ["inspect", "sweep", str(sweep_dir), "--compare", "--format", "json"]
    )
    assert insp_json.exit_code == 0, insp_json.output
    payload = json.loads(insp_json.output)
    assert payload["objective"] == {"metric": "fullframe.mAP50_95", "direction": "maximize"}
    assert payload["comparison"]["comparable"] is True
    assert len(payload["comparison"]["ranked"]) == 2
    assert payload["comparison"]["unranked"] == []

    insp_text = runner.invoke(
        app,
        [
            "inspect",
            "sweep",
            str(sweep_dir),
            "--compare",
            "--objective",
            "validation.map50_95",
            "--direction",
            "minimize",
        ],
    )
    assert insp_text.exit_code == 0, insp_text.output
    assert "ranking by validation.map50_95 (minimize)" in insp_text.output
    after_files = {p: p.stat().st_mtime_ns for p in sweep_dir.rglob("*") if p.is_file()}
    assert before_files == after_files

    # 7. Grow axis to 3 values -> only 1 new child trains
    grow = runner.invoke(
        app,
        ["train", "--yes", *base_args, "sweep.axes.training.lr=[0.001,0.01,0.05]"],
    )
    assert grow.exit_code == 0, grow.output
    assert len(fake.train_calls) == 3
    assert len(scan_sweep(sweep_dir).completed) == 3

    # 8. Retire 1 value -> child dir preserved, marked retired in index, 0 new trains
    retire = runner.invoke(
        app,
        ["train", "--yes", *base_args, "sweep.axes.training.lr=[0.001,0.01]"],
    )
    assert retire.exit_code == 0, retire.output
    assert len(fake.train_calls) == 3
    st_retired = scan_sweep(sweep_dir)
    assert len(st_retired.current) == 2
    assert len(st_retired.retired) == 1
    assert st_retired.retired[0].run_dir.is_dir()

    # 9. Reactivate -> restored without re-training
    reactivate = runner.invoke(
        app,
        ["train", "--yes", *base_args, "sweep.axes.training.lr=[0.001,0.01,0.05]"],
    )
    assert reactivate.exit_code == 0, reactivate.output
    assert len(fake.train_calls) == 3
    assert len(scan_sweep(sweep_dir).current) == 3


def test_sweep_continue_on_error_and_stop_policies(tmp_path, monkeypatch):
    anns = _make_coco_dataset(tmp_path)
    _prepare_product(tmp_path, anns)
    split_path = anns.parent / "splits.toml"
    out_root = tmp_path / "runs"

    # Default on_error=continue: child 0 (lr=0.001) fails, child 1 (lr=0.01) still runs, exits non-zero
    fake_cont = _SweepFakeBackend(fail_lrs={0.001})
    monkeypatch.setattr(
        "sati.sweeps.orchestrate.subprocess_runner",
        lambda prefix, **kw: _in_process_child_runner(monkeypatch, fake_cont),
    )
    res_cont = runner.invoke(
        app,
        [
            "train",
            "--yes",
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "sweep.name=err-continue",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert res_cont.exit_code == 1
    assert len(fake_cont.train_calls) == 2
    st = scan_sweep(out_root / "starter" / "sweeps" / "err-continue")
    assert len(st.completed) == 1

    # Explicit on_error=stop: stops immediately on child 0 failure
    fake_stop = _SweepFakeBackend(fail_lrs={0.001})
    monkeypatch.setattr(
        "sati.sweeps.orchestrate.subprocess_runner",
        lambda prefix, **kw: _in_process_child_runner(monkeypatch, fake_stop),
    )
    res_stop = runner.invoke(
        app,
        [
            "train",
            "--yes",
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "sweep.name=err-stop",
            "sweep.execution.on_error=stop",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert res_stop.exit_code == 1
    assert len(fake_stop.train_calls) == 1


def test_advisory_lock_skips_busy_child_in_sweep(tmp_path, monkeypatch):
    anns = _make_coco_dataset(tmp_path)
    _prepare_product(tmp_path, anns)
    split_path = anns.parent / "splits.toml"
    out_root = tmp_path / "runs"

    fake = _SweepFakeBackend()
    monkeypatch.setattr(
        "sati.sweeps.orchestrate.subprocess_runner",
        lambda prefix, **kw: _in_process_child_runner(monkeypatch, fake),
    )
    init_res = runner.invoke(
        app,
        [
            "train",
            "--init",
            "--yes",
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "sweep.name=lock-test",
            "sweep.axes.training.lr=[0.001,0.01]",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    sweep_dir = out_root / "starter" / "sweeps" / "lock-test"
    children = scan_sweep(sweep_dir).current
    assert len(children) == 2

    # Hold lock on child 0 while continuing the sweep
    with run_lock(children[0].run_dir):
        assert run_is_locked(children[0].run_dir)
        assert not run_is_locked(children[1].run_dir)
        cont = runner.invoke(app, ["train", "--resolved", str(sweep_dir), "--yes"])
        assert cont.exit_code == 1
        assert "running in another process" in cont.output.lower()
        assert Manifest.load(children[0].run_dir).state == "initialized"
        assert Manifest.load(children[1].run_dir).state == "completed"
    assert not run_is_locked(children[0].run_dir)


def test_fork_from_sweep_wires_weights_and_parent_lineage(tmp_path, monkeypatch):
    anns = _make_coco_dataset(tmp_path)
    _prepare_product(tmp_path, anns)
    split_path = anns.parent / "splits.toml"
    out_root = tmp_path / "runs"

    fake = _SweepFakeBackend()
    monkeypatch.setattr("sati.train.UltralyticsBackend", lambda: fake)
    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)
    monkeypatch.setattr("sati.train.extract_inference_contract", _fake_extract)

    parent_res = runner.invoke(
        app,
        [
            "train",
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "training_outputs.dir=parent_run",
            "training_outputs.dir_template=null",
        ],
    )
    assert parent_res.exit_code == 0, parent_res.output
    parent_dir = out_root / "parent_run"
    parent_best = parent_dir / Manifest.load(parent_dir).data["artifacts"]["best_checkpoint"]

    fork_sweep = runner.invoke(
        app,
        [
            "train",
            "--fork-from",
            str(parent_dir),
            "--init",
            "--yes",
            "sweep.name=ft-lr",
            "sweep.axes.training.lr=[0.0005,0.001]",
        ],
    )
    assert fork_sweep.exit_code == 0, fork_sweep.output
    sweep_dir = out_root / "starter" / "sweeps" / "ft-lr"
    for child in scan_sweep(sweep_dir).current:
        manifest = Manifest.load(child.run_dir)
        assert Path(manifest.data["parent"]["run_dir"]).resolve() == parent_dir.resolve()
        resolved_cfg = yaml.safe_load((child.run_dir / "config" / "resolved.yaml").read_text())
        assert resolved_cfg["model"]["ultralytics"]["weights"]["source"] == "checkpoint"
        assert (
            Path(resolved_cfg["model"]["ultralytics"]["weights"]["uri"]).resolve()
            == parent_best.resolve()
        )


def test_fullframe_comparison_allows_slicing_and_recombination_differences(tmp_path, monkeypatch):
    anns = _make_coco_dataset(tmp_path)
    _prepare_product(tmp_path, anns, extra_overrides=("slicing.overlap_ratio=0.10",))
    _prepare_product(tmp_path, anns, extra_overrides=("slicing.overlap_ratio=0.25",))
    split_path = anns.parent / "splits.toml"
    out_root = tmp_path / "runs"

    fake = _SweepFakeBackend()
    monkeypatch.setattr(
        "sati.sweeps.orchestrate.subprocess_runner",
        lambda prefix, **kw: _in_process_child_runner(monkeypatch, fake),
    )
    res = runner.invoke(
        app,
        [
            "train",
            "--yes",
            f"data.source.uri={anns}",
            f"data.source.split_file={split_path}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={out_root}",
            "sweep.name=overlap-compare",
            "sweep.axes.slicing.overlap_ratio=[0.10,0.25]",
        ],
    )
    assert res.exit_code == 0, res.output
    sweep_dir = out_root / "starter" / "sweeps" / "overlap-compare"
    insp = runner.invoke(
        app, ["inspect", "sweep", str(sweep_dir), "--compare", "--format", "json"]
    )
    assert insp.exit_code == 0, insp.output
    payload = json.loads(insp.output)
    assert payload["comparison"]["comparable"] is True
    assert len(payload["comparison"]["ranked"]) == 2


# --------------------------------------------------------------------------- #
# 4. Per-epoch full-frame evaluator, _EpochTracker checkpointing & resume_from_last
# --------------------------------------------------------------------------- #


def test_epoch_tracker_selects_fullframe_and_loss_monitors_and_resumes(tmp_path):
    anns = _make_coco_dataset(tmp_path)
    product = _prepare_product(tmp_path, anns)

    cfg_ff = compose_and_resolve(
        [
            f"data.source.uri={anns}",
            f"data.prepared.uri={product}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={tmp_path / 'runs'}",
            "training_outputs.dir=run_ff",
            "training_outputs.dir_template=null",
            "checkpointing.monitor=fullframe.mAP50_95",
            "checkpointing.mode=max",
        ],
        command="train",
        base_dir=tmp_path,
    )
    evaluator = EpochFullframeEvaluator.from_prepared(product, cfg_ff)
    assert evaluator is not None

    native_root = cfg_ff.training_outputs.backend.dir / "ultralytics"
    weights_dir = native_root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    last_pt = weights_dir / "last.pt"

    tracker = _EpochTracker(
        cfg=cfg_ff,
        evaluator=evaluator,
        native_root=native_root,
        resuming=False,
    )

    val_slice_name = next((product / "yolo" / "images" / "validation").iterdir()).name

    def _run_epoch(ep_idx, tile_map, box_loss, jdict, payload_bytes):
        model = SimpleNamespace(trainer=SimpleNamespace(epoch=ep_idx))
        validator = SimpleNamespace(
            training=True,
            metrics=SimpleNamespace(results_dict={"metrics/mAP50-95(B)": tile_map}),
            jdict=jdict,
            class_map=[1],
            loss=None,
            dataloader=None,
        )
        # Attach box_loss directly via results_dict key for testing
        validator.metrics.results_dict["val/box_loss"] = box_loss
        tracker.on_val_end(validator, model=model)
        last_pt.write_bytes(payload_bytes)
        tracker.on_model_save(SimpleNamespace(last=last_pt))

    # Epoch 1: high tile mAP (0.9), poor full-frame (wrong box -> 0.0), box_loss=0.8
    _run_epoch(
        0,
        tile_map=0.9,
        box_loss=0.8,
        jdict=[{"file_name": val_slice_name, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}],
        payload_bytes=b"epoch1",
    )
    # Epoch 2: lower tile mAP (0.5), perfect full-frame box [30, 30, 40, 40], box_loss=0.6
    _run_epoch(
        1,
        tile_map=0.5,
        box_loss=0.6,
        jdict=[{"file_name": val_slice_name, "category_id": 1, "bbox": [30, 30, 40, 40], "score": 0.95}],
        payload_bytes=b"epoch2",
    )

    assert tracker.best_tile_epoch == 1
    assert tracker.best_fullframe_epoch == 2
    assert tracker.best_monitored_epoch == 2
    assert tracker.best_fullframe_path.read_bytes() == b"epoch2"
    # Default monitor (fullframe.mAP50_95 max) reuses best_fullframe.pt without duplicating it.
    assert not tracker.best_monitored_path.exists()

    # Resume tracker from disk and run Epoch 3 (worse fullframe -> must NOT overwrite best_fullframe)
    resumed = _EpochTracker(
        cfg=cfg_ff,
        evaluator=evaluator,
        native_root=native_root,
        resuming=True,
    )
    assert resumed.best_fullframe_epoch == 2
    model3 = SimpleNamespace(trainer=SimpleNamespace(epoch=2))
    val3 = SimpleNamespace(
        training=True,
        metrics=SimpleNamespace(results_dict={"metrics/mAP50-95(B)": 0.4, "val/box_loss": 0.2}),
        jdict=[],
        class_map=[1],
        loss=None,
        dataloader=None,
    )
    resumed.on_val_end(val3, model=model3)
    last_pt.write_bytes(b"epoch3")
    resumed.on_model_save(SimpleNamespace(last=last_pt))
    assert resumed.best_fullframe_epoch == 2
    assert resumed.best_fullframe_path.read_bytes() == b"epoch2"

    # Now verify min-mode loss monitor selects Epoch 3 and writes best_monitored.pt on save!
    cfg_loss = cfg_ff.model_copy(
        update={"checkpointing": cfg_ff.checkpointing.model_copy(update={"monitor": "validation.box_loss", "mode": "min"})}
    )
    loss_tracker = _EpochTracker(
        cfg=cfg_loss,
        evaluator=evaluator,
        native_root=native_root,
        resuming=True,
    )
    assert loss_tracker.best_monitored_epoch == 3
    assert loss_tracker.best_fullframe_epoch == 2
    model4 = SimpleNamespace(trainer=SimpleNamespace(epoch=3))
    val4 = SimpleNamespace(
        training=True,
        metrics=SimpleNamespace(results_dict={"metrics/mAP50-95(B)": 0.4, "val/box_loss": 0.1}),
        jdict=[],
        class_map=[1],
        loss=None,
        dataloader=None,
    )
    loss_tracker.on_val_end(val4, model=model4)
    last_pt.write_bytes(b"epoch4")
    loss_tracker.on_model_save(SimpleNamespace(last=last_pt))
    assert loss_tracker.best_monitored_epoch == 4
    assert loss_tracker.best_monitored_path.read_bytes() == b"epoch4"


def test_resume_from_last_false_restarts_without_last_checkpoint(tmp_path, monkeypatch):
    from sati.train import _resolve_resume_checkpoint, execute_train_run

    anns = _make_coco_dataset(tmp_path)
    product = _prepare_product(tmp_path, anns)
    loaded, res, _ = resolve_configuration(
        [
            f"data.source.uri={anns}",
            f"data.prepared.uri={product}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            f"output_root={tmp_path / 'runs'}",
            "training_outputs.dir=rfl_test",
            "training_outputs.dir_template=null",
            "training_outputs.results.enabled=false",
            "checkpointing.resume_from_last=false",
        ],
        command="train",
        base_dir=tmp_path,
    )
    # First invocation fails mid-fit leaving stale native weights behind.
    class _FailOnceBackend:
        def train(self, data_yaml, cfg, *, resume_from=None):
            native = cfg.training_outputs.backend.dir / "ultralytics"
            (native / "weights").mkdir(parents=True, exist_ok=True)
            (native / "weights" / "last.pt").write_bytes(b"stale-last")
            (native / "stale_marker.txt").write_text("stale")
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        with open_training_run(
            res, composed=loaded.composed, argv_text="train", clobber=False, resume=False
        ) as run:
            execute_train_run(run, backend=_FailOnceBackend())

    # Second invocation resumes with resume_from_last=false: stale native dir must be cleared
    # and resume_from must be None.
    seen: dict[str, Any] = {}

    class _FreshRestartBackend:
        def train(self, data_yaml, cfg, *, resume_from=None):
            native = cfg.training_outputs.backend.dir / "ultralytics"
            seen["resume_from"] = resume_from
            seen["stale_marker_existed"] = (native / "stale_marker.txt").exists()
            (native / "weights").mkdir(parents=True, exist_ok=True)
            best = native / "weights" / "best.pt"
            last = native / "weights" / "last.pt"
            best.write_bytes(b"fresh-best")
            last.write_bytes(b"fresh-last")
            (native / "results.csv").write_text("epoch,metrics/mAP50-95(B)\n1,0.5\n")
            return BackendTrainingArtifacts(root=native, best=best, last=last, best_tile=best)

    monkeypatch.setattr("sati.checkpoints.embed_inference_contract", lambda path, contract: None)
    with open_training_run(
        res, composed=loaded.composed, argv_text="train", clobber=False, resume=True
    ) as run:
        assert _resolve_resume_checkpoint(run) is None
        execute_train_run(run, backend=_FreshRestartBackend())
    assert seen["resume_from"] is None
    assert seen["stale_marker_existed"] is False


def test_prepare_allows_active_sweep_block_and_inspect_config_resolved_sweep_dir(tmp_path):
    anns = _make_coco_dataset(tmp_path)
    cache_dir = tmp_path / "cache"
    runs_dir = tmp_path / "runs"
    sweep_cfg = tmp_path / "unified_sweep.yaml"
    sweep_cfg.write_text(
        "\n".join(
            [
                "defaults:",
                "  - config",
                "  - _self_",
                "experiment:",
                "  name: unified",
                "data:",
                "  source:",
                f"    uri: {anns}",
                f"prepared_cache_root: {cache_dir}",
                f"output_root: {runs_dir}",
                "model:",
                "  num_classes: 1",
                "slicing:",
                "  nominal_slice_size: 128",
                "  size_gate_px: 4",
                "sweep:",
                "  name: unified_models",
                "  axes:",
                "    model.ultralytics: [yolo26n, yolo26s]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. `sati prepare -c <sweep_cfg>` must work despite the active sweep block.
    prep = runner.invoke(app, ["prepare", "-c", str(sweep_cfg)])
    assert prep.exit_code == 0, prep.output

    # 2. Stage the group-axis sweep and inspect it via `inspect config --resolved <sweep_dir>`.
    init_res = runner.invoke(app, ["train", "-c", str(sweep_cfg), "--init", "--yes"])
    assert init_res.exit_code == 0, init_res.output
    sweep_dir = runs_dir / "unified" / "sweeps" / "unified_models"
    insp = runner.invoke(app, ["inspect", "config", "--resolved", str(sweep_dir), "--format", "json"])
    assert insp.exit_code == 0, insp.output
    payload = json.loads(insp.stdout)
    assert payload["valid"] is True
    assert payload["sweep"]["work"]["fits_outstanding"] == 2
    assert len(payload["sweep"]["deferred_checks"]) == 0


def test_training_val_parity_knobs_defaults_hashing_and_callbacks(tmp_path):
    anns = _make_coco_dataset(tmp_path)
    base_cfg = compose_and_resolve(
        [f"data.source.uri={anns}", "model.num_classes=1", "slicing.nominal_slice_size=128"],
        command="train",
    )
    pad_cfg = compose_and_resolve(
        [
            f"data.source.uri={anns}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "training.val_rect_pad=true",
        ],
        command="train",
    )
    amp_cfg = compose_and_resolve(
        [
            f"data.source.uri={anns}",
            "model.num_classes=1",
            "slicing.nominal_slice_size=128",
            "training.val_amp=true",
        ],
        command="train",
    )
    assert base_cfg.training.val_rect_pad is False
    assert base_cfg.training.val_amp is False
    assert config_hash(base_cfg, "train") != config_hash(pad_cfg, "train")
    assert config_hash(base_cfg, "train") != config_hash(amp_cfg, "train")
    assert config_hash(base_cfg, "eval") == config_hash(pad_cfg, "eval")
    assert config_hash(base_cfg, "eval") == config_hash(amp_cfg, "eval")

    # Default (val_rect_pad=False, val_amp=False): disables rect/pad, resets loader, forces FP32 val
    reset_calls = [0]
    dataset = SimpleNamespace(rect=True, batch_shapes=np.full((3, 2), 160, dtype=int))
    loader = SimpleNamespace(dataset=dataset, reset=lambda: reset_calls.__setitem__(0, reset_calls[0] + 1))
    tracker_default = _EpochTracker(
        cfg=base_cfg, evaluator=None, native_root=tmp_path / "nat1", resuming=False
    )
    tracker_default.on_train_start(SimpleNamespace(test_loader=loader))
    assert dataset.rect is False
    assert np.all(dataset.batch_shapes == 128)
    assert reset_calls[0] == 1

    val_train = SimpleNamespace(training=True, args=SimpleNamespace(quantize=16))
    val_standalone = SimpleNamespace(training=False, args=SimpleNamespace(quantize=16))
    tracker_default.on_val_start(val_train)
    tracker_default.on_val_start(val_standalone)
    assert val_train.args.quantize is None
    assert val_standalone.args.quantize == 16

    # Opt-in (val_rect_pad=True, val_amp=True): preserves Ultralytics defaults untouched
    dataset2 = SimpleNamespace(rect=True, batch_shapes=np.full((3, 2), 160, dtype=int))
    reset_calls2 = [0]
    loader2 = SimpleNamespace(dataset=dataset2, reset=lambda: reset_calls2.__setitem__(0, reset_calls2[0] + 1))
    tracker_pad = _EpochTracker(
        cfg=pad_cfg, evaluator=None, native_root=tmp_path / "nat2", resuming=False
    )
    tracker_pad.on_train_start(SimpleNamespace(test_loader=loader2))
    assert dataset2.rect is True
    assert np.all(dataset2.batch_shapes == 160)
    assert reset_calls2[0] == 0

    val_amp_obj = SimpleNamespace(training=True, args=SimpleNamespace(quantize=16))
    tracker_amp = _EpochTracker(
        cfg=amp_cfg, evaluator=None, native_root=tmp_path / "nat3", resuming=False
    )
    tracker_amp.on_val_start(val_amp_obj)
    assert val_amp_obj.args.quantize == 16

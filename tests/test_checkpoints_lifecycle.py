"""Portable checkpoint and Honbu collision-safe/resume lifecycle integration contracts."""

from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np
import pytest
import yaml
from honbu import RefusalError
from honbu.core.targets import prepare_target, validate_destructive_target
from honbu.flow import Manifest, open_run

import sati
from sati.backends import BackendTrainingArtifacts
from sati.checkpoints import (
    apply_inference_contract,
    build_inference_contract,
    embed_inference_contract,
    extract_inference_contract,
    finalize_checkpoint,
    read_checkpoint_metadata,
    write_checkpoint_metadata,
)
from sati.config_loader import resolve_configuration
from sati.errors import CheckpointContractError
from sati.hashing import (
    checkpoint_hash,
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
from sati.train import TrainRefusedError, canonical_last_checkpoint, execute_train_run


def _resolution(tmp_path, *, command="train", extra=()):
    return resolve_configuration(
        [
            "data.source.uri=unused.json",
            f"data.prepared.uri={tmp_path}/prepared",
            "model.num_classes=2",
            f"output_root={tmp_path}",
            "training_outputs.dir=run",
            "training_outputs.dir_template=null",
            *extra,
        ],
        command=command,
        base_dir=tmp_path,
    )


def test_checkpoint_contract_embed_hash_name_and_torch_free_metadata(tmp_path):
    torch = pytest.importorskip("torch")
    _, res, _ = _resolution(tmp_path)
    cfg = res.config
    source = tmp_path / "native.pt"
    torch.save({"model": {"weight": torch.tensor([1.0])}}, source)
    contract = build_inference_contract(cfg, class_mapping={0: "ring", 1: "spiral"})
    assert contract.sati_version == sati.__version__
    artifact, digest = finalize_checkpoint(
        source,
        role="best",
        output_dir=tmp_path / "checkpoints",
        contract=contract,
    )
    assert artifact.name == f"best.{digest.removeprefix('sha256:')[:6]}.pt"
    assert checkpoint_hash(artifact) == digest
    assert extract_inference_contract(artifact) == contract
    metadata = write_checkpoint_metadata(
        artifact.parent,
        contract=contract,
        checkpoints={"best": (artifact, digest)},
    )
    assert read_checkpoint_metadata(metadata)["checkpoints"]["best"]["checkpoint_hash"] == digest


def test_collision_clobber_and_failed_manifest_via_honbu(tmp_path):
    with pytest.raises(RefusalError, match="containment root"):
        validate_destructive_target(tmp_path, containment_root=tmp_path)
    with pytest.raises(RefusalError, match="outside its containment root"):
        validate_destructive_target(tmp_path / "outside", containment_root=tmp_path / "runs")

    target = tmp_path / "runs" / "one"
    target.mkdir(parents=True)
    (target / "existing").write_text("x")
    with pytest.raises(RefusalError, match="not empty"):
        prepare_target(target, containment_root=tmp_path / "runs")
    prepare_target(target, containment_root=tmp_path / "runs", clobber=True)
    assert list(target.iterdir()) == []

    loaded, res, _ = _resolution(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        with open_run(res, composed=loaded.composed, project=SATI_PROJECT, argv_text="train"):
            raise RuntimeError("boom")

    root = tmp_path / "run"
    manifest = Manifest.load(root)
    assert manifest.state == "failed"
    assert manifest.data["failure"] == {"kind": "RuntimeError", "message": "boom"}
    assert (root / "config" / "resolved.yaml").is_file()
    assert (root / "config" / "cli.txt").is_file()
    assert not (root / "run_manifest.json").exists()


def test_resume_refuses_completed_and_config_drift_and_continues_failed_run(tmp_path, monkeypatch):
    # Prepare a fake prepared tree
    prepared = tmp_path / "prepared"
    yolo = prepared / "yolo"
    yolo.mkdir(parents=True)
    _, probe_res, _ = _resolution(tmp_path)
    dataset_digest = "sha256:" + "d" * 64
    prepared_digest = prepared_dataset_hash(dataset_digest, probe_res.config.slicing)
    (yolo / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(yolo),
                "train": "images/training",
                "val": "images/validation",
                "names": {0: "ring", 1: "spiral"},
                "sati_dataset_hash": dataset_digest,
                "sati_prepared_dataset_hash": prepared_digest,
                "sati_preprocessing_hash": preprocessing_hash(probe_res.config.slicing),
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
                "dataset_hash": HashWithSource(value=dataset_digest, source={"version": "3"}),
                "prepared_dataset_hash": HashWithSource(
                    value=prepared_digest, source={"version": "2"}
                ),
            },
        ),
        prepared / "manifests",
    )

    loaded, res, _ = _resolution(tmp_path)

    def fake_finalize(source, *, role, output_dir, contract):
        output_dir.mkdir(parents=True, exist_ok=True)
        digest = "sha256:" + (role[0] * 64)
        destination = output_dir / f"{role}.{digest[-6:]}.pt"
        shutil.copy2(source, destination)
        return destination, digest

    monkeypatch.setattr("sati.train.finalize_checkpoint", fake_finalize)

    # First attempt: fail inside metrics step after fit completed
    class SucceedFitBackend:
        def __init__(self):
            self.train_calls = 0

        def train(self, data_yaml, cfg, *, resume_from=None):
            self.train_calls += 1
            root = cfg.training_outputs.backend.dir / "ultralytics"
            weights = root / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            best, last = weights / "best.pt", weights / "last.pt"
            best.write_bytes(b"best")
            last.write_bytes(b"last")
            (root / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.5\n")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                live = Manifest.load(cfg.training_outputs.dir)
                if (live.data.get("progress") or {}).get("epochs_completed") == 1:
                    break
                time.sleep(0.05)
            assert live.data["progress"]["epoch"] == 1
            assert live.data["best"]["metrics"]["validation.map50"] == 0.5
            return BackendTrainingArtifacts(root=root, best=best, last=last)

    backend = SucceedFitBackend()
    monkeypatch.setattr(
        "sati.train.normalize_epoch_metrics",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("metrics crash")),
    )
    with pytest.raises(RuntimeError, match="metrics crash"):
        with open_run(res, composed=loaded.composed, project=SATI_PROJECT, argv_text="train") as run:
            execute_train_run(run, backend=backend)

    run_dir = tmp_path / "run"
    assert Manifest.load(run_dir).state == "failed"
    assert backend.train_calls == 1

    # Config drift on resume is refused
    _, drifted_res, _ = _resolution(tmp_path, extra=["training.epochs=999"])
    with pytest.raises(RefusalError, match="config_hash"):
        with open_run(
            drifted_res,
            composed=loaded.composed,
            project=SATI_PROJECT,
            resume=True,
        ):
            pass

    # Resuming with original config skips satisfied `gate` and `fit`, completes `metrics` + `figures`
    from sati import train as train_mod

    monkeypatch.undo()
    monkeypatch.setattr("sati.train.finalize_checkpoint", fake_finalize)
    replayed_loaded, replayed_res, _ = resolve_configuration(
        command="train", resolved=run_dir, base_dir=tmp_path
    )
    with open_run(
        replayed_res,
        composed=replayed_loaded.composed,
        project=SATI_PROJECT,
        resume=True,
    ) as run:
        ckpt, _ = train_mod.execute_train_run(run, backend=backend)
    assert backend.train_calls == 1  # `fit` was skipped!
    assert ckpt.is_file()
    assert Manifest.load(run_dir).state == "completed"

    # Resuming a completed run is refused
    with pytest.raises(RefusalError, match="cannot resume a completed run"):
        with open_run(
            replayed_res,
            composed=replayed_loaded.composed,
            project=SATI_PROJECT,
            resume=True,
        ):
            pass


def test_resume_requires_existing_canonical_last_checkpoint(tmp_path):
    _, res, _ = _resolution(tmp_path)
    cfg = res.config
    checkpoint_dir = cfg.training_outputs.checkpoints.dir
    checkpoint_dir.mkdir(parents=True)
    metadata = checkpoint_dir / "checkpoint_metadata.json"
    metadata.write_text(json.dumps({"checkpoints": {"last": {"path": "last.abc123.pt"}}}))
    with pytest.raises(TrainRefusedError, match="missing"):
        canonical_last_checkpoint(cfg)
    checkpoint = checkpoint_dir / "last.abc123.pt"
    checkpoint.write_bytes(b"last")
    assert canonical_last_checkpoint(cfg) == checkpoint


def _write_fake_prepared_for_lifecycle(tmp_path):
    prepared = tmp_path / "prepared"
    yolo = prepared / "yolo"
    yolo.mkdir(parents=True, exist_ok=True)
    _, probe_res, _ = _resolution(tmp_path)
    dataset_digest = "sha256:" + "d" * 64
    prepared_digest = prepared_dataset_hash(dataset_digest, probe_res.config.slicing)
    (yolo / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(yolo),
                "train": "images/training",
                "val": "images/validation",
                "names": {0: "ring", 1: "spiral"},
                "sati_dataset_hash": dataset_digest,
                "sati_prepared_dataset_hash": prepared_digest,
                "sati_preprocessing_hash": preprocessing_hash(probe_res.config.slicing),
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
                "dataset_hash": HashWithSource(value=dataset_digest, source={"version": "3"}),
                "prepared_dataset_hash": HashWithSource(
                    value=prepared_digest, source={"version": "2"}
                ),
            },
        ),
        prepared / "manifests",
    )


def test_resume_interrupted_fit_uses_native_last_pt_and_refuses_without_checkpoint(
    tmp_path, monkeypatch
):
    _write_fake_prepared_for_lifecycle(tmp_path)

    def fake_finalize(source, *, role, output_dir, contract):
        output_dir.mkdir(parents=True, exist_ok=True)
        digest = "sha256:" + (role[0] * 64)
        destination = output_dir / f"{role}.{digest[-6:]}.pt"
        shutil.copy2(source, destination)
        return destination, digest

    monkeypatch.setattr("sati.train.finalize_checkpoint", fake_finalize)

    # 1. Interrupted fit writes native backend/ultralytics/weights/last.pt and crashes.
    class InterruptedFitBackend:
        def __init__(self):
            self.resume_args = []

        def train(self, data_yaml, cfg, *, resume_from=None):
            self.resume_args.append(resume_from)
            root = cfg.training_outputs.backend.dir / "ultralytics"
            weights = root / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            last = weights / "last.pt"
            if len(self.resume_args) == 1:
                last.write_bytes(b"native-last-epoch-1")
                raise RuntimeError("interrupted mid-fit")
            best = weights / "best.pt"
            best.write_bytes(b"best")
            last.write_bytes(b"last")
            (root / "results.csv").write_text("epoch,metrics/mAP50(B)\n0,0.4\n1,0.6\n")
            return BackendTrainingArtifacts(root=root, best=best, last=last)

    loaded, res, _ = _resolution(tmp_path)
    backend = InterruptedFitBackend()
    with pytest.raises(RuntimeError, match="interrupted mid-fit"):
        with open_run(res, composed=loaded.composed, project=SATI_PROJECT, argv_text="train") as run:
            execute_train_run(run, backend=backend)

    run_dir = tmp_path / "run"
    expected_native_last = run_dir / "backend" / "ultralytics" / "weights" / "last.pt"
    assert expected_native_last.is_file()
    assert Manifest.load(run_dir).state == "failed"

    replayed_loaded, replayed_res, _ = resolve_configuration(
        command="train", resolved=run_dir, base_dir=tmp_path
    )
    with open_run(
        replayed_res,
        composed=replayed_loaded.composed,
        project=SATI_PROJECT,
        resume=True,
    ) as run:
        ckpt, _ = execute_train_run(run, backend=backend)

    assert backend.resume_args == [None, expected_native_last]
    assert ckpt.is_file()
    assert Manifest.load(run_dir).state == "completed"

    # 2. Interrupted fit that never produced any checkpoint still refuses on resume.
    class CrashBeforeCheckpointBackend:
        def train(self, data_yaml, cfg, *, resume_from=None):
            raise RuntimeError("crashed before first checkpoint")

    loaded_no_ckpt, res_no_ckpt, _ = _resolution(
        tmp_path, extra=["training_outputs.dir=run_no_ckpt"]
    )
    crash_backend = CrashBeforeCheckpointBackend()
    with pytest.raises(RuntimeError, match="crashed before first checkpoint"):
        with open_run(
            res_no_ckpt,
            composed=loaded_no_ckpt.composed,
            project=SATI_PROJECT,
            argv_text="train",
        ) as run:
            execute_train_run(run, backend=crash_backend)

    no_ckpt_dir = tmp_path / "run_no_ckpt"
    reloaded_no_ckpt, res_no_ckpt_replay, _ = resolve_configuration(
        command="train", resolved=no_ckpt_dir, base_dir=tmp_path
    )
    with pytest.raises(TrainRefusedError, match="last_checkpoint"):
        with open_run(
            res_no_ckpt_replay,
            composed=reloaded_no_ckpt.composed,
            project=SATI_PROJECT,
            resume=True,
        ) as run:
            execute_train_run(run, backend=crash_backend)


def test_apply_inference_contract_rejects_tampered_class_mapping_hash(tmp_path):
    torch = pytest.importorskip("torch")
    _, res, _ = _resolution(tmp_path)
    cfg = res.config
    source = tmp_path / "native.pt"
    torch.save({"model": {"weight": torch.tensor([1.0])}}, source)
    contract = build_inference_contract(cfg, class_mapping={0: "ring", 1: "spiral"})
    tampered = contract.model_copy(
        update={
            "hashes": {
                **contract.hashes,
                "class_mapping_hash": "sha256:" + "0" * 64,
            }
        }
    )
    embed_inference_contract(source, tampered)

    _, infer_res, _ = resolve_configuration(
        [
            "data.source.uri=unused.json",
            "model.num_classes=2",
            f"output_root={tmp_path}",
        ],
        command="infer",
        base_dir=tmp_path,
    )
    with pytest.raises(
        CheckpointContractError,
        match="checkpoint class_mapping_hash failed verification",
    ):
        apply_inference_contract(infer_res.config, source)


@pytest.mark.skipif(
    not os.environ.get("SATI_RUN_TRIPWIRE"),
    reason="set SATI_RUN_TRIPWIRE=1 for real Ultralytics checkpoint round trip",
)
def test_real_ultralytics_finalized_checkpoint_round_trip(tmp_path):
    from ultralytics import YOLO

    _, res, _ = resolve_configuration(
        [
            "data.source.uri=unused.json",
            "data.prepared.uri=unused-prepared",
            "model.num_classes=80",
            "model.imgsz=640",
            f"output_root={tmp_path}",
            "training_outputs.dir=run",
            "training_outputs.dir_template=null",
        ],
        command="train",
        base_dir=tmp_path,
    )
    model = YOLO("yolo26n.pt")
    source = __import__("pathlib").Path(model.ckpt_path)
    contract = build_inference_contract(
        res.config,
        class_mapping={index: str(index) for index in range(80)},
    )
    artifact, digest = finalize_checkpoint(
        source,
        role="best",
        output_dir=tmp_path / "checkpoints",
        contract=contract,
    )
    reloaded = YOLO(str(artifact))
    reloaded.predict(np.zeros((640, 640, 3), np.uint8), imgsz=640, verbose=False)
    assert checkpoint_hash(artifact) == digest

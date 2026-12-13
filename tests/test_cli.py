"""CLI lifecycle, Option A dual-mode, guardrails, init, and refusal contracts."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from honbu import HonbuError, RefusalError
from honbu.flow import Manifest
from pydantic import ValidationError
from typer.testing import CliRunner

import sati.checkpoints as checkpoints_mod
import sati.cli as cli
from sati.backends import BackendTrainingArtifacts, SliceDetection
from sati.checkpoints import InferenceContract
from sati.cli import app
from sati.config_loader import resolve_configuration
from sati.errors import (
    CheckpointContractError,
    MissingDependencyError,
    PreprocessingOverrideRefused,
    SatiError,
)
from sati.hashing import (
    checkpoint_hash,
    class_mapping_hash,
    class_mapping_hash_full_source,
    config_hash,
    model_config_hash,
    prepared_dataset_hash,
    prepared_dataset_hash_full_source,
    prepared_dataset_id,
    preprocessing_hash,
)
from sati.io import IngestError
from sati.manifests import VALIDATION_RESULTS_SCHEMA, read_manifest
from sati.train import TrainRefusedError

runner = CliRunner()


# --------------------------------------------------------------------------- #
# refusal & error exit codes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "error",
    [
        RefusalError("output directory is not empty"),
        IngestError("COCO source not found"),
        TrainRefusedError("no prepared dataset"),
        PreprocessingOverrideRefused("nominal_slice_size", 512, 640),
        CheckpointContractError("checkpoint lacks sati_inference_contract"),
        MissingDependencyError("pycocotools is required"),
        SatiError("generic domain refusal"),
    ],
)
def test_sati_and_honbu_errors_exit_cleanly_with_code_1(monkeypatch, capsys, error):
    def boom() -> None:
        raise error

    monkeypatch.setattr(cli, "app", boom)
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert str(error) in (captured.err + captured.out)


def test_all_user_facing_errors_share_honbu_base():
    assert issubclass(SatiError, HonbuError)
    assert issubclass(CheckpointContractError, ValueError)
    assert issubclass(MissingDependencyError, RuntimeError)
    for cls in (
        IngestError,
        TrainRefusedError,
        PreprocessingOverrideRefused,
        CheckpointContractError,
        MissingDependencyError,
    ):
        assert issubclass(cls, SatiError)
        assert issubclass(cls, HonbuError)


def test_unknown_dash_prefixed_option_is_rejected_with_code_1():
    result = runner.invoke(app, ["prepare", "--not-a-sati-option"])
    assert result.exit_code == 1
    assert "--not-a-sati-option" in result.output


# --------------------------------------------------------------------------- #
# convert & positional [CONFIG]
# --------------------------------------------------------------------------- #


def _write_tiny_coco(tmp_path: Path) -> Path:
    for i, (w, h) in enumerate(((180, 140), (180, 140)), start=1):
        img = np.zeros((h, w, 3), np.uint8)
        img[20:70, 30:90] = 200
        cv2.imwrite(str(tmp_path / f"img{i}.png"), img)
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "img1.png", "width": 180, "height": 140},
                    {"id": 2, "file_name": "img2.png", "width": 180, "height": 140},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [30, 20, 60, 50]},
                    {"id": 2, "image_id": 2, "category_id": 1, "bbox": [30, 20, 60, 50]},
                ],
                "categories": [{"id": 1, "name": "ring"}, {"id": 2, "name": "spiral"}],
            }
        )
    )
    return annotations


def test_convert_exact_resolved_replay_needs_no_output_override(tmp_path):
    annotations = _write_tiny_coco(tmp_path)
    output = tmp_path / "converted"
    _, res, _ = resolve_configuration(
        [
            f"data.source.uri={annotations}",
            "model.num_classes=2",
            f"output_root={tmp_path}",
            "prepare_outputs.dir=converted",
            "prepare_outputs.dir_template=null",
        ],
        command="convert",
        base_dir=tmp_path,
    )
    resolved = tmp_path / "resolved.yaml"
    resolved.write_text(
        yaml.safe_dump(
            res.portable.model_dump(mode="json", exclude_none=False),
            sort_keys=False,
        )
    )
    result = runner.invoke(
        app,
        ["convert", "--resolved", str(resolved), "--to", "manifests"],
    )
    assert result.exit_code == 0, result.output
    assert (output / "config" / "resolved.yaml").is_file()
    cli_txt = (output / "config" / "cli.txt").read_text().strip()
    assert cli_txt.startswith("sati convert ")
    assert "--resolved" in cli_txt and str(resolved) in cli_txt
    assert "--to" in cli_txt and "manifests" in cli_txt
    assert (output / "manifests" / "fullframes.parquet").is_file()
    manifest = Manifest.load(output)
    assert manifest.state == "completed"
    assert manifest.data["artifacts"]["convert_manifests"] == "manifests"


def test_positional_config_resolution_and_ambiguity_refusal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    annotations = _write_tiny_coco(tmp_path)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "custom.yaml").write_text(
        yaml.safe_dump(
            {
                "defaults": [
                    {"/base": "default"},
                    {"/data": "coco"},
                    {"/model": "yolo26n"},
                    {"/slicing": "default"},
                    {"/recombination": "default"},
                    {"/prediction": "default"},
                    {"/training": "default"},
                    {"/rendering": "default"},
                    "_self_",
                ],
                "experiment": {"name": "custom"},
                "data": {"source": {"uri": str(annotations)}},
                "model": {"num_classes": 2},
            },
            sort_keys=False,
        )
    )
    out = tmp_path / "out_pos"
    res = runner.invoke(app, ["convert", "custom", "--output", str(out), "--to", "manifests"])
    assert res.exit_code == 0, res.output
    assert (out / "manifests" / "fullframes.parquet").is_file()

    # Ambiguous stem present both in CWD and under ./configs
    shutil.copy2(configs / "custom.yaml", tmp_path / "dup.yaml")
    shutil.copy2(configs / "custom.yaml", configs / "dup.yaml")
    amb = runner.invoke(app, ["convert", "dup", "--output", str(tmp_path / "out_dup")])
    assert amb.exit_code == 1
    assert "ambiguous" in amb.output.lower() or "dup.yaml" in amb.output


# --------------------------------------------------------------------------- #
# Option A dual-mode eval / infer / export + guardrails
# --------------------------------------------------------------------------- #


class _FakeCliBackend:
    """Torch-free backend supporting train, predict, and export for CLI integration tests."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.train_calls = 0
        self.loaded: list[Path] = []
        self.exported: list[tuple[Path, str]] = []

    def train(self, data_yaml, cfg, *, resume_from=None):
        self.train_calls += 1
        root = cfg.training_outputs.backend.dir / "ultralytics"
        weights = root / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        best, last = weights / "best.pt", weights / "last.pt"
        best.write_bytes(b"fake-best-checkpoint")
        last.write_bytes(b"fake-last-checkpoint")
        with (root / "results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["epoch", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "val/box_loss"],
            )
            writer.writeheader()
            writer.writerow(
                {"epoch": 1, "metrics/mAP50(B)": 0.85, "metrics/mAP50-95(B)": 0.55, "val/box_loss": 0.4}
            )
        return BackendTrainingArtifacts(
            root=root,
            best=best,
            last=last,
        )

    def load(self, model_ref):
        self.loaded.append(Path(model_ref))

    def predict(self, slices, *, imgsz, confidence_threshold, iou, agnostic_nms):
        det = SliceDetection(bbox_xyxy=(10.0, 10.0, 50.0, 50.0), score=0.9, class_id=0)
        return [[det] for _ in slices]

    def export(self, checkpoint, *, fmt, imgsz):
        self.exported.append((Path(checkpoint), fmt))
        ext = "torchscript" if fmt == "torchscript" else fmt
        out = Path(checkpoint).parent / f"native_{fmt}.{ext}"
        out.write_bytes(f"exported-{fmt}-bytes".encode())
        return out


def _setup_torch_free_contract_hooks(monkeypatch, contracts: dict[Path, InferenceContract]):
    """Replace torch-backed embed/extract/finalize so CLI tests exercise full flow without torch."""

    def _fake_finalize(source, *, role, output_dir, contract):
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = Path(source).read_bytes() + role.encode()
        staging = output_dir / f".{role}.staging.pt"
        staging.write_bytes(payload)
        digest = checkpoint_hash(staging)
        dest = output_dir / f"{role}.{digest.removeprefix('sha256:')[:6]}.pt"
        staging.replace(dest)
        contracts[dest.resolve()] = contract
        return dest, digest

    def _fake_extract(path):
        resolved = Path(path).resolve()
        if resolved in contracts:
            return contracts[resolved]
        # Fallback to sibling checkpoint_metadata.json if present
        meta = resolved.parent / "checkpoint_metadata.json"
        if meta.is_file():
            data = json.loads(meta.read_text())
            return InferenceContract.model_validate(data["contract"])
        raise AssertionError(f"no fake contract registered for {resolved}")

    monkeypatch.setattr("sati.train.finalize_checkpoint", _fake_finalize)
    monkeypatch.setattr(checkpoints_mod, "extract_inference_contract", _fake_extract)
    monkeypatch.setattr("sati.export.extract_inference_contract", _fake_extract)


def _create_prepared_and_trained_run(tmp_path: Path, monkeypatch):
    """Prepare a real tiny dataset and run `sati train` to obtain a genuine Honbu training run."""
    annotations = _write_tiny_coco(tmp_path)
    # Prepare via materialize_dataset with explicit training/validation splits
    from sati.config_loader import compose_and_resolve
    from sati.io import apply_split_override, ingest_coco
    from sati.materialize import materialize_dataset

    prep_cfg = compose_and_resolve(
        [
            f"data.source.uri={annotations}",
            "model.num_classes=2",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
        ],
        command="infer",
        base_dir=tmp_path,
    )
    ds = ingest_coco(annotations)
    frames = apply_split_override(ds.frames, {"1": "training", "2": "validation"})
    ds = type(ds)(frames=frames, annotations=ds.annotations, class_map=ds.class_map)
    prepared_dir = materialize_dataset(ds, prep_cfg, tmp_path / "prepared")

    # Add dataset/prepared hashes to manifests/_metadata.json & data.yaml (same as execute_prepare)
    meta_path = prepared_dir / "manifests" / "_metadata.json"
    meta_raw = json.loads(meta_path.read_text())
    d_hash = "sha256:" + "d" * 64
    p_hash = prepared_dataset_hash(d_hash, prep_cfg.slicing)
    meta_raw["hashes"]["dataset_hash"] = {"value": d_hash, "source": {"version": "3", "stub": "ds"}}
    meta_raw["hashes"]["prepared_dataset_hash"] = {
        "value": p_hash,
        "source": prepared_dataset_hash_full_source(d_hash, prep_cfg.slicing),
    }
    meta_raw["hashes"]["class_mapping_hash"] = {
        "value": class_mapping_hash({0: "ring", 1: "spiral"}),
        "source": class_mapping_hash_full_source({0: "ring", 1: "spiral"}),
    }
    meta_path.write_text(json.dumps(meta_raw, indent=2))
    data_yaml_path = prepared_dir / "yolo" / "data.yaml"
    data_yaml = yaml.safe_load(data_yaml_path.read_text())
    data_yaml["sati_dataset_hash"] = d_hash
    data_yaml["sati_prepared_dataset_hash"] = p_hash
    data_yaml["sati_preprocessing_hash"] = preprocessing_hash(prep_cfg.slicing)
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False))

    contracts: dict[Path, InferenceContract] = {}
    _setup_torch_free_contract_hooks(monkeypatch, contracts)
    backend = _FakeCliBackend(tmp_path)
    monkeypatch.setattr("sati.train.UltralyticsBackend", lambda: backend)
    monkeypatch.setattr("sati.evaluation.UltralyticsBackend", lambda: backend)
    monkeypatch.setattr("sati.infer.UltralyticsBackend", lambda: backend)
    monkeypatch.setattr("sati.export.UltralyticsBackend", lambda: backend)

    run_dir = tmp_path / "runs" / "train_run"
    result = runner.invoke(
        app,
        [
            "train",
            f"data.source.uri={annotations}",
            f"data.prepared.uri={prepared_dir}",
            "model.num_classes=2",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
            f"output_root={tmp_path / 'runs'}",
            "training_outputs.dir=train_run",
            "training_outputs.dir_template=null",
        ],
    )
    assert result.exit_code == 0, result.output
    return run_dir, prepared_dir, backend, contracts


def test_option_a_dual_mode_eval_infer_export_and_guardrails(tmp_path, monkeypatch):
    run_dir, prepared_dir, backend, contracts = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    train_manifest = Manifest.load(run_dir)
    assert train_manifest.state == "completed"
    best_ckpt = (run_dir / train_manifest.data["artifacts"]["best_checkpoint"]).resolve()
    last_ckpt = (run_dir / train_manifest.data["artifacts"]["last_checkpoint"]).resolve()
    resolved_bytes_before = (run_dir / "config" / "resolved.yaml").read_bytes()

    # 1. Augmenting eval (default leaf -> <run_dir>/eval/eval/ using best_checkpoint)
    r_eval = runner.invoke(app, ["eval", str(run_dir)])
    assert r_eval.exit_code == 0, r_eval.output
    default_eval_dir = run_dir / "eval" / "eval"
    assert (default_eval_dir / "results" / "validation_results.parquet").is_file()
    assert (default_eval_dir / "metrics" / "metrics.json").is_file()
    assert backend.loaded[-1] == best_ckpt

    # 2. Named augmenting eval + explicit --checkpoint override + clobber isolation
    r_named = runner.invoke(
        app,
        [
            "eval",
            str(run_dir),
            "--name",
            "iou50",
            "--checkpoint",
            str(last_ckpt),
            "recombination.cross_level.iou_threshold=0.5",
        ],
    )
    assert r_named.exit_code == 0, r_named.output
    named_eval_dir = run_dir / "eval" / "iou50"
    assert (named_eval_dir / "results" / "validation_results.parquet").is_file()
    assert backend.loaded[-1] == last_ckpt
    # Collision refusal without --clobber
    r_collide = runner.invoke(app, ["eval", str(run_dir), "--name", "iou50"])
    assert r_collide.exit_code == 1
    # --clobber clears only eval/iou50/, leaving eval/eval/ and training artifacts intact
    marker = named_eval_dir / "stale.txt"
    marker.write_text("old")
    r_clobber = runner.invoke(app, ["eval", str(run_dir), "--name", "iou50", "--clobber"])
    assert r_clobber.exit_code == 0, r_clobber.output
    assert not marker.exists()
    assert (default_eval_dir / "metrics" / "metrics.json").is_file()
    assert best_ckpt.is_file()

    # 3. Augmenting infer (<run_dir>/infer/survey_a/)
    imgs = tmp_path / "survey_imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "frame1.png"), np.zeros((140, 180, 3), np.uint8))
    r_infer = runner.invoke(
        app,
        [
            "infer",
            str(run_dir),
            "--input",
            str(imgs),
            "--name",
            "survey_a",
            "rendering.enabled=false",
        ],
    )
    assert r_infer.exit_code == 0, r_infer.output
    infer_leaf = run_dir / "infer" / "survey_a"
    assert (infer_leaf / "results" / "predictions.parquet").is_file()
    table = read_manifest(infer_leaf / "results" / "predictions.parquet", VALIDATION_RESULTS_SCHEMA)
    assert {row["fullframe_id"] for row in table.to_pylist()} == {"frame1"}

    # 4. Multiple augmenting exports (onnx then torchscript)
    r_exp_onnx = runner.invoke(app, ["export", str(run_dir), "--format", "onnx"])
    assert r_exp_onnx.exit_code == 0, r_exp_onnx.output
    r_exp_ts = runner.invoke(app, ["export", str(run_dir), "--format", "torchscript"])
    assert r_exp_ts.exit_code == 0, r_exp_ts.output
    assert (run_dir / "exports" / "onnx" / "models" / "inference_config.yaml").is_file()
    assert (run_dir / "exports" / "torchscript" / "models" / "inference_config.yaml").is_file()

    # Training manifest stays completed, config/resolved.yaml immutable, all artifacts & exports recorded
    final_manifest = Manifest.load(run_dir)
    assert final_manifest.state == "completed"
    assert (run_dir / "config" / "resolved.yaml").read_bytes() == resolved_bytes_before
    artifacts = final_manifest.data["artifacts"]
    assert "eval/eval/results" in artifacts
    assert "eval/iou50/metrics" in artifacts
    assert "infer/survey_a/results" in artifacts
    assert "export/onnx/model" in artifacts
    assert "export/torchscript/model" in artifacts
    export_events = [
        ev for ev in final_manifest.data["timeline"] if ev.get("event") == "export:completed"
    ]
    assert len(export_events) == 2
    assert export_events[0]["checkpoint_hash"] == export_events[1]["checkpoint_hash"]
    assert export_events[0]["model_hash"] != export_events[1]["model_hash"]
    invocations = [inv.get("argv", "") for inv in final_manifest.data.get("invocations", [])]
    assert any(
        cmd.startswith("sati eval ") and "--name iou50" in cmd and "--checkpoint" in cmd
        for cmd in invocations
    )
    assert any(
        cmd.startswith("sati infer ") and "--name survey_a" in cmd and "--input" in cmd
        for cmd in invocations
    )
    assert any(
        cmd.startswith("sati export ") and "--format onnx" in cmd for cmd in invocations
    )

    # 5. Standalone eval / infer / export (--checkpoint without [RUN_DIR])
    standalone_root = tmp_path / "standalone_runs"
    r_sa_eval = runner.invoke(
        app,
        [
            "eval",
            "--checkpoint",
            str(best_ckpt),
            f"data.prepared.uri={prepared_dir}",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
            f"output_root={standalone_root}",
            "eval_outputs.dir=sa_eval",
            "eval_outputs.dir_template=null",
        ],
    )
    assert r_sa_eval.exit_code == 0, r_sa_eval.output
    assert (standalone_root / "sa_eval" / "manifest.json").is_file()
    sa_eval_cli = (standalone_root / "sa_eval" / "config" / "cli.txt").read_text().strip()
    assert sa_eval_cli.startswith("sati eval ")
    assert "--checkpoint" in sa_eval_cli and str(best_ckpt) in sa_eval_cli
    assert "eval_outputs.dir=sa_eval" in sa_eval_cli
    assert Manifest.load(standalone_root / "sa_eval").state == "completed"

    r_sa_infer = runner.invoke(
        app,
        [
            "infer",
            "--checkpoint",
            str(best_ckpt),
            "--input",
            str(imgs),
            "slicing.nominal_slice_size=128",
            "rendering.enabled=false",
            f"output_root={standalone_root}",
            "infer_outputs.dir=sa_infer",
            "infer_outputs.dir_template=null",
        ],
    )
    assert r_sa_infer.exit_code == 0, r_sa_infer.output
    assert (standalone_root / "sa_infer" / "results" / "predictions.parquet").is_file()
    assert Manifest.load(standalone_root / "sa_infer").state == "completed"

    r_sa_export = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(best_ckpt),
            "--format",
            "onnx",
            "slicing.nominal_slice_size=128",
            f"output_root={standalone_root}",
            "export_outputs.dir=sa_export",
            "export_outputs.dir_template=null",
        ],
    )
    assert r_sa_export.exit_code == 0, r_sa_export.output
    sa_export_manifest = Manifest.load(standalone_root / "sa_export")
    assert sa_export_manifest.state == "completed"
    assert "model_hash" in sa_export_manifest.data["hashes"]
    assert "checkpoint_hash" in sa_export_manifest.data["hashes"]
    assert (standalone_root / "sa_export" / "models" / "inference_config.yaml").is_file()

    # 6. Guardrails
    authored_yaml = tmp_path / "exp.yaml"
    authored_yaml.write_text("experiment:\n  name: demo\n")
    r_yaml_pos = runner.invoke(app, ["eval", str(authored_yaml)])
    assert r_yaml_pos.exit_code == 1
    assert f"-c {authored_yaml} --checkpoint" in r_yaml_pos.output

    not_a_run = tmp_path / "not_a_run"
    not_a_run.mkdir()
    r_non_run = runner.invoke(app, ["eval", str(not_a_run)])
    assert r_non_run.exit_code == 1
    assert "config/resolved.yaml" in r_non_run.output

    r_train_rundir = runner.invoke(app, ["train", str(run_dir)])
    assert r_train_rundir.exit_code == 1
    assert "--resolved" in r_train_rundir.output or "--fork-from" in r_train_rundir.output

    r_sa_name = runner.invoke(
        app, ["eval", "--checkpoint", str(best_ckpt), "--name", "bad"]
    )
    assert r_sa_name.exit_code == 1
    assert "--name" in r_sa_name.output

    r_no_source = runner.invoke(app, ["eval"])
    assert r_no_source.exit_code == 1
    assert "--checkpoint" in r_no_source.output


# --------------------------------------------------------------------------- #
# sati init
# --------------------------------------------------------------------------- #


def test_sati_init_minimal_all_dry_run_clobber_and_from(tmp_path):
    dest = tmp_path / "configs"

    # --dry-run writes nothing
    dry = runner.invoke(app, ["init", str(tmp_path), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert not dest.exists()
    assert "config.yaml" in dry.output
    assert "rendering/style.toml" in dry.output

    # Default minimal scope materializes config closure + rendering/style.toml, excludes AGENTS.md
    minimal = runner.invoke(app, ["init", str(tmp_path), "--minimal"])
    assert minimal.exit_code == 0, minimal.output
    assert (dest / "config.yaml").is_file()
    assert (dest / "base" / "default.yaml").is_file()
    assert (dest / "rendering" / "style.toml").is_file()
    assert not (dest / "AGENTS.md").exists()
    assert not (dest / "__init__.py").exists()
    # Minimal does not copy unselected options (e.g. data/yolo.yaml when config.yaml picks coco)
    assert not (dest / "data" / "yolo.yaml").exists()

    # Existing edits are preserved unless --clobber is passed
    style_path = dest / "rendering" / "style.toml"
    original_style = style_path.read_text()
    style_path.write_text("# custom edit\n" + original_style)
    rerun = runner.invoke(app, ["init", str(tmp_path)])
    assert rerun.exit_code == 0, rerun.output
    assert style_path.read_text().startswith("# custom edit\n")
    clobbered = runner.invoke(app, ["init", str(tmp_path), "--clobber"])
    assert clobbered.exit_code == 0, clobbered.output
    assert style_path.read_text() == original_style

    # --from pulls only newly referenced packaged options and skips local-only ones
    (dest / "model" / "local_only.yaml").write_text("num_classes: 3\n")
    edited = dest / "custom_exp.yaml"
    edited.write_text(
        yaml.safe_dump(
            {
                "defaults": [
                    {"/base": "default"},
                    {"/data": "yolo"},
                    {"/model": "local_only"},
                    {"/slicing": "default"},
                    {"/recombination": "default"},
                    {"/prediction": "default"},
                    {"/training": "default"},
                    {"/rendering": "default"},
                    "_self_",
                ],
            },
            sort_keys=False,
        )
    )
    from_res = runner.invoke(app, ["init", str(tmp_path), "--from", str(edited)])
    assert from_res.exit_code == 0, from_res.output
    assert (dest / "data" / "yolo.yaml").is_file()

    # --all materializes the entire packaged defaults tree except AGENTS.md / __init__.py
    dest_all = tmp_path / "another" / "configs"
    all_res = runner.invoke(app, ["init", "--all", str(dest_all.parent)])
    assert all_res.exit_code == 0, all_res.output
    assert (dest_all / "data" / "yolo.yaml").is_file()
    assert (dest_all / "data" / "coco.yaml").is_file()
    assert (dest_all / "rendering" / "style.toml").is_file()
    assert not (dest_all / "AGENTS.md").exists()
    assert not (dest_all / "__init__.py").exists()


# --------------------------------------------------------------------------- #
# Step 3 regressions: convert safety, resolved.yaml, hashes, resume, presets
# --------------------------------------------------------------------------- #


def test_convert_output_with_spaces_and_unsafe_target_refusals(tmp_path, monkeypatch):
    src_dir = tmp_path / "source_data"
    src_dir.mkdir()
    annotations = _write_tiny_coco(src_dir)
    work_dir = tmp_path / "workspace" / "nested"
    work_dir.mkdir(parents=True)
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    base_args = [
        f"data.source.uri={annotations}",
        "model.num_classes=2",
        f"output_root={work_dir / 'runs'}",
    ]

    # Spaces, commas, and '=' in --output must not break Hydra override parsing.
    spaced_out = tmp_path / "my converted, out=1"
    ok = runner.invoke(
        app,
        ["convert", *base_args, "--output", str(spaced_out), "--to", "manifests"],
    )
    assert ok.exit_code == 0, ok.output
    assert (spaced_out / "manifests" / "fullframes.parquet").is_file()
    composed = yaml.safe_load((spaced_out / "config" / "composed.yaml").read_text())
    assert composed["prepare_outputs"]["dir"] == str(spaced_out.resolve())
    assert composed["prepare_outputs"]["dir_template"] is None

    # Re-clobbering a genuine prior SATI output outside output_root succeeds.
    reclobber = runner.invoke(
        app,
        ["convert", *base_args, "--output", str(spaced_out), "--to", "manifests", "--clobber"],
    )
    assert reclobber.exit_code == 0, reclobber.output

    # Unsafe targets are refused cleanly with exit code 1.
    for unsafe in (
        Path(tmp_path.anchor),
        fake_home,
        work_dir,
        work_dir.parent,
        src_dir,
    ):
        res = runner.invoke(
            app,
            ["convert", *base_args, "--output", str(unsafe), "--to", "manifests"],
        )
        assert res.exit_code == 1, f"expected refusal for {unsafe}, got: {res.output}"

    # --clobber on a non-empty non-SATI directory outside output_root refuses and preserves files.
    non_sati = tmp_path / "precious_notes"
    non_sati.mkdir()
    keep = non_sati / "notes.txt"
    keep.write_text("do not delete")
    refused = runner.invoke(
        app,
        ["convert", *base_args, "--output", str(non_sati), "--to", "manifests", "--clobber"],
    )
    assert refused.exit_code == 1
    assert keep.read_text() == "do not delete"


def test_augmenting_eval_accepts_resolved_yaml_and_writes_portable_paths(tmp_path, monkeypatch):
    run_dir, _, _, _ = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    resolved_yaml = run_dir / "config" / "resolved.yaml"

    res = runner.invoke(app, ["eval", str(resolved_yaml)])
    assert res.exit_code == 0, res.output
    assert (run_dir / "eval" / "eval" / "results" / "validation_results.parquet").is_file()

    aug_resolved = yaml.safe_load((run_dir / "config" / "2" / "resolved.yaml").read_text())
    assert aug_resolved["eval_outputs"]["dir"] == "eval/eval"
    assert aug_resolved["eval_outputs"]["results"]["dir"] == "results"
    assert aug_resolved["eval_outputs"]["metrics"]["dir"] == "metrics"


def test_resliced_eval_and_infer_preprocessing_hash_provenance_agreement(tmp_path, monkeypatch):
    run_dir, prepared_dir, _, _ = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    train_manifest = Manifest.load(run_dir)
    best_ckpt = (run_dir / train_manifest.data["artifacts"]["best_checkpoint"]).resolve()
    trained_prep_hash = train_manifest.data["hashes"]["preprocessing_hash"]["value"]

    standalone_root = tmp_path / "standalone_resliced"

    # 1. Standalone re-sliced eval
    r_eval = runner.invoke(
        app,
        [
            "eval",
            "--checkpoint",
            str(best_ckpt),
            f"data.prepared.uri={prepared_dir}",
            "slicing.nominal_slice_size=128",
            "slicing.overlap_ratio=0.4",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
            f"output_root={standalone_root}",
            "eval_outputs.dir=eval_resliced",
            "eval_outputs.dir_template=null",
        ],
    )
    assert r_eval.exit_code == 0, r_eval.output
    eval_dir = standalone_root / "eval_resliced"
    eval_prep_artifact = json.loads(
        (eval_dir / "config" / "hashes" / "preprocessing_hash.json").read_text()
    )
    eval_eff_artifact = json.loads(
        (eval_dir / "config" / "hashes" / "effective_preprocessing_hash.json").read_text()
    )
    eval_manifest = Manifest.load(eval_dir).data
    eval_meta = json.loads((eval_dir / "results" / "_metadata.json").read_text())
    eval_rows = read_manifest(
        eval_dir / "results" / "validation_results.parquet", VALIDATION_RESULTS_SCHEMA
    ).to_pylist()

    assert eval_prep_artifact["value"] == trained_prep_hash
    assert eval_prep_artifact["provenance"] == "checkpoint_contract"
    assert eval_eff_artifact["value"] != trained_prep_hash
    assert eval_manifest["hashes"]["preprocessing_hash"]["value"] == trained_prep_hash
    assert eval_manifest["hashes"]["preprocessing_hash"]["provenance"] == "checkpoint_contract"
    assert (
        eval_manifest["hashes"]["effective_preprocessing_hash"]["value"]
        == eval_eff_artifact["value"]
    )
    assert eval_meta["hashes"]["preprocessing_hash"]["value"] == trained_prep_hash
    assert (
        eval_meta["hashes"]["effective_preprocessing_hash"]["value"]
        == eval_eff_artifact["value"]
    )
    assert {r["preprocessing_hash"] for r in eval_rows} == {trained_prep_hash}
    assert {r["effective_preprocessing_hash"] for r in eval_rows} == {eval_eff_artifact["value"]}

    # 2. Standalone re-sliced infer
    imgs = tmp_path / "reslice_imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "frame1.png"), np.zeros((140, 180, 3), np.uint8))
    r_infer = runner.invoke(
        app,
        [
            "infer",
            "--checkpoint",
            str(best_ckpt),
            "--input",
            str(imgs),
            "slicing.nominal_slice_size=128",
            "slicing.overlap_ratio=0.4",
            "rendering.enabled=false",
            f"output_root={standalone_root}",
            "infer_outputs.dir=infer_resliced",
            "infer_outputs.dir_template=null",
        ],
    )
    assert r_infer.exit_code == 0, r_infer.output
    infer_dir = standalone_root / "infer_resliced"
    infer_prep_artifact = json.loads(
        (infer_dir / "config" / "hashes" / "preprocessing_hash.json").read_text()
    )
    infer_eff_artifact = json.loads(
        (infer_dir / "config" / "hashes" / "effective_preprocessing_hash.json").read_text()
    )
    infer_manifest = Manifest.load(infer_dir).data
    infer_meta = json.loads((infer_dir / "results" / "_metadata.json").read_text())
    infer_rows = read_manifest(
        infer_dir / "results" / "predictions.parquet", VALIDATION_RESULTS_SCHEMA
    ).to_pylist()

    assert infer_prep_artifact["value"] == trained_prep_hash
    assert infer_prep_artifact["provenance"] == "checkpoint_contract"
    assert infer_eff_artifact["value"] == eval_eff_artifact["value"]
    assert infer_manifest["hashes"]["preprocessing_hash"]["value"] == trained_prep_hash
    assert infer_manifest["hashes"]["preprocessing_hash"]["provenance"] == "checkpoint_contract"
    assert infer_meta["hashes"]["preprocessing_hash"]["value"] == trained_prep_hash
    assert (
        infer_meta["hashes"]["effective_preprocessing_hash"]["value"]
        == infer_eff_artifact["value"]
    )
    assert {r["preprocessing_hash"] for r in infer_rows} == {trained_prep_hash}
    assert {r["effective_preprocessing_hash"] for r in infer_rows} == {infer_eff_artifact["value"]}

    # 3. Augmenting re-sliced eval writes checkpoint_contract into config/2/hashes/
    r_aug = runner.invoke(
        app,
        [
            "eval",
            str(run_dir),
            "--name",
            "resliced",
            "slicing.overlap_ratio=0.4",
        ],
    )
    assert r_aug.exit_code == 0, r_aug.output
    aug_prep_artifact = json.loads(
        (run_dir / "config" / "2" / "hashes" / "preprocessing_hash.json").read_text()
    )
    aug_eff_artifact = json.loads(
        (run_dir / "config" / "2" / "hashes" / "effective_preprocessing_hash.json").read_text()
    )
    aug_meta = json.loads(
        (run_dir / "eval" / "resliced" / "results" / "_metadata.json").read_text()
    )
    assert aug_prep_artifact["value"] == trained_prep_hash
    assert aug_prep_artifact["provenance"] == "checkpoint_contract"
    assert aug_eff_artifact["value"] == eval_eff_artifact["value"]
    assert aug_meta["hashes"]["preprocessing_hash"]["value"] == trained_prep_hash


def test_deterministic_train_resume_without_resolved_and_timestamped_hint(tmp_path, monkeypatch):
    from sati import train as train_mod

    _, prepared_dir, backend, _ = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    annotations = tmp_path / "annotations.json"

    real_normalize = train_mod.normalize_epoch_metrics
    fail_once = [True]

    def _flaky_normalize(native_csv, destination):
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("simulated metrics crash")
        return real_normalize(native_csv, destination)

    monkeypatch.setattr(train_mod, "normalize_epoch_metrics", _flaky_normalize)

    det_args = [
        "train",
        f"data.source.uri={annotations}",
        f"data.prepared.uri={prepared_dir}",
        "model.num_classes=2",
        "slicing.nominal_slice_size=128",
        "slicing.size_gate_px=4",
        "slicing.min_area_ratio=0.2",
        f"output_root={tmp_path / 'runs'}",
        "training_outputs.dir=det_resume_run",
        "training_outputs.dir_template=null",
    ]
    calls_before = backend.train_calls
    first = runner.invoke(app, det_args)
    assert first.exit_code != 0
    det_dir = tmp_path / "runs" / "det_resume_run"
    assert Manifest.load(det_dir).state == "failed"
    assert backend.train_calls == calls_before + 1

    # Resume deterministic target WITHOUT --resolved: skips completed fit and finishes cleanly.
    resumed = runner.invoke(app, ["train", "--resume", *det_args[1:]])
    assert resumed.exit_code == 0, resumed.output
    assert Manifest.load(det_dir).state == "completed"
    assert backend.train_calls == calls_before + 1
    assert not (det_dir / "config" / "2").exists()

    # Timestamped / random-id target without --resolved fails with actionable hint.
    ts_resumed = runner.invoke(
        app,
        [
            "train",
            "--resume",
            f"data.source.uri={annotations}",
            f"data.prepared.uri={prepared_dir}",
            "model.num_classes=2",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
            f"output_root={tmp_path / 'runs'}",
        ],
    )
    assert ts_resumed.exit_code == 1
    assert "--resolved <run_dir> --resume" in ts_resumed.output


def test_checkpoint_contract_error_exits_cleanly_with_code_1_in_cli(tmp_path, monkeypatch):
    bad_ckpt = tmp_path / "bad.pt"
    bad_ckpt.write_bytes(b"not-a-sati-checkpoint")
    img = tmp_path / "img.png"
    cv2.imwrite(str(img), np.zeros((64, 64, 3), np.uint8))

    def _raise_missing_contract(_path):
        raise CheckpointContractError("checkpoint lacks sati_inference_contract")

    monkeypatch.setattr(checkpoints_mod, "extract_inference_contract", _raise_missing_contract)
    # export (and eval) remain strict and refuse missing contracts with exit code 1.
    res_export = runner.invoke(
        app,
        ["export", "--checkpoint", str(bad_ckpt), f"output_root={tmp_path / 'out'}"],
    )
    assert res_export.exit_code == 1
    assert "sati_inference_contract" in res_export.output

    # infer still refuses a corrupted contract cleanly with exit code 1.
    def _raise_corrupt_contract(_path):
        raise CheckpointContractError("checkpoint model_config_hash failed verification")

    monkeypatch.setattr(checkpoints_mod, "extract_inference_contract", _raise_corrupt_contract)
    res_infer = runner.invoke(
        app,
        ["infer", "--model", str(bad_ckpt), "--input", str(img)],
    )
    assert res_infer.exit_code == 1
    assert "model_config_hash" in res_infer.output


def test_model_presets_yolo26s_and_yolo26m_compose(tmp_path):
    hashes = {}
    for preset in ("yolo26n", "yolo26s", "yolo26m"):
        _, res, _ = resolve_configuration(
            [
                "data.source.uri=unused.json",
                f"model={preset}",
                "model.num_classes=2",
            ],
            command="train",
            base_dir=tmp_path,
            for_inspection=True,
        )
        cfg = res.config
        assert cfg.model.ultralytics.architecture.source == "ultralytics"
        assert cfg.model.ultralytics.architecture.name == preset
        assert cfg.model.ultralytics.weights.source == "library"
        assert cfg.model.ultralytics.weights.uri == f"{preset}.pt"
        assert cfg.model.ultralytics.weights.library_name == f"{preset}.pt"
        hashes[preset] = (model_config_hash(cfg.model), config_hash(cfg, "train"))

    assert len({pair[0] for pair in hashes.values()}) == 3
    assert len({pair[1] for pair in hashes.values()}) == 3


# --------------------------------------------------------------------------- #
# CLI validation refusal, standalone eval reslicing, augment prepared override,
# convert --to guard & Wave 2 hashes
# --------------------------------------------------------------------------- #


def test_cli_schema_validation_errors_exit_cleanly_with_code_1(tmp_path):
    dummy_ckpt = tmp_path / "dummy.pt"
    dummy_ckpt.write_bytes(b"ckpt")
    dummy_img = tmp_path / "img.png"
    cv2.imwrite(str(dummy_img), np.zeros((64, 64, 3), np.uint8))

    invalid = runner.invoke(app, ["inspect", "config", "--format", "json", "training.epochs=0"])
    assert invalid.exit_code == 1
    assert "training.epochs" in json.loads(invalid.output)["error"]

    cases = [
        (["prepare", "model.num_classes=0"], "num_classes"),
        (["train", "slicing.overlap_ratio=1.5"], "overlap_ratio"),
        (
            ["convert", "--output", str(tmp_path / "conv_out"), "model.num_classes=0"],
            "num_classes",
        ),
        (
            [
                "infer",
                "--checkpoint",
                str(dummy_ckpt),
                "--input",
                str(dummy_img),
                "recombination.cross_level.cut_tolerance_px=20",
            ],
            "cut_tolerance_px",
        ),
        (
            [
                "infer",
                "--checkpoint",
                str(dummy_ckpt),
                "--input",
                str(dummy_img),
                "recombination.method=nms",
            ],
            "recombination.method",
        ),
    ]
    for argv, expected_snippet in cases:
        res = runner.invoke(app, argv)
        assert res.exit_code == 1, f"{argv}: {res.output}"
        assert not isinstance(res.exception, ValidationError), f"{argv}: leaked ValidationError"
        assert "ValidationError" not in res.output
        assert "Traceback" not in res.output
        assert expected_snippet in res.output, f"{argv}: {res.output}"


def test_standalone_eval_overridden_slicing_omitted_prepared_uri(tmp_path, monkeypatch):
    annotations = _write_tiny_coco(tmp_path)
    split_file = tmp_path / "splits.toml"
    split_file.write_text('training = ["img1.png"]\nvalidation = ["img2.png"]\n')
    cache_root = tmp_path / "prepared_cache"

    # 1. Real `sati prepare` into prepared_cache_root
    r_prep = runner.invoke(
        app,
        [
            "prepare",
            f"data.source.uri={annotations}",
            f"data.source.split_file={split_file}",
            f"prepared_cache_root={cache_root}",
            "model.num_classes=2",
            "slicing.nominal_slice_size=128",
            "slicing.overlap_ratio=0.2",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
        ],
    )
    assert r_prep.exit_code == 0, r_prep.output

    # 2. Train using the prepared cache (omitting data.prepared.uri)
    contracts: dict[Path, InferenceContract] = {}
    _setup_torch_free_contract_hooks(monkeypatch, contracts)
    backend = _FakeCliBackend(tmp_path)
    monkeypatch.setattr("sati.train.UltralyticsBackend", lambda: backend)
    monkeypatch.setattr("sati.evaluation.UltralyticsBackend", lambda: backend)

    run_dir = tmp_path / "runs" / "train_from_cache"
    r_train = runner.invoke(
        app,
        [
            "train",
            f"data.source.uri={annotations}",
            f"data.source.split_file={split_file}",
            f"prepared_cache_root={cache_root}",
            "model.num_classes=2",
            "slicing.nominal_slice_size=128",
            "slicing.overlap_ratio=0.2",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
            f"output_root={tmp_path / 'runs'}",
            "training_outputs.dir=train_from_cache",
            "training_outputs.dir_template=null",
        ],
    )
    assert r_train.exit_code == 0, r_train.output
    train_manifest = Manifest.load(run_dir)
    best_ckpt = (run_dir / train_manifest.data["artifacts"]["best_checkpoint"]).resolve()
    trained_prep_hash = train_manifest.data["hashes"]["preprocessing_hash"]["value"]

    # 3. Standalone eval with overridden slicing.overlap_ratio and NO data.prepared.uri
    standalone_root = tmp_path / "standalone_eval"
    r_eval = runner.invoke(
        app,
        [
            "eval",
            "--checkpoint",
            str(best_ckpt),
            f"data.source.uri={annotations}",
            f"data.source.split_file={split_file}",
            f"prepared_cache_root={cache_root}",
            "slicing.nominal_slice_size=128",
            "slicing.overlap_ratio=0.4",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
            f"output_root={standalone_root}",
            "eval_outputs.dir=resliced_no_uri",
            "eval_outputs.dir_template=null",
        ],
    )
    assert r_eval.exit_code == 0, r_eval.output
    eval_dir = standalone_root / "resliced_no_uri"
    assert (eval_dir / "results" / "validation_results.parquet").is_file()

    eval_resolved = yaml.safe_load((eval_dir / "config" / "resolved.yaml").read_text())
    assert eval_resolved["slicing"]["overlap_ratio"] == 0.4
    assert Path(eval_resolved["data"]["prepared"]["uri"]).parent == cache_root.resolve()

    prep_artifact = json.loads(
        (eval_dir / "config" / "hashes" / "preprocessing_hash.json").read_text()
    )
    eff_artifact = json.loads(
        (eval_dir / "config" / "hashes" / "effective_preprocessing_hash.json").read_text()
    )
    assert prep_artifact["value"] == trained_prep_hash
    assert prep_artifact["provenance"] == "checkpoint_contract"
    assert eff_artifact["value"] != trained_prep_hash

    eval_rows = read_manifest(
        eval_dir / "results" / "validation_results.parquet", VALIDATION_RESULTS_SCHEMA
    ).to_pylist()
    assert {r["preprocessing_hash"] for r in eval_rows} == {trained_prep_hash}
    assert {r["effective_preprocessing_hash"] for r in eval_rows} == {eff_artifact["value"]}


def test_augmenting_eval_overridden_prepared_uri_refreshes_resolved_identities(
    tmp_path, monkeypatch
):
    from sati.config_loader import compose_and_resolve
    from sati.io import apply_split_override, ingest_coco
    from sati.materialize import materialize_dataset

    run_dir, prepared_dir_1, _, _ = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    resolved_1_before = (run_dir / "config" / "resolved.yaml").read_bytes()

    # Build a second prepared dataset with distinct logical & prepared hashes
    alt_src = tmp_path / "alt_src"
    alt_src.mkdir()
    alt_annotations = _write_tiny_coco(alt_src)
    prep_cfg = compose_and_resolve(
        [
            f"data.source.uri={alt_annotations}",
            "model.num_classes=2",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
        ],
        command="infer",
        base_dir=tmp_path,
    )
    ds = ingest_coco(alt_annotations)
    frames = apply_split_override(ds.frames, {"1": "training", "2": "validation"})
    ds = type(ds)(frames=frames, annotations=ds.annotations, class_map=ds.class_map)
    prepared_dir_2 = materialize_dataset(ds, prep_cfg, tmp_path / "prepared_alt")
    meta_path = prepared_dir_2 / "manifests" / "_metadata.json"
    meta_raw = json.loads(meta_path.read_text())
    d_hash_2 = "sha256:" + "e" * 64
    p_hash_2 = prepared_dataset_hash(d_hash_2, prep_cfg.slicing)
    p_id_2 = prepared_dataset_id(p_hash_2)
    meta_raw["hashes"]["dataset_hash"] = {"value": d_hash_2, "source": {"version": "3", "stub": "alt"}}
    meta_raw["hashes"]["prepared_dataset_hash"] = {
        "value": p_hash_2,
        "source": prepared_dataset_hash_full_source(d_hash_2, prep_cfg.slicing),
    }
    meta_raw["hashes"]["class_mapping_hash"] = {
        "value": class_mapping_hash({0: "ring", 1: "spiral"}),
        "source": class_mapping_hash_full_source({0: "ring", 1: "spiral"}),
    }
    meta_path.write_text(json.dumps(meta_raw, indent=2))

    # Pass a relative data.prepared.uri against CWD
    monkeypatch.chdir(tmp_path)
    res = runner.invoke(
        app,
        [
            "eval",
            str(run_dir),
            "--name",
            "alt_val",
            f"data.prepared.uri={prepared_dir_2.name}",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (run_dir / "config" / "resolved.yaml").read_bytes() == resolved_1_before

    aug_resolved = yaml.safe_load((run_dir / "config" / "2" / "resolved.yaml").read_text())
    assert Path(aug_resolved["data"]["prepared"]["uri"]) == prepared_dir_2.resolve()
    assert aug_resolved["data"]["prepared"]["dataset_hash"] == d_hash_2
    assert aug_resolved["data"]["prepared"]["prepared_dataset_hash"] == p_hash_2
    assert aug_resolved["data"]["prepared"]["prepared_dataset_id"] == p_id_2

    aug_ds_hash = json.loads((run_dir / "config" / "2" / "hashes" / "dataset_hash.json").read_text())
    aug_prep_hash = json.loads(
        (run_dir / "config" / "2" / "hashes" / "prepared_dataset_hash.json").read_text()
    )
    assert aug_prep_hash["value"] == p_hash_2
    assert aug_ds_hash["source"] == {"version": "3", "stub": "alt"}

    rows = read_manifest(
        run_dir / "eval" / "alt_val" / "results" / "validation_results.parquet",
        VALIDATION_RESULTS_SCHEMA,
    ).to_pylist()
    assert {r["dataset_hash"] for r in rows} == {d_hash_2}
    assert {r["prepared_dataset_hash"] for r in rows} == {p_hash_2}


def test_convert_invalid_to_refuses_without_clobber_and_coco_yolo_record_hashes(tmp_path):
    annotations = _write_tiny_coco(tmp_path)

    # (a) --to bogus --clobber refuses before touching an existing directory
    existing = tmp_path / "existing_sati_out"
    existing.mkdir()
    (existing / "manifest.json").write_text("{}")
    keep = existing / "keep.txt"
    keep.write_text("still here")
    bad = runner.invoke(
        app,
        [
            "convert",
            f"data.source.uri={annotations}",
            "model.num_classes=2",
            "--output",
            str(existing),
            "--to",
            "bogus",
            "--clobber",
        ],
    )
    assert bad.exit_code == 1
    assert "bogus" in bad.output
    assert keep.is_file() and keep.read_text() == "still here"

    # (b) manifests -> coco and manifests -> yolo record dataset_hash and class_mapping_hash
    manifests_out = tmp_path / "conv_manifests"
    r_man = runner.invoke(
        app,
        [
            "convert",
            f"data.source.uri={annotations}",
            "model.num_classes=2",
            "--output",
            str(manifests_out),
            "--to",
            "manifests",
        ],
    )
    assert r_man.exit_code == 0, r_man.output
    man_hashes = Manifest.load(manifests_out).data["hashes"]
    expected_ds_hash = man_hashes["dataset_hash"]["value"]
    expected_cm_hash = man_hashes["class_mapping_hash"]["value"]

    for target_fmt in ("coco", "yolo"):
        out_dir = tmp_path / f"conv_{target_fmt}"
        r_conv = runner.invoke(
            app,
            [
                "convert",
                f"data.source.uri={manifests_out}",
                "model.num_classes=2",
                "--output",
                str(out_dir),
                "--to",
                target_fmt,
            ],
        )
        assert r_conv.exit_code == 0, r_conv.output
        manifest = Manifest.load(out_dir)
        assert manifest.state == "completed"
        assert manifest.data["hashes"]["dataset_hash"]["value"] == expected_ds_hash
        assert manifest.data["hashes"]["class_mapping_hash"]["value"] == expected_cm_hash


def test_eval_registers_artifacts_directory_when_enabled(tmp_path, monkeypatch):
    run_dir, prepared_dir, _, _ = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    best_ckpt = (run_dir / Manifest.load(run_dir).data["artifacts"]["best_checkpoint"]).resolve()
    rendered_dirs: list[Path] = []

    def _stub_render_frame(inference, pixels, *, cfg, class_names, artifacts_dir, pyramid=None):
        rendered_dirs.append(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        return []

    monkeypatch.setattr("sati.evaluation.render_frame", _stub_render_frame)

    # Augmenting eval with artifacts enabled
    r_aug = runner.invoke(
        app,
        [
            "eval",
            str(run_dir),
            "--name",
            "with_art",
            "rendering.enabled=true",
            "eval_outputs.artifacts.enabled=true",
        ],
    )
    assert r_aug.exit_code == 0, r_aug.output
    aug_artifacts = Manifest.load(run_dir).data["artifacts"]
    assert aug_artifacts["eval/with_art/artifacts"] == "eval/with_art/artifacts"

    # Standalone eval with artifacts enabled
    standalone_root = tmp_path / "standalone_art"
    r_sa = runner.invoke(
        app,
        [
            "eval",
            "--checkpoint",
            str(best_ckpt),
            f"data.prepared.uri={prepared_dir}",
            "slicing.nominal_slice_size=128",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
            "rendering.enabled=true",
            "eval_outputs.artifacts.enabled=true",
            f"output_root={standalone_root}",
            "eval_outputs.dir=sa_art",
            "eval_outputs.dir_template=null",
        ],
    )
    assert r_sa.exit_code == 0, r_sa.output
    sa_artifacts = Manifest.load(standalone_root / "sa_art").data["artifacts"]
    assert sa_artifacts["artifacts"] == "artifacts"
    assert len(rendered_dirs) == 2


def test_prepare_progress_bar_and_quiet_flag(tmp_path):
    annotations = _write_tiny_coco(tmp_path)
    split_file = tmp_path / "splits.toml"
    split_file.write_text('training = ["img1.png"]\nvalidation = ["img2.png"]\n')

    base_args = [
        f"data.source.uri={annotations}",
        f"data.source.split_file={split_file}",
        "model.num_classes=2",
        "slicing.nominal_slice_size=128",
        "slicing.overlap_ratio=0.2",
        "slicing.size_gate_px=4",
        "slicing.min_area_ratio=0.2",
        f"prepared_cache_root={tmp_path / 'prepared'}",
        "prepare_outputs.dir_template=null",
    ]

    r_default = runner.invoke(
        app,
        ["prepare", *base_args, "prepare_outputs.dir=prep_default"],
    )
    assert r_default.exit_code == 0, r_default.output
    assert "Preparing frames" in r_default.output
    assert "2/2" in r_default.output
    assert "prepared " in r_default.output

    r_quiet = runner.invoke(
        app,
        ["prepare", "--quiet", *base_args, "prepare_outputs.dir=prep_quiet"],
    )
    assert r_quiet.exit_code == 0, r_quiet.output
    assert "Preparing frames" not in r_quiet.output
    assert "prepared " in r_quiet.output
    cli_txt = (tmp_path / "prepared" / "prep_quiet" / "config" / "cli.txt").read_text().strip()
    assert "--quiet" in cli_txt

    r_short_q = runner.invoke(
        app,
        ["prepare", "-q", *base_args, "prepare_outputs.dir=prep_short_q"],
    )
    assert r_short_q.exit_code == 0, r_short_q.output
    assert "Preparing frames" not in r_short_q.output
    assert "prepared " in r_short_q.output


# --------------------------------------------------------------------------- #
# Standalone inference ergonomics: -m/-i/-o, --export, --render-*, external models
# --------------------------------------------------------------------------- #


def test_infer_standalone_model_output_exports_and_localisations(tmp_path, monkeypatch):
    run_dir, _, backend, _ = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    train_manifest = Manifest.load(run_dir)
    best_ckpt = (run_dir / train_manifest.data["artifacts"]["best_checkpoint"]).resolve()

    imgs = tmp_path / "slides"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "slide01.png"), np.zeros((160, 220, 3), np.uint8))

    out_dir = tmp_path / "standalone_out"
    # Note: NO -c and NO slicing.nominal_slice_size override — checkpoint contract
    # automatically supplies its trained slicing (128px, overlap=0.2) and classes!
    res = runner.invoke(
        app,
        [
            "infer",
            "-m",
            str(best_ckpt),
            "-i",
            str(imgs),
            "-o",
            str(out_dir),
            "--export",
            "coco,yolo",
            "--render-localisations",
            "0.2",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "results" / "predictions.parquet").is_file()
    assert (out_dir / "exports" / "coco" / "predictions.json").is_file()
    assert (out_dir / "exports" / "yolo" / "data.yaml").is_file()
    assert list((out_dir / "localisations" / "slide01").glob("*.png"))
    assert not (out_dir / "artifacts").exists()

    coco = json.loads((out_dir / "exports" / "coco" / "predictions.json").read_text())
    assert coco["images"][0]["file_name"] == "slide01.png"

    resolved = yaml.safe_load((out_dir / "config" / "resolved.yaml").read_text())
    assert resolved["slicing"]["nominal_slice_size"] == 128
    assert resolved["slicing"]["overlap_ratio"] == pytest.approx(0.1)
    assert resolved["infer_outputs"]["coco"]["enabled"] is True
    assert resolved["infer_outputs"]["yolo"]["enabled"] is True
    assert resolved["infer_outputs"]["localisations"]["enabled"] is True
    assert resolved["infer_outputs"]["artifacts"]["enabled"] is False
    assert resolved["rendering"]["localisations"]["padding"] == 0.2

    manifest = Manifest.load(out_dir)
    assert manifest.state == "completed"
    assert set(manifest.data["artifacts"]) >= {"results", "coco", "yolo", "localisations"}

    # --render-localisations without numeric arg works alongside trailing overrides
    out_dir2 = tmp_path / "standalone_out_nopad"
    res2 = runner.invoke(
        app,
        [
            "infer",
            "-m",
            str(best_ckpt),
            "-i",
            str(imgs),
            "-o",
            str(out_dir2),
            "--render-localisations",
            "slicing.overlap_ratio=0.3",
        ],
    )
    assert res2.exit_code == 0, res2.output
    resolved2 = yaml.safe_load((out_dir2 / "config" / "resolved.yaml").read_text())
    assert resolved2["infer_outputs"]["localisations"]["enabled"] is True
    assert resolved2["rendering"]["localisations"]["padding"] == 0
    assert resolved2["slicing"]["overlap_ratio"] == pytest.approx(0.3)

    # --render-preview enables artifacts leaf
    rendered_calls: list[Path] = []
    monkeypatch.setattr(
        "sati.infer.render_frame",
        lambda inference, pixels, *, cfg, class_names, artifacts_dir, pyramid=None: rendered_calls.append(
            artifacts_dir
        )
        or [],
    )
    out_dir3 = tmp_path / "standalone_preview"
    res3 = runner.invoke(
        app,
        [
            "infer",
            "-m",
            str(best_ckpt),
            "-i",
            str(imgs),
            "-o",
            str(out_dir3),
            "--render-preview",
        ],
    )
    assert res3.exit_code == 0, res3.output
    assert rendered_calls == [out_dir3 / "artifacts"]
    assert "artifacts" in Manifest.load(out_dir3).data["artifacts"]


def test_infer_external_ultralytics_model_with_lightweight_yaml(tmp_path, monkeypatch):
    import torch

    plain_pt = tmp_path / "plain_yolo.pt"
    torch.save(
        {"names": {0: "tooth", 1: "denticle"}, "train_args": {"imgsz": 128}},
        plain_pt,
    )
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "f1.png"), np.zeros((160, 200, 3), np.uint8))

    # Lightweight YAML: no `defaults:`, no `experiment`, no `data`, no `training`
    infer_yaml = tmp_path / "my_infer.yaml"
    infer_yaml.write_text(
        yaml.safe_dump(
            {
                "slicing": {"overlap_ratio": 0.15},
                "prediction": {"confidence_threshold": 0.1, "batch": 4},
                "infer_outputs": {"coco": {"enabled": True}},
            }
        )
    )
    backend = _FakeCliBackend(tmp_path)
    monkeypatch.setattr("sati.infer.UltralyticsBackend", lambda: backend)

    out_dir = tmp_path / "ext_out"
    res = runner.invoke(
        app,
        [
            "infer",
            "-m",
            str(plain_pt),
            "-i",
            str(imgs),
            "-o",
            str(out_dir),
            "-c",
            str(infer_yaml),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "external Ultralytics mode" in res.output
    assert (out_dir / "results" / "predictions.parquet").is_file()
    coco = json.loads((out_dir / "exports" / "coco" / "predictions.json").read_text())
    assert coco["categories"] == [{"id": 0, "name": "tooth"}, {"id": 1, "name": "denticle"}]
    assert coco["images"][0]["file_name"] == "f1.png"

    resolved = yaml.safe_load((out_dir / "config" / "resolved.yaml").read_text())
    assert resolved["slicing"]["nominal_slice_size"] == 128
    assert resolved["slicing"]["overlap_ratio"] == pytest.approx(0.15)
    assert resolved["prediction"]["confidence_threshold"] == pytest.approx(0.1)
    assert resolved["prediction"]["batch"] == 4


def test_infer_from_exported_model_directory_sidecar(tmp_path, monkeypatch):
    run_dir, _, backend, contracts = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    train_manifest = Manifest.load(run_dir)
    best_ckpt = (run_dir / train_manifest.data["artifacts"]["best_checkpoint"]).resolve()

    # Export to an onnx artifact + inference_config.yaml sidecar
    export_root = tmp_path / "exported"
    r_exp = runner.invoke(
        app,
        [
            "export",
            "--checkpoint",
            str(best_ckpt),
            "--format",
            "onnx",
            "slicing.nominal_slice_size=128",
            f"output_root={export_root}",
            "export_outputs.dir=onnx_pkg",
            "export_outputs.dir_template=null",
        ],
    )
    assert r_exp.exit_code == 0, r_exp.output
    export_dir = export_root / "onnx_pkg"
    assert (export_dir / "models" / "inference_config.yaml").is_file()

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "x.png"), np.zeros((160, 200, 3), np.uint8))

    out_dir = tmp_path / "from_export_out"
    r_inf = runner.invoke(
        app,
        ["infer", "-m", str(export_dir), "-i", str(imgs), "-o", str(out_dir), "--export", "coco"],
    )
    assert r_inf.exit_code == 0, r_inf.output
    assert backend.loaded[-1].suffix == ".onnx"
    assert (out_dir / "exports" / "coco" / "predictions.json").is_file()
    resolved = yaml.safe_load((out_dir / "config" / "resolved.yaml").read_text())
    assert resolved["slicing"]["nominal_slice_size"] == 128


def test_infer_shorthand_conflicts_and_output_safety(tmp_path, monkeypatch):
    run_dir, _, _, _ = _create_prepared_and_trained_run(tmp_path, monkeypatch)
    train_manifest = Manifest.load(run_dir)
    best_ckpt = (run_dir / train_manifest.data["artifacts"]["best_checkpoint"]).resolve()
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "x.png"), np.zeros((64, 64, 3), np.uint8))

    # Unknown export format
    r1 = runner.invoke(
        app, ["infer", "-m", str(best_ckpt), "-i", str(imgs), "--export", "voc"]
    )
    assert r1.exit_code == 1 and "unknown --export format" in r1.output

    # Contradictory --export vs YAML override
    r2 = runner.invoke(
        app,
        [
            "infer",
            "-m",
            str(best_ckpt),
            "-i",
            str(imgs),
            "--export",
            "coco",
            "infer_outputs.coco.enabled=false",
        ],
    )
    assert r2.exit_code == 1 and "contradictory" in r2.output

    # Contradictory --render-preview
    r3 = runner.invoke(
        app,
        [
            "infer",
            "-m",
            str(best_ckpt),
            "-i",
            str(imgs),
            "--render-preview",
            "infer_outputs.artifacts.enabled=false",
        ],
    )
    assert r3.exit_code == 1 and "contradictory" in r3.output

    # Negative --render-localisations padding
    r4 = runner.invoke(
        app,
        ["infer", "-m", str(best_ckpt), "-i", str(imgs), "--render-localisations=-1"],
    )
    assert r4.exit_code == 1 and "padding" in r4.output

    # --output refused in augmenting mode
    r5 = runner.invoke(
        app, ["infer", str(run_dir), "-i", str(imgs), "-o", str(tmp_path / "bad_out")]
    )
    assert r5.exit_code == 1 and "--output" in r5.output

    # --output targeting --input refused
    r6 = runner.invoke(
        app, ["infer", "-m", str(best_ckpt), "-i", str(imgs), "-o", str(imgs)]
    )
    assert r6.exit_code == 1 and "--input" in r6.output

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
from typer.testing import CliRunner

import sati.checkpoints as checkpoints_mod
import sati.cli as cli
from sati.backends import BackendTrainingArtifacts, SliceDetection
from sati.checkpoints import InferenceContract
from sati.cli import app
from sati.config_loader import resolve_configuration
from sati.errors import PreprocessingOverrideRefused, SatiError
from sati.hashing import (
    checkpoint_hash,
    class_mapping_hash,
    class_mapping_hash_full_source,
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
    for cls in (IngestError, TrainRefusedError, PreprocessingOverrideRefused):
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
        self.loaded: list[Path] = []
        self.exported: list[tuple[Path, str]] = []

    def train(self, data_yaml, cfg, *, resume_from=None):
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
        out = self.tmp_path / f"native_{fmt}.{ext}"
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
    p_hash = "sha256:" + "p" * 64
    meta_raw["hashes"]["dataset_hash"] = {"value": d_hash, "source": {"version": "3", "stub": "ds"}}
    meta_raw["hashes"]["prepared_dataset_hash"] = {
        "value": p_hash,
        "source": {"version": "2", "stub": "prep"},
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
            "recombination.cross_level_threshold=0.5",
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
    dry = runner.invoke(app, ["init", "--dest", str(dest), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert not dest.exists()
    assert "config.yaml" in dry.output
    assert "rendering/style.toml" in dry.output

    # Default minimal scope materializes config closure + rendering/style.toml, excludes AGENTS.md
    minimal = runner.invoke(app, ["init", "--dest", str(dest)])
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
    rerun = runner.invoke(app, ["init", "--dest", str(dest)])
    assert rerun.exit_code == 0, rerun.output
    assert style_path.read_text().startswith("# custom edit\n")
    clobbered = runner.invoke(app, ["init", "--dest", str(dest), "--clobber"])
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
    from_res = runner.invoke(app, ["init", "--dest", str(dest), "--from", str(edited)])
    assert from_res.exit_code == 0, from_res.output
    assert (dest / "data" / "yolo.yaml").is_file()

    # --all materializes the entire packaged defaults tree except AGENTS.md / __init__.py
    dest_all = tmp_path / "configs_all"
    all_res = runner.invoke(app, ["init", "--all", "--dest", str(dest_all)])
    assert all_res.exit_code == 0, all_res.output
    assert (dest_all / "data" / "yolo.yaml").is_file()
    assert (dest_all / "data" / "coco.yaml").is_file()
    assert (dest_all / "rendering" / "style.toml").is_file()
    assert not (dest_all / "AGENTS.md").exists()
    assert not (dest_all / "__init__.py").exists()

"""Read-only config, drift, N-way compare, and artifact introspection (Option C)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from honbu.compare import ConfigOperand
from honbu.flow import Manifest, open_run
from typer.testing import CliRunner

from sati.cli import app
from sati.config_loader import compose_and_resolve, resolve_configuration
from sati.errors import SatiError
from sati.inspect import (
    summarize_checkpoint,
    summarize_config,
    summarize_config_compare,
    summarize_dataset,
    summarize_results,
    summarize_slices,
)
from sati.io import IngestedAnnotation, IngestedDataset, IngestedFrame
from sati.manifests import (
    SCHEMA_VERSION,
    VALIDATION_RESULTS_SCHEMA,
    ManifestMetadata,
    build_table,
    write_manifest,
    write_metadata_sidecar,
)
from sati.materialize import materialize_dataset
from sati.project import SATI_PROJECT

runner = CliRunner()


# --------------------------------------------------------------------------- #
# inspect subcommand tree
# --------------------------------------------------------------------------- #


def test_inspect_help_lists_option_c_commands_and_drops_model():
    res = runner.invoke(app, ["inspect", "--help"])
    assert res.exit_code == 0, res.output
    for name in (
        "config",
        "config-compare",
        "config-drift",
        "dataset",
        "slices",
        "results",
        "checkpoint",
    ):
        assert name in res.output
    gone = runner.invoke(app, ["inspect", "model", "nonexistent.pt"])
    assert gone.exit_code != 0


# --------------------------------------------------------------------------- #
# inspect config
# --------------------------------------------------------------------------- #


def test_inspect_config_bare_default_and_prepare_deferred_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = runner.invoke(app, ["inspect", "config", "--format", "json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["valid"] is True
    assert payload["command"] == "train"
    assert payload["hashes"]["config_hash"].startswith("sha256:")
    assert "dataset_hash" in payload["deferred"]
    assert not (tmp_path / "runs").exists()

    # --command prepare works read-only without reading any dataset
    prep = runner.invoke(app, ["inspect", "config", "--command", "prepare", "--format", "json"])
    assert prep.exit_code == 0, prep.output
    prep_payload = json.loads(prep.output)
    assert prep_payload["valid"] is True
    assert prep_payload["command"] == "prepare"
    assert prep_payload["active_output"] is None


def test_inspect_config_json_error_exits_with_code_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = runner.invoke(app, ["inspect", "config", "does_not_exist", "--format", "json"])
    assert res.exit_code == 1
    payload = json.loads(res.output)
    assert "error" in payload and payload["error"]
    assert "type" in payload


def test_inspect_config_prepare_rejects_unknown_template_token(tmp_path, monkeypatch):
    """Only null data.prepared.* tokens fall back to targetless; bogus tokens fail cleanly."""
    monkeypatch.chdir(tmp_path)
    for bad_template in ('"{nonexistent.field}"', '"{data.prepared.nonexistent}"'):
        bad = runner.invoke(
            app,
            [
                "inspect",
                "config",
                "--command",
                "prepare",
                "--format",
                "json",
                f"prepare_outputs.dir_template={bad_template}",
            ],
        )
        assert bad.exit_code == 1, bad.output
        payload = json.loads(bad.output)
        assert payload["type"] == "TemplateError"
        assert "unknown value" in payload["error"]

    # Default prepare still succeeds read-only
    ok = runner.invoke(app, ["inspect", "config", "--command", "prepare", "--format", "json"])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.output)["active_output"] is None


def test_summarize_config_root_config_matches_resolution_hashes(tmp_path):
    """summarize_config(RootConfig) exposes the same pure hashes and deferred list as Resolution."""
    for cmd in ("train", "eval", "infer"):
        _, res, _ = resolve_configuration(
            [
                "data.source.uri=unused.json",
                f"data.prepared.uri={tmp_path}/prepared",
                "model.num_classes=2",
                f"output_root={tmp_path}",
            ],
            command=cmd,
            base_dir=tmp_path,
        )
        from_res = summarize_config(res)
        from_cfg = summarize_config(res.config, command=cmd)
        assert from_cfg["hashes"] == from_res["hashes"]
        assert from_cfg["deferred"] == from_res["deferred"]
        if cmd in ("eval", "infer"):
            assert "effective_preprocessing_hash" in from_cfg["hashes"]
            assert "recombination_hash.level_merge" in from_cfg["hashes"]
            assert "recombination_hash.final_merge" in from_cfg["hashes"]


def test_config_bundle_can_be_inspected_without_mutation(tmp_path):
    loaded, res, _ = resolve_configuration(
        [
            "data.source.uri=unused.json",
            "model.num_classes=2",
            f"output_root={tmp_path}",
            "infer_outputs.dir=run",
            "infer_outputs.dir_template=null",
        ],
        command="infer",
        base_dir=tmp_path,
    )
    with open_run(res, composed=loaded.composed, project=SATI_PROJECT, argv_text="infer"):
        pass
    resolved_path = tmp_path / "run" / "config" / "resolved.yaml"
    before = resolved_path.read_bytes()

    cli_res = runner.invoke(
        app, ["inspect", "config", "--resolved", str(tmp_path / "run"), "--format", "json"]
    )
    assert cli_res.exit_code == 0, cli_res.output
    summary = json.loads(cli_res.output)
    assert summary["command"] == "infer"
    assert summary["hashes"]["config_hash"] == res.config.runtime.config_hash
    assert resolved_path.read_bytes() == before


# --------------------------------------------------------------------------- #
# inspect config-compare (N-way, @default/@packaged, levels, run dirs)
# --------------------------------------------------------------------------- #


def test_config_compare_nway_levels_and_hash_attribution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # 3-way comparison at by_hash via CLI JSON
    res = runner.invoke(
        app,
        [
            "inspect",
            "config-compare",
            "@packaged",
            "@packaged",
            "recombination.cross_level.iou_threshold=0.4",
            "@packaged",
            "slicing.overlap_ratio=0.4",
            "--level",
            "by_hash",
            "--command",
            "infer",
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["level"] == "by_hash"
    assert len(data["labels"]) == 3
    by_name = {hc["name"]: hc for hc in data["hash_comparisons"]}
    # recombination_hash.final_merge moved for operand 2 (level_merge stayed equal);
    # both preprocessing_hash and effective_preprocessing_hash moved for operand 3;
    # model_config_hash stayed equal across all 3 (only slicing overlap and cross-level threshold changed)
    assert by_name["model_config_hash"]["equal"] is True
    assert by_name["recombination_hash.level_merge"]["equal"] is True
    assert by_name["recombination_hash.final_merge"]["equal"] is False
    assert by_name["preprocessing_hash"]["equal"] is False
    assert by_name["effective_preprocessing_hash"]["equal"] is False
    assert by_name["config_hash"]["equal"] is False
    # Wave 2 hashes are opaque when comparing authored inputs
    assert "dataset_hash" in data["opaque_hashes"]

    # Pinned slicing change moves preprocessing_hash
    pinned = summarize_config_compare(
        (
            ConfigOperand(source="packaged", label="a"),
            ConfigOperand(
                source="packaged",
                overrides=("slicing.nominal_slice_size=512",),
                label="b",
            ),
        ),
        level="by_hash",
        command="infer",
        cwd=tmp_path,
    )
    pinned_by_name = {hc.name: hc for hc in pinned.hash_comparisons}
    assert pinned_by_name["preprocessing_hash"].equal is False
    assert pinned_by_name["model_config_hash"].equal is False  # model.imgsz defaults from nominal_slice_size

    # Path-only diff is non-behavioral (no differences at behavioral level; residual at literal/authored)
    path_only = summarize_config_compare(
        (
            ConfigOperand(
                source="packaged",
                overrides=(f"output_root={tmp_path}/a",),
                label="a",
            ),
            ConfigOperand(
                source="packaged",
                overrides=(f"output_root={tmp_path}/b",),
                label="b",
            ),
        ),
        level="behavioral",
        command="infer",
        cwd=tmp_path,
    )
    assert path_only.differences == ()

    path_authored = summarize_config_compare(
        (
            ConfigOperand(
                source="packaged",
                overrides=(f"output_root={tmp_path}/a",),
                label="a",
            ),
            ConfigOperand(
                source="packaged",
                overrides=(f"output_root={tmp_path}/b",),
                label="b",
            ),
        ),
        level="authored",
        command="infer",
        cwd=tmp_path,
    )
    assert any(d.path == "output_root" and d.excluded for d in path_authored.differences)

    path_by_hash = summarize_config_compare(
        (
            ConfigOperand(
                source="packaged",
                overrides=(f"output_root={tmp_path}/a",),
                label="a",
            ),
            ConfigOperand(
                source="packaged",
                overrides=(f"output_root={tmp_path}/b",),
                label="b",
            ),
        ),
        level="by_hash",
        command="infer",
        cwd=tmp_path,
    )
    assert "output_root" in path_by_hash.residual_paths

    # @packaged:config syntax works
    named = runner.invoke(
        app,
        ["inspect", "config-compare", "@packaged:config", "@default", "--format", "text"],
    )
    assert named.exit_code == 0, named.output


def test_config_compare_run_dirs_compares_wave2_hashes(tmp_path):
    run_dirs: list[Path] = []
    for idx, ckpt_bytes in enumerate((b"ckpt-one", b"ckpt-two"), start=1):
        ckpt = tmp_path / f"ckpt_{idx}.pt"
        ckpt.write_bytes(ckpt_bytes)
        loaded, res, _ = resolve_configuration(
            [
                "data.source.uri=unused.json",
                "model.num_classes=2",
                f"output_root={tmp_path}",
                f"infer_outputs.dir=run_{idx}",
                "infer_outputs.dir_template=null",
            ],
            command="infer",
            base_dir=tmp_path,
        )
        with open_run(res, composed=loaded.composed, project=SATI_PROJECT, argv_text="infer") as run:
            run.complete_hash("checkpoint_hash", inputs={"checkpoint": ckpt})
        run_dirs.append(tmp_path / f"run_{idx}")

    cmp_res = runner.invoke(
        app,
        [
            "inspect",
            "config-compare",
            str(run_dirs[0]),
            str(run_dirs[1]),
            "--level",
            "by_hash",
            "--format",
            "json",
        ],
    )
    assert cmp_res.exit_code == 0, cmp_res.output
    payload = json.loads(cmp_res.output)
    by_name = {hc["name"]: hc for hc in payload["hash_comparisons"]}
    assert "checkpoint_hash" in by_name
    assert by_name["checkpoint_hash"]["equal"] is False
    assert "checkpoint_hash" not in payload["opaque_hashes"]


def test_config_compare_refusals(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    too_few = runner.invoke(app, ["inspect", "config-compare", "@default", "--format", "json"])
    assert too_few.exit_code == 1
    assert "error" in json.loads(too_few.output)

    bad_at = runner.invoke(
        app, ["inspect", "config-compare", "@unknown", "@default", "--format", "json"]
    )
    assert bad_at.exit_code == 1
    assert "@unknown" in json.loads(bad_at.output)["error"]


# --------------------------------------------------------------------------- #
# inspect config-drift (including rendering/style.toml)
# --------------------------------------------------------------------------- #


def test_inspect_config_drift_detects_yaml_and_style_toml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_res = runner.invoke(app, ["init"])
    assert init_res.exit_code == 0, init_res.output

    clean = runner.invoke(
        app, ["inspect", "config-drift", "--scope", "minimal", "--format", "json"]
    )
    assert clean.exit_code == 0, clean.output
    clean_data = json.loads(clean.output)
    assert clean_data["file_drift"]["has_drift"] is False
    assert clean_data["file_drift"]["modified"] == []
    assert clean_data["semantic_diff"]["differences"] == []

    # Mutate both a YAML file and rendering/style.toml
    slicing_file = tmp_path / "configs" / "slicing" / "default.yaml"
    slicing_data = yaml.safe_load(slicing_file.read_text())
    slicing_data["overlap_ratio"] = 0.25
    slicing_file.write_text(yaml.safe_dump(slicing_data, sort_keys=False))

    style_file = tmp_path / "configs" / "rendering" / "style.toml"
    style_file.write_text(style_file.read_text() + "\n# local tweak\n")

    drifted = runner.invoke(app, ["inspect", "config-drift", "--format", "json"])
    assert drifted.exit_code == 0, drifted.output
    drift_data = json.loads(drifted.output)
    assert drift_data["file_drift"]["has_drift"] is True
    assert "rendering/style.toml" in drift_data["file_drift"]["modified"]
    assert "slicing/default.yaml" in drift_data["file_drift"]["modified"]
    diff_paths = {d["path"] for d in drift_data["semantic_diff"]["differences"]}
    assert "slicing.overlap_ratio" in diff_paths

    # Scoped text output also renders cleanly
    scoped = runner.invoke(app, ["inspect", "config-drift", "--scope", "minimal"])
    assert scoped.exit_code == 0, scoped.output
    assert "rendering/style.toml" in scoped.output

    # Explicit -c / --config flag matches its packaged counterpart and enforces exclusivity
    via_flag = runner.invoke(
        app, ["inspect", "config-drift", "-c", "configs/config.yaml", "--format", "json"]
    )
    assert via_flag.exit_code == 0, via_flag.output
    via_flag_data = json.loads(via_flag.output)
    assert via_flag_data["semantic_diff"]["labels"] == ["packaged", "configs/config.yaml"]
    assert "slicing.overlap_ratio" in {
        d["path"] for d in via_flag_data["semantic_diff"]["differences"]
    }

    conflict = runner.invoke(
        app,
        ["inspect", "config-drift", "configs/config.yaml", "-c", "configs/config.yaml"],
    )
    assert conflict.exit_code == 1

    missing = runner.invoke(app, ["inspect", "config-drift", "-c", "missing.yaml"])
    assert missing.exit_code == 1


# --------------------------------------------------------------------------- #
# inspect dataset, slices, results, checkpoint
# --------------------------------------------------------------------------- #


def test_dataset_slice_and_result_summaries(tmp_path):
    image = tmp_path / "image.png"
    cv2.imwrite(str(image), np.zeros((80, 100, 3), np.uint8))
    dataset = IngestedDataset(
        frames=(IngestedFrame("f", str(image), 100, 80, "RGB", "training"),),
        annotations=(IngestedAnnotation("f", 1, 0, "ring", (10, 10, 30, 30)),),
        class_map={0: "ring"},
    )
    cfg = compose_and_resolve(
        [
            "data.source.uri=unused.json",
            "model.num_classes=1",
            "slicing.nominal_slice_size=64",
        ],
        command="infer",
        base_dir=tmp_path,
    )
    root = materialize_dataset(dataset, cfg, tmp_path / "prepared")
    dataset_summary = summarize_dataset(root)
    authored = tmp_path / "survey.yaml"
    authored.write_text(f"defaults: [/config, _self_]\ndata:\n  prepared:\n    uri: {root}\n")
    for args in ([str(root)], [str(authored)], ["-c", str(authored)]):
        result = runner.invoke(app, ["inspect", "dataset", *args, "--format", "json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["n_frames"] == 1
    assert dataset_summary["n_frames"] == 1
    assert dataset_summary["hash_verification"]
    assert dataset_summary["zero_annotation_frames"] == 0
    assert dataset_summary["image_width"] == {"count": 1, "min": 100, "max": 100, "median": 100}
    assert dataset_summary["box_long_side"]["max"] == 20.0

    slice_summary = summarize_slices(root)
    assert slice_summary["per_level"]
    assert set(slice_summary["stretched_axes"]) == {"x", "y", "both", "none"}
    assert set(slice_summary["dropped_targets"]) == {"size_gate", "min_area_ratio"}
    assert slice_summary["yolo_tree_bytes"] > 0

    # Standalone and augmenting results with Honbu manifest.json
    parent_run = tmp_path / "train_run"
    Manifest.create(parent_run, command=("train",), identities={"run_id": "rid"})
    eval_leaf = parent_run / "eval" / "eval"
    results_dir = eval_leaf / "results"
    write_manifest(
        build_table(
            VALIDATION_RESULTS_SCHEMA,
            [
                {
                    "record_type": "final_merge",
                    "fullframe_id": "f",
                    "dataset_split": "validation",
                    "run_id": "rid",
                    "schema_version": SCHEMA_VERSION,
                    "bbox_fullres_xyxy": [1.0, 2.0, 3.0, 4.0],
                    "score": 0.9,
                    "class_id": 0,
                    "config_hash": "sha256:" + "c" * 64,
                    "checkpoint_hash": "sha256:" + "k" * 64,
                }
            ],
        ),
        results_dir / "validation_results.parquet",
    )
    write_metadata_sidecar(
        ManifestMetadata(schema_version=SCHEMA_VERSION, class_mapping={"0": "ring"}, hashes={}),
        results_dir,
    )
    result_summary = summarize_results(eval_leaf)
    assert result_summary["run_ids"] == ["rid"]
    assert result_summary["hashes_present"]["config_hash"] == ["sha256:" + "c" * 64]
    assert result_summary["lifecycle"] is not None
    assert result_summary["lifecycle"]["command"] == ["train"]

    with pytest.raises(SatiError, match="no canonical result table"):
        summarize_results(tmp_path / "missing")

    missing_cli = runner.invoke(
        app, ["inspect", "results", str(tmp_path / "missing"), "--format", "json"]
    )
    assert missing_cli.exit_code == 1
    assert "no canonical result table" in json.loads(missing_cli.output)["error"]


def test_checkpoint_inspection_file_run_dir_and_export_dir_torch_free(tmp_path):
    # 1. Direct .pt file with sibling checkpoint_metadata.json
    run_dir = tmp_path / "train_run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    checkpoint = ckpt_dir / "best.abcdef.pt"
    checkpoint.write_bytes(b"checkpoint-bytes")
    metadata = {
        "schema_version": 2,
        "contract": {"schema_version": 2},
        "checkpoints": {
            "best": {
                "path": checkpoint.name,
                "checkpoint_hash": "sha256:" + "a" * 64,
            }
        },
    }
    (ckpt_dir / "checkpoint_metadata.json").write_text(json.dumps(metadata))

    file_summary = summarize_checkpoint(checkpoint)
    assert file_summary["checkpoint_metadata"] == metadata
    assert file_summary["checkpoint_hash"].startswith("sha256:")

    # 2. Training run directory via Honbu manifest.json best_checkpoint artifact
    manifest = Manifest.create(run_dir, command=("train",), identities={"run_id": "r1"})
    manifest.record_artifact("best_checkpoint", "checkpoints/best.abcdef.pt")
    manifest.record_hash("checkpoint_hash", "sha256:" + "a" * 64)

    run_cli = runner.invoke(app, ["inspect", "checkpoint", str(run_dir), "--format", "json"])
    assert run_cli.exit_code == 0, run_cli.output
    run_payload = json.loads(run_cli.output)
    assert run_payload["checkpoint_hash"] == "sha256:" + "a" * 64
    assert run_payload["checkpoint_metadata"] == metadata

    # 3. Export directory with inference_config.yaml
    export_dir = tmp_path / "export_run"
    models_dir = export_dir / "models"
    models_dir.mkdir(parents=True)
    sidecar = {"schema_version": 2, "export": {"format": "onnx", "artifact": "model.onnx"}}
    (models_dir / "inference_config.yaml").write_text(yaml.safe_dump(sidecar))

    exp_cli = runner.invoke(app, ["inspect", "checkpoint", str(export_dir), "--format", "json"])
    assert exp_cli.exit_code == 0, exp_cli.output
    exp_payload = json.loads(exp_cli.output)
    assert exp_payload["inference_config"] == sidecar

    # 4. Missing metadata refuses with exit code 1 + JSON error
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    bad_cli = runner.invoke(app, ["inspect", "checkpoint", str(empty_dir), "--format", "json"])
    assert bad_cli.exit_code == 1
    assert "checkpoint_metadata.json" in json.loads(bad_cli.output)["error"]

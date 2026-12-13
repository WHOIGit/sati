"""Golden hash-source, canonical JSON, ID, marker, and Honbu template contracts."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from honbu import CanonicalizationError, TemplateError
from honbu.core.markers import DerivedMarker, DirectiveMarker, marked_field_paths
from honbu.core.templates import TemplateContext, TemplateRegistry, render_template
from honbu.flow import open_run

from sati.config_loader import compose_and_resolve, resolve_configuration
from sati.config_schemas import RootConfig
from sati.hashing import (
    ACTIVE_BLOCKS,
    HASH_REGISTRY,
    canonical_json,
    checkpoint_hash,
    class_mapping_hash,
    class_mapping_hash_full_source,
    config_hash,
    config_hash_source,
    config_id,
    dataset_hash,
    dataset_hash_full_source,
    deterministic_id,
    model_config_hash,
    model_config_hash_full_source,
    model_hash,
    prepared_dataset_hash,
    prepared_dataset_hash_full_source,
    prepared_dataset_id,
    preprocessing_hash,
    preprocessing_hash_full_source,
    recombination_hash,
    recombination_hash_full_source,
    target_schema_hash,
    target_schema_hash_full_source,
)
from sati.project import SATI_PROJECT

REQUIRED = [
    "data.source.uri=datasets/demo/annotations.json",
    "model.num_classes=3",
]


def _cfg(tmp_path, overrides=(), *, command="infer"):
    return compose_and_resolve(
        [*REQUIRED, *overrides],
        command=command,
        base_dir=tmp_path,
        for_inspection=(command in {"prepare", "train", "eval"}),
    )


def test_canonical_json_shape_and_honbu_float_rules():
    assert canonical_json({"b": [1, 2.5, None], "a": {"y": True, "x": "s"}}) == (
        '{"a":{"x":"s","y":true},"b":[1,2.5,null]}'
    )
    assert canonical_json(1.0) == "1.0"
    assert canonical_json(0.1) == "0.1"
    # Honbu folds -0.0 to 0.0 and refuses non-finite floats loudly.
    assert canonical_json({"neg_zero": -0.0}) == '{"neg_zero":0.0}'
    for bad in (float("nan"), math.inf, -math.inf):
        with pytest.raises(CanonicalizationError):
            canonical_json({"bad": bad})


def test_generated_identities_and_directives_are_honbu_marked():
    derived = {".".join(path) for path in marked_field_paths(RootConfig, DerivedMarker)}
    assert derived == {
        "runtime.run_id",
        "runtime.config_id",
        "runtime.config_hash",
        "runtime.sweep_id",
        "data.prepared.dataset_hash",
        "data.prepared.prepared_dataset_hash",
        "data.prepared.prepared_dataset_id",
    }
    directives = {".".join(path) for path in marked_field_paths(RootConfig, DirectiveMarker)}
    assert {
        "experiment.name",
        "training.device",
        "rendering",
        "prediction.iou",
        "prediction.agnostic_nms",
        "prepare_outputs.dir_template",
        "training_outputs.dir_template",
        "eval_outputs.dir_template",
        "infer_outputs.dir_template",
        "export_outputs.dir_template",
    } <= directives


def test_portable_path_change_leaves_config_hash_equal(tmp_path):
    a = _cfg(tmp_path, ["data.source.uri=/one/a.json"])
    b = _cfg(tmp_path, ["data.source.uri=/two/b.json"])
    assert config_hash(a, "prepare") == config_hash(b, "prepare")


def test_experiment_name_and_training_device_excluded_from_config_hash(tmp_path):
    a = _cfg(tmp_path, ["experiment.name=exp_one", "training.device=cuda:0"], command="train")
    b = _cfg(tmp_path, ["experiment.name=exp_two", "training.device=cpu"], command="train")
    assert a.experiment.name != b.experiment.name
    assert a.training.device != b.training.device
    for cmd in ("prepare", "convert", "train", "eval", "infer", "export"):
        assert config_hash(a, cmd) == config_hash(b, cmd), cmd
        src = config_hash_source(a, cmd)
        assert "experiment" not in src
        assert "device" not in src.get("training", {})


def test_config_hash_is_portable_command_aware_and_output_independent(tmp_path):
    a = _cfg(tmp_path / "a")
    b = _cfg(
        tmp_path / "b",
        ["infer_outputs.dir=elsewhere", "infer_outputs.dir_template=null"],
    )
    assert config_hash(a, "infer") == config_hash(b, "infer")
    source = config_hash_source(a, "infer")
    assert "data" not in source  # infer does not read data
    assert "config" not in source and "recipe" not in source
    prepare_source = config_hash_source(a, "prepare")
    assert "uri" not in prepare_source["data"]["source"]
    assert prepare_source["data"]["source"]["format"] == "coco"
    assert "run_id" not in source["runtime"]
    assert "infer_outputs" not in source
    assert "prepared_cache_root" not in prepare_source
    changed = _cfg(tmp_path, ["recombination.cross_level.iou_threshold=0.4"])
    assert config_hash(a, "infer") != config_hash(changed, "infer")
    assert config_hash(a, "prepare") == config_hash(changed, "prepare")


def test_pure_config_hash_omits_local_checkpoint_and_records_init_checkpoint_hash(tmp_path):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    a = _cfg(
        tmp_path,
        ["model.ultralytics.weights.source=checkpoint", f"model.ultralytics.weights.uri={first}"],
        command="train",
    )
    b = _cfg(
        tmp_path,
        ["model.ultralytics.weights.source=checkpoint", f"model.ultralytics.weights.uri={second}"],
        command="train",
    )
    # Local checkpoint path is PortablePath -> omitted from pure config_hash;
    # checkpoint bytes move to Wave 2 init_checkpoint_hash.
    assert model_config_hash(a.model) == model_config_hash(b.model)
    assert config_hash(a, "train") == config_hash(b, "train")
    assert "uri" not in config_hash_source(a, "train")["model"]["ultralytics"]["weights"]

    # Wave 2 ByteHash("init_checkpoint_hash") distinguishes the two files' bytes.
    res_a = HASH_REGISTRY.compute(
        {"config": a, "command": "train"},
        only=("init_checkpoint_hash",),
        input_reading=True,
    )
    res_b = HASH_REGISTRY.compute(
        {"config": b, "command": "train"},
        only=("init_checkpoint_hash",),
        input_reading=True,
    )
    assert res_a.entries["init_checkpoint_hash"].value == checkpoint_hash(first)
    assert res_b.entries["init_checkpoint_hash"].value == checkpoint_hash(second)
    assert (
        res_a.entries["init_checkpoint_hash"].value
        != res_b.entries["init_checkpoint_hash"].value
    )

    # Library asset name stays in pure config_hash!
    lib_n = _cfg(
        tmp_path,
        ["model.ultralytics.weights.source=library", "model.ultralytics.weights.uri=yolo26n.pt"],
        command="train",
    )
    lib_s = _cfg(
        tmp_path,
        ["model.ultralytics.weights.source=library", "model.ultralytics.weights.uri=yolo26s.pt"],
        command="train",
    )
    assert config_hash(lib_n, "train") != config_hash(lib_s, "train")
    assert config_hash_source(lib_n, "train")["model"]["ultralytics"]["weights"] == {
        "source": "library",
        "library_name": "yolo26n.pt",
    }


def test_identity_sources_match_golden_fixture(tmp_path):
    cfg = _cfg(tmp_path)
    fullframes = [
        {
            "fullframe_id": "f1",
            "source_uri": "/elsewhere/image.png",
            "dataset_split": "training",
            "fullres_wh": [100, 80],
            "color_mode": "RGB",
        }
    ]
    annotations = [
        {
            "fullframe_id": "f1",
            "ann_id": 7,
            "class_id": 0,
            "bbox_xyxy": [1.0, 2.0, 10.0, 20.0],
        }
    ]
    classes = {0: "ring", 1: "spiral"}
    logical = dataset_hash(fullframes, annotations, classes)
    sources = {
        "config": config_hash_source(cfg, "infer"),
        "dataset": dataset_hash_full_source(fullframes, annotations, classes),
        "prepared_dataset": prepared_dataset_hash_full_source(logical, cfg.slicing),
        "target_schema": target_schema_hash_full_source(cfg),
        "class_mapping": class_mapping_hash_full_source(classes),
        "model": model_config_hash_full_source(cfg.model),
        "preprocessing": preprocessing_hash_full_source(cfg.slicing),
        "level_recombination": recombination_hash_full_source(cfg, "level_merge"),
        "final_recombination": recombination_hash_full_source(cfg, "final_merge"),
    }
    fixture = json.loads((Path(__file__).parent / "fixtures" / "hash_sources.json").read_text())
    assert sources == fixture["sources"]
    assert {
        name: canonical_json(source) for name, source in sources.items()
    } == fixture["canonical_json"]
    assert {
        "config": config_hash(cfg, "infer"),
        "dataset": logical,
        "prepared_dataset": prepared_dataset_hash(logical, cfg.slicing),
        "target_schema": target_schema_hash(cfg),
        "class_mapping": class_mapping_hash(classes),
        "model": model_config_hash(cfg.model),
        "preprocessing": preprocessing_hash(cfg.slicing),
        "level_recombination": recombination_hash(cfg, "level_merge"),
        "final_recombination": recombination_hash(cfg, "final_merge"),
    } == fixture["hashes"]


def test_checkpoint_and_exported_model_hash_golden_values(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    exported = tmp_path / "model.onnx"
    checkpoint.write_bytes(b"checkpoint-bytes")
    exported.write_bytes(b"exported-model-bytes")
    assert checkpoint_hash(checkpoint) == (
        "sha256:68ff0e8c172a352fc955978d2357b69ca"
        "36d9836f5a251bdcafe408960449e8d"
    )
    assert model_hash(exported) == (
        "sha256:558b5626372c000fdee0a20ea5df3f057"
        "26222a9aca93c7578b91ebdcad1d6a3"
    )


def test_directory_model_hash_tracks_paths_and_contents(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "relocated"
    for root, names in ((first, ("z.bin", "nested/a.xml")), (second, ("nested/a.xml", "z.bin"))):
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
    digest = model_hash(first)
    assert model_hash(second) == digest  # creation order and root name do not matter
    (second / "empty").mkdir()
    assert model_hash(second) == digest
    weights = second / "z.bin"
    weights.write_bytes(b"changed")
    assert model_hash(second) != digest
    weights.write_bytes(b"z.bin")
    weights.rename(second / "renamed.bin")
    assert model_hash(second) != digest
    (second / "renamed.bin").rename(weights)
    extra = second / "extra.bin"
    extra.write_bytes(b"extra")
    assert model_hash(second) != digest
    extra.unlink()
    assert model_hash(second) == digest
    weights.unlink()
    assert model_hash(second) != digest


def test_human_ids_and_honbu_template_tokens_are_pinned(tmp_path):
    digest = "sha256:" + "a" * 64
    assert config_id(digest) == deterministic_id("value", digest)
    assert prepared_dataset_id(digest) == deterministic_id(
        "prepared_dataset_hash",
        digest,
    )
    assert config_id(digest) != prepared_dataset_id(digest)
    cfg = _cfg(tmp_path)
    values = cfg.model_dump(mode="json", exclude_none=True)
    ctx = TemplateContext(
        now_local=datetime(2026, 7, 29, 12, 34, 56),
        now_utc=datetime(2026, 7, 29, 16, 34, 56, tzinfo=timezone.utc),
        seed="fixedseed",
    )
    rendered = render_template(
        "{experiment.name}/{:timestamp}_{runtime.config_id}",
        values,
        context=ctx,
        registry=TemplateRegistry(),
    )
    assert rendered.text == f"starter/2026-07-29_12-34-56_{cfg.runtime.config_id}"
    first = _cfg(tmp_path)
    second = _cfg(tmp_path)
    assert first.runtime.run_id != second.runtime.run_id
    with pytest.raises(TemplateError):
        render_template("{not.closed", values, context=ctx, registry=TemplateRegistry())


def test_only_the_confidence_cutoff_of_prediction_is_hashed():
    """Backend NMS stays declared-unhashed; only the input cutoff enters (infer/eval)."""
    offenders = {
        cmd: [b for b in blocks if b.startswith("prediction") and b != "prediction.confidence_threshold"]
        for cmd, blocks in ACTIVE_BLOCKS.items()
    }
    assert all(not found for found in offenders.values()), (
        "backend NMS became hashed; that is a breaking identity change — bump the "
        f"relevant hash version deliberately and update this test. Found: {offenders}"
    )
    with_cutoff = {
        cmd for cmd, blocks in ACTIVE_BLOCKS.items() if "prediction.confidence_threshold" in blocks
    }
    assert with_cutoff == {"infer", "eval"}


def test_prediction_change_moves_no_identity(tmp_path):
    base = _cfg(tmp_path)
    changed = _cfg(
        tmp_path,
        [
            "prediction.iou=0.35",
            "prediction.agnostic_nms=true",
            "prediction.batch=8",
            "prediction.device=cpu",
        ],
    )
    assert changed.prediction.iou == 0.35
    assert changed.prediction.batch == 8
    assert changed.prediction.device == "cpu"
    assert config_hash(base, "infer") == config_hash(changed, "infer")
    assert config_hash_source(base, "infer") == config_hash_source(changed, "infer")
    for identity in (
        lambda c: model_config_hash(c.model),
        lambda c: preprocessing_hash(c.slicing),
        lambda c: target_schema_hash(c),
    ):
        assert identity(base) == identity(changed)


def test_prediction_is_recorded_in_the_resolved_artifact(tmp_path):
    loaded, res, _ = resolve_configuration(
        [
            *REQUIRED,
            f"output_root={tmp_path}",
            "infer_outputs.dir=run",
            "infer_outputs.dir_template=null",
        ],
        command="infer",
        base_dir=tmp_path,
    )
    with open_run(res, composed=loaded.composed, project=SATI_PROJECT, argv_text="infer"):
        pass
    root = tmp_path / "run"
    doc = yaml.safe_load((root / "config" / "resolved.yaml").read_text())
    assert doc["prediction"] == {
        "confidence_threshold": 0.05,
        "iou": 0.7,
        "agnostic_nms": False,
        "batch": None,
        "device": None,
    }
    assert "prediction" in (root / "config" / "composed.yaml").read_text()


def test_dataset_hash_numeric_class_indices_and_class_mapping_key_normalization():
    fullframes = [
        {
            "fullframe_id": "f1",
            "source_uri": "/elsewhere/image.png",
            "dataset_split": "training",
            "fullres_wh": [100, 80],
            "color_mode": "RGB",
        }
    ]
    annotations = [
        {
            "fullframe_id": "f1",
            "ann_id": 7,
            "class_id": 0,
            "bbox_xyxy": [1.0, 2.0, 10.0, 20.0],
        }
    ]
    ascending = {0: "ring", 1: "spiral", 10: "star"}
    reversed_order = {10: "star", 1: "spiral", 0: "ring"}
    string_keyed_ascending = {"0": "ring", "1": "spiral", "10": "star"}
    string_keyed_reversed = {"10": "star", "1": "spiral", "0": "ring"}

    # class_mapping_hash normalizes str vs int keys while preserving ordered items (§4.5).
    assert class_mapping_hash(ascending) == class_mapping_hash(string_keyed_ascending)
    assert class_mapping_hash({0: "ring", 1: "spiral"}) != class_mapping_hash(
        {1: "spiral", 0: "ring"}
    )

    # dataset_hash sorts class_indices numerically so int/str keys and order agree.
    assert dataset_hash_full_source(fullframes, annotations, ascending) == (
        dataset_hash_full_source(fullframes, annotations, reversed_order)
    )
    assert dataset_hash(fullframes, annotations, ascending) == dataset_hash(
        fullframes, annotations, string_keyed_reversed
    )
    assert dataset_hash_full_source(fullframes, annotations, string_keyed_reversed)[
        "class_indices"
    ] == [0, 1, 10]

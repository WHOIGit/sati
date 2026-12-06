"""Golden config composition, schema, resolution, ProjectSpec, and replay contracts."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from honbu import (
    RefusalError,
    unmarked_path_fields,
    validate_identity_fields,
    validate_root_contract,
)
from honbu.cli import resolve_positional_config
from honbu.flow import open_run
from pydantic import ValidationError

from sati.config_loader import (
    compose_and_resolve,
    packaged_defaults_dir,
    resolve_configuration,
)
from sati.config_schemas import RecombinationConfig, RootConfig
from sati.hashing import (
    model_config_hash,
    preprocessing_hash,
    recombination_hash,
    target_schema_hash,
)
from sati.project import (
    AUGMENT_COMMAND_REGISTRY,
    COMMAND_REGISTRY,
    HASH_REGISTRY,
    MATERIALIZATION_SCOPES,
    SATI_PROJECT,
)

REQUIRED = [
    "data.source.uri=datasets/demo/annotations.json",
    "model.num_classes=3",
]


def _resolve(overrides=(), **kwargs):
    return compose_and_resolve(
        [*REQUIRED, *overrides],
        command=kwargs.pop("command", "infer"),
        **kwargs,
    )


def test_project_spec_and_honbu_contracts_validate():
    validate_root_contract(RootConfig)
    validate_identity_fields(RootConfig, HASH_REGISTRY)
    assert unmarked_path_fields(RootConfig) == ()
    assert SATI_PROJECT.root_type is RootConfig
    assert SATI_PROJECT.write_cli_txt is True
    assert set(COMMAND_REGISTRY.names) == {
        "prepare",
        "convert",
        "train",
        "eval",
        "infer",
        "export",
    }
    assert set(AUGMENT_COMMAND_REGISTRY.names) == {"eval", "infer", "export"}
    assert set(MATERIALIZATION_SCOPES) == {"minimal", "all"}


def test_packaged_defaults_dir_is_real():
    assert (packaged_defaults_dir() / "config.yaml").is_file()
    assert (packaged_defaults_dir() / "rendering" / "style.toml").is_file()
    assert not (packaged_defaults_dir() / "experiment" / "example.yaml").exists()


def test_bare_packaged_defaults_compose_and_validate_without_overrides(tmp_path):
    cfg = compose_and_resolve(command="infer", base_dir=tmp_path)
    assert cfg.experiment.name == "starter"
    assert cfg.data.source.format == "coco"
    assert cfg.model.num_classes == 1
    assert cfg.model.imgsz == cfg.slicing.nominal_slice_size
    assert cfg.runtime.config_id
    assert cfg.runtime.config_hash
    assert cfg.runtime.run_id != "{:coolname}"
    assert cfg.prepared_cache_root == (tmp_path / ".cache/prepared_datasets").resolve()


def test_strict_schema_rejects_legacy_and_deferred_keys(tmp_path):
    base = _resolve(base_dir=tmp_path).model_dump(mode="json")
    base["output"] = {"run_dir": "old"}
    with pytest.raises(ValidationError, match="output"):
        RootConfig.model_validate(base)
    base.pop("output")
    base["sweeps"] = {}
    with pytest.raises(ValidationError, match="sweeps"):
        RootConfig.model_validate(base)
    base.pop("sweeps")
    base["runtime"]["command"] = "train"
    with pytest.raises(ValidationError, match="command"):
        RootConfig.model_validate(base)


def test_unknown_and_out_of_range_keys_rejected(tmp_path):
    with pytest.raises(Exception):
        _resolve(["slicing.bogus_knob=1"], base_dir=tmp_path)
    with pytest.raises(ValidationError):
        _resolve(["slicing.overlap_ratio=1.0"], base_dir=tmp_path)


def test_paths_and_active_output_resolve_without_writes(tmp_path):
    cfg = _resolve(base_dir=tmp_path)
    assert cfg.data.source.uri == tmp_path / "datasets/demo/annotations.json"
    assert cfg.infer_outputs.dir.is_absolute()
    assert cfg.infer_outputs.results.dir == cfg.infer_outputs.dir / "results"
    assert cfg.training_outputs.dir is None
    assert not cfg.infer_outputs.dir.exists()
    assert cfg.model.imgsz == cfg.slicing.nominal_slice_size


def test_structured_model_weight_invariants(tmp_path):
    checkpoint = tmp_path / "init.pt"
    checkpoint.write_bytes(b"init")
    cfg = _resolve(
        [
            "model.weights.source=checkpoint",
            f"model.weights.uri={checkpoint}",
        ],
        base_dir=tmp_path,
    )
    assert cfg.model.weights.uri == checkpoint.resolve()
    assert cfg.model.weights.library_name is None

    lib_cfg = _resolve(base_dir=tmp_path)
    assert lib_cfg.model.weights.source == "library"
    assert lib_cfg.model.weights.uri == "yolo26n.pt"
    assert isinstance(lib_cfg.model.weights.uri, str)
    assert lib_cfg.model.weights.library_name == "yolo26n.pt"

    with pytest.raises(ValidationError, match="required"):
        _resolve(
            ["model.weights.source=checkpoint", "model.weights.uri=null"],
            base_dir=tmp_path,
        )
    with pytest.raises(ValidationError, match="must be absent"):
        _resolve(
            ["model.weights.source=none", "model.weights.uri=anything.pt"],
            base_dir=tmp_path,
        )


def test_resolved_yaml_is_authoritative_replay_via_honbu(tmp_path):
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
    with open_run(
        res,
        composed=loaded.composed,
        project=SATI_PROJECT,
        argv_text="infer",
    ):
        pass
    root = tmp_path / "run"
    resolved_path = root / "config" / "resolved.yaml"
    assert resolved_path.is_file()
    assert (root / "config" / "composed.yaml").is_file()
    assert (root / "config" / "cli.txt").is_file()
    assert (root / "manifest.json").is_file()
    assert not (root / "config" / "resolved.json").exists()
    assert not (root / "config" / "overrides.txt").exists()
    before = resolved_path.read_bytes()

    again = compose_and_resolve(
        command="infer",
        resolved=root,
        base_dir=tmp_path,
    )
    assert again.runtime.config_hash == res.config.runtime.config_hash
    assert again.runtime.run_id == res.config.runtime.run_id
    assert resolved_path.read_bytes() == before
    assert yaml.safe_load(resolved_path.read_text())["infer_outputs"]["dir"] == "run"


def test_root_sources_are_exclusive(tmp_path):
    authored = tmp_path / "root.yaml"
    authored.write_text((packaged_defaults_dir() / "config.yaml").read_text())
    with pytest.raises(RefusalError, match="mutually exclusive"):
        resolve_configuration(
            REQUIRED,
            command="infer",
            config_file=authored,
            resolved=tmp_path,
        )


def test_external_authored_root_composes_packaged_groups(tmp_path):
    root = tmp_path / "external.yaml"
    root.write_text(
        "# @package _global_\n"
        "defaults:\n"
        "  - /base: default\n"
        "  - /data: coco\n"
        "  - /model: yolo26n\n"
        "  - /slicing: default\n"
        "  - /recombination: default\n"
        "  - /training: default\n"
        "  - _self_\n"
        "experiment: {name: external}\n"
    )
    cfg = compose_and_resolve(
        REQUIRED,
        command="infer",
        config_file=root,
        base_dir=tmp_path,
    )
    assert cfg.experiment.name == "external"


def test_local_configs_shadow_packaged_fragment(tmp_path, monkeypatch):
    local = tmp_path / "configs"
    (local / "slicing").mkdir(parents=True)
    shutil.copy(packaged_defaults_dir() / "config.yaml", local / "config.yaml")
    (local / "slicing" / "default.yaml").write_text(
        "nominal_slice_size: 512\n"
        "overlap_ratio: 0.25\n"
        "max_levels: null\n"
        "min_area_ratio: 0.2\n"
        "size_gate_px: 16\n"
        "image_format: png\n"
        "level_policy: {kind: auto}\n"
    )
    monkeypatch.chdir(tmp_path)
    cfg = _resolve(base_dir=tmp_path)
    assert cfg.slicing.nominal_slice_size == 512
    assert cfg.recombination.intra_level.covis_iou_threshold == 0.5


def test_positional_config_lookup_resolves_shadowed_and_refuses_ambiguity(tmp_path, monkeypatch):
    exp = tmp_path / "configs" / "experiment"
    exp.mkdir(parents=True)
    (exp / "mine.yaml").write_text(
        "# @package _global_\n"
        "defaults:\n"
        "  - /base: default\n"
        "  - /data: coco\n"
        "  - /model: yolo26n\n"
        "  - /slicing: default\n"
        "  - /recombination: default\n"
        "  - /training: default\n"
        "  - _self_\n"
        "experiment: {name: mine}\n"
        "data: {source: {uri: ./d.json}}\n"
        "model: {num_classes: 2}\n"
        "slicing: {nominal_slice_size: 768}\n"
    )
    monkeypatch.chdir(tmp_path)
    located = resolve_positional_config("experiment/mine", project=SATI_PROJECT, cwd=tmp_path)
    assert located == (exp / "mine.yaml").resolve()
    local = compose_and_resolve(command="infer", config_file=located, base_dir=tmp_path)
    assert local.experiment.name == "mine"
    assert local.slicing.nominal_slice_size == 768

    # Ambiguous direct + search-path match refuses listing both candidates
    (tmp_path / "dup.yaml").write_text("experiment: {name: a}\n")
    (tmp_path / "configs" / "dup.yaml").write_text("experiment: {name: b}\n")
    with pytest.raises(RefusalError, match="ambiguous"):
        resolve_positional_config("dup", project=SATI_PROJECT, cwd=tmp_path)


def test_image_root_is_coco_only(tmp_path):
    assert _resolve(["data.source.image_root=imgs"], base_dir=tmp_path).data.source.image_root
    with pytest.raises(ValidationError, match="only supported"):
        _resolve(
            [
                "data=yolo",
                "data.source.uri=x",
                "data.source.image_root=imgs",
            ],
            base_dir=tmp_path,
        )


def test_reused_prepared_product_derives_prepared_dataset_id(tmp_path):
    from sati.hashing import prepared_dataset_id
    from sati.manifests import (
        SCHEMA_VERSION,
        HashWithSource,
        ManifestMetadata,
        write_metadata_sidecar,
    )

    prepared = tmp_path / "prepared"
    (prepared / "manifests").mkdir(parents=True)
    prepared_hash = "sha256:" + "a" * 64
    write_metadata_sidecar(
        ManifestMetadata(
            schema_version=SCHEMA_VERSION,
            class_mapping={"0": "obj"},
            hashes={
                "dataset_hash": HashWithSource(value="sha256:" + "d" * 64, source={}),
                "prepared_dataset_hash": HashWithSource(value=prepared_hash, source={}),
            },
        ),
        prepared / "manifests",
    )
    cfg = compose_and_resolve(
        [
            "data.source.uri=unused.json",
            "model.num_classes=1",
            f"data.prepared.uri={prepared}",
            f"output_root={tmp_path}",
            "training_outputs.dir=run",
            "training_outputs.dir_template=null",
        ],
        command="train",
        base_dir=tmp_path,
    )
    assert cfg.data.prepared.prepared_dataset_hash == prepared_hash
    assert cfg.data.prepared.prepared_dataset_id == prepared_dataset_id(prepared_hash)


def test_inspection_resolution_is_dataset_free(tmp_path):
    args = [
        "data.source.uri=/does/not/exist.json",
        "model.num_classes=1",
        f"output_root={tmp_path}",
        "training_outputs.dir=run",
        "training_outputs.dir_template=null",
    ]
    # Full resolution ingests the raw dataset and fails when it is absent.
    with pytest.raises(Exception):
        resolve_configuration(args, command="train", base_dir=tmp_path)
    # Inspection resolution succeeds without the dataset: identities and the
    # active output resolve; dataset-derived identities stay deferred (None).
    _, res, _ = resolve_configuration(
        args, command="train", base_dir=tmp_path, for_inspection=True
    )
    cfg = res.config
    assert cfg.runtime.config_hash is not None
    assert cfg.runtime.config_id is not None
    assert cfg.training_outputs.dir is not None
    assert cfg.data.prepared.dataset_hash is None
    assert cfg.data.prepared.prepared_dataset_id is None
    assert "dataset_hash" in res.deferred
    assert "prepared_dataset_hash" in res.deferred


def test_no_unmarked_path_fields():
    assert unmarked_path_fields(RootConfig) == ()


@pytest.mark.parametrize(
    "override",
    [
        "recombination.method=nms",
        "recombination.max_merge_growth=8.0",
        "recombination.within_level_threshold=0.5",
        "recombination.prefer_whole_boxes=true",
        "recombination.confidence_threshold=0.1",
        "+recombination.method=nms",
        "+recombination.max_merge_growth=8.0",
    ],
)
def test_retired_recombination_keys_are_rejected(tmp_path, override):
    with pytest.raises(Exception):
        _resolve([override], base_dir=tmp_path)


def test_recombination_defaults_are_covis_fusion(tmp_path):
    cfg = _resolve(base_dir=tmp_path)
    rec = cfg.recombination
    assert set(type(rec).model_fields) == {"intra_level", "cross_level"}
    assert rec == RecombinationConfig()
    assert cfg.prediction.confidence_threshold == 0.05
    intra, cross = rec.intra_level, rec.cross_level
    switches = {
        stage_name: [n for n in type(stage).model_fields if n.startswith("enable_")]
        for stage_name, stage in (("intra", intra), ("cross", cross))
    }
    assert (len(switches["intra"]), len(switches["cross"])) == (12, 15)
    assert all(getattr(intra, n) for n in switches["intra"])
    assert all(getattr(cross, n) for n in switches["cross"])
    assert (intra.covis_iou_threshold, cross.covis_iou_threshold) == (0.50, 0.35)
    assert (intra.verify_covis_iou, cross.verify_covis_iou) == (0.40, 0.30)
    assert intra.same_slice_iou_threshold == 0.60 and intra.cut_only_perp_mode == "envelope"
    assert cross.iou_threshold == 0.45 and cross.cut_tolerance_px == 2.5
    assert cross.resolution_weight_power == 0.5
    assert intra.class_agnostic and cross.class_agnostic


def test_nested_stage_overrides_compose(tmp_path):
    cfg = _resolve(
        [
            "recombination.cross_level.enable_merge=false",
            "recombination.intra_level.seam_tolerance.min_px=10",
            "prediction.confidence_threshold=0.2",
        ],
        base_dir=tmp_path,
    )
    assert cfg.recombination.cross_level.enable_merge is False
    assert cfg.recombination.intra_level.seam_tolerance.min_px == 10
    assert cfg.prediction.confidence_threshold == 0.2


def test_cross_field_relations_apply_only_to_active_consumers(tmp_path):
    with pytest.raises(ValidationError):
        _resolve(["recombination.cross_level.verify_covis_iou=0.9"], base_dir=tmp_path)
    with pytest.raises(ValidationError):
        _resolve(["recombination.intra_level.corner_min_1d_iou=0.9"], base_dir=tmp_path)
    with pytest.raises(ValidationError):
        _resolve(["recombination.cross_level.cut_tolerance_px=20"], base_dir=tmp_path)
    with pytest.raises(ValidationError):
        _resolve(["recombination.intra_level.seam_tolerance.min_px=40"], base_dir=tmp_path)
    # Inert under a bypassed parent: accepted, recorded, not validated.
    cfg = _resolve(
        [
            "recombination.cross_level.enable_cluster_verification=false",
            "recombination.cross_level.verify_covis_iou=0.9",
            "recombination.intra_level.enable_sliver_rescue=false",
            "recombination.intra_level.corner_min_1d_iou=0.9",
            "recombination.cross_level.enable_unresolved_cut_removal=false",
            "recombination.cross_level.cut_tolerance_px=20",
        ],
        base_dir=tmp_path,
    )
    assert cfg.recombination.cross_level.verify_covis_iou == 0.9
    # A bypassed stage accepts enabled child flags and otherwise-invalid children.
    cfg = _resolve(
        [
            "recombination.intra_level.enable_merge=false",
            "recombination.intra_level.verify_covis_iou=0.9",
        ],
        base_dir=tmp_path,
    )
    assert cfg.recombination.intra_level.enable_overlap_matching is True


_REPO_ROOT = Path(__file__).resolve().parents[1]
_ARMS = {
    "combo1": "configs/experiment/v1/combo1/default.yaml",
    "combo1b": "configs/experiment/v1/combo1b/default.yaml",
}


def _arm(name):
    _, res, _ = resolve_configuration(
        command="infer",
        config_file=_REPO_ROOT / _ARMS[name],
        base_dir=_REPO_ROOT,
        for_inspection=True,
    )
    return res.config


def test_combo1_is_deliberately_not_compatible_with_combo1b():
    combo1, combo1b = _arm("combo1"), _arm("combo1b")

    assert model_config_hash(combo1.model) != model_config_hash(combo1b.model)
    assert preprocessing_hash(combo1.slicing) != preprocessing_hash(combo1b.slicing)
    assert target_schema_hash(combo1) == target_schema_hash(combo1b)
    # combo1 keeps class-aware matching; combo1b uses the packaged defaults.
    assert combo1b.recombination == RecombinationConfig()
    assert combo1.recombination.intra_level.class_agnostic is False
    for scope in ("level_merge", "final_merge"):
        assert recombination_hash(combo1, scope) != recombination_hash(combo1b, scope)


_AUTHORED = sorted((_REPO_ROOT / "configs" / "experiment").rglob("*.yaml"))


@pytest.mark.parametrize("path", _AUTHORED, ids=lambda p: str(p.relative_to(_REPO_ROOT)))
def test_authored_experiments_compose_and_replay(path, tmp_path):
    _, res, _ = resolve_configuration(
        command="infer", config_file=path, base_dir=_REPO_ROOT, for_inspection=True
    )
    cfg = res.config
    replayed = RootConfig.model_validate(cfg.model_dump(mode="json"))
    assert replayed.recombination == cfg.recombination
    assert replayed.prediction == cfg.prediction


def test_retired_greedy_arm_is_gone():
    assert not (_REPO_ROOT / "configs/experiment/v1/combo1b/greedy_nmm.yaml").exists()


def test_pre_resolve_wraps_validation_error_as_refusal(tmp_path):
    from honbu.flow import load_config

    from sati.config_loader import pre_resolve_prepared_identity
    from sati.project import PREPARE

    loaded = load_config(
        "default",
        None,
        overrides=("model.num_classes=0",),
        project=SATI_PROJECT,
        command=PREPARE,
        cwd=tmp_path,
    )
    with pytest.raises(RefusalError, match="num_classes"):
        pre_resolve_prepared_identity(loaded.composed, command=PREPARE, cwd=tmp_path)


def test_pre_resolve_slicing_override_keeps_runtime_slicing(tmp_path):
    import json

    import cv2
    import numpy as np
    from honbu.flow import load_config

    from sati.config_loader import pre_resolve_prepared_identity
    from sati.config_schemas import SlicingConfig
    from sati.hashing import prepared_dataset_hash, prepared_dataset_id
    from sati.project import EVAL

    img = np.zeros((140, 180, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "img1.png"), img)
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "img1.png", "width": 180, "height": 140}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40]}
                ],
                "categories": [{"id": 1, "name": "obj"}],
            }
        )
    )
    loaded = load_config(
        "default",
        None,
        overrides=(
            f"data.source.uri={annotations}",
            f"prepared_cache_root={tmp_path / 'cache'}",
            "slicing.nominal_slice_size=128",
            "slicing.overlap_ratio=0.4",
            "slicing.size_gate_px=4",
            "slicing.min_area_ratio=0.2",
        ),
        project=SATI_PROJECT,
        command=EVAL,
        cwd=tmp_path,
    )
    trained_slicing = SlicingConfig(
        nominal_slice_size=128,
        overlap_ratio=0.2,
        size_gate_px=4,
        min_area_ratio=0.2,
    )
    populated, identity, injected = pre_resolve_prepared_identity(
        loaded.composed,
        command=EVAL,
        cwd=tmp_path,
        slicing_override=trained_slicing,
    )
    assert injected is True
    assert populated["slicing"]["overlap_ratio"] == 0.4
    assert identity.dataset_hash is not None
    expected_prep_hash = prepared_dataset_hash(identity.dataset_hash, trained_slicing)
    expected_prep_id = prepared_dataset_id(expected_prep_hash)
    assert identity.prepared_dataset_hash == expected_prep_hash
    assert identity.prepared_dataset_id == expected_prep_id
    assert populated["data"]["prepared"]["prepared_dataset_id"] == expected_prep_id
    assert Path(populated["data"]["prepared"]["uri"]) == (
        tmp_path / "cache" / expected_prep_id
    ).resolve()

"""Effective-settings identity for covis_fusion (openspec results-provenance)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from sati.cli import app
from sati.config_loader import compose_and_resolve
from sati.hashing import (
    HASH_REGISTRY,
    RECOMBINATION_HASH_VERSION,
    config_hash,
    config_hash_source,
    hash_source,
    model_config_hash,
    preprocessing_hash,
    recombination_hash,
    recombination_hash_full_source,
    target_schema_hash,
)

runner = CliRunner()
SCOPES = ("level_merge", "final_merge")


def _cfg(tmp_path, overrides=(), command="infer"):
    return compose_and_resolve(
        [
            f"data.source.uri={tmp_path}/unused.json",
            "model.num_classes=2",
            f"output_root={tmp_path}",
            "infer_outputs.dir=run",
            "infer_outputs.dir_template=null",
            *overrides,
        ],
        command=command,
        base_dir=tmp_path,
    )


def _identity(cfg):
    return {
        **{scope: recombination_hash_full_source(cfg, scope) for scope in SCOPES},
        **{f"{scope}_digest": recombination_hash(cfg, scope) for scope in SCOPES},
        "infer": config_hash(cfg, "infer"),
        "eval": config_hash(cfg, "eval"),
    }


def _compat(cfg):
    return (
        model_config_hash(cfg.model),
        preprocessing_hash(cfg.slicing),
        target_schema_hash(cfg),
        config_hash(cfg, "train"),
        config_hash(cfg, "prepare"),
        config_hash(cfg, "export"),
    )


def assert_inert(tmp_path, base_overrides, changes):
    base = _cfg(tmp_path, base_overrides)
    changed = _cfg(tmp_path, [*base_overrides, *changes])
    assert base.recombination != changed.recombination  # resolved configs expose it
    assert _identity(base) == _identity(changed)


@pytest.mark.parametrize(
    "parents,changes",
    [
        (["recombination.intra_level.class_agnostic=false"], ["recombination.intra_level.class_voting_mode=max_score"]),
        (["recombination.cross_level.class_agnostic=false"], ["recombination.cross_level.class_voting_mode=max_score"]),
        # disabled parents
        (["recombination.cross_level.enable_merge=false"], ["recombination.cross_level.iou_threshold=0.9", "recombination.cross_level.covis_iou_threshold=0.9", "recombination.cross_level.cut_tolerance_px=20", "recombination.cross_level.enable_unresolved_cut_removal=false"]),
        (["recombination.intra_level.enable_merge=false"], ["recombination.intra_level.same_slice_iou_threshold=0.9", "recombination.intra_level.covis_iou_threshold=0.8", "recombination.intra_level.edge_fusion_mode=best_single"]),
        # disabled cut removal makes cut_tolerance_px inert
        (["recombination.cross_level.enable_unresolved_cut_removal=false"], ["recombination.cross_level.cut_tolerance_px=10.0"]),
    ],
)
def test_inert_descendants_leave_sources_and_digests_equal(tmp_path, parents, changes):
    assert_inert(tmp_path, parents, changes)


def test_level_scope_ignores_cross_level_settings(tmp_path):
    base = _cfg(tmp_path)
    changed = _cfg(tmp_path, ["recombination.cross_level.iou_threshold=0.4"])
    assert recombination_hash(base, "level_merge") == recombination_hash(changed, "level_merge")
    assert recombination_hash(base, "final_merge") != recombination_hash(changed, "final_merge")
    assert config_hash(base, "infer") != config_hash(changed, "infer")
    assert config_hash(base, "eval") != config_hash(changed, "eval")
    assert _compat(base) == _compat(changed)


@pytest.mark.parametrize("remove", [False, True])
def test_strict_tolerance_identity_follows_removal(tmp_path, remove):
    switch = f"recombination.cross_level.enable_unresolved_cut_removal={str(remove).lower()}"
    a, b = [_cfg(tmp_path, [switch, f"recombination.cross_level.cut_tolerance_px={t}"]) for t in (1, 3)]
    assert recombination_hash(a, "level_merge") == recombination_hash(b, "level_merge")
    for cfg in (a, b):
        params = recombination_hash_full_source(cfg, "final_merge")["params"]["cross_level"]
        assert ("cut_tolerance_px" in params) == remove
    assert (recombination_hash(a, "final_merge") != recombination_hash(b, "final_merge")) == remove
    for command in ("infer", "eval"):
        assert (config_hash(a, command) != config_hash(b, command)) == remove


def test_resolution_weight_power_zero_disables_weighting_and_moves_identity(tmp_path):
    zero = _cfg(tmp_path, ["recombination.cross_level.resolution_weight_power=0.0"])
    one = _cfg(tmp_path, ["recombination.cross_level.resolution_weight_power=1.0"])
    assert recombination_hash(zero, "final_merge") != recombination_hash(one, "final_merge")
    params = recombination_hash_full_source(zero, "final_merge")["params"]
    assert params["cross_level"]["resolution_weight_power"] == 0.0


def test_disabled_parent_alone_moves_identity(tmp_path):
    base = _cfg(tmp_path)
    off = _cfg(tmp_path, ["recombination.intra_level.enable_merge=false"])
    assert recombination_hash(base, "level_merge") != recombination_hash(off, "level_merge")


def test_both_bypasses_still_identify_algorithm_scope_and_cutoff(tmp_path):
    cfg = _cfg(
        tmp_path,
        ["recombination.intra_level.enable_merge=false", "recombination.cross_level.enable_merge=false"],
    )
    level = recombination_hash_full_source(cfg, "level_merge")
    final = recombination_hash_full_source(cfg, "final_merge")
    assert level == {
        "version": RECOMBINATION_HASH_VERSION,
        "strategy": "covis_fusion",
        "strategy_version": 3,
        "scope": "level_merge",
        "params": {
            "prediction": {"confidence_threshold": 0.05},
            "intra_level": {"enable_merge": False},
        },
    }
    assert final["params"]["cross_level"] == {"enable_merge": False}
    assert RECOMBINATION_HASH_VERSION == "7"


def test_cutoff_is_owned_by_prediction_and_hashed_even_when_bypassed(tmp_path):
    bypass = ["recombination.intra_level.enable_merge=false", "recombination.cross_level.enable_merge=false"]
    base = _cfg(tmp_path, bypass)
    changed = _cfg(tmp_path, [*bypass, "prediction.confidence_threshold=0.2"])
    for scope in SCOPES:
        assert recombination_hash(base, scope) != recombination_hash(changed, scope)
    assert config_hash(base, "infer") != config_hash(changed, "infer")
    assert config_hash(base, "eval") != config_hash(changed, "eval")
    assert _compat(base) == _compat(changed)


def test_backend_nms_settings_are_declared_unhashed(tmp_path):
    base = _cfg(tmp_path)
    changed = _cfg(tmp_path, ["prediction.iou=0.2", "prediction.agnostic_nms=true"])
    assert base.prediction != changed.prediction
    assert _identity(base) == _identity(changed)
    assert _compat(base) == _compat(changed)
    # The projection carries exactly the cutoff, never the whole prediction block.
    for command in ("infer", "eval"):
        assert config_hash_source(base, command)["prediction"] == {"confidence_threshold": 0.05}


@pytest.mark.parametrize(
    "change",
    [
        "recombination.intra_level.covis_iou_threshold=0.6",
        "recombination.cross_level.enable_merge=false",
        "prediction.confidence_threshold=0.3",
    ],
)
def test_fusion_and_cutoff_never_move_compatibility_identities(tmp_path, change):
    assert _compat(_cfg(tmp_path)) == _compat(_cfg(tmp_path, [change]))


def test_config_sources_are_pure_bare_and_command_scoped(tmp_path):
    cfg = _cfg(tmp_path)
    for name in ("config_hash", "recombination_hash"):
        assert HASH_REGISTRY.declaration(name).reads_inputs is False
    infer = config_hash_source(cfg, "infer")
    assert "config" not in infer and {"recombination", "prediction", "slicing"} <= set(infer)
    assert infer["recombination"] == {
        "intra_level": recombination_hash_full_source(cfg, "final_merge")["params"]["intra_level"],
        "cross_level": recombination_hash_full_source(cfg, "final_merge")["params"]["cross_level"],
    }
    for command in ("prepare", "convert", "train", "export"):
        source = config_hash_source(cfg, command)
        assert "recombination" not in source and "prediction" not in source, command
    # Registry computation, inspection and the direct helper agree.
    computed = HASH_REGISTRY.compute({"config": cfg, "command": "infer"})
    assert computed.entries["config_hash"].value == hash_source(infer) == config_hash(cfg, "infer")
    assert computed.entries["config_hash"].version is None
    for scope in SCOPES:
        entry = computed.entries[f"recombination_hash.{scope}"]
        assert entry.value == recombination_hash(cfg, scope)
    assert cfg.runtime.config_hash == config_hash(cfg, "infer")


def test_hash_inspection_reports_inert_changes_as_equal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = runner.invoke(
        app,
        [
            "inspect",
            "config-compare",
            "@packaged",
            "recombination.cross_level.enable_unresolved_cut_removal=false",
            "@packaged",
            "recombination.cross_level.enable_unresolved_cut_removal=false",
            "recombination.cross_level.cut_tolerance_px=10.0",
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
    by_name = {hc["name"]: hc for hc in data["hash_comparisons"]}
    for name in ("config_hash", "recombination_hash.level_merge", "recombination_hash.final_merge"):
        assert by_name[name]["equal"] is True, name
    assert any(d["path"] == "recombination.cross_level.cut_tolerance_px" for d in data["differences"])


def test_sidecar_publishes_the_exact_hash_sources(tmp_path):
    from sati.backends import SliceDetection
    from sati.infer import execute_infer
    from sati.manifests import read_metadata_sidecar

    class Echo:
        def load(self, ref):
            pass

        def predict(self, slices, *, imgsz, confidence_threshold, iou, agnostic_nms):
            return [[SliceDetection((5.0, 5.0, 40.0, 40.0), 0.9, 0)] for _ in slices]

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "a.png"), np.zeros((120, 200, 3), np.uint8))
    cfg = _cfg(tmp_path, ["rendering.enabled=false", "slicing.nominal_slice_size=64"])
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"checkpoint")
    out = execute_infer(cfg, checkpoint=checkpoint, input_path=imgs, backend=Echo())
    meta = read_metadata_sidecar(out.parent)
    for scope in SCOPES:
        entry = meta.hashes[f"recombination_hash_{scope}"]
        assert entry.source == recombination_hash_full_source(cfg, scope)
        assert entry.value == hash_source(entry.source)
    assert meta.hashes["config_hash"].source == config_hash_source(cfg, "infer")

"""Tests for the five-stage ichthyolith tuning campaign configs and driver."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER_PATH = REPO_ROOT / "REPORTS" / "ichthyolith_tuning_campaign.py"


def _load_driver():
    spec = importlib.util.spec_from_file_location("ichthyolith_tuning_campaign", DRIVER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_all_five_campaign_stages_preview_cleanly(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    driver = _load_driver()
    expected = {
        "geometry": (16, 16),
        "min_area_ratio": (4, 4),
        "model_aug": (12, 1),
        "optim": (4, 1),
        "confirm": (3, 1),
    }
    for stage, (n_children, n_products) in expected.items():
        plan = driver.preview_stage(stage, driver.ROOT)
        assert len(plan["children"]) == n_children, stage
        prep_cfgs = driver.unique_slicing_configs(driver.ROOT, driver.recipe_for(stage))
        assert len(prep_cfgs) == n_products
        assert "sweep" not in prep_cfgs[0]


def test_generated_prepare_yaml_validates_with_sati_prepare(tmp_path, monkeypatch):
    import json
    import subprocess

    monkeypatch.chdir(REPO_ROOT)
    driver = _load_driver()
    prep_cfgs = driver.unique_slicing_configs(driver.ROOT, driver.recipe_for("geometry"))
    prep_yaml = tmp_path / "geometry_00.yaml"
    prep_yaml.write_text("# @package _global_\n" + yaml.safe_dump(prep_cfgs[0], sort_keys=False))
    out = subprocess.check_output(
        driver.sati_cmd("inspect", "config", "-c", str(prep_yaml), "--command", "prepare", "--format", "json")
    )
    assert json.loads(out)["valid"] is True


def test_promote_across_all_stages_composes_cleanly_from_state_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    driver = _load_driver()

    # Copy configs/ into a sandbox configs dir to verify promotion + re-composition
    # without mutating the repository's tracked configs/.
    fake_configs = tmp_path / "configs"
    fake_configs.mkdir()
    for subdir in ("slicing", "augmentation"):
        (fake_configs / subdir).mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    root = driver.read_yaml(driver.ROOT)

    # 1. Promote a `kind: auto` geometry winner (different union branch from default!)
    geom_run = tmp_path / "geom_child"
    (geom_run / "config").mkdir(parents=True)
    (geom_run / "config" / "composed.yaml").write_text(
        yaml.safe_dump(
            {
                "slicing": {
                    "nominal_slice_size": 1024,
                    "overlap_ratio": 0.05,
                    "min_area_ratio": 0.20,
                    "size_gate_px": 16,
                    "image_format": "png",
                    "max_levels": None,
                    "level_policy": {"kind": "auto", "downsample_factor": 3.0},
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    geom_child = SimpleNamespace(gate_value="test-geom", run_dir=geom_run)
    driver.promote("geometry", root, {"slicing.overlap_ratio": 0.05}, geom_child, configs_dir=fake_configs)
    assert (fake_configs / "slicing" / "ichthyolith-tuning-test-geom.yaml").is_file()

    # Verify loading the saved state YAML from outside configs/ with --config-dir fake_configs
    stage2_yaml = state_dir / "min_area_ratio.yaml"
    driver.save_input(stage2_yaml, root, header=driver.ROOT_HEADER)
    from honbu.flow import load_config
    from sati.project import SATI_PROJECT, TRAIN

    loaded_s2 = load_config(
        "file",
        stage2_yaml,
        overrides=("sweep=ichthyolith-tuning/min_area_ratio",),
        extra_dirs=(fake_configs,),
        project=SATI_PROJECT,
        command=TRAIN,
    )
    assert loaded_s2.composed["slicing"]["level_policy"] == {
        "kind": "auto",
        "downsample_factor": 3.0,
    }
    assert loaded_s2.composed["slicing"]["overlap_ratio"] == 0.05
    assert loaded_s2.composed["slicing"]["size_gate_px"] == 16

    # 2. Promote min_area_ratio winner (0.10)
    mar_run = tmp_path / "mar_child"
    (mar_run / "config").mkdir(parents=True)
    mar_slicing = dict(loaded_s2.composed["slicing"])
    mar_slicing["min_area_ratio"] = 0.10
    (mar_run / "config" / "composed.yaml").write_text(
        yaml.safe_dump({"slicing": mar_slicing}, sort_keys=False), encoding="utf-8"
    )
    mar_child = SimpleNamespace(gate_value="test-mar", run_dir=mar_run)
    driver.promote(
        "min_area_ratio",
        root,
        {"slicing.min_area_ratio": 0.10},
        mar_child,
        configs_dir=fake_configs,
    )

    # 3. Promote model_aug winner (yolo26m + scale=0.25)
    ma_run = tmp_path / "ma_child"
    (ma_run / "config").mkdir(parents=True)
    (ma_run / "config" / "composed.yaml").write_text(
        yaml.safe_dump(
            {
                "training": {
                    "yolo_augment": {
                        "hsv_h": 0.01,
                        "hsv_s": 0.2,
                        "hsv_v": 0.2,
                        "translate": 0.0,
                        "scale": 0.25,
                        "flipud": 0.5,
                        "fliplr": 0.5,
                        "mosaic": 0.0,
                        "close_mosaic": 0,
                        "auto_augment": None,
                        "erasing": 0.0,
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    ma_child = SimpleNamespace(gate_value="test-ma", run_dir=ma_run)
    driver.promote(
        "model_aug",
        root,
        {"model.ultralytics": "yolo26m"},
        ma_child,
        configs_dir=fake_configs,
    )

    # 3. Promote optim winner (lr=0.001)
    opt_run = tmp_path / "opt_child"
    (opt_run / "config").mkdir(parents=True)
    (opt_run / "config" / "composed.yaml").write_text("training:\n  lr: 0.001\n", encoding="utf-8")
    opt_child = SimpleNamespace(gate_value="test-opt", run_dir=opt_run)
    driver.promote("optim", root, {"training.lr": 0.001}, opt_child, configs_dir=fake_configs)

    # 4. Confirm final root composes cleanly with confirm sweep from state_dir
    confirm_yaml = state_dir / "confirm.yaml"
    driver.save_input(confirm_yaml, root, header=driver.ROOT_HEADER)
    loaded_final = load_config(
        "file",
        confirm_yaml,
        overrides=("sweep=ichthyolith-tuning/confirm",),
        extra_dirs=(fake_configs,),
        project=SATI_PROJECT,
        command=TRAIN,
    )
    assert loaded_final.composed["slicing"]["size_gate_px"] == 16
    assert loaded_final.composed["slicing"]["min_area_ratio"] == 0.10
    assert loaded_final.composed["slicing"]["level_policy"] == {
        "kind": "auto",
        "downsample_factor": 3.0,
    }
    assert loaded_final.composed["model"]["ultralytics"]["architecture"]["name"] == "yolo26m"
    assert loaded_final.composed["training"]["yolo_augment"]["scale"] == 0.25
    assert loaded_final.composed["training"]["lr"] == 0.001


def test_select_and_write_report(tmp_path):
    driver = _load_driver()
    c0 = SimpleNamespace(
        index=0,
        gate_value="alpha-fox",
        state="completed",
        values={"training.lr": 0.0005},
        best={"metrics": {driver.METRIC: 0.491}},
        run_dir=tmp_path / "r0",
    )
    c1 = SimpleNamespace(
        index=1,
        gate_value="bravo-owl",
        state="completed",
        values={"training.lr": 0.001},
        best={"metrics": {driver.METRIC: 0.512}},
        run_dir=tmp_path / "r1",
    )
    winner, members = driver.select("optim", [c0, c1])
    assert winner == {"training.lr": 0.001}
    assert members[None][0] == 0.512

    confirm_children = [
        SimpleNamespace(
            index=i,
            gate_value=f"seed-{i}",
            state="completed",
            values={"runtime.seed": i},
            best={"metrics": {driver.METRIC: 0.51 + i * 0.005}},
            run_dir=tmp_path / f"c{i}",
        )
        for i in (0, 1, 2)
    ]
    _, confirm_members = driver.select("confirm", confirm_children)
    report_path = tmp_path / "ichthyolith-tuning-results.md"
    driver.write_report(
        [("optim", tmp_path / "sweep_opt", winner, 0.512)],
        confirm_members,
        report_path=report_path,
    )
    text = report_path.read_text(encoding="utf-8")
    assert "Mean canonical full-frame mAP50-95 **0.515000**" in text
    assert "seed-0" in text and "seed-2" in text

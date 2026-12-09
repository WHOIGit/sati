"""Five-stage ichthyolith tuning campaign driver on coco-ichthyoliths-2026-11-18.

Launch through ``REPORTS/run-ichthyolith-tuning-campaign.sh`` (single command,
flock-guarded, resumable across interruptions). Modeled on dojo's
``REPORTS/nes_tuning_campaign.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from honbu.core.io import atomic_write_text
from honbu.flow import load_config
from honbu.sweeps import child_configuration, plan_sweep, scan_sweep, sweep_block_of

from sati.config_schemas import RootConfig
from sati.project import SATI_PROJECT, TRAIN

CONFIGS = Path("configs")
ROOT = CONFIGS / "ichthyolith-tuning.yaml"
STATE = Path("runs/ichthyolith-tuning/campaign")
REPORT = Path("REPORTS/ichthyolith-tuning-results.md")
METRIC = "fullframe.mAP50_95"
STAGES: tuple[str, ...] = ("geometry", "min_area_ratio", "model_aug", "optim", "confirm")
ROOT_HEADER = (
    "# @package _global_\n"
    "# Ichthyolith tuning campaign root. Stage winners are published here.\n"
    "# Edit common settings in configs/ichthyolith-tuning-base.yaml.\n"
)


def timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")


def sati_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "sati.cli", *args]


def read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_input(path: Path, config: Mapping[str, Any], header: str = "") -> None:
    """Keep earlier stage inputs reproducible across retries and promotions."""
    if path.exists():
        if read_yaml(path) != dict(config):
            raise ValueError(f"saved campaign input differs from the new selection: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, header + yaml.safe_dump(dict(config), sort_keys=False))


def recipe_for(stage: str) -> str:
    return f"ichthyolith-tuning/{stage}"


def unique_slicing_configs(
    stage_input: Path,
    recipe: str,
    overrides: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Expand a stage's sweep and return one composed config per unique slicing setup."""
    loaded = load_config(
        "file",
        stage_input,
        overrides=(f"sweep={recipe}", *overrides),
        extra_dirs=(),
        project=SATI_PROJECT,
        command=TRAIN,
    )
    composed = dict(loaded.composed)
    block = sweep_block_of(composed, root_type=RootConfig)
    if block is None or not block.is_active():
        return [composed]
    plan = plan_sweep(
        block,
        root_type=RootConfig,
        composed=composed,
        overrides=loaded.overrides,
        compose_spec=SATI_PROJECT.compose_spec,
    )
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for coord in plan.coordinates:
        # Prepare only cares about data + slicing + prepared_cache_root, never group axes
        # like model.ultralytics. Strip group selections so child_configuration applies
        # scalar slicing overrides cleanly.
        child = child_configuration(deepcopy(composed), coord)
        slicing_key = json.dumps(
            {
                "source": child.get("data", {}).get("source"),
                "slicing": child.get("slicing"),
                "prepared_cache_root": child.get("prepared_cache_root"),
            },
            sort_keys=True,
        )
        if slicing_key in seen:
            continue
        seen.add(slicing_key)
        # Drop any sweep block from the standalone prepare config for clarity.
        child.pop("sweep", None)
        unique.append(child)
    return unique


def ensure_prepared_products(
    stage: str,
    stage_input: Path,
    recipe: str,
    overrides: Sequence[str] = (),
) -> int:
    """Run ``sati prepare`` for each unique slicing geometry required by a stage.

    Already-prepared products are reused automatically by ``sati prepare``.
    """
    configs = unique_slicing_configs(stage_input, recipe, overrides=overrides)
    prep_dir = STATE / "prepare"
    prep_dir.mkdir(parents=True, exist_ok=True)
    for idx, child in enumerate(configs):
        prep_yaml = prep_dir / f"{stage}_{idx:02d}.yaml"
        atomic_write_text(
            prep_yaml,
            "# @package _global_\n" + yaml.safe_dump(child, sort_keys=False),
        )
        print(
            f"{timestamp()} Preparing {stage} product {idx + 1}/{len(configs)} "
            f"(policy={child['slicing']['level_policy']}, "
            f"overlap={child['slicing']['overlap_ratio']}, "
            f"min_area_ratio={child['slicing']['min_area_ratio']})",
            flush=True,
        )
        subprocess.run(sati_cmd("prepare", "-c", str(prep_yaml)), check=True)
    return len(configs)


def preview_stage(stage: str, stage_input: Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    args = ["-c", str(stage_input), f"sweep={recipe_for(stage)}", *overrides]
    raw = subprocess.check_output(sati_cmd("inspect", "config", *args, "--format", "json"))
    payload = json.loads(raw)
    plan = payload["sweep"]
    skipped = [c for c in plan["children"] if c["disposition"] == "skipped"]
    if skipped:
        raise ValueError(f"{stage} has skipped combinations: {skipped}")
    return plan


def run_stage(
    stage: str,
    stage_input: Path,
    overrides: Sequence[str] = (),
    *,
    prepare_only: bool = False,
) -> tuple[Path, list[Any]]:
    recipe = recipe_for(stage)
    plan = preview_stage(stage, stage_input, overrides=overrides)
    ensure_prepared_products(stage, stage_input, recipe, overrides=overrides)
    directory = Path(plan["sweep_dir"])
    if prepare_only:
        return directory, []
    args = ["-c", str(stage_input), f"sweep={recipe}", *overrides]
    print(f"{timestamp()} Starting {stage} in {directory}", flush=True)
    subprocess.run(sati_cmd("train", *args, "--yes"), check=True)
    children = list(scan_sweep(directory).current)
    planned = {c["config_id"] for c in plan["children"] if c["disposition"] != "retired"}
    if {c.gate_value for c in children} != planned:
        raise ValueError(f"{stage} membership changed since preview")
    return directory, children


def select(
    stage: str,
    children: Sequence[Any],
    *,
    expected_seeds: Mapping[str, set[int | None]] | None = None,
) -> tuple[dict[str, Any], dict[int | None, tuple[float, Any]]]:
    """Maximize mean canonical ``fullframe.mAP50_95``. Exact ties go to recipe order."""
    groups: dict[str, dict[int | None, tuple[float, Any]]] = {}
    for child in sorted(children, key=lambda c: c.index):
        score = ((child.best or {}).get("metrics") or {}).get(METRIC)
        if child.state != "completed" or score is None or not math.isfinite(float(score)):
            raise ValueError(f"{stage} child {child.index} needs a completed, finite {METRIC}")
        treatment = dict(child.values)
        seed = treatment.pop("runtime.seed", None)
        key = json.dumps(treatment, sort_keys=True)
        members = groups.setdefault(key, {})
        if seed in members:
            raise ValueError(f"{stage} repeats seed {seed} for {treatment}")
        members[seed] = (float(score), child)
    seed_map = expected_seeds if expected_seeds is not None else {"confirm": {0, 1, 2}}
    expected = seed_map.get(stage, {None})
    if not groups or any(set(members) != expected for members in groups.values()):
        raise ValueError(f"{stage} has incomplete seed coverage (expected {sorted(expected, key=str)})")
    if stage == "confirm" and len(groups) != 1:
        raise ValueError("confirmation must repeat one configuration across seeds")
    winner = max(groups, key=lambda key: statistics.mean(v[0] for v in groups[key].values()))
    return json.loads(winner), groups[winner]


def _set_group_override(root: dict[str, Any], name: str, option: str) -> None:
    defaults = root.setdefault("defaults", ["ichthyolith-tuning-base", "_self_"])
    key = f"override /{name}"
    for entry in defaults:
        if isinstance(entry, dict) and key in entry:
            entry[key] = option
            return
    insert_at = defaults.index("_self_") if "_self_" in defaults else len(defaults)
    defaults.insert(insert_at, {key: option})


def promote(
    stage: str,
    root: dict[str, Any],
    treatment: Mapping[str, Any],
    child: Any,
    *,
    configs_dir: Path = CONFIGS,
) -> None:
    """Publish a stage winner cleanly into ``configs/ichthyolith-tuning.yaml``."""
    composed = read_yaml(Path(child.run_dir) / "config" / "composed.yaml")
    if stage in ("geometry", "min_area_ratio"):
        option = f"ichthyolith-tuning-{child.gate_value}"
        save_input(configs_dir / "slicing" / f"{option}.yaml", composed["slicing"])
        _set_group_override(root, "slicing", option)
    elif stage == "model_aug":
        _set_group_override(root, "model", str(treatment["model.ultralytics"]))
        option = f"ichthyolith-tuning-{child.gate_value}"
        save_input(
            configs_dir / "augmentation" / f"{option}.yaml",
            composed["training"]["yolo_augment"],
            header="# @package training.yolo_augment\n",
        )
        _set_group_override(root, "augmentation", option)
    elif stage == "optim":
        root.setdefault("training", {})["lr"] = treatment.get("training.lr")


def write_report(
    stages: Sequence[tuple[str, Path, Mapping[str, Any], float]],
    members: Mapping[int | None, tuple[float, Any]],
    *,
    report_path: Path = REPORT,
) -> None:
    scores = [score for score, _ in members.values()]
    mean_score = statistics.mean(scores)
    sd_text = (
        f"sample SD {statistics.stdev(scores):.6f}" if len(scores) >= 2 else "single seed"
    )
    lines = [
        f"Mean canonical full-frame mAP50-95 **{mean_score:.6f}** "
        f"({sd_text}, {len(scores)} seeds).",
        "",
    ]
    for stage, directory, treatment, mean in stages:
        link = os.path.relpath(directory, report_path.parent)
        lines.append(
            f"- [{stage}]({link}) — `{json.dumps(treatment, sort_keys=True)}`, "
            f"mean {METRIC}={mean:.6f}"
        )
    lines.extend(["", f"| Seed | {METRIC} | Run |", "|---:|---:|---|"])
    for seed, (score, child) in sorted(members.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
        link = os.path.relpath(child.run_dir, report_path.parent)
        lines.append(f"| {seed} | {score:.6f} | [{child.gate_value}]({link}) |")
    body = "\n".join(lines) + "\n"
    heading = f"## {timestamp()} — Ichthyolith tuning confirmation\n\n"
    if not report_path.exists():
        atomic_write_text(report_path, "# Ichthyolith tuning campaign results\n\n" + heading + body)
    else:
        existing = report_path.read_text(encoding="utf-8")
        if body not in existing:
            atomic_write_text(report_path, existing.rstrip() + "\n\n" + heading + body)
    print(f"{timestamp()} Confirmation report written: {report_path}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or preview the 5-stage ichthyolith tuning sweep campaign."
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Preview every stage plan (child counts and unique prepared products) without writing.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare required datasets for the active stage(s) without running training.",
    )
    parser.add_argument(
        "--stages",
        default=",".join(STAGES),
        help=f"Comma-separated subset/prefix of stages to run (default: {','.join(STAGES)}).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional Hydra overrides forwarded to every stage (e.g. prepared_cache_root=/mnt/cache).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    requested = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    unknown = [s for s in requested if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s): {', '.join(unknown)} (expected subset of {', '.join(STAGES)})")
    overrides = tuple(args.overrides)

    if args.plan:
        total_runs = 0
        for stage in requested:
            stage_input = STATE / f"{stage}.yaml"
            source_yaml = stage_input if stage_input.exists() else ROOT
            plan = preview_stage(stage, source_yaml, overrides=overrides)
            n_children = len(plan["children"])
            n_products = len(unique_slicing_configs(source_yaml, recipe_for(stage), overrides=overrides))
            total_runs += n_children
            print(
                f"{stage:<10}  children={n_children:<3d}  unique_products={n_products:<3d}  "
                f"work={plan['work']['summary']}  dir={plan['sweep_dir']}"
            )
        print(f"Total across {len(requested)} stage(s): {total_runs} child runs (plan only; nothing written)")
        return

    first_stage = requested[0]
    first_input = STATE / f"{first_stage}.yaml"
    if not first_input.exists():
        save_input(first_input, read_yaml(ROOT), header=ROOT_HEADER)

    results: list[tuple[str, Path, Mapping[str, Any], float]] = []
    for index, stage in enumerate(requested):
        stage_input = STATE / f"{stage}.yaml"
        if stage == "confirm" and read_yaml(ROOT) != read_yaml(stage_input):
            raise ValueError(f"{ROOT} differs from the saved confirmation configuration")
        directory, children = run_stage(
            stage, stage_input, overrides=overrides, prepare_only=args.prepare_only
        )
        if args.prepare_only:
            print(f"{timestamp()} Prepared products for {stage} ({directory})", flush=True)
            continue
        treatment, members = select(stage, children)
        if stage == "confirm":
            write_report(results, members)
            return
        mean = statistics.mean(score for score, _ in members.values())
        results.append((stage, directory, treatment, mean))
        print(f"{timestamp()} {stage} winner: {treatment}, mean {METRIC}={mean:.6f}", flush=True)
        if index + 1 >= len(requested):
            return
        root = read_yaml(stage_input)
        promote(stage, root, treatment, next(iter(members.values()))[1])
        following = STATE / f"{requested[index + 1]}.yaml"
        if not following.exists():
            if read_yaml(ROOT) not in (read_yaml(stage_input), root):
                raise ValueError(f"{ROOT} changed during the campaign; review it before resuming")
            atomic_write_text(ROOT, ROOT_HEADER + yaml.safe_dump(root, sort_keys=False))
        save_input(following, root, header=ROOT_HEADER)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Ichthyolith tuning campaign stopped: {error}")

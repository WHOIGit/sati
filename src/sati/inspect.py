"""Read-only config, drift, N-way compare, and artifact introspection."""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
import yaml
from honbu.cli import (
    emit_warnings,
    exit_on_refusal,
    resolve_positional_config,
    select_config_source,
    split_dash_rule,
    validate_override_tokens,
)
from honbu.cli.presets import (
    DEFAULT_OPERAND,
    HYDRA_CONTEXT_SETTINGS,
    PACKAGED_OPERAND,
    ConfigDirsOpt,
    ConfigOpt,
    ResolvedOpt,
)
from honbu.compare import (
    Comparison,
    ComparisonLevel,
    ConfigOperand,
    HashComparison,
    compare_operands,
    comparison_to_dict,
    render_comparison,
)
from honbu.errors import HonbuError, RefusalError, TemplateError
from honbu.flow import CommandSpec, Manifest, Resolution, load_config, resolve as honbu_resolve
from honbu.flow.compose import prior_config_path
from honbu.materialize import (
    FileDrift,
    compare_materialized_config,
    file_drift_to_dict,
    materialized_file_drift,
    plan_materialization,
    render_file_drift,
)
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from sati.checkpoints import read_checkpoint_metadata
from sati.config_loader import resolve_sati_config
from sati.config_loader.conductor import _format_validation_error, training_replay_mapping
from sati.config_schemas import CommandName, RootConfig
from sati.errors import SatiError
from sati.hashing import checkpoint_hash
from sati.manifests import (
    ANNOTATIONS_SCHEMA,
    FULLFRAMES_SCHEMA,
    SLICE_ANNOTATIONS_SCHEMA,
    SLICES_SCHEMA,
    VALIDATION_RESULTS_SCHEMA,
    read_manifest,
    read_metadata_sidecar,
    verify_metadata_hashes,
)
from sati.project import (
    COMMAND_REGISTRY,
    HASH_REGISTRY,
    MATERIALIZATION_SCOPES,
    SATI_PROJECT,
)

inspect_app = typer.Typer(name="inspect", no_args_is_help=True)
console = Console()

OutputFormat = Annotated[
    Literal["text", "json"],
    typer.Option("--format", help="text or json"),
]

_VALID_COMMANDS: frozenset[str] = frozenset(COMMAND_REGISTRY.names)


def _is_run_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "manifest.json").is_file()
        or (path / "config" / "resolved.yaml").is_file()
    )


@contextmanager
def _refusal_context(fmt: str):
    if fmt == "json":
        def _on_error(err: HonbuError) -> None:
            typer.echo(json.dumps({"error": str(err), "type": type(err).__name__}))

        context = exit_on_refusal(prog="sati", on_error=_on_error)
    else:
        context = exit_on_refusal(prog="sati")
    with context:
        try:
            yield
        except ValidationError as exc:
            raise RefusalError(_format_validation_error(exc)) from None


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        dotted = f"{prefix}{key}"
        if isinstance(item, dict):
            result.update(_flatten(item, f"{dotted}."))
        else:
            result[dotted] = item
    return result


def _emit(summary: dict[str, Any], fmt: str, title: str) -> None:
    if fmt == "json":
        typer.echo(json.dumps(summary, indent=2, default=str))
        return
    table = Table(title=title)
    table.add_column("field")
    table.add_column("value")
    for key, value in _flatten(summary).items():
        table.add_row(key, str(value))
    console.print(table)


def summarize_config(
    target: Resolution | RootConfig,
    *,
    command: CommandName | None = None,
) -> dict[str, Any]:
    if isinstance(target, Resolution):
        cfg: RootConfig = target.config
        cmd_slug = target.command.slug
        return {
            "valid": True,
            "command": cmd_slug,
            "run_id": cfg.runtime.run_id,
            "config_id": cfg.runtime.config_id,
            "active_output": str(target.target) if target.target is not None else None,
            "hashes": dict(target.digests),
            "deferred": list(target.deferred),
            "resolved": target.portable.model_dump(mode="json", exclude_none=False),
        }
    active_cmd: CommandName = command or "train"
    cmd_spec = COMMAND_REGISTRY.get(active_cmd)
    active_dir = target.output_for(active_cmd).dir
    computed = HASH_REGISTRY.compute(
        {"config": target, "command": active_cmd},
        only=tuple(cmd_spec.hashes) or None,
        input_reading=False,
    )
    return {
        "valid": True,
        "command": active_cmd,
        "run_id": target.runtime.run_id,
        "config_id": target.runtime.config_id,
        "active_output": str(active_dir) if active_dir is not None else None,
        "hashes": {name: entry.value for name, entry in computed.entries.items()},
        "deferred": list(computed.deferred),
        "resolved": target.model_dump(mode="json", exclude_none=False),
    }


def _infer_run_command(reference: Path) -> CommandName | None:
    candidate = reference.resolve()
    run_dir = candidate
    if candidate.is_file():
        _, run_dir = prior_config_path(candidate, candidate.name)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = Manifest.load(run_dir)
    except (HonbuError, OSError, ValueError):
        return None
    cmd_segments = manifest.data.get("command")
    if isinstance(cmd_segments, list) and cmd_segments:
        slug = "-".join(str(seg) for seg in cmd_segments)
        if slug in _VALID_COMMANDS:
            return slug  # type: ignore[return-value]
    return None


def _compare_run_dir_wave2_hashes(
    comparison: Comparison,
    run_dirs: Sequence[Path],
) -> Comparison:
    """When comparing run directories at ``by_hash``, compare recorded Wave 2 hashes."""
    manifests: list[Mapping[str, Any]] = []
    for run_dir in run_dirs:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            return comparison
        try:
            manifests.append(Manifest.load(run_dir).data)
        except (HonbuError, OSError, ValueError):
            return comparison

    extra_comparisons: list[HashComparison] = []
    still_opaque: list[str] = []
    for hash_name in comparison.opaque_hashes:
        values: list[str | None] = []
        for data in manifests:
            recorded = (data.get("hashes") or {}).get(hash_name)
            val = recorded.get("value") if isinstance(recorded, Mapping) else None
            values.append(str(val) if val is not None else None)
        if any(v is not None for v in values):
            equal = len(set(values)) == 1 and values[0] is not None
            extra_comparisons.append(
                HashComparison(
                    name=hash_name,
                    equal=equal,
                    values=tuple(values),
                    source_differences=(),
                )
            )
        else:
            still_opaque.append(hash_name)

    return replace(
        comparison,
        hash_comparisons=(*comparison.hash_comparisons, *extra_comparisons),
        opaque_hashes=tuple(still_opaque),
    )


def summarize_config_compare(
    operands: Sequence[ConfigOperand],
    *,
    level: ComparisonLevel = "behavioral",
    command: CommandName | None = None,
    cwd: Path | None = None,
) -> Comparison:
    """N-way schema- and hash-aware comparison backed by :mod:`honbu.compare`."""
    all_run_dirs = all(
        op.source in {"resolved", "composed"}
        and op.reference is not None
        and Path(op.reference).is_dir()
        for op in operands
    )
    effective_command = command
    if level == "by_hash" and effective_command is None and all_run_dirs:
        inferred = {_infer_run_command(Path(op.reference)) for op in operands if op.reference}
        inferred.discard(None)
        if len(inferred) == 1:
            effective_command = next(iter(inferred))

    result = compare_operands(
        operands,
        project=SATI_PROJECT,
        level=level,
        command=effective_command,
        cwd=cwd,
    )
    if level == "by_hash" and all_run_dirs:
        run_dirs = [Path(op.reference).resolve() for op in operands if op.reference is not None]
        result = _compare_run_dir_wave2_hashes(result, run_dirs)
    return result


def _filter_file_drift_by_scopes(
    drift: FileDrift,
    local_root: Path,
    scopes: Sequence[str],
    *,
    cwd: Path | None = None,
) -> FileDrift:
    plan = plan_materialization(
        local_root,
        project=SATI_PROJECT,
        scopes=MATERIALIZATION_SCOPES,
        selected=tuple(scopes),
        cwd=cwd,
    )
    allowed = {
        item.destination.relative_to(plan.destination).as_posix() for item in plan.files
    }
    return FileDrift(
        local_root=drift.local_root,
        packaged_root=drift.packaged_root,
        modified=tuple(p for p in drift.modified if p in allowed),
        unchanged=tuple(p for p in drift.unchanged if p in allowed),
        local_only=drift.local_only,
        packaged_only=tuple(p for p in drift.packaged_only if p in allowed),
    )


def summarize_config_drift(
    local_root: Path = Path("configs"),
    *,
    config_token: str | None = None,
    config_file: Path | None = None,
    scopes: Sequence[str] = (),
    extra_dirs: Sequence[Path | str] = (),
    overrides: Sequence[str] = (),
    level: ComparisonLevel = "authored",
    command: CommandName | None = None,
    cwd: Path | None = None,
) -> tuple[FileDrift, Comparison]:
    """Audit a local ``./configs`` tree against packaged defaults (file + semantic drift)."""
    base = (cwd or Path.cwd()).resolve()
    resolved_local = (
        local_root.resolve() if local_root.is_absolute() else (base / local_root).resolve()
    )
    file_drift = materialized_file_drift(
        resolved_local,
        project=SATI_PROJECT,
        exclude=("AGENTS.md",),
        cwd=base,
    )
    if scopes:
        file_drift = _filter_file_drift_by_scopes(file_drift, resolved_local, scopes, cwd=base)

    if config_file is None and config_token is None:
        semantic = compare_materialized_config(
            resolved_local,
            project=SATI_PROJECT,
            overrides=overrides,
            level=level,
            command=command,
            cwd=base,
        )
        return file_drift, semantic

    pkg_root = file_drift.packaged_root.resolve()
    if config_file is None and config_token is not None:
        stem = config_token.removesuffix(".yaml")
        if (pkg_root / f"{stem}.yaml").is_file() and not Path(config_token).is_file():
            semantic = compare_materialized_config(
                resolved_local,
                project=SATI_PROJECT,
                config_name=stem,
                overrides=overrides,
                level=level,
                command=command,
                cwd=base,
            )
            return file_drift, semantic

    if config_file is not None:
        candidate = config_file if config_file.is_absolute() else (base / config_file)
        if not candidate.is_file():
            raise RefusalError(f"configuration file does not exist: {config_file}")
        located = candidate.resolve()
        operand_label = str(config_file)
    else:
        assert config_token is not None
        located = resolve_positional_config(
            config_token,
            project=SATI_PROJECT,
            extra_dirs=extra_dirs,
            cwd=base,
        )
        operand_label = config_token

    matched_packaged: str | None = None
    for root in (resolved_local, pkg_root):
        try:
            rel = located.relative_to(root)
        except ValueError:
            continue
        if rel.suffix.lower() == ".yaml" and (pkg_root / rel).is_file():
            matched_packaged = rel.with_suffix("").as_posix()
            break

    packaged_operand = (
        ConfigOperand(
            source="packaged",
            config_name=matched_packaged,
            label=(
                "packaged"
                if matched_packaged == "config"
                else f"packaged:{matched_packaged}"
            ),
        )
        if matched_packaged is not None
        else ConfigOperand(source="packaged", label="packaged")
    )
    semantic = compare_operands(
        (
            packaged_operand,
            ConfigOperand(
                source="file",
                reference=located,
                overrides=tuple(overrides),
                extra_dirs=tuple(extra_dirs),
                label=operand_label,
            ),
        ),
        project=SATI_PROJECT,
        level=level,
        command=command,
        cwd=base,
    )
    return file_drift, semantic


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
    }


def summarize_dataset(root: Path) -> dict[str, Any]:
    manifests = root / "manifests" if (root / "manifests").is_dir() else root
    if not (manifests / "fullframes.parquet").is_file():
        raise SatiError(f"no canonical dataset manifests under {root}")
    fullframes = read_manifest(manifests / "fullframes.parquet", FULLFRAMES_SCHEMA).to_pylist()
    annotations = read_manifest(manifests / "annotations.parquet", ANNOTATIONS_SCHEMA).to_pylist()
    metadata = read_metadata_sidecar(manifests)
    per_split: dict[str, int] = {}
    per_class: dict[str, int] = {}
    for frame in fullframes:
        per_split[frame["dataset_split"]] = per_split.get(frame["dataset_split"], 0) + 1
    for annotation in annotations:
        name = annotation["class_name"]
        per_class[name] = per_class.get(name, 0) + 1
    frames_with_annotations = {annotation["fullframe_id"] for annotation in annotations}
    return {
        "n_frames": len(fullframes),
        "n_annotations": len(annotations),
        "zero_annotation_frames": len(fullframes) - len(frames_with_annotations),
        "per_split": per_split,
        "class_mapping": metadata.class_mapping,
        "per_class_counts": per_class,
        "image_width": _distribution([frame["fullres_wh"][0] for frame in fullframes]),
        "image_height": _distribution([frame["fullres_wh"][1] for frame in fullframes]),
        "box_long_side": _distribution(
            [max(a["bbox_w"], a["bbox_h"]) for a in annotations]
        ),
        "hashes": {name: entry.value for name, entry in metadata.hashes.items()},
        "hash_verification": verify_metadata_hashes(metadata),
    }


def summarize_slices(root: Path, spot_check: int = 100) -> dict[str, Any]:
    manifests = root / "manifests"
    if not (manifests / "slices.parquet").is_file():
        raise SatiError(f"no prepared slice manifests under {root}")
    slices = read_manifest(manifests / "slices.parquet", SLICES_SCHEMA).to_pylist()
    annotations = read_manifest(
        manifests / "slice_annotations.parquet",
        SLICE_ANNOTATIONS_SCHEMA,
    ).to_pylist()
    per_level: dict[int, dict[str, int]] = {}
    for row in slices:
        per_level.setdefault(row["level"], {"slices": 0, "objects": 0})["slices"] += 1
    for row in annotations:
        per_level.setdefault(row["level"], {"slices": 0, "objects": 0})["objects"] += 1
    stretched = {"x": 0, "y": 0, "both": 0, "none": 0}
    for row in slices:
        axes = set(row["stretched_axes"] or [])
        if axes >= {"x", "y"}:
            stretched["both"] += 1
        elif "x" in axes:
            stretched["x"] += 1
        elif "y" in axes:
            stretched["y"] += 1
        else:
            stretched["none"] += 1
    dropped = {
        "size_gate": sum(1 for row in annotations if row["dropped_by_size_gate"]),
        "min_area_ratio": sum(1 for row in annotations if row["dropped_by_min_area_ratio"]),
    }
    yolo_tree = root / "yolo"
    yolo_tree_bytes = (
        sum(f.stat().st_size for f in yolo_tree.rglob("*") if f.is_file())
        if yolo_tree.is_dir()
        else 0
    )
    missing = [
        row["slice_uri"]
        for row in slices[:spot_check]
        if not (root / row["slice_uri"]).is_file()
    ]
    return {
        "per_level": {str(key): value for key, value in sorted(per_level.items())},
        "dropped_targets": dropped,
        "stretched_axes": stretched,
        "yolo_tree_bytes": yolo_tree_bytes,
        "spot_check": {"checked": min(spot_check, len(slices)), "missing": missing},
    }


def _find_results(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = (
        path / "results" / "validation_results.parquet",
        path / "results" / "predictions.parquet",
        path / "validation_results.parquet",
        path / "predictions.parquet",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SatiError(f"no canonical result table under {path}")


def _find_lifecycle_manifest(run_root: Path) -> dict[str, Any] | None:
    """Locate Honbu's ``manifest.json`` for standalone or augmenting results."""
    candidates = (run_root / "manifest.json",)
    if run_root.parent.name in {"eval", "infer"}:
        candidates = (*candidates, run_root.parent.parent / "manifest.json")
    for candidate in candidates:
        if candidate.is_file():
            return dict(Manifest.load(candidate.parent).data)
    return None


def summarize_results(path: Path) -> dict[str, Any]:
    parquet = _find_results(path)
    rows = read_manifest(parquet, VALIDATION_RESULTS_SCHEMA).to_pylist()
    metadata = read_metadata_sidecar(parquet.parent)
    by_type: dict[str, int] = {}
    for row in rows:
        by_type[row["record_type"]] = by_type.get(row["record_type"], 0) + 1
    run_ids = sorted({row["run_id"] for row in rows if row.get("run_id")})
    hash_columns = (
        "config_hash",
        "model_config_hash",
        "checkpoint_hash",
        "dataset_hash",
        "prepared_dataset_hash",
        "target_schema_hash",
        "class_mapping_hash",
        "preprocessing_hash",
        "effective_preprocessing_hash",
    )
    hashes_present = {
        column: present
        for column in hash_columns
        if (present := sorted({row[column] for row in rows if row.get(column)}))
    }
    re_sliced = hashes_present.get("preprocessing_hash") != hashes_present.get(
        "effective_preprocessing_hash"
    )
    merge_strategies = sorted(
        {row["merge_strategy_name"] for row in rows if row.get("merge_strategy_name")}
    )
    class_collapses = sum(
        1 for row in rows if row.get("merged_class_ids") and len(row["merged_class_ids"]) > 1
    )
    run_root = parquet.parent.parent if parquet.parent.name == "results" else parquet.parent
    metrics_path = run_root / "metrics" / "metrics.json"
    return {
        "path": str(parquet),
        "n_rows": len(rows),
        "record_types": by_type,
        "run_ids": run_ids,
        "sweep_id": metadata.sweep_id,
        "sweep_hash": metadata.sweep_hash,
        "merge_strategies": merge_strategies,
        "class_collapsed_merges": class_collapses,
        "hashes_present": hashes_present,
        "re_sliced": re_sliced,
        "hash_verification": verify_metadata_hashes(metadata),
        "metrics": json.loads(metrics_path.read_text()) if metrics_path.is_file() else None,
        "lifecycle": _find_lifecycle_manifest(run_root),
    }


def summarize_checkpoint(path: Path) -> dict[str, Any]:
    """Inspect a ``.pt`` checkpoint, training run directory, or export directory without torch."""
    if not path.exists():
        raise SatiError(f"checkpoint or run path does not exist: {path}")

    if path.is_file():
        metadata_path = path.parent / "checkpoint_metadata.json"
        if metadata_path.is_file():
            return {
                "path": str(path),
                "checkpoint_hash": checkpoint_hash(path),
                "checkpoint_metadata": read_checkpoint_metadata(metadata_path),
            }
        sidecar = path.parent / "inference_config.yaml"
        if sidecar.is_file():
            return {
                "path": str(path),
                "inference_config": yaml.safe_load(sidecar.read_text()),
            }
        raise SatiError(
            "no checkpoint_metadata.json or inference_config.yaml found; "
            "inspect canonical SATI artifacts rather than loading checkpoint tensors"
        )

    # Directory: check training/export run manifest first, then direct metadata/sidecar.
    manifest_path = path / "manifest.json"
    if manifest_path.is_file():
        manifest = Manifest.load(path)
        artifacts = manifest.data.get("artifacts") or {}
        best_rel = artifacts.get("best_checkpoint")
        if best_rel:
            best_path = Path(best_rel) if Path(best_rel).is_absolute() else (path / best_rel)
            meta_path = best_path.parent / "checkpoint_metadata.json"
            summary: dict[str, Any] = {
                "run_dir": str(path),
                "best_checkpoint": str(best_path),
            }
            recorded_hash = (manifest.data.get("hashes") or {}).get("checkpoint_hash")
            if isinstance(recorded_hash, Mapping) and recorded_hash.get("value"):
                summary["checkpoint_hash"] = recorded_hash["value"]
            elif best_path.is_file():
                summary["checkpoint_hash"] = checkpoint_hash(best_path)
            if meta_path.is_file():
                summary["checkpoint_metadata"] = read_checkpoint_metadata(meta_path)
            return summary
        inf_cfg_rel = artifacts.get("inference_config")
        if inf_cfg_rel:
            sidecar = (
                Path(inf_cfg_rel) if Path(inf_cfg_rel).is_absolute() else (path / inf_cfg_rel)
            )
            if sidecar.is_file():
                return {
                    "run_dir": str(path),
                    "inference_config": yaml.safe_load(sidecar.read_text()),
                }

    for meta_candidate in (
        path / "checkpoint_metadata.json",
        path / "checkpoints" / "checkpoint_metadata.json",
    ):
        if meta_candidate.is_file():
            return {"checkpoint_metadata": read_checkpoint_metadata(meta_candidate)}

    for sidecar_candidate in (
        path / "inference_config.yaml",
        path / "models" / "inference_config.yaml",
    ):
        if sidecar_candidate.is_file():
            return {"inference_config": yaml.safe_load(sidecar_candidate.read_text())}

    raise SatiError(
        "no checkpoint_metadata.json or inference_config.yaml found; "
        "inspect canonical SATI artifacts rather than loading checkpoint tensors"
    )


def _to_compare_operand(
    ref: str,
    overrides: tuple[str, ...],
    *,
    extra: tuple[Path, ...],
    composed: bool,
) -> ConfigOperand:
    if ref == DEFAULT_OPERAND:
        return ConfigOperand(source="default", overrides=overrides, extra_dirs=extra, label=ref)
    if ref == PACKAGED_OPERAND or ref.startswith(f"{PACKAGED_OPERAND}:"):
        raw_name = ref.partition(":")[2] if ":" in ref else None
        name = raw_name.removesuffix(".yaml") if raw_name is not None else None
        if name is not None and not name.strip():
            raise RefusalError(
                f"{ref!r} names no packaged root; use {PACKAGED_OPERAND}:<name>"
            )
        return ConfigOperand(
            source="packaged", config_name=name, overrides=overrides, label=ref
        )
    if ref.startswith("@"):
        raise RefusalError(
            f"unknown operand designator {ref!r}; use {DEFAULT_OPERAND}, "
            f"{PACKAGED_OPERAND}, or {PACKAGED_OPERAND}:<name>"
        )
    path = Path(ref)
    if _is_run_dir(path.resolve()):
        return ConfigOperand(
            source="composed" if composed else "resolved",
            reference=path,
            overrides=overrides,
            label=ref,
        )
    try:
        located = resolve_positional_config(
            ref, project=SATI_PROJECT, extra_dirs=extra, reject_run_dir=False
        )
    except RefusalError as exc:
        if ref in {"default", "packaged"}:
            raise RefusalError(f"{exc}\nDid you mean @{ref}?") from None
        raise
    return ConfigOperand(
        source="file",
        reference=located,
        overrides=overrides,
        extra_dirs=extra,
        label=ref,
    )


def _is_deferred_prepare_template_error(
    selected_command: CommandName,
    composed: Mapping[str, Any],
    exc: TemplateError,
) -> bool:
    """True only when prepare/convert target templating failed on an unset data.prepared.* field."""
    if selected_command not in {"prepare", "convert"}:
        return False
    message = str(exc)
    if "'data.prepared." not in message or " is null" not in message:
        return False
    prepare_outputs = composed.get("prepare_outputs")
    if isinstance(prepare_outputs, Mapping) and "dir_template" in prepare_outputs:
        dir_template = prepare_outputs["dir_template"]
        return isinstance(dir_template, str) and "data.prepared." in dir_template
    return True


def _inspect_source(
    positionals: Sequence[str],
    config: Path | None,
    resolved: Path | None,
    config_dirs: Sequence[Path] | None,
    command: CommandSpec,
):
    if len(positionals) > 1:
        raise RefusalError(f"expected at most one positional config; got {', '.join(positionals)}")
    if positionals:
        if config is not None:
            raise RefusalError("positional [CONFIG] and -c/--config are mutually exclusive")
        config = resolve_positional_config(
            positionals[0], project=SATI_PROJECT, extra_dirs=config_dirs or (),
        )
    source, ref = select_config_source(
        config=config, resolved=resolved, accepted=command.config_sources,
    )
    assert source is not None
    return source, ref


@inspect_app.command(
    "config", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [CONFIG] [OVERRIDE]..."
)
def inspect_config(
    ctx: typer.Context,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    command: Annotated[
        CommandName | None,
        typer.Option("--command", help="Command context for command-scoped hashes and targets."),
    ] = None,
    fmt: OutputFormat = "text",
) -> None:
    """Resolve and summarize a configuration without touching datasets or disk."""
    with _refusal_context(fmt):
        split = split_dash_rule(ctx.args)
        selected_command: CommandName = command or "train"
        if resolved is not None and command is None:
            inferred = _infer_run_command(resolved)
            if inferred is not None:
                selected_command = inferred

        if resolved is not None and selected_command == "train":
            from honbu.sweeps import is_sweep_dir

            if is_sweep_dir(resolved):
                if split.overrides or split.positionals or config is not None:
                    raise RefusalError(
                        "--resolved <sweep_dir> inspects a prepared sweep as prepared; "
                        "overrides and other config sources are not accepted"
                    )
                from sati.sweeps import format_plan, plan_payload, session_from_sweep_dir

                session = session_from_sweep_dir(Path(resolved).resolve())
                if fmt == "json":
                    typer.echo(
                        json.dumps(
                            {"valid": True, "command": selected_command, "sweep": plan_payload(session)},
                            indent=2,
                            default=str,
                        )
                    )
                else:
                    typer.echo(format_plan(session))
                return

        cmd_spec = COMMAND_REGISTRY.get(selected_command)
        source, ref = _inspect_source(split.positionals, config, resolved, config_dir, cmd_spec)
        loaded = load_config(
            source,
            ref,
            overrides=split.overrides,
            extra_dirs=config_dir or (),
            project=SATI_PROJECT,
            command=cmd_spec,
        )
        if selected_command == "train":
            from sati.sweeps import (
                format_plan,
                is_active_sweep,
                plan_payload,
                plan_sweep_run,
            )

            if is_active_sweep(loaded.composed):
                session = plan_sweep_run(
                    loaded.composed,
                    source=loaded.source,
                    file_path=Path(ref) if loaded.source == "file" and ref is not None else None,
                    overrides=loaded.overrides,
                    extra_dirs=config_dir or (),
                )
                if fmt == "json":
                    typer.echo(
                        json.dumps(
                            {"valid": True, "command": selected_command, "sweep": plan_payload(session)},
                            indent=2,
                            default=str,
                        )
                    )
                else:
                    assert session.preview is not None
                    emit_warnings(session.preview.warnings)
                    typer.echo(format_plan(session))
                return
        try:
            res = honbu_resolve(
                training_replay_mapping(loaded, ref) if selected_command == "train" else loaded.composed,
                command=cmd_spec,
                project=SATI_PROJECT,
                replay=loaded.replay,
                overrides=loaded.overrides,
                allow_sweep_block=selected_command != "train",
            )
        except TemplateError as exc:
            if not _is_deferred_prepare_template_error(selected_command, loaded.composed, exc):
                raise
            # Dataset-derived data.prepared.* tokens are deferred during read-only inspection.
            targetless = CommandSpec(
                name=cmd_spec.name,
                target=None,
                hashes=cmd_spec.hashes,
                config_sources=cmd_spec.config_sources,
            )
            res = honbu_resolve(
                loaded.composed,
                command=targetless,
                project=SATI_PROJECT,
                replay=loaded.replay,
                overrides=loaded.overrides,
                allow_sweep_block=selected_command != "train",
            )
        _emit(summarize_config(res), fmt, "inspect config")


@inspect_app.command("config-compare", context_settings=HYDRA_CONTEXT_SETTINGS)
def inspect_config_compare(
    ctx: typer.Context,
    operands: Annotated[
        list[str],
        typer.Argument(
            help=(
                "Two or more operands: @default, @packaged, @packaged:<name>, a run "
                "directory, or a config name/path; key=value overrides apply to the "
                "operand they follow."
            ),
            show_default=False,
        ),
    ],
    level: Annotated[
        ComparisonLevel,
        typer.Option("--level", help="literal | authored | behavioral | by_hash"),
    ] = "behavioral",
    command: Annotated[
        CommandName | None,
        typer.Option("--command", help="Command slug for command-scoped hashes at by_hash."),
    ] = None,
    composed: Annotated[
        bool,
        typer.Option("--composed", help="Read composed.yaml instead of resolved.yaml for run dirs."),
    ] = False,
    config_dir: ConfigDirsOpt = None,
    fmt: OutputFormat = "text",
) -> None:
    """N-way schema- and hash-aware configuration comparison."""
    with _refusal_context(fmt):
        tokens = [*operands, *ctx.args]
        split_dash_rule(tokens)
        groups: list[tuple[str, list[str]]] = []
        for token in tokens:
            if "=" in token or token.startswith("~"):
                if not groups:
                    raise RefusalError(
                        f"override {token!r} precedes every operand; overrides "
                        "apply to the operand they follow"
                    )
                groups[-1][1].append(token)
            else:
                groups.append((token, []))
        if len(groups) < 2:
            raise RefusalError("configuration comparison needs at least two operands")
        for _, group_overrides in groups:
            validate_override_tokens(group_overrides)

        extra = tuple(config_dir or ())
        resolved_operands = tuple(
            _to_compare_operand(ref, tuple(ovr), extra=extra, composed=composed)
            for ref, ovr in groups
        )
        comparison = summarize_config_compare(
            resolved_operands,
            level=level,
            command=command,
        )
        if fmt == "json":
            typer.echo(json.dumps(comparison_to_dict(comparison), indent=2, default=str))
        else:
            typer.echo(render_comparison(comparison))


@inspect_app.command(
    "config-drift", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [CONFIG] [OVERRIDE]..."
)
def inspect_config_drift(
    ctx: typer.Context,
    config: ConfigOpt = None,
    scope: Annotated[
        list[str] | None,
        typer.Option("--scope", help="Filter file-level drift to materialization scope(s)."),
    ] = None,
    config_dir: ConfigDirsOpt = None,
    level: Annotated[
        ComparisonLevel,
        typer.Option("--level", help="Semantic diff level: literal, authored, behavioral, by_hash."),
    ] = "authored",
    command: Annotated[
        CommandName | None,
        typer.Option("--command", help="Command slug for command-scoped hashes at by_hash."),
    ] = None,
    fmt: OutputFormat = "text",
) -> None:
    """Audit local ./configs (including rendering/style.toml) against packaged defaults."""
    with _refusal_context(fmt):
        split = split_dash_rule(ctx.args)
        if len(split.positionals) > 1:
            raise RefusalError(
                f"expected at most one positional config; got {', '.join(split.positionals)}"
            )
        config_token = split.positionals[0] if split.positionals else None
        if config is not None and config_token is not None:
            raise RefusalError("positional [CONFIG] and -c/--config are mutually exclusive")
        extra = tuple(config_dir or ())
        local_root = extra[0] if extra else Path("configs")
        file_drift, semantic = summarize_config_drift(
            local_root,
            config_token=config_token,
            config_file=config,
            scopes=tuple(scope or ()),
            extra_dirs=extra,
            overrides=split.overrides,
            level=level,
            command=command,
        )
        if fmt == "json":
            payload = {
                "file_drift": file_drift_to_dict(file_drift),
                "semantic_diff": comparison_to_dict(semantic),
            }
            typer.echo(json.dumps(payload, indent=2, default=str))
        else:
            typer.echo(render_file_drift(file_drift))
            typer.echo("")
            typer.echo(render_comparison(semantic))


@inspect_app.command(
    "dataset", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [CONFIG_OR_PRODUCT] [OVERRIDE]..."
)
def inspect_dataset(
    ctx: typer.Context,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    fmt: OutputFormat = "text",
) -> None:
    """Summarize a prepared dataset selected by [CONFIG] or a positional product directory."""
    with _refusal_context(fmt):
        split = split_dash_rule(ctx.args)
        if len(split.positionals) == 1 and Path(split.positionals[0]).is_dir():
            if config or resolved or config_dir or split.overrides:
                raise RefusalError("a dataset directory cannot be combined with config options or overrides")
            root = Path(split.positionals[0])
        else:
            cmd = COMMAND_REGISTRY.get("train")
            source, ref = _inspect_source(split.positionals, config, resolved, config_dir, cmd)
            _, result, _ = resolve_sati_config(
                command=cmd, source=source, reference=ref,
                extra_dirs=config_dir or (), overrides=split.overrides,
            )
            root = result.config.data.prepared.uri
            if root is None:
                raise RefusalError("data.prepared.uri was not resolved")
        _emit(summarize_dataset(root), fmt, "inspect dataset")


@inspect_app.command("slices")
def inspect_slices(path: Path, fmt: OutputFormat = "text") -> None:
    """Summarize prepared slices, drop gates, and YOLO tree."""
    with _refusal_context(fmt):
        _emit(summarize_slices(path), fmt, "inspect slices")


@inspect_app.command("results")
def inspect_results(path: Path, fmt: OutputFormat = "text") -> None:
    """Summarize canonical results Parquet tables, hashes, metrics, and manifest state."""
    with _refusal_context(fmt):
        _emit(summarize_results(path), fmt, "inspect results")


@inspect_app.command("checkpoint")
def inspect_checkpoint(path: Path, fmt: OutputFormat = "text") -> None:
    """Inspect a .pt checkpoint, training run directory, or export directory without torch."""
    with _refusal_context(fmt):
        _emit(summarize_checkpoint(path), fmt, "inspect checkpoint")


_FULLFRAME_COMPATIBILITY_GATES: tuple[str, ...] = (
    "dataset_hash",
    "target_schema_hash",
    "class_mapping_hash",
)


def _sweep_default_objective(sweep_dir: Path) -> tuple[str, Literal["maximize", "minimize"]]:
    resolved_path = sweep_dir / "config" / "resolved.yaml"
    if resolved_path.is_file():
        loaded = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            ckpt = loaded.get("checkpointing")
            if isinstance(ckpt, dict):
                monitor = ckpt.get("monitor") or "fullframe.mAP50_95"
                mode = ckpt.get("mode")
                direction: Literal["maximize", "minimize"] = (
                    "minimize" if mode == "min" else "maximize"
                )
                return str(monitor), direction
    return "fullframe.mAP50_95", "maximize"


def _sweep_child_rows(
    sweep_dir: Path, status: Any, metric: str | None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for child in status.children:
        best = child.best or {}
        metrics = best.get("metrics") or {}
        try:
            run_dir = child.run_dir.relative_to(sweep_dir).as_posix()
        except ValueError:
            run_dir = str(child.run_dir)
        rows.append(
            {
                "index": child.index,
                "config_id": child.gate_value,
                "values": dict(child.values),
                "state": child.state,
                "in_definition": child.in_definition,
                "run_dir": run_dir,
                "best_epoch": best.get("epoch"),
                "best_metric": metrics.get(metric) if metric else None,
            }
        )
    return rows


@inspect_app.command("sweep")
def inspect_sweep(
    sweep_dir: Annotated[Path, typer.Argument(help="A prepared sweep directory.")],
    compare: Annotated[
        bool, typer.Option("--compare", help="Rank children by the objective.")
    ] = False,
    objective: Annotated[
        str | None,
        typer.Option(
            "--objective",
            help="Metric to rank by (default: checkpointing.monitor, i.e. fullframe.mAP50_95).",
        ),
    ] = None,
    direction: Annotated[
        Literal["maximize", "minimize"] | None,
        typer.Option("--direction", help="Ranking direction (default: from checkpointing.mode)."),
    ] = None,
    fmt: OutputFormat = "text",
) -> None:
    """Report a sweep's children, states, and scores. Strictly read-only."""
    from honbu.compare import Objective, compare_sweep
    from honbu.sweeps import is_sweep_dir, scan_sweep

    with _refusal_context(fmt):
        sweep_dir = sweep_dir.resolve()
        if not is_sweep_dir(sweep_dir):
            raise SatiError(f"not a sweep directory (no config/index.json): {sweep_dir}")
        default_metric, default_direction = _sweep_default_objective(sweep_dir)
        metric = objective or default_metric
        chosen_direction = direction or default_direction
        status = scan_sweep(sweep_dir)
        rows = _sweep_child_rows(sweep_dir, status, metric)
        payload: dict[str, Any] = {
            "sweep_dir": str(sweep_dir),
            "sweep_id": status.sweep_id,
            "sweep_hash": status.sweep_hash,
            "counts": {
                "active": len(status.current),
                "completed": len(status.completed),
                "outstanding": len(status.outstanding),
                "missing": len(status.missing),
                "retired": len(status.retired),
                "by_state": status.counts(),
            },
            "objective": {"metric": metric, "direction": chosen_direction},
            "children": rows,
        }
        if compare:
            comparison: dict[str, Any]
            present = [c for c in status.current if not c.missing]
            if len(present) < 2:
                comparison = {
                    "comparable": True,
                    "ranked": [],
                    "unranked": [],
                    "warnings": [],
                    "note": (
                        f"need at least two present active children to rank "
                        f"(found {len(present)})"
                    ),
                }
            else:
                result = compare_sweep(
                    sweep_dir,
                    gates=_FULLFRAME_COMPATIBILITY_GATES,
                    objective=Objective(metric, direction=chosen_direction),
                    project=SATI_PROJECT,
                    command="train",
                    refresh=False,
                )
                comparison = {
                    "comparable": result.comparable,
                    "gates": [
                        {
                            "gate": check.gate,
                            "compatible": check.compatible,
                            "status": check.status,
                            "detail": check.detail,
                        }
                        for check in result.compatibility.checks
                    ],
                    "ranked": [
                        {
                            "rank": r.rank,
                            "label": r.label,
                            "run_dir": str(r.run_dir),
                            "value": r.metric_value,
                            "values": dict(r.axis_values),
                        }
                        for r in result.ranked
                    ],
                    "unranked": [
                        {
                            "label": u.label,
                            "run_dir": str(u.run_dir),
                            "state": u.state,
                            "reason": u.reason,
                        }
                        for u in result.unranked
                    ],
                    "warnings": list(result.warnings),
                }
            payload["comparison"] = comparison

    if fmt == "json":
        typer.echo(json.dumps(payload, indent=2, default=str))
        return
    counts = payload["counts"]
    typer.echo(f"sweep {payload['sweep_id']} -> {payload['sweep_dir']}")
    typer.echo(
        f"{counts['completed']}/{counts['active']} complete, "
        f"{counts['outstanding']} outstanding, {counts['missing']} missing, "
        f"{counts['retired']} retired"
    )
    table = Table(show_header=True, header_style="bold")
    for column in ("#", "values", "config_id", "state", metric):
        table.add_column(column)
    for row in rows:
        values = ", ".join(f"{k}={v}" for k, v in row["values"].items())
        state = row["state"] if row["in_definition"] else f"{row['state']} (retired)"
        best = row["best_metric"]
        table.add_row(
            str(row["index"]),
            values,
            str(row["config_id"]),
            state,
            "-"
            if best is None
            else (f"{best:.4f}" if isinstance(best, (int, float)) else str(best)),
        )
    console.print(table)
    if "comparison" in payload:
        comparison = payload["comparison"]
        typer.echo(f"ranking by {metric} ({chosen_direction}):")
        if comparison.get("note"):
            typer.echo(f"  {comparison['note']}")
        if not comparison.get("comparable", True):
            for gate in comparison.get("gates", ()):
                if not gate.get("compatible", True):
                    detail = f": {gate['detail']}" if gate.get("detail") else ""
                    typer.echo(
                        f"  not comparable ({gate['gate']} — {gate['status']}){detail}"
                    )
        for r in comparison["ranked"]:
            typer.echo(f"  {r['rank']}. {r['label']}: {r['value']:.4f}")
        for u in comparison["unranked"]:
            typer.echo(f"  unranked: {u['label']} [{u['state']}] {u['reason']}")
        for warning in comparison.get("warnings", ()):
            typer.echo(f"  warning: {warning}")

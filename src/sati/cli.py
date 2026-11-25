"""Config-first SATI command line interface backed by Honbu."""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any

import typer
from honbu import OutputBlock, OutputLeaf, RefusalError
from honbu.cli import (
    emit_warnings,
    exit_on_refusal,
    resolve_positional_config,
    select_config_source,
    split_dash_rule,
)
from honbu.cli.presets import (
    HYDRA_CONTEXT_SETTINGS,
    ClobberOpt,
    ConfigDirsOpt,
    ConfigOpt,
    ForkArtifactOpt,
    ForkFromOpt,
    ResolvedOpt,
    ResumeOpt,
    clobber_option,
)
from honbu.core.paths import sanitize_path_component
from honbu.flow import (
    CommandSpec,
    Manifest,
    load_config,
    open_run,
    parent_record,
    resolve as honbu_resolve,
)
from honbu.flow.compose import check_overrides, prior_config_path
from honbu.flow.resolve import anchor
from honbu.materialize import (
    MaterializationRoot,
    MaterializationScope,
    apply_materialization,
    plan_materialization,
    render_plan,
)
from rich.console import Console
from rich.table import Table

from sati.checkpoints import InferenceContract, apply_inference_contract
from sati.config_loader import (
    PreparedIdentity,
    check_authored_invariants,
    pre_resolve_prepared_identity,
    prepared_product_reusable,
)
from sati.config_schemas import CommandName, RootConfig
from sati.project import (
    CONVERT,
    EVAL,
    EVAL_AUGMENT,
    EXPORT,
    EXPORT_AUGMENT,
    INFER,
    INFER_AUGMENT,
    MATERIALIZATION_SCOPES,
    PREPARE,
    SATI_PROJECT,
    TRAIN,
)

app = typer.Typer(name="sati", no_args_is_help=True, add_completion=False)
console = Console()


# --------------------------------------------------------------------------- #
# shared CLI helpers
# --------------------------------------------------------------------------- #


def _parse_config_command_args(
    raw_args: Sequence[str],
    *,
    config: Path | None,
    resolved: Path | None,
    fork_from: Path | None = None,
    extra_dirs: Sequence[Path],
    command: CommandSpec,
) -> tuple[str, Path | str | None, tuple[str, ...]]:
    split = split_dash_rule(raw_args)
    if len(split.positionals) > 1:
        raise RefusalError(
            f"expected at most one positional configuration; got {', '.join(split.positionals)}"
        )
    positional_path: Path | None = None
    if split.positionals:
        if config is not None:
            raise RefusalError("positional [CONFIG] and -c/--config are mutually exclusive")
        positional_path = resolve_positional_config(
            split.positionals[0],
            project=SATI_PROJECT,
            extra_dirs=extra_dirs,
            reject_run_dir=True,
        )
    check_overrides(split.overrides)
    source, ref = select_config_source(
        config=positional_path or config,
        resolved=resolved,
        fork_from=fork_from,
        accepted=command.config_sources,
    )
    assert source is not None
    return source, ref, split.overrides


def _override_keys(overrides: Sequence[str]) -> set[str]:
    keys: set[str] = set()
    for token in overrides:
        body = token.lstrip("+~")
        if not body:
            continue
        key = body.split("=", 1)[0].strip()
        if "@" in key:
            key = key.split("@", 1)[0]
        key = key.replace("/", ".")
        if key:
            keys.add(key)
    return keys


def _validate_leaf_name(name: str, *, option: str = "--name") -> str:
    cleaned = name.strip()
    if not cleaned:
        raise RefusalError(f"{option} cannot be empty")
    if "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."} or ".." in Path(cleaned).parts:
        raise RefusalError(f"{option} must be a single path segment, not {name!r}")
    return sanitize_path_component(cleaned)


def _anchor_output_leaves(block: OutputBlock, base_dir: Path) -> None:
    """Anchor an output block's ``OutputLeaf.dir`` entries relative to ``base_dir``."""
    block.dir = base_dir
    for value in vars(block).values():
        if isinstance(value, OutputLeaf) and value.dir is not None:
            value.dir = anchor(value.dir, base=base_dir)


def _format_cli_argv(
    command: str,
    *,
    config: Path | None = None,
    resolved: Path | None = None,
    fork_from: Path | None = None,
    fork_artifact: str | None = None,
    config_dirs: Sequence[Path] = (),
    checkpoint: Path | None = None,
    name: str | None = None,
    output: Path | None = None,
    to: str | None = None,
    input_path: Path | None = None,
    fmt: str | None = None,
    clobber: bool = False,
    resume: bool = False,
    extra_args: Sequence[str] = (),
) -> str:
    tokens = ["sati", command]
    if config is not None:
        tokens.extend(["--config", str(config)])
    if resolved is not None:
        tokens.extend(["--resolved", str(resolved)])
    if fork_from is not None:
        tokens.extend(["--fork-from", str(fork_from)])
    if fork_artifact is not None:
        tokens.extend(["--fork-artifact", fork_artifact])
    for entry in config_dirs:
        tokens.extend(["--config-dir", str(entry)])
    if checkpoint is not None:
        tokens.extend(["--checkpoint", str(checkpoint)])
    if name is not None:
        tokens.extend(["--name", name])
    if output is not None:
        tokens.extend(["--output", str(output)])
    if to is not None:
        tokens.extend(["--to", to])
    if input_path is not None:
        tokens.extend(["--input", str(input_path)])
    if fmt is not None:
        tokens.extend(["--format", fmt])
    if clobber:
        tokens.append("--clobber")
    if resume:
        tokens.append("--resume")
    tokens.extend(extra_args)
    return shlex.join(tokens)


def _parse_dual_mode_args(
    raw_args: Sequence[str],
    *,
    command_name: CommandName,
    config: Path | None,
    resolved: Path | None,
    checkpoint: Path | None,
    leaf_name: str | None,
) -> tuple[bool, Path | None, tuple[str, ...]]:
    """Parse Option A dual-mode arguments for ``eval``, ``infer``, and ``export``.

    Returns ``(is_augmenting, effective_resolved, overrides)``.
    """
    split = split_dash_rule(raw_args)
    check_overrides(split.overrides)
    if len(split.positionals) > 1:
        raise RefusalError(
            f"expected at most one positional run directory; got {', '.join(split.positionals)}"
        )

    run_dir_token = split.positionals[0] if split.positionals else None
    if run_dir_token is not None:
        candidate = Path(run_dir_token)
        if candidate.suffix.lower() in {".yaml", ".yml"} or (
            candidate.is_file() and candidate.name != "resolved.yaml"
        ):
            raise RefusalError(
                f"{run_dir_token!r} is an authored YAML file, not a run directory; "
                f"run standalone with: sati {command_name} -c {run_dir_token} --checkpoint <ckpt>"
            )
        if candidate.is_dir():
            if not (candidate / "config" / "resolved.yaml").is_file():
                raise RefusalError(
                    f"{candidate} is not a run directory (missing config/resolved.yaml); "
                    f"pass a training run directory or run standalone with --checkpoint <ckpt>"
                )
        else:
            raise RefusalError(
                f"{run_dir_token!r} is not a run directory (missing config/resolved.yaml); "
                f"pass a training run directory or run standalone with -c <path> --checkpoint <ckpt>"
            )
        if resolved is not None:
            raise RefusalError("positional [RUN_DIR] and --resolved are mutually exclusive")

    effective_resolved = Path(run_dir_token) if run_dir_token is not None else resolved
    if effective_resolved is not None:
        if config is not None:
            raise RefusalError(
                "[RUN_DIR] / --resolved and -c/--config are mutually exclusive"
            )
        return True, effective_resolved, split.overrides

    # Standalone mode
    if leaf_name is not None:
        raise RefusalError(
            "--name applies only when augmenting an existing run directory ([RUN_DIR] or --resolved)"
        )
    if checkpoint is None:
        raise RefusalError(
            f"{command_name} requires a run directory ([RUN_DIR] or --resolved) "
            "or standalone --checkpoint <path>"
        )
    if not checkpoint.is_file():
        raise RefusalError(f"checkpoint does not exist: {checkpoint}")
    return False, None, split.overrides


def _resolve_augment_checkpoint(run_dir: Path, explicit_checkpoint: Path | None) -> Path:
    if explicit_checkpoint is not None:
        if not explicit_checkpoint.is_file():
            raise RefusalError(f"checkpoint does not exist: {explicit_checkpoint}")
        return explicit_checkpoint.resolve()
    manifest = Manifest.load(run_dir)
    stored = (manifest.data.get("artifacts") or {}).get("best_checkpoint")
    if not stored:
        raise RefusalError(
            f"{run_dir} registered no 'best_checkpoint' artifact in manifest.json; "
            "pass --checkpoint <path> explicitly"
        )
    candidate = Path(stored) if Path(stored).is_absolute() else (run_dir / stored)
    if not candidate.is_file():
        raise RefusalError(f"registered best_checkpoint does not exist: {candidate}")
    return candidate.resolve()


def _apply_contract_to_mapping(
    mapping: Mapping[str, Any],
    checkpoint: Path,
    *,
    pin_geometry: bool = False,
) -> tuple[dict[str, Any], InferenceContract]:
    """Validate and apply a checkpoint inference contract onto a resolve mapping."""
    probe = RootConfig.model_validate(dict(mapping))
    contract = apply_inference_contract(probe, checkpoint, pin_geometry=pin_geometry)
    updated = deepcopy(dict(mapping))
    model_section = updated.setdefault("model", {})
    model_section["architecture"] = probe.model.architecture.model_dump(mode="json")
    model_section["num_classes"] = probe.model.num_classes
    model_section["imgsz"] = probe.model.imgsz
    if pin_geometry:
        updated["slicing"] = probe.slicing.model_dump(mode="json")
    return updated, contract


def _complete_prepared_hashes(
    run: Any,
    *,
    identity: PreparedIdentity,
    manifests_dir: Path | None = None,
) -> None:
    if identity.dataset_source is not None:
        run.complete_hash("dataset_hash", inputs={"dataset_source": identity.dataset_source})
        if identity.prepared_dataset_source is not None:
            run.complete_hash(
                "prepared_dataset_hash",
                inputs={"prepared_dataset_source": identity.prepared_dataset_source},
            )
        if identity.class_map is not None:
            run.complete_hash("class_mapping_hash", inputs={"class_mapping": identity.class_map})
        return
    if manifests_dir is not None and (manifests_dir / "_metadata.json").is_file():
        from sati.manifests import read_metadata_sidecar

        meta = read_metadata_sidecar(manifests_dir)
        if "dataset_hash" in meta.hashes:
            run.complete_hash("dataset_hash", inputs={"dataset_source": meta.hashes["dataset_hash"].source})
        if "prepared_dataset_hash" in meta.hashes:
            run.complete_hash(
                "prepared_dataset_hash",
                inputs={"prepared_dataset_source": meta.hashes["prepared_dataset_hash"].source},
            )
        if meta.class_mapping:
            run.complete_hash("class_mapping_hash", inputs={"class_mapping": meta.class_mapping})


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


@app.command("init")
def init_cmd(
    all_files: Annotated[
        bool,
        typer.Option("--all", help="Materialize all packaged config defaults and rendering/style.toml."),
    ] = False,
    scope: Annotated[
        list[str] | None,
        typer.Option("--scope", help="Materialization scope(s) to include (repeatable)."),
    ] = None,
    from_file: Annotated[
        Path | None,
        typer.Option(
            "--from",
            help=(
                "Pull only newly referenced packaged group options for an authored YAML "
                "(existing local files and local-only options are skipped)."
            ),
        ),
    ] = None,
    destination: Annotated[
        Path,
        typer.Option("--dest", "--destination", help="Target local config directory."),
    ] = Path("configs"),
    clobber: Annotated[
        bool,
        clobber_option(help="Overwrite existing local config files."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Report planned actions without writing files."),
    ] = False,
) -> None:
    """Materialize packaged SATI configuration defaults and rendering/style.toml."""
    with exit_on_refusal(prog="sati"):
        selected = list(scope or ())
        if all_files and "all" not in selected:
            selected.append("all")
        all_scopes: dict[str, MaterializationScope] = dict(MATERIALIZATION_SCOPES)
        if from_file is not None:
            from_name = "--from"
            all_scopes[from_name] = MaterializationScope(
                from_name,
                roots=(MaterializationRoot.from_file(from_file),),
                exclude=("AGENTS.md",),
            )
            selected.append(from_name)
        plan = plan_materialization(
            destination,
            project=SATI_PROJECT,
            scopes=all_scopes,
            selected=tuple(selected),
            defaults=("minimal",),
            overwrite=clobber,
        )
        if not dry_run:
            apply_materialization(plan)
        typer.echo(render_plan(plan))


@app.command("prepare", context_settings=HYDRA_CONTEXT_SETTINGS)
def prepare(
    ctx: typer.Context,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
) -> None:
    """Ingest raw COCO/YOLO data and build a reusable prepared product."""
    from sati.materialize import execute_prepare

    with exit_on_refusal(prog="sati"):
        extra = tuple(config_dir or ())
        source, ref, overrides = _parse_config_command_args(
            ctx.args,
            config=config,
            resolved=resolved,
            extra_dirs=extra,
            command=PREPARE,
        )
        loaded = load_config(
            source,
            ref,
            overrides=overrides,
            extra_dirs=extra,
            project=SATI_PROJECT,
            command=PREPARE,
        )
        resolve_mapping, identity, injected = pre_resolve_prepared_identity(
            loaded.composed,
            command=PREPARE,
            replay=loaded.replay,
        )
        res = honbu_resolve(
            resolve_mapping,
            command=PREPARE,
            project=SATI_PROJECT,
            replay=loaded.replay or injected,
            overrides=loaded.overrides,
        )
        target = res.target
        if (
            not clobber
            and target is not None
            and prepared_product_reusable(target, res.config.data.prepared.prepared_dataset_hash)
        ):
            console.print(f"prepared product reused: {target}")
            return

        argv_text = _format_cli_argv(
            "prepare",
            config=config,
            resolved=resolved,
            config_dirs=extra,
            clobber=clobber,
            extra_args=ctx.args,
        )
        with open_run(
            res,
            composed=loaded.composed,
            project=SATI_PROJECT,
            argv_text=argv_text,
            clobber=clobber,
        ) as run:
            emit_warnings(run.warnings)
            root, per_level = execute_prepare(run.config, dataset=identity.dataset)
            _complete_prepared_hashes(
                run,
                identity=identity,
                manifests_dir=root / "manifests",
            )
            run.record_progress(slices_by_level={str(k): v for k, v in per_level.items()})
            run.record_artifact("data_yaml", root / "yolo" / "data.yaml")
            run.record_artifact("manifests", root / "manifests")

        table = Table(title=f"prepared {root}")
        table.add_column("level", justify="right")
        table.add_column("slices", justify="right")
        for level, count in per_level.items():
            table.add_row(str(level), str(count))
        console.print(table)


@app.command("convert", context_settings=HYDRA_CONTEXT_SETTINGS)
def convert(
    ctx: typer.Context,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Conversion output directory."),
    ] = None,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
    to: Annotated[str, typer.Option("--to", help="manifests | coco | yolo")] = "manifests",
) -> None:
    """Convert COCO/YOLO/manifests without slicing."""
    from sati.convert import execute_convert

    with exit_on_refusal(prog="sati"):
        if resolved is not None and output is not None:
            raise RefusalError("--output cannot be combined with --resolved")
        if resolved is None and output is None:
            raise RefusalError("--output is required unless --resolved is used")

        extra = tuple(config_dir or ())
        source, ref, overrides = _parse_config_command_args(
            ctx.args,
            config=config,
            resolved=resolved,
            extra_dirs=extra,
            command=CONVERT,
        )
        effective_overrides = list(overrides)
        resolved_out: Path | None = None
        if output is not None:
            resolved_out = output.resolve()
            effective_overrides.extend(
                [
                    f"prepare_outputs.dir={resolved_out}",
                    "prepare_outputs.dir_template=null",
                ]
            )
        loaded = load_config(
            source,
            ref,
            overrides=effective_overrides,
            extra_dirs=extra,
            project=SATI_PROJECT,
            command=CONVERT,
        )
        resolve_mapping = deepcopy(loaded.composed)
        if resolved_out is not None:
            probe = RootConfig.model_validate(dict(resolve_mapping))
            root_dir = (
                probe.output_root
                if probe.output_root.is_absolute()
                else (Path.cwd() / probe.output_root).resolve()
            )
            if not (resolved_out.is_relative_to(root_dir) and resolved_out != root_dir):
                resolve_mapping["output_root"] = str(resolved_out.parent)

        res = honbu_resolve(
            resolve_mapping,
            command=CONVERT,
            project=SATI_PROJECT,
            replay=loaded.replay,
            overrides=loaded.overrides,
        )
        argv_text = _format_cli_argv(
            "convert",
            config=config,
            resolved=resolved,
            config_dirs=extra,
            output=output,
            to=to,
            clobber=clobber,
            extra_args=ctx.args,
        )
        with open_run(
            res,
            composed=loaded.composed,
            project=SATI_PROJECT,
            argv_text=argv_text,
            clobber=clobber,
        ) as run:
            emit_warnings(run.warnings)
            converted = execute_convert(run.config, to=to)
            run.record_artifact(f"convert_{to}", converted)
            if to == "manifests" and (converted / "_metadata.json").is_file():
                from sati.manifests import read_metadata_sidecar

                meta = read_metadata_sidecar(converted)
                if "dataset_hash" in meta.hashes:
                    run.complete_hash(
                        "dataset_hash",
                        inputs={"dataset_source": meta.hashes["dataset_hash"].source},
                    )
                if meta.class_mapping:
                    run.complete_hash(
                        "class_mapping_hash",
                        inputs={"class_mapping": meta.class_mapping},
                    )
        console.print(f"converted: {converted}")


@app.command("train", context_settings=HYDRA_CONTEXT_SETTINGS)
def train(
    ctx: typer.Context,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    fork_from: ForkFromOpt = None,
    fork_artifact: ForkArtifactOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
    resume: ResumeOpt = False,
) -> None:
    """Train stock Ultralytics over a SATI-prepared product."""
    from sati.train import execute_train_run

    with exit_on_refusal(prog="sati"):
        if resume and resolved is None:
            raise RefusalError("--resume requires --resolved <run_dir>")
        if fork_artifact is not None and fork_from is None:
            raise RefusalError("--fork-artifact requires --fork-from <run_dir>")

        extra = tuple(config_dir or ())
        source, ref, overrides = _parse_config_command_args(
            ctx.args,
            config=config,
            resolved=resolved,
            fork_from=fork_from,
            extra_dirs=extra,
            command=TRAIN,
        )
        loaded = load_config(
            source,
            ref,
            overrides=overrides,
            extra_dirs=extra,
            project=SATI_PROJECT,
            command=TRAIN,
        )
        composed = deepcopy(loaded.composed)
        parent: dict[str, str] | None = None
        if loaded.source == "fork" and loaded.prior_run is not None:
            parent = parent_record(
                loaded.prior_run,
                artifact=fork_artifact,
                command=TRAIN,
                project=SATI_PROJECT,
            )
            override_keys = _override_keys(overrides)
            source_overridden = any(
                key in {"model", "model.weights", "model.weights.source"}
                for key in override_keys
            )
            uri_overridden = any(
                key in {"model", "model.weights", "model.weights.uri"}
                for key in override_keys
            )
            if not source_overridden:
                weights_section = composed.setdefault("model", {}).setdefault("weights", {})
                if not uri_overridden:
                    artifact_path = Path(parent["artifact"])
                    if not artifact_path.is_absolute():
                        artifact_path = Path(parent["run_dir"]) / artifact_path
                    weights_section["source"] = "checkpoint"
                    weights_section["uri"] = str(artifact_path)
                elif weights_section.get("uri") is not None:
                    weights_section["source"] = "checkpoint"

        resolve_mapping, _, injected = pre_resolve_prepared_identity(
            composed,
            command=TRAIN,
            replay=loaded.replay,
        )
        res = honbu_resolve(
            resolve_mapping,
            command=TRAIN,
            project=SATI_PROJECT,
            replay=loaded.replay or injected,
            overrides=loaded.overrides,
        )
        argv_text = _format_cli_argv(
            "train",
            config=config,
            resolved=resolved,
            fork_from=fork_from,
            fork_artifact=fork_artifact,
            config_dirs=extra,
            clobber=clobber,
            resume=resume,
            extra_args=ctx.args,
        )
        with open_run(
            res,
            composed=composed,
            project=SATI_PROJECT,
            argv_text=argv_text,
            clobber=clobber,
            resume=resume,
            parent=parent,
        ) as run:
            emit_warnings(run.warnings)
            checkpoint, digest = execute_train_run(run)
        console.print(f"checkpoint: {checkpoint}")
        console.print(f"checkpoint_hash: {digest}")


@app.command("eval", context_settings=HYDRA_CONTEXT_SETTINGS)
def eval_cmd(
    ctx: typer.Context,
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Canonical checkpoint (.pt); optional when augmenting a run."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Named eval leaf under <run_dir>/eval/<name>/ (default: eval)."),
    ] = None,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
) -> None:
    """Run full-frame validation evaluation (augmenting [RUN_DIR] or standalone --checkpoint)."""
    from sati.evaluation import execute_eval
    from sati.manifests import read_metadata_sidecar

    with exit_on_refusal(prog="sati"):
        extra = tuple(config_dir or ())
        augmenting, effective_resolved, overrides = _parse_dual_mode_args(
            ctx.args,
            command_name="eval",
            config=config,
            resolved=resolved,
            checkpoint=checkpoint,
            leaf_name=name,
        )
        if augmenting:
            assert effective_resolved is not None
            _, run_dir = prior_config_path(effective_resolved, "resolved.yaml")
            ckpt_path = _resolve_augment_checkpoint(run_dir, checkpoint)
            leaf_slug = _validate_leaf_name(name or "eval")
            leaf_dir = run_dir / "eval" / leaf_slug
            loaded = load_config(
                "resolved",
                effective_resolved,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=EVAL_AUGMENT,
            )
            resolve_mapping, contract = _apply_contract_to_mapping(loaded.composed, ckpt_path)
            eval_section = resolve_mapping.setdefault("eval_outputs", {})
            eval_section["dir"] = str(leaf_dir.resolve())
            eval_section["dir_template"] = None
            res = honbu_resolve(
                resolve_mapping,
                command=EVAL_AUGMENT,
                project=SATI_PROJECT,
                existing_target=run_dir,
                replay=True,
                overrides=loaded.overrides,
            )
            _anchor_output_leaves(res.config.eval_outputs, leaf_dir)
            argv_text = _format_cli_argv(
                "eval",
                resolved=resolved,
                config_dirs=extra,
                checkpoint=checkpoint,
                name=name,
                clobber=clobber,
                extra_args=ctx.args,
            )
            with open_run(
                res,
                composed=loaded.composed,
                project=SATI_PROJECT,
                argv_text=argv_text,
                clobber=clobber,
            ) as run:
                emit_warnings(run.warnings)
                results, metrics = execute_eval(
                    run.config, checkpoint=ckpt_path, contract=contract
                )
                run.complete_hash("checkpoint_hash", inputs={"checkpoint": ckpt_path})
                if run.config.data.prepared.uri is not None:
                    _complete_prepared_hashes(
                        run,
                        identity=PreparedIdentity(),
                        manifests_dir=run.config.data.prepared.uri / "manifests",
                    )
                run.record_artifact(f"eval/{leaf_slug}/results", results)
                assert run.config.eval_outputs.metrics.dir is not None
                run.record_artifact(
                    f"eval/{leaf_slug}/metrics",
                    run.config.eval_outputs.metrics.dir / "metrics.json",
                )
        else:
            assert checkpoint is not None
            ckpt_path = checkpoint.resolve()
            source, ref = select_config_source(config=config, accepted=("default", "file"))
            assert source is not None
            loaded = load_config(
                source,
                ref,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=EVAL,
            )
            resolve_mapping, identity, injected = pre_resolve_prepared_identity(
                loaded.composed,
                command=EVAL,
                replay=loaded.replay,
            )
            resolve_mapping, contract = _apply_contract_to_mapping(resolve_mapping, ckpt_path)
            res = honbu_resolve(
                resolve_mapping,
                command=EVAL,
                project=SATI_PROJECT,
                replay=loaded.replay or injected,
                overrides=loaded.overrides,
            )
            argv_text = _format_cli_argv(
                "eval",
                config=config,
                config_dirs=extra,
                checkpoint=checkpoint,
                clobber=clobber,
                extra_args=ctx.args,
            )
            with open_run(
                res,
                composed=loaded.composed,
                project=SATI_PROJECT,
                argv_text=argv_text,
                clobber=clobber,
            ) as run:
                emit_warnings(run.warnings)
                results, metrics = execute_eval(
                    run.config, checkpoint=ckpt_path, contract=contract
                )
                run.complete_hash("checkpoint_hash", inputs={"checkpoint": ckpt_path})
                if run.config.data.prepared.uri is not None:
                    meta = read_metadata_sidecar(run.config.data.prepared.uri / "manifests")
                    _complete_prepared_hashes(
                        run,
                        identity=identity,
                        manifests_dir=run.config.data.prepared.uri / "manifests",
                    )
                    if meta.class_mapping and "class_mapping_hash" in run.deferred:
                        run.complete_hash(
                            "class_mapping_hash",
                            inputs={"class_mapping": meta.class_mapping},
                        )
                run.record_artifact("results", results)
                assert run.config.eval_outputs.metrics.dir is not None
                run.record_artifact(
                    "metrics", run.config.eval_outputs.metrics.dir / "metrics.json"
                )

        console.print(f"results: {results}")
        table = Table(title="eval")
        table.add_column("metric")
        table.add_column("value", justify="right")
        for key in ("mAP50_95", "mAP50", "mAP75", "n_frames", "n_final_merge"):
            value = metrics[key]
            table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
        console.print(table)


@app.command("infer", context_settings=HYDRA_CONTEXT_SETTINGS)
def infer(
    ctx: typer.Context,
    input_path: Annotated[Path, typer.Option("--input", exists=True)],
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Canonical checkpoint (.pt); optional when augmenting a run."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Named infer leaf under <run_dir>/infer/<name>/ (default: infer)."),
    ] = None,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
) -> None:
    """Run sliced inference over explicit ad-hoc imagery (augmenting [RUN_DIR] or standalone)."""
    from sati.infer import execute_infer
    from sati.render import artifacts_enabled

    with exit_on_refusal(prog="sati"):
        extra = tuple(config_dir or ())
        augmenting, effective_resolved, overrides = _parse_dual_mode_args(
            ctx.args,
            command_name="infer",
            config=config,
            resolved=resolved,
            checkpoint=checkpoint,
            leaf_name=name,
        )
        if augmenting:
            assert effective_resolved is not None
            _, run_dir = prior_config_path(effective_resolved, "resolved.yaml")
            ckpt_path = _resolve_augment_checkpoint(run_dir, checkpoint)
            leaf_slug = _validate_leaf_name(name or "infer")
            leaf_dir = run_dir / "infer" / leaf_slug
            loaded = load_config(
                "resolved",
                effective_resolved,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=INFER_AUGMENT,
            )
            resolve_mapping, contract = _apply_contract_to_mapping(loaded.composed, ckpt_path)
            infer_section = resolve_mapping.setdefault("infer_outputs", {})
            infer_section["dir"] = str(leaf_dir.resolve())
            infer_section["dir_template"] = None
            res = honbu_resolve(
                resolve_mapping,
                command=INFER_AUGMENT,
                project=SATI_PROJECT,
                existing_target=run_dir,
                replay=True,
                overrides=loaded.overrides,
            )
            _anchor_output_leaves(res.config.infer_outputs, leaf_dir)
            class_mapping = {int(k): v for k, v in contract.class_mapping.items()}
            argv_text = _format_cli_argv(
                "infer",
                resolved=resolved,
                config_dirs=extra,
                checkpoint=checkpoint,
                name=name,
                input_path=input_path,
                clobber=clobber,
                extra_args=ctx.args,
            )
            with open_run(
                res,
                composed=loaded.composed,
                project=SATI_PROJECT,
                argv_text=argv_text,
                clobber=clobber,
            ) as run:
                emit_warnings(run.warnings)
                results = execute_infer(
                    run.config,
                    checkpoint=ckpt_path,
                    input_path=input_path,
                    class_mapping=class_mapping,
                    contract=contract,
                )
                run.complete_hash("checkpoint_hash", inputs={"checkpoint": ckpt_path})
                run.complete_hash("class_mapping_hash", inputs={"class_mapping": class_mapping})
                run.record_artifact(f"infer/{leaf_slug}/results", results)
                if (
                    artifacts_enabled(run.config, "infer")
                    and run.config.infer_outputs.artifacts.dir is not None
                ):
                    run.record_artifact(
                        f"infer/{leaf_slug}/artifacts",
                        run.config.infer_outputs.artifacts.dir,
                    )
        else:
            assert checkpoint is not None
            ckpt_path = checkpoint.resolve()
            source, ref = select_config_source(config=config, accepted=("default", "file"))
            assert source is not None
            loaded = load_config(
                source,
                ref,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=INFER,
            )
            check_authored_invariants(loaded.composed, INFER)
            resolve_mapping, contract = _apply_contract_to_mapping(loaded.composed, ckpt_path)
            res = honbu_resolve(
                resolve_mapping,
                command=INFER,
                project=SATI_PROJECT,
                replay=False,
                overrides=loaded.overrides,
            )
            class_mapping = {int(k): v for k, v in contract.class_mapping.items()}
            argv_text = _format_cli_argv(
                "infer",
                config=config,
                config_dirs=extra,
                checkpoint=checkpoint,
                input_path=input_path,
                clobber=clobber,
                extra_args=ctx.args,
            )
            with open_run(
                res,
                composed=loaded.composed,
                project=SATI_PROJECT,
                argv_text=argv_text,
                clobber=clobber,
            ) as run:
                emit_warnings(run.warnings)
                results = execute_infer(
                    run.config,
                    checkpoint=ckpt_path,
                    input_path=input_path,
                    class_mapping=class_mapping,
                    contract=contract,
                )
                run.complete_hash("checkpoint_hash", inputs={"checkpoint": ckpt_path})
                run.complete_hash("class_mapping_hash", inputs={"class_mapping": class_mapping})
                run.record_artifact("results", results)
                if (
                    artifacts_enabled(run.config, "infer")
                    and run.config.infer_outputs.artifacts.dir is not None
                ):
                    run.record_artifact("artifacts", run.config.infer_outputs.artifacts.dir)

        console.print(f"results: {results}")


@app.command("export", context_settings=HYDRA_CONTEXT_SETTINGS)
def export(
    ctx: typer.Context,
    checkpoint: Annotated[
        Path | None,
        typer.Option("--checkpoint", help="Canonical checkpoint (.pt); optional when augmenting a run."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option(
            "--name",
            help="Named export leaf under <run_dir>/exports/<name>/ (default: <format>).",
        ),
    ] = None,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
    fmt: Annotated[str, typer.Option("--format", help="Ultralytics export format")] = "onnx",
) -> None:
    """Export a canonical checkpoint and portable inference config."""
    from sati.export import execute_export

    with exit_on_refusal(prog="sati"):
        extra = tuple(config_dir or ())
        augmenting, effective_resolved, overrides = _parse_dual_mode_args(
            ctx.args,
            command_name="export",
            config=config,
            resolved=resolved,
            checkpoint=checkpoint,
            leaf_name=name,
        )
        if augmenting:
            assert effective_resolved is not None
            _, run_dir = prior_config_path(effective_resolved, "resolved.yaml")
            ckpt_path = _resolve_augment_checkpoint(run_dir, checkpoint)
            leaf_slug = _validate_leaf_name(name or fmt)
            leaf_dir = run_dir / "exports" / leaf_slug
            loaded = load_config(
                "resolved",
                effective_resolved,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=EXPORT_AUGMENT,
            )
            resolve_mapping, contract = _apply_contract_to_mapping(
                loaded.composed, ckpt_path, pin_geometry=True
            )
            export_section = resolve_mapping.setdefault("export_outputs", {})
            export_section["dir"] = str(leaf_dir.resolve())
            export_section["dir_template"] = None
            res = honbu_resolve(
                resolve_mapping,
                command=EXPORT_AUGMENT,
                project=SATI_PROJECT,
                existing_target=run_dir,
                replay=True,
                overrides=loaded.overrides,
            )
            _anchor_output_leaves(res.config.export_outputs, leaf_dir)
            argv_text = _format_cli_argv(
                "export",
                resolved=resolved,
                config_dirs=extra,
                checkpoint=checkpoint,
                name=name,
                fmt=fmt,
                clobber=clobber,
                extra_args=ctx.args,
            )
            with open_run(
                res,
                composed=loaded.composed,
                project=SATI_PROJECT,
                argv_text=argv_text,
                clobber=clobber,
            ) as run:
                emit_warnings(run.warnings)
                artifact, sidecar = execute_export(
                    run.config,
                    checkpoint=ckpt_path,
                    fmt=fmt,
                    contract=contract,
                )
                ckpt_entries = run.complete_hash("checkpoint_hash", inputs={"checkpoint": ckpt_path})
                model_entries = run.complete_hash("model_hash", inputs={"model": artifact})
                run.record_artifact(f"export/{leaf_slug}/model", artifact)
                run.record_artifact(f"export/{leaf_slug}/inference_config", sidecar)
                run.record_event(
                    "export:completed",
                    name=leaf_slug,
                    format=fmt,
                    checkpoint_hash=ckpt_entries["checkpoint_hash"].value,
                    model_hash=model_entries["model_hash"].value,
                )
        else:
            assert checkpoint is not None
            ckpt_path = checkpoint.resolve()
            source, ref = select_config_source(config=config, accepted=("default", "file"))
            assert source is not None
            loaded = load_config(
                source,
                ref,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=EXPORT,
            )
            check_authored_invariants(loaded.composed, EXPORT)
            resolve_mapping, contract = _apply_contract_to_mapping(
                loaded.composed, ckpt_path, pin_geometry=True
            )
            res = honbu_resolve(
                resolve_mapping,
                command=EXPORT,
                project=SATI_PROJECT,
                replay=False,
                overrides=loaded.overrides,
            )
            argv_text = _format_cli_argv(
                "export",
                config=config,
                config_dirs=extra,
                checkpoint=checkpoint,
                fmt=fmt,
                clobber=clobber,
                extra_args=ctx.args,
            )
            with open_run(
                res,
                composed=loaded.composed,
                project=SATI_PROJECT,
                argv_text=argv_text,
                clobber=clobber,
            ) as run:
                emit_warnings(run.warnings)
                artifact, sidecar = execute_export(
                    run.config,
                    checkpoint=ckpt_path,
                    fmt=fmt,
                    contract=contract,
                )
                run.complete_hash("checkpoint_hash", inputs={"checkpoint": ckpt_path})
                run.complete_hash("model_hash", inputs={"model": artifact})
                run.record_artifact("model", artifact)
                run.record_artifact("inference_config", sidecar)

        console.print(f"artifact: {artifact}")
        console.print(f"inference config: {sidecar}")


def _register_inspect() -> None:
    from sati.inspect import inspect_app

    app.add_typer(inspect_app, name="inspect", help="Read-only artifact introspection.")


_register_inspect()


def main() -> None:
    with exit_on_refusal(prog="sati"):
        app()

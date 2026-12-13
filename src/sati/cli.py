"""Config-first SATI command line interface backed by Honbu."""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from omegaconf import OmegaConf
from typer.core import TyperCommand
from honbu import HashEntry, RefusalError
from honbu.cli import (
    confirm,
    emit_warnings,
    exit_on_refusal,
    resolve_positional_config,
    resolve_positional_run_ref,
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
    YesOpt,
    clobber_option,
)
from honbu.core.hashes import write_hash_entries
from honbu.core.paths import sanitize_path_component
from honbu.flow import (
    CONFIG_DIRNAME,
    CommandSpec,
    Manifest,
    config_dir_for,
    load_config,
    open_run,
    parent_record,
    resolve as honbu_resolve,
)
from honbu.flow.compose import check_overrides, prior_config_path
from honbu.materialize import (
    MaterializationRoot,
    MaterializationScope,
    apply_materialization,
    plan_materialization,
    render_plan,
)
from honbu.sweeps import CHILD_COORDINATE_NAME, is_sweep_dir, scan_sweep, write_commands
from pydantic import ValidationError
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from sati.checkpoints import (
    InferenceContract,
    ResolvedInferenceModel,
    apply_inference_contract,
    resolve_inference_model,
)
from sati.config_loader import (
    PreparedIdentity,
    check_authored_invariants,
    pre_resolve_prepared_identity,
    prepared_product_reusable,
)
from sati.config_loader.conductor import _format_validation_error, _validate_probe, training_replay_mapping
from sati.config_schemas import CommandName, SlicingConfig
from sati.errors import SatiError
from sati.hashing import PREPROCESSING_HASH_VERSION, prepared_dataset_id
from sati.lock import open_training_run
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


def _validate_convert_output_path(
    resolved_out: Path,
    composed: Mapping[str, Any],
    *,
    clobber: bool,
) -> bool:
    """Validate ``convert --output`` before widening ``output_root`` containment.

    Returns ``True`` when ``resolved_out`` lies outside the configured
    ``output_root`` and has passed all safety checks, or ``False`` when it is
    already strictly contained within ``output_root``.
    """
    if resolved_out == Path(resolved_out.anchor):
        raise RefusalError(
            f"refusing unsafe --output directory {resolved_out}: cannot target filesystem root"
        )
    try:
        home_dir: Path | None = Path.home().resolve()
    except RuntimeError:
        home_dir = None
    if home_dir is not None and resolved_out == home_dir:
        raise RefusalError(
            f"refusing unsafe --output directory {resolved_out}: cannot target home directory"
        )
    cwd = Path.cwd().resolve()
    if resolved_out == cwd or cwd.is_relative_to(resolved_out):
        raise RefusalError(
            f"refusing unsafe --output directory {resolved_out}: cannot target or contain "
            f"the current working directory ({cwd})"
        )

    probe = _validate_probe(composed)
    source_uri = probe.data.source.uri
    if source_uri is not None:
        source_path = (
            source_uri.resolve()
            if source_uri.is_absolute()
            else (cwd / source_uri).resolve()
        )
        if resolved_out == source_path or source_path.is_relative_to(resolved_out):
            raise RefusalError(
                f"refusing unsafe --output directory {resolved_out}: cannot target or contain "
                f"data.source.uri ({source_path})"
            )

    root_dir = (
        probe.output_root.resolve()
        if probe.output_root.is_absolute()
        else (cwd / probe.output_root).resolve()
    )
    inside_root = resolved_out.is_relative_to(root_dir) and resolved_out != root_dir
    if not inside_root:
        if clobber and resolved_out.exists() and resolved_out.is_dir() and any(
            resolved_out.iterdir()
        ):
            looks_like_sati_output = (
                (resolved_out / "manifest.json").is_file()
                or (resolved_out / "dataset_manifest.json").is_file()
                or (resolved_out / "data.yaml").is_file()
                or (resolved_out / "manifests").is_dir()
            )
            if not looks_like_sati_output:
                raise RefusalError(
                    f"refusing --clobber on non-empty directory outside output_root ({root_dir}): "
                    f"{resolved_out} does not look like a prior SATI output "
                    "(missing manifest.json, dataset_manifest.json, data.yaml, or manifests/)"
                )
        return True
    return False


def _record_trained_preprocessing_hash(run: Any, contract: InferenceContract) -> None:
    """Persist the checkpoint contract's trained ``preprocessing_hash`` on the run."""
    from sati.infer import trained_preprocessing_of

    trained = trained_preprocessing_of(contract)
    if trained is None:
        return
    trained_entry = HashEntry(
        name="preprocessing_hash",
        value=trained.value,
        version=str(trained.source.get("version", PREPROCESSING_HASH_VERSION)),
        source=dict(trained.source),
        provenance="checkpoint_contract",
    )
    if run.command.mode == "produce" or run.config_dir != config_dir_for(run.run_dir, 1):
        write_hash_entries(run.config_dir, {"preprocessing_hash": trained_entry})
    if run.command.mode == "produce":
        run.manifest.record_hash(
            "preprocessing_hash",
            trained_entry.value,
            version=trained_entry.version,
            provenance="checkpoint_contract",
        )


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
    export: Sequence[str] = (),
    render_preview: bool = False,
    render_localisations: str | None = None,
    clobber: bool = False,
    resume: bool = False,
    quiet: bool = False,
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
        tokens.extend(["--model" if command == "infer" else "--checkpoint", str(checkpoint)])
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
    for exp in export:
        tokens.extend(["--export", exp])
    if render_preview:
        tokens.append("--render-preview")
    if render_localisations is not None:
        if render_localisations == "":
            tokens.append("--render-localisations")
        else:
            tokens.extend(["--render-localisations", render_localisations])
    if clobber:
        tokens.append("--clobber")
    if resume:
        tokens.append("--resume")
    if quiet:
        tokens.append("--quiet")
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
    allow_dir_checkpoint: bool = False,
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
    resolved_ref: Path | None = None
    if run_dir_token is not None:
        flag_hint = "-m <model>" if command_name == "infer" else "--checkpoint <ckpt>"
        resolved_ref = resolve_positional_run_ref(
            run_dir_token,
            standalone_hint=f"sati {command_name} -c {run_dir_token} {flag_hint}",
        )
        if resolved is not None:
            raise RefusalError("positional [RUN_DIR] and --resolved are mutually exclusive")

    effective_resolved = resolved_ref if run_dir_token is not None else resolved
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
        model_hint = "-m/--model <path>" if command_name == "infer" else "--checkpoint <path>"
        raise RefusalError(
            f"{command_name} requires a run directory ([RUN_DIR] or --resolved) "
            f"or standalone {model_hint}"
        )
    exists = checkpoint.exists() if allow_dir_checkpoint else checkpoint.is_file()
    if not exists:
        label = "model" if command_name == "infer" else "checkpoint"
        raise RefusalError(f"{label} does not exist: {checkpoint}")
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


def _resolve_config(*args: Any, **kwargs: Any) -> Any:
    """Delegate to ``honbu.flow.resolve``, translating schema ``ValidationError`` to refusal.

    Non-train commands (prepare/convert/eval/infer/export) ignore a declared
    ``sweep`` directive block, matching ``inspect config``.
    """
    if "allow_sweep_block" not in kwargs and kwargs.get("command") is not TRAIN:
        kwargs["allow_sweep_block"] = True
    try:
        return honbu_resolve(*args, **kwargs)
    except ValidationError as exc:
        raise RefusalError(_format_validation_error(exc)) from None


def _apply_contract_to_mapping(
    mapping: Mapping[str, Any],
    checkpoint: Path | None = None,
    *,
    contract: InferenceContract | None = None,
    pin_geometry: bool = False,
) -> tuple[dict[str, Any], InferenceContract]:
    """Validate and apply a checkpoint inference contract onto a resolve mapping."""
    probe = _validate_probe(mapping)
    verified = apply_inference_contract(
        probe, checkpoint, contract=contract, pin_geometry=pin_geometry
    )
    updated = deepcopy(dict(mapping))
    model_section = updated.setdefault("model", {})
    ultralytics_section = model_section.setdefault("ultralytics", {})
    ultralytics_section["architecture"] = probe.model.ultralytics.architecture.model_dump(
        mode="json"
    )
    model_section["num_classes"] = probe.model.num_classes
    model_section["imgsz"] = probe.model.imgsz
    if pin_geometry:
        updated["slicing"] = probe.slicing.model_dump(mode="json")
    return updated, verified


_NUMERIC_ARG_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_INFER_EXPORT_FORMATS = frozenset({"coco", "yolo"})
_HYDRA_CONFIG_GROUPS = frozenset(
    {
        "augmentation",
        "base",
        "data",
        "evaluation",
        "model",
        "prediction",
        "recombination",
        "rendering",
        "slicing",
        "sweep",
        "training",
    }
)


class _InferCommand(TyperCommand):
    """Allow ``--render-localisations`` with an optional numeric ``PADDING`` argument."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        normalized: list[str] = []
        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "--render-localisations":
                if i + 1 < len(args) and _NUMERIC_ARG_RE.match(args[i + 1]):
                    normalized.append(f"--render-localisations={args[i + 1]}")
                    i += 2
                    continue
                normalized.append("--render-localisations=")
                i += 1
                continue
            normalized.append(tok)
            i += 1
        return super().parse_args(ctx, normalized)


def _override_value_map(overrides: Sequence[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for token in overrides:
        body = token.lstrip("+~")
        if "=" not in body:
            continue
        key, raw_val = body.split("=", 1)
        key = key.strip()
        if key:
            values[key] = raw_val.strip()
    return values


def _parse_localisations_padding(raw: str) -> str | None:
    stripped = raw.strip()
    if stripped == "":
        return None
    if "." in stripped or "e" in stripped.lower():
        try:
            val = float(stripped)
        except ValueError:
            raise RefusalError(
                f"invalid --render-localisations padding {raw!r}: expected non-negative int or float"
            ) from None
        if not math.isfinite(val) or val < 0.0:
            raise RefusalError(
                f"invalid --render-localisations padding {raw!r}: must be finite and >= 0"
            )
        text = repr(val)
        return text if ("." in text or "e" in text.lower()) else f"{text}.0"
    try:
        ival = int(stripped)
    except ValueError:
        raise RefusalError(
            f"invalid --render-localisations padding {raw!r}: expected non-negative int or float"
        ) from None
    if ival < 0:
        raise RefusalError(
            f"invalid --render-localisations padding {raw!r}: must be >= 0"
        )
    return str(ival)


def _infer_shorthand_overrides(
    user_overrides: Sequence[str],
    *,
    export: Sequence[str] | None,
    render_preview: bool,
    render_localisations: str | None,
) -> tuple[str, ...]:
    """Desugar ``--export``, ``--render-preview``, and ``--render-localisations`` into overrides."""
    explicit = _override_value_map(user_overrides)
    added: list[str] = []

    if export:
        formats: list[str] = []
        for raw_entry in export:
            for part in raw_entry.split(","):
                fmt = part.strip().lower()
                if not fmt:
                    continue
                if fmt not in _INFER_EXPORT_FORMATS:
                    raise RefusalError(
                        f"unknown --export format {part.strip()!r}; expected coco or yolo"
                    )
                if fmt not in formats:
                    formats.append(fmt)
        if not formats:
            raise RefusalError("--export requires at least one format (coco or yolo)")
        for fmt in formats:
            key = f"infer_outputs.{fmt}.enabled"
            if explicit.get(key, "").lower() == "false":
                raise RefusalError(
                    f"contradictory options: --export {fmt} conflicts with {key}=false"
                )
            added.append(f"{key}=true")

    if render_preview:
        for key in ("infer_outputs.artifacts.enabled", "rendering.enabled"):
            if explicit.get(key, "").lower() == "false":
                raise RefusalError(
                    f"contradictory options: --render-preview conflicts with {key}=false"
                )
        added.extend(["infer_outputs.artifacts.enabled=true", "rendering.enabled=true"])

    if render_localisations is not None:
        key = "infer_outputs.localisations.enabled"
        if explicit.get(key, "").lower() == "false":
            raise RefusalError(
                f"contradictory options: --render-localisations conflicts with {key}=false"
            )
        added.append(f"{key}=true")
        pad_token = _parse_localisations_padding(render_localisations)
        if pad_token is not None:
            pad_key = "rendering.localisations.padding"
            if pad_key in explicit and explicit[pad_key] != pad_token:
                raise RefusalError(
                    f"contradictory options: --render-localisations {pad_token} conflicts "
                    f"with {pad_key}={explicit[pad_key]}"
                )
            added.append(f"{pad_key}={pad_token}")

    return (*user_overrides, *added)


def _validate_infer_output_path(
    resolved_out: Path,
    *,
    input_path: Path,
    composed: Mapping[str, Any],
    clobber: bool,
) -> bool:
    """Validate ``infer --output`` before widening ``output_root`` containment."""
    if resolved_out == Path(resolved_out.anchor):
        raise RefusalError(
            f"refusing unsafe --output directory {resolved_out}: cannot target filesystem root"
        )
    try:
        home_dir: Path | None = Path.home().resolve()
    except RuntimeError:
        home_dir = None
    if home_dir is not None and resolved_out == home_dir:
        raise RefusalError(
            f"refusing unsafe --output directory {resolved_out}: cannot target home directory"
        )
    cwd = Path.cwd().resolve()
    if resolved_out == cwd or cwd.is_relative_to(resolved_out):
        raise RefusalError(
            f"refusing unsafe --output directory {resolved_out}: cannot target or contain "
            f"the current working directory ({cwd})"
        )
    resolved_input = input_path.resolve()
    if resolved_out == resolved_input or resolved_input.is_relative_to(resolved_out):
        raise RefusalError(
            f"refusing unsafe --output directory {resolved_out}: cannot target or contain "
            f"--input ({resolved_input})"
        )

    probe = _validate_probe(composed)
    root_dir = (
        probe.output_root.resolve()
        if probe.output_root.is_absolute()
        else (cwd / probe.output_root).resolve()
    )
    inside_root = resolved_out.is_relative_to(root_dir) and resolved_out != root_dir
    if not inside_root:
        if clobber and resolved_out.exists() and resolved_out.is_dir() and any(
            resolved_out.iterdir()
        ):
            looks_like_sati_output = (
                (resolved_out / "manifest.json").is_file()
                or (resolved_out / "results" / "predictions.parquet").is_file()
            )
            if not looks_like_sati_output:
                raise RefusalError(
                    f"refusing --clobber on non-empty directory outside output_root ({root_dir}): "
                    f"{resolved_out} does not look like a prior SATI inference output "
                    "(missing manifest.json or results/predictions.parquet)"
                )
        return True
    return False


def _load_lightweight_infer_yaml(config_path: Path) -> dict[str, Any] | None:
    """Return parsed dict if ``config_path`` is a lightweight inference YAML (no Hydra root)."""
    if not config_path.is_file():
        return None
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RefusalError(f"config file must be a YAML mapping: {config_path}")
    if "defaults" in raw:
        return None
    if "data" in raw and "training" in raw and "experiment" in raw:
        return None
    return raw


def _deep_merge_infer_mapping(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    for key, val in patch.items():
        if (
            key == "level_policy"
            and isinstance(val, Mapping)
            and "kind" in val
            and isinstance(base.get(key), Mapping)
            and base[key].get("kind") != val.get("kind")
        ):
            base[key] = deepcopy(dict(val))
        elif isinstance(val, Mapping) and isinstance(base.get(key), dict):
            _deep_merge_infer_mapping(base[key], val)
        else:
            base[key] = deepcopy(val)
    return base


def _delete_dotted_key(mapping: dict[str, Any], dotted: str) -> None:
    parts = dotted.split(".")
    cur: Any = mapping
    for part in parts[:-1]:
        if not isinstance(cur, dict) or part not in cur:
            return
        cur = cur[part]
    if isinstance(cur, dict):
        cur.pop(parts[-1], None)


def _apply_infer_cli_overrides(
    mapping: dict[str, Any],
    overrides: Sequence[str],
    *,
    extra_dirs: Sequence[Path],
) -> None:
    """Apply Hydra group and dotlist overrides onto a standalone inference mapping."""
    if not overrides:
        return
    group_overrides: list[str] = []
    dotlist_tokens: list[str] = []
    deletions: list[str] = []
    for token in overrides:
        if token.startswith("~"):
            deletions.append(token.lstrip("~").split("=", 1)[0].strip())
            continue
        stripped = token.lstrip("+")
        key = stripped.split("=", 1)[0].strip()
        if "." not in key and key.split("@", 1)[0].lstrip("/") in _HYDRA_CONFIG_GROUPS:
            group_overrides.append(token)
        else:
            dotlist_tokens.append(stripped)

    if group_overrides:
        group_loaded = load_config(
            "default",
            None,
            overrides=tuple(group_overrides),
            extra_dirs=extra_dirs,
            project=SATI_PROJECT,
            command=INFER,
        )
        for token in group_overrides:
            raw_key = token.lstrip("+").split("=", 1)[0].strip()
            target_root = raw_key.split("@", 1)[-1].lstrip("/").split(".")[0]
            if target_root in group_loaded.composed:
                mapping[target_root] = deepcopy(group_loaded.composed[target_root])

    for dotted in deletions:
        _delete_dotted_key(mapping, dotted)

    if dotlist_tokens:
        parsed = OmegaConf.to_container(OmegaConf.from_dotlist(dotlist_tokens), resolve=False)
        assert isinstance(parsed, dict)
        _deep_merge_infer_mapping(mapping, parsed)


def _compose_standalone_infer_mapping(
    resolved_model: ResolvedInferenceModel,
    *,
    config: Path | None,
    overrides: Sequence[str],
    extra_dirs: Sequence[Path],
) -> tuple[dict[str, Any], dict[str, Any], InferenceContract | None]:
    """Compose standalone ``sati infer`` with 4-layer precedence.

    1. Packaged defaults
    2. Model contract (slicing, recombination, model) or external metadata
    3. User ``-c`` YAML (full Hydra root OR lightweight inference-only YAML)
    4. CLI overrides and shorthands
    """
    lightweight = _load_lightweight_infer_yaml(config) if config is not None else None
    if config is not None and lightweight is None:
        # Full Hydra experiment root.
        loaded = load_config(
            "file",
            config,
            overrides=tuple(overrides),
            extra_dirs=extra_dirs,
            project=SATI_PROJECT,
            command=INFER,
        )
        check_authored_invariants(loaded.composed, INFER)
        composed_for_bundle = deepcopy(loaded.composed)
        if resolved_model.contract is not None:
            resolve_mapping, contract = _apply_contract_to_mapping(
                loaded.composed,
                resolved_model.model_path,
                contract=resolved_model.contract,
            )
            return composed_for_bundle, resolve_mapping, contract
        resolve_mapping = deepcopy(loaded.composed)
        return composed_for_bundle, resolve_mapping, None

    # No -c, or lightweight inference YAML: build from packaged defaults + model baseline.
    base_loaded = load_config(
        "default",
        None,
        overrides=(),
        extra_dirs=extra_dirs,
        project=SATI_PROJECT,
        command=INFER,
    )
    mapping = deepcopy(base_loaded.composed)
    model_stem = sanitize_path_component(resolved_model.model_path.stem) or "infer"
    mapping.setdefault("experiment", {})["name"] = model_stem

    if resolved_model.contract is not None:
        contract = resolved_model.contract
        mapping["model"] = {
            "ultralytics": {
                "architecture": deepcopy(contract.model["architecture"]),
                "weights": {"source": "none", "uri": None},
            },
            "num_classes": int(contract.model["num_classes"]),
            "imgsz": int(contract.model["imgsz"]),
        }
        mapping["slicing"] = deepcopy(contract.slicing)
        mapping["recombination"] = deepcopy(contract.recombination)
    else:
        mapping.setdefault("model", {})["num_classes"] = max(1, len(resolved_model.class_mapping))
        if resolved_model.inferred_imgsz is not None:
            mapping.setdefault("slicing", {})["nominal_slice_size"] = resolved_model.inferred_imgsz
            mapping["model"]["imgsz"] = resolved_model.inferred_imgsz

    override_keys = _override_keys(overrides)
    yaml_touched_slice = False
    yaml_touched_imgsz = False
    if lightweight:
        yaml_slicing = lightweight.get("slicing")
        yaml_model = lightweight.get("model")
        yaml_touched_slice = isinstance(yaml_slicing, Mapping) and "nominal_slice_size" in yaml_slicing
        yaml_touched_imgsz = isinstance(yaml_model, Mapping) and "imgsz" in yaml_model
        _deep_merge_infer_mapping(mapping, lightweight)

    _apply_infer_cli_overrides(mapping, overrides, extra_dirs=extra_dirs)

    # For external models, re-derive model.imgsz from nominal_slice_size when slice size changed
    # without an explicit model.imgsz override.
    cli_touched_slice = "slicing.nominal_slice_size" in override_keys or "slicing" in override_keys
    cli_touched_imgsz = "model.imgsz" in override_keys
    if (
        resolved_model.contract is None
        and (yaml_touched_slice or cli_touched_slice)
        and not (yaml_touched_imgsz or cli_touched_imgsz)
    ):
        mapping.setdefault("model", {})["imgsz"] = None

    composed_for_bundle = deepcopy(mapping)
    if resolved_model.contract is not None:
        resolve_mapping, verified_contract = _apply_contract_to_mapping(
            mapping,
            resolved_model.model_path,
            contract=resolved_model.contract,
        )
        return composed_for_bundle, resolve_mapping, verified_contract
    return composed_for_bundle, mapping, None


def _record_infer_outputs(
    run: Any,
    results: Path,
    *,
    prefix: str = "",
) -> dict[str, Path]:
    from sati.render import artifacts_enabled, localisations_enabled

    recorded: dict[str, Path] = {"results": results}
    run.record_artifact(f"{prefix}results", results)
    if (
        artifacts_enabled(run.config, "infer")
        and run.config.infer_outputs.artifacts.dir is not None
    ):
        run.record_artifact(f"{prefix}artifacts", run.config.infer_outputs.artifacts.dir)
        recorded["artifacts"] = run.config.infer_outputs.artifacts.dir
    if (
        localisations_enabled(run.config, "infer")
        and run.config.infer_outputs.localisations.dir is not None
    ):
        run.record_artifact(
            f"{prefix}localisations", run.config.infer_outputs.localisations.dir
        )
        recorded["localisations"] = run.config.infer_outputs.localisations.dir
    if (
        run.config.infer_outputs.coco.enabled
        and run.config.infer_outputs.coco.dir is not None
    ):
        coco_path = run.config.infer_outputs.coco.dir / "predictions.json"
        run.record_artifact(f"{prefix}coco", coco_path)
        recorded["coco"] = coco_path
    if (
        run.config.infer_outputs.yolo.enabled
        and run.config.infer_outputs.yolo.dir is not None
    ):
        yolo_dir = run.config.infer_outputs.yolo.dir
        run.record_artifact(f"{prefix}yolo", yolo_dir)
        recorded["yolo"] = yolo_dir
    return recorded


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
    project_dir: Annotated[
        Path, typer.Argument(help="Project directory. Files are written under PROJECT_DIR/configs.")
    ] = Path("."),
    minimal: Annotated[
        bool, typer.Option("--minimal", help="Materialize the starter closure (default).")
    ] = False,
    all_files: Annotated[
        bool,
        typer.Option("--all", help="Materialize all packaged config defaults and rendering/style.toml."),
    ] = False,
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
        if sum((minimal, all_files, from_file is not None)) > 1:
            raise RefusalError("--minimal, --all and --from are mutually exclusive")
        if project_dir.exists() and not project_dir.is_dir():
            raise RefusalError(f"project directory is a file: {project_dir}")
        destination = project_dir.resolve() / "configs"
        selected = ["all"] if all_files else []
        all_scopes: dict[str, MaterializationScope] = dict(MATERIALIZATION_SCOPES)
        if from_file is not None:
            from_file = from_file.resolve()
            if not from_file.is_file():
                raise RefusalError(f"configuration file does not exist: {from_file}")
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
            cwd=project_dir.resolve(),
        )
        if not dry_run:
            apply_materialization(plan)
        typer.echo(render_plan(plan))


@app.command(
    "prepare", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [CONFIG] [OVERRIDE]..."
)
def prepare(
    ctx: typer.Context,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress progress bar output."),
    ] = False,
) -> None:
    """Prepare [CONFIG] from raw COCO/YOLO data and build a reusable prepared product."""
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
        res = _resolve_config(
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
            quiet=quiet,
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
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("• {task.fields[slices]:,} slices"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=Console(stderr=True),
                disable=quiet,
            ) as progress:
                initial_total = (
                    len(identity.dataset.frames) if identity.dataset is not None else None
                )
                task_id = progress.add_task("Preparing frames", total=initial_total, slices=0)
                total_slices = 0

                def _on_frame(
                    _frame: Any,
                    completed: int,
                    total: int,
                    frame_slices: int,
                ) -> None:
                    nonlocal total_slices
                    total_slices += frame_slices
                    progress.update(
                        task_id,
                        total=total,
                        completed=completed,
                        slices=total_slices,
                    )

                root, per_level = execute_prepare(
                    run.config,
                    dataset=identity.dataset,
                    on_frame=_on_frame,
                )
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


@app.command(
    "convert", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [CONFIG] [OVERRIDE]..."
)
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
    """Convert [CONFIG] between COCO, YOLO and manifests without slicing."""
    from sati.convert import _find_manifests_dir, execute_convert

    with exit_on_refusal(prog="sati"):
        if to not in ("manifests", "coco", "yolo"):
            raise RefusalError(
                f"unknown convert target '{to}' (expected manifests, coco, or yolo)"
            )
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
        resolved_out = output.resolve() if output is not None else None
        loaded = load_config(
            source,
            ref,
            overrides=overrides,
            extra_dirs=extra,
            project=SATI_PROJECT,
            command=CONVERT,
        )
        composed_for_bundle = deepcopy(loaded.composed)
        resolve_mapping = deepcopy(loaded.composed)
        if resolved_out is not None:
            outside_root = _validate_convert_output_path(
                resolved_out, resolve_mapping, clobber=clobber
            )
            for target_mapping in (resolve_mapping, composed_for_bundle):
                prep_section = target_mapping.setdefault("prepare_outputs", {})
                prep_section["dir"] = str(resolved_out)
                prep_section["dir_template"] = None
            if outside_root:
                resolve_mapping["output_root"] = str(resolved_out.parent)

        res = _resolve_config(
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
            composed=composed_for_bundle,
            project=SATI_PROJECT,
            argv_text=argv_text,
            clobber=clobber,
        ) as run:
            emit_warnings(run.warnings)
            converted = execute_convert(run.config, to=to)
            run.record_artifact(f"convert_{to}", converted)
            manifests_dir = (
                converted
                if to == "manifests"
                else _find_manifests_dir(run.config.data.source.uri)
            )
            if (manifests_dir / "_metadata.json").is_file():
                from sati.manifests import read_metadata_sidecar

                meta = read_metadata_sidecar(manifests_dir)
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


PlanOpt = Annotated[
    bool,
    typer.Option(
        "--plan",
        help="Sweeps: print the plan (every check runs) and stop. Writes nothing.",
    ),
]
InitOpt = Annotated[
    bool,
    typer.Option(
        "--init",
        help="Sweeps: validate products, stage child directories and commands.txt; run nothing.",
    ),
]


def _confirm_sweep_work(session: Any, *, yes: bool) -> None:
    from sati.sweeps import work_summary

    question = f"{work_summary(session.work)}. Proceed?"
    if not confirm(question, yes=yes):
        raise SatiError("not confirmed; nothing was written")


def _finish_sweep(sweep_dir: Path, *, init: bool, run_fits: bool) -> None:
    """Run outstanding children (unless --init) and update commands.txt."""
    from sati.sweeps import COMMANDS_ARGV_PREFIX, run_children

    if init:
        console.print(f"initialized; commands: {sweep_dir / 'commands.txt'}")
        console.print(f"continue with: sati train --resolved {shlex.quote(str(sweep_dir))}")
        return
    failed = ()
    busy = ()
    if run_fits:
        execution = run_children(sweep_dir)
        result = execution.result
        failed = result.failed
        busy = execution.busy
        console.print(
            f"ran {len(result.ran) + len(result.failed)} child(ren): "
            f"{len(result.ran)} ok, {len(result.failed)} failed"
        )
        for child in execution.busy:
            console.print(
                f"[yellow]skipped:[/yellow] #{child.index} {child.run_dir} is running "
                "in another process"
            )
    status = scan_sweep(sweep_dir)
    if run_fits:
        write_commands(sweep_dir, status.current, argv_prefix=list(COMMANDS_ARGV_PREFIX))  # type: ignore[arg-type]
    incomplete = [c for c in status.current if c.state != "completed"]
    console.print(status.summary())
    if failed:
        for item in failed:
            console.print(f"[red]failed:[/red] #{item.index} {item.child.run_dir}: {item.error}")
        raise SatiError(f"{len(failed)} sweep child(ren) failed; re-run to resume them")
    if busy:
        raise SatiError(
            f"{len(busy)} sweep child(ren) still running in another process; re-run "
            "once they finish"
        )
    if incomplete and run_fits:
        raise SatiError(f"{len(incomplete)} sweep child(ren) did not complete")


def _run_sweep(
    composed: Mapping[str, Any],
    *,
    source: Any,
    file_path: Path | None,
    overrides: Sequence[str],
    extra_dirs: Sequence[Path],
    argv_text: str,
    parent: Mapping[str, Any] | None,
    plan: bool,
    init: bool,
    yes: bool,
) -> None:
    from sati.sweeps import format_plan, plan_sweep_run, stage_sweep

    session = plan_sweep_run(
        composed,
        source=source,
        file_path=file_path,
        overrides=overrides,
        extra_dirs=extra_dirs,
        argv_text=argv_text,
        parent=parent,
    )
    assert session.preview is not None
    emit_warnings(session.preview.warnings)
    typer.echo(format_plan(session))
    if plan:
        console.print("plan only; nothing written")
        return
    if session.work.nothing_outstanding:
        return
    _confirm_sweep_work(session, yes=yes)
    stage_sweep(session)
    _finish_sweep(session.sweep_dir, init=init, run_fits=session.work.fits_outstanding)


def _continue_sweep_dir(
    ctx: typer.Context,
    sweep_dir: Path,
    *,
    fork_from: Path | None,
    config: Path | None,
    clobber: bool,
    plan: bool,
    init: bool,
    yes: bool,
) -> None:
    from sati.sweeps import format_plan, session_from_sweep_dir, stage_sweep

    split = split_dash_rule(ctx.args)
    if split.overrides or split.positionals or config is not None or fork_from is not None:
        raise SatiError(
            "--resolved <sweep_dir> continues a prepared sweep as it was prepared; "
            "overrides and other config sources would not reach its children. "
            "Re-run the original command with changes to grow or edit the sweep"
        )
    if clobber:
        raise SatiError("--clobber is ambiguous for a sweep (which children?)")
    session = session_from_sweep_dir(Path(sweep_dir).resolve())
    typer.echo(format_plan(session))
    if plan:
        console.print("plan only; nothing written")
        return
    if session.work.nothing_outstanding:
        return
    _confirm_sweep_work(session, yes=yes)
    stage_sweep(session)
    _finish_sweep(session.sweep_dir, init=init, run_fits=session.work.fits_outstanding)


@app.command(
    "train", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [CONFIG] [OVERRIDE]..."
)
def train(
    ctx: typer.Context,
    config: ConfigOpt = None,
    resolved: ResolvedOpt = None,
    fork_from: ForkFromOpt = None,
    fork_artifact: ForkArtifactOpt = None,
    config_dir: ConfigDirsOpt = None,
    clobber: ClobberOpt = False,
    resume: ResumeOpt = False,
    plan: PlanOpt = False,
    init: InitOpt = False,
    yes: YesOpt = False,
) -> None:
    """Train [CONFIG] with Hydra overrides — or run a config-driven training sweep."""
    with exit_on_refusal(prog="sati"):
        if plan and init:
            raise RefusalError("--plan and --init are mutually exclusive; choose one")
        if fork_artifact is not None and fork_from is None:
            raise RefusalError("--fork-artifact requires --fork-from <run_dir>")

        if resolved is not None and is_sweep_dir(resolved):
            _continue_sweep_dir(
                ctx,
                resolved,
                fork_from=fork_from,
                config=config,
                clobber=clobber,
                plan=plan,
                init=init,
                yes=yes,
            )
            return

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
                key
                in {
                    "model",
                    "model.ultralytics",
                    "model.ultralytics.weights",
                    "model.ultralytics.weights.source",
                }
                for key in override_keys
            )
            uri_overridden = any(
                key
                in {
                    "model",
                    "model.ultralytics",
                    "model.ultralytics.weights",
                    "model.ultralytics.weights.uri",
                }
                for key in override_keys
            )
            if not source_overridden:
                weights_section = (
                    composed.setdefault("model", {})
                    .setdefault("ultralytics", {})
                    .setdefault("weights", {})
                )
                if not uri_overridden:
                    artifact_path = Path(parent["artifact"])
                    if not artifact_path.is_absolute():
                        artifact_path = Path(parent["run_dir"]) / artifact_path
                    weights_section["source"] = "checkpoint"
                    weights_section["uri"] = str(artifact_path)
                elif weights_section.get("uri") is not None:
                    weights_section["source"] = "checkpoint"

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

        from sati.sweeps import disabled_sweep_warnings, is_active_sweep

        if is_active_sweep(composed):
            if clobber:
                raise RefusalError(
                    "--clobber is ambiguous for a sweep (which children?); re-running "
                    "resumes or grows it, and a fresh repeat needs a new sweep.name"
                )
            _run_sweep(
                composed,
                source=loaded.source,
                file_path=Path(ref) if loaded.source == "file" and ref is not None else None,
                overrides=loaded.overrides,
                extra_dirs=extra,
                argv_text=argv_text,
                parent=parent,
                plan=plan,
                init=init,
                yes=yes,
            )
            return

        if plan or init:
            flag = "--plan" if plan else "--init"
            raise RefusalError(
                f"{flag} applies to sweeps, and this configuration has no active sweep "
                "block (declare sweep.name=... and sweep.axes...=[...])"
            )

        disabled_warnings = disabled_sweep_warnings(composed)
        resolve_mapping, _, injected = pre_resolve_prepared_identity(
            training_replay_mapping(loaded, ref) if loaded.replay else composed,
            command=TRAIN,
            replay=loaded.replay,
        )
        res = _resolve_config(
            resolve_mapping,
            command=TRAIN,
            project=SATI_PROJECT,
            replay=loaded.replay or injected,
            overrides=loaded.overrides,
        )
        if res.target is not None and (
            res.target / CONFIG_DIRNAME / CHILD_COORDINATE_NAME
        ).is_file():
            from sati.sweeps import validate_prepared_sweep_destinations

            sweep_dir = next((p for p in res.target.resolve().parents if is_sweep_dir(p)), None)
            if sweep_dir is not None:
                status = scan_sweep(sweep_dir)
                validate_prepared_sweep_destinations(
                    sweep_dir, (child.run_dir for child in status.children), replay=res
                )

        from sati.train import execute_train_run

        try:
            with open_training_run(
                res,
                composed=composed,
                argv_text=argv_text,
                clobber=clobber,
                resume=resume,
                parent=parent,
            ) as run:
                emit_warnings((*disabled_warnings, *run.warnings))
                checkpoint, digest = execute_train_run(run)
        except RefusalError as exc:
            if resume and resolved is None and "nothing to resume" in str(exc):
                raise RefusalError(
                    f"{exc}; pass --resolved <run_dir> --resume when resuming a "
                    "timestamped or random-id run"
                ) from None
            raise
        console.print(f"checkpoint: {checkpoint}")
        console.print(f"checkpoint_hash: {digest}")


@app.command(
    "eval", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [RUN_DIR] [OVERRIDE]..."
)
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
    from sati.render import artifacts_enabled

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
            loaded = load_config(
                "resolved",
                effective_resolved,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=EVAL_AUGMENT,
            )
            resolve_mapping, contract = _apply_contract_to_mapping(loaded.composed, ckpt_path)
            override_keys = _override_keys(overrides)
            if any(
                key in {"data", "data.prepared", "data.prepared.uri"}
                for key in override_keys
            ):
                prepared_section = resolve_mapping.setdefault("data", {}).setdefault(
                    "prepared", {}
                )
                raw_uri = prepared_section.get("uri")
                if raw_uri is not None:
                    prep_path = Path(str(raw_uri))
                    if not prep_path.is_absolute():
                        prep_path = (Path.cwd() / prep_path).resolve()
                    manifests_dir = prep_path / "manifests"
                    if (manifests_dir / "_metadata.json").is_file():
                        meta = read_metadata_sidecar(manifests_dir)
                        logical_entry = meta.hashes.get("dataset_hash")
                        prepared_entry = meta.hashes.get("prepared_dataset_hash")
                        logical_hash = (
                            logical_entry.value if logical_entry is not None else None
                        )
                        prepared_hash = (
                            prepared_entry.value if prepared_entry is not None else None
                        )
                        prepared_section["dataset_hash"] = logical_hash
                        prepared_section["prepared_dataset_hash"] = prepared_hash
                        prepared_section["prepared_dataset_id"] = (
                            prepared_dataset_id(prepared_hash)
                            if prepared_hash is not None
                            else None
                        )
                    else:
                        prepared_section["dataset_hash"] = None
                        prepared_section["prepared_dataset_hash"] = None
                        prepared_section["prepared_dataset_id"] = None
                else:
                    prepared_section["dataset_hash"] = None
                    prepared_section["prepared_dataset_hash"] = None
                    prepared_section["prepared_dataset_id"] = None
            eval_section = resolve_mapping.setdefault("eval_outputs", {})
            eval_section["dir"] = f"eval/{leaf_slug}"
            eval_section["dir_template"] = None
            res = _resolve_config(
                resolve_mapping,
                command=EVAL_AUGMENT,
                project=SATI_PROJECT,
                existing_target=run_dir,
                replay=True,
                overrides=loaded.overrides,
            )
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
                from sati.train import sweep_membership

                emit_warnings(run.warnings)
                _record_trained_preprocessing_hash(run, contract)
                sweep_id, sweep_hash = sweep_membership(run_dir)
                results, metrics = execute_eval(
                    run.config,
                    checkpoint=ckpt_path,
                    contract=contract,
                    sweep_id=sweep_id,
                    sweep_hash=sweep_hash,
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
                if (
                    artifacts_enabled(run.config, "eval")
                    and run.config.eval_outputs.artifacts.dir is not None
                ):
                    run.record_artifact(
                        f"eval/{leaf_slug}/artifacts",
                        run.config.eval_outputs.artifacts.dir,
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
            if not loaded.replay:
                check_authored_invariants(loaded.composed, EVAL)
            resolve_mapping, contract = _apply_contract_to_mapping(loaded.composed, ckpt_path)
            trained_slicing = SlicingConfig.model_validate(contract.slicing)
            resolve_mapping, identity, injected = pre_resolve_prepared_identity(
                resolve_mapping,
                command=EVAL,
                replay=loaded.replay,
                slicing_override=trained_slicing,
            )
            res = _resolve_config(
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
                _record_trained_preprocessing_hash(run, contract)
                results, metrics = execute_eval(
                    run.config,
                    checkpoint=ckpt_path,
                    contract=contract,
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
                if (
                    artifacts_enabled(run.config, "eval")
                    and run.config.eval_outputs.artifacts.dir is not None
                ):
                    run.record_artifact("artifacts", run.config.eval_outputs.artifacts.dir)

        console.print(f"results: {results}")
        table = Table(title="eval")
        table.add_column("metric")
        table.add_column("value", justify="right")
        for key in ("mAP50_95", "mAP50", "mAP75", "n_frames", "n_final_merge"):
            value = metrics[key]
            table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
        console.print(table)


@app.command(
    "infer",
    cls=_InferCommand,
    context_settings=HYDRA_CONTEXT_SETTINGS,
    options_metavar="[OPTIONS] [RUN_DIR] [OVERRIDE]...",
)
def infer(
    ctx: typer.Context,
    input_path: Annotated[
        Path,
        typer.Option("-i", "--input", exists=True, help="Image file or directory of imagery."),
    ],
    checkpoint: Annotated[
        Path | None,
        typer.Option(
            "-m",
            "--model",
            "--checkpoint",
            help=(
                "SATI checkpoint (.pt), SATI export dir/artifact, or external Ultralytics model. "
                "Optional when augmenting a run."
            ),
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--output",
            help="Direct output directory for standalone inference.",
        ),
    ] = None,
    export: Annotated[
        list[str] | None,
        typer.Option(
            "--export",
            help="Export final predictions as coco and/or yolo (repeatable or comma-separated).",
        ),
    ] = None,
    render_preview: Annotated[
        bool,
        typer.Option(
            "--render-preview",
            help="Render full-frame/pipeline detection overlays (requires the render extra).",
        ),
    ] = False,
    render_localisations: Annotated[
        str | None,
        typer.Option(
            "--render-localisations",
            metavar="[PADDING]",
            help=(
                "Crop full-resolution ROI chips around final detections with optional padding "
                "(int px or float fraction)."
            ),
        ),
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
    from sati.manifests import read_metadata_sidecar

    with exit_on_refusal(prog="sati"):
        extra = tuple(config_dir or ())
        augmenting, effective_resolved, raw_overrides = _parse_dual_mode_args(
            ctx.args,
            command_name="infer",
            config=config,
            resolved=resolved,
            checkpoint=checkpoint,
            leaf_name=name,
            allow_dir_checkpoint=True,
        )
        overrides = _infer_shorthand_overrides(
            raw_overrides,
            export=export,
            render_preview=render_preview,
            render_localisations=render_localisations,
        )
        recorded: dict[str, Path]
        if augmenting:
            if output is not None:
                raise RefusalError(
                    "--output applies only to standalone inference; augmenting mode writes under "
                    "<run_dir>/infer/<name>/ (use --name)"
                )
            assert effective_resolved is not None
            _, run_dir = prior_config_path(effective_resolved, "resolved.yaml")
            ckpt_path = _resolve_augment_checkpoint(run_dir, checkpoint)
            resolved_model = resolve_inference_model(ckpt_path)
            leaf_slug = _validate_leaf_name(name or "infer")
            loaded = load_config(
                "resolved",
                effective_resolved,
                overrides=overrides,
                extra_dirs=extra,
                project=SATI_PROJECT,
                command=INFER_AUGMENT,
            )
            if resolved_model.contract is not None:
                resolve_mapping, contract = _apply_contract_to_mapping(
                    loaded.composed,
                    resolved_model.model_path,
                    contract=resolved_model.contract,
                )
            else:
                resolve_mapping, contract = deepcopy(loaded.composed), None
            infer_section = resolve_mapping.setdefault("infer_outputs", {})
            infer_section["dir"] = f"infer/{leaf_slug}"
            infer_section["dir_template"] = None
            res = _resolve_config(
                resolve_mapping,
                command=INFER_AUGMENT,
                project=SATI_PROJECT,
                existing_target=run_dir,
                replay=True,
                overrides=loaded.overrides,
            )
            argv_text = _format_cli_argv(
                "infer",
                resolved=resolved,
                config_dirs=extra,
                checkpoint=checkpoint,
                name=name,
                input_path=input_path,
                export=export or (),
                render_preview=render_preview,
                render_localisations=render_localisations,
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
                from sati.train import sweep_membership

                all_warnings = (
                    (resolved_model.warning,) if resolved_model.warning else ()
                ) + tuple(run.warnings)
                emit_warnings(all_warnings)
                if contract is not None:
                    _record_trained_preprocessing_hash(run, contract)
                sweep_id, sweep_hash = sweep_membership(run_dir)
                results = execute_infer(
                    run.config,
                    checkpoint=resolved_model.model_path,
                    input_path=input_path,
                    class_mapping=resolved_model.class_mapping,
                    contract=contract,
                    sweep_id=sweep_id,
                    sweep_hash=sweep_hash,
                )
                if resolved_model.model_path.is_file():
                    run.complete_hash(
                        "checkpoint_hash", inputs={"checkpoint": resolved_model.model_path}
                    )
                sidecar_classes = {
                    int(k): v
                    for k, v in read_metadata_sidecar(results.parent).class_mapping.items()
                }
                run.complete_hash("class_mapping_hash", inputs={"class_mapping": sidecar_classes})
                recorded = _record_infer_outputs(run, results, prefix=f"infer/{leaf_slug}/")
        else:
            assert checkpoint is not None
            resolved_model = resolve_inference_model(checkpoint)
            composed_for_bundle, resolve_mapping, contract = _compose_standalone_infer_mapping(
                resolved_model,
                config=config,
                overrides=overrides,
                extra_dirs=extra,
            )
            if output is not None:
                resolved_out = output.resolve()
                outside_root = _validate_infer_output_path(
                    resolved_out,
                    input_path=input_path,
                    composed=resolve_mapping,
                    clobber=clobber,
                )
                for target_mapping in (resolve_mapping, composed_for_bundle):
                    infer_section = target_mapping.setdefault("infer_outputs", {})
                    infer_section["dir"] = str(resolved_out)
                    infer_section["dir_template"] = None
                if outside_root:
                    resolve_mapping["output_root"] = str(resolved_out.parent)

            res = _resolve_config(
                resolve_mapping,
                command=INFER,
                project=SATI_PROJECT,
                replay=False,
                overrides=overrides,
            )
            argv_text = _format_cli_argv(
                "infer",
                config=config,
                config_dirs=extra,
                checkpoint=checkpoint,
                output=output,
                input_path=input_path,
                export=export or (),
                render_preview=render_preview,
                render_localisations=render_localisations,
                clobber=clobber,
                extra_args=ctx.args,
            )
            with open_run(
                res,
                composed=composed_for_bundle,
                project=SATI_PROJECT,
                argv_text=argv_text,
                clobber=clobber,
            ) as run:
                all_warnings = (
                    (resolved_model.warning,) if resolved_model.warning else ()
                ) + tuple(run.warnings)
                emit_warnings(all_warnings)
                if contract is not None:
                    _record_trained_preprocessing_hash(run, contract)
                results = execute_infer(
                    run.config,
                    checkpoint=resolved_model.model_path,
                    input_path=input_path,
                    class_mapping=resolved_model.class_mapping,
                    contract=contract,
                )
                if resolved_model.model_path.is_file():
                    run.complete_hash(
                        "checkpoint_hash", inputs={"checkpoint": resolved_model.model_path}
                    )
                sidecar_classes = {
                    int(k): v
                    for k, v in read_metadata_sidecar(results.parent).class_mapping.items()
                }
                run.complete_hash("class_mapping_hash", inputs={"class_mapping": sidecar_classes})
                recorded = _record_infer_outputs(run, results)

        for label, path in recorded.items():
            console.print(f"{label}: {path}")


@app.command(
    "export", context_settings=HYDRA_CONTEXT_SETTINGS, options_metavar="[OPTIONS] [RUN_DIR] [OVERRIDE]..."
)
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
            export_section["dir"] = f"exports/{leaf_slug}"
            export_section["dir_template"] = None
            res = _resolve_config(
                resolve_mapping,
                command=EXPORT_AUGMENT,
                project=SATI_PROJECT,
                existing_target=run_dir,
                replay=True,
                overrides=loaded.overrides,
            )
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
            res = _resolve_config(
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


if __name__ == "__main__":
    main()

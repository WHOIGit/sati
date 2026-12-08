"""Plan → confirm → validate products → stage → execute sweeps through ``sati train``.

Honbu owns sweep expansion, gate checks, preparation, and sequential execution
(:mod:`honbu.sweeps`). This module supplies SATI's side of the contract:

* renders the sweep directory from ``sweep.outputs.dir_template`` while
  ``sweep.name`` is present, and places every child at
  ``<rendered_sweep_rel>/{runtime.config_id}`` (including recomposed group
  children);
* keeps preview/inspection strictly dataset-independent while validating every
  unique ``(data.source, data.prepared.uri, slicing)`` prepared product upfront
  before staging writes anything; staged child ``config/resolved.yaml`` stays
  pure and resolves omitted ``data.prepared.uri`` at worker startup;
* enforces output/lock destination disjointness at plan, stage, continuation,
  and child replay time;
* executes children sequentially via ``sati train --resolved <child> --resume``,
  skipping any child whose advisory lock another process holds.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from honbu.core import TemplateContext
from honbu.core.targets import validate_destructive_target
from honbu.flow import (
    CONFIG_DIRNAME,
    RESOLVED_NAME,
    CommandSpec,
    ConfigSource,
    Resolution,
    TargetSpec,
    resolve,
)
from honbu.sweeps import (
    COMMANDS_NAME,
    SWEEP_BLOCK,
    SWEEP_MANIFEST_NAME,
    ExecutionResult,
    Preparation,
    PreviewChild,
    RunChild,
    SweepPreview,
    SweepStatus,
    check_prepared_sweep_outputs,
    child_configuration,
    execute_sweep,
    load_sweep_index,
    normalize_axes,
    normalize_covariant_axes,
    override_key,
    plan_sweep,
    prepare_sweep,
    preview_sweep,
    scan_sweep,
    subprocess_runner,
    sweep_block_of,
    sweep_composers,
    write_commands,
)
from pydantic import ValidationError

from sati.config_loader.conductor import (
    _absolutize_probe_paths,
    _format_validation_error,
    _validate_probe,
    pre_resolve_prepared_identity,
)
from sati.config_schemas import RootConfig
from sati.errors import SatiError
from sati.hashing import canonical_json
from sati.lock import LOCK_DIRNAME, run_is_locked
from sati.project import SATI_PROJECT, TRAIN
from sati.train import check_prepared_gate, locate_data_yaml

#: Where a sweep directory comes from: SATI's sweep block output spec.
SWEEP_TARGET = TargetSpec(
    template="sweep.outputs.dir_template",
    resolved="sweep.outputs.dir",
    root="output_root",
)

#: Renders the sweep directory (and nothing else) from a base with its block.
SWEEP_DIR_COMMAND = CommandSpec(
    name=("sweep",),
    target=SWEEP_TARGET,
    hashes=("config_hash",),
    advances_run=False,
)

#: How ``commands.txt`` spells each child's invocation.
COMMANDS_ARGV_PREFIX: tuple[str, ...] = ("sati", "train")

#: Overrides an active sweep owns: every child's directory is fixed by the sweep.
_SWEEP_OWNED_PATHS = ("training_outputs.dir", "training_outputs.dir_template")

#: Checks intentionally deferred from read-only preview/inspection to staging.
DEFERRED_STAGING_CHECKS: tuple[str, ...] = ("prepared_product_validation",)


def runner_argv_prefix() -> list[str]:
    """``sati train`` as run by the current interpreter, for child subprocesses."""
    return [sys.executable, "-m", "sati.cli", "train"]


@dataclass(frozen=True)
class SweepWork:
    """What a sweep invocation still has to do."""

    new: tuple[PreviewChild, ...] = ()
    newly_retired: tuple[Any, ...] = ()
    restored: tuple[Any, ...] = ()
    definition_changed: bool = False
    #: Active children that still need a fit (new ones included).
    fits: tuple[Any, ...] = ()

    @property
    def membership_changed(self) -> bool:
        return bool(
            self.new or self.newly_retired or self.restored or self.definition_changed
        )

    @property
    def fits_outstanding(self) -> bool:
        return bool(self.fits)

    @property
    def nothing_outstanding(self) -> bool:
        return not (self.membership_changed or self.fits_outstanding)


@dataclass
class SweepSession:
    """One planned sweep invocation: the preview plus what preparing it would take."""

    sweep_dir: Path
    preview: SweepPreview | None
    work: SweepWork
    #: The composed base handed to Honbu (child template assigned), or None when
    #: continuing an existing sweep directory without recomposing.
    base: dict[str, Any] | None = None
    prepare_kwargs: dict[str, Any] = field(default_factory=dict)
    status: SweepStatus | None = None

    @property
    def commands_path(self) -> Path:
        return self.sweep_dir / COMMANDS_NAME


def is_active_sweep(composed: Mapping[str, Any]) -> bool:
    """Whether ``sati train`` should hand this composed config to sweep orchestration."""
    from honbu.flow import sweep_is_active

    return sweep_is_active(composed)


def _lookup_path(node: Mapping[str, Any], dotted: str) -> tuple[bool, Any]:
    current: Any = node
    for segment in dotted.split("."):
        if isinstance(current, Mapping) and segment in current:
            current = current[segment]
        else:
            return False, None
    return True, current


def disabled_sweep_warnings(composed: Mapping[str, Any]) -> tuple[str, ...]:
    """Warnings naming disabled sweep axes and their active base values."""
    raw = composed.get(SWEEP_BLOCK)
    if not isinstance(raw, Mapping):
        return ()
    if raw.get("enabled", True):
        return ()
    axes_raw = raw.get("axes")
    cov_raw = raw.get("covariant_axes")
    if not axes_raw and not cov_raw:
        return ()
    warnings: list[str] = []
    if isinstance(axes_raw, Mapping) and axes_raw:
        try:
            flat = normalize_axes(axes_raw)
        except Exception:
            flat = {str(k): v for k, v in axes_raw.items()}
        for path in flat:
            present, base_val = _lookup_path(composed, path)
            detail = f" (using base value {base_val!r})" if present else ""
            warnings.append(f"sweep is disabled; ignoring axis {path!r}{detail}")
    if isinstance(cov_raw, Mapping) and cov_raw:
        try:
            cov = normalize_covariant_axes(cov_raw)
        except Exception:
            cov = {str(k): [] for k in cov_raw}
        for label, opts in cov.items():
            paths = sorted({p for opt in opts for p in opt}) if opts else []
            if paths:
                parts = []
                for p in paths:
                    present, base_val = _lookup_path(composed, p)
                    parts.append(f"{p}={base_val!r}" if present else p)
                detail = f" (using base {', '.join(parts)})"
            else:
                detail = ""
            warnings.append(f"sweep is disabled; ignoring covariant axis {label!r}{detail}")
    return tuple(warnings)


def _assign_child_template(node: dict[str, Any], template: str) -> dict[str, Any]:
    outputs = node.get("training_outputs")
    if not isinstance(outputs, dict):
        outputs = {}
        node["training_outputs"] = outputs
    outputs["dir_template"] = template
    outputs["dir"] = None
    return node


def _refuse_owned_overrides(overrides: Sequence[str]) -> None:
    for token in overrides:
        key = override_key(token)
        if key is None:
            continue
        if any(key == path or key.startswith(f"{path}.") for path in _SWEEP_OWNED_PATHS):
            raise SatiError(
                f"override {token!r} sets {key!r}, which an active sweep owns: every "
                "child lives at <sweep_dir>/<config_id>. Move the sweep with "
                "sweep.name=... or sweep.outputs.dir_template=... instead"
            )


def _overlaps(left: Path, right: Path) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


def _resolved_sweep_config(sweep_dir: Path) -> dict[str, Any]:
    path = sweep_dir / CONFIG_DIRNAME / RESOLVED_NAME
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _sweep_report_leaves(
    sweep_dir: Path, *, config: Mapping[str, Any] | None = None
) -> tuple[Path, ...]:
    cfg = _resolved_sweep_config(sweep_dir) if config is None else config
    outputs = ((cfg.get("sweep") or {}).get("outputs")) or {}
    leaves: list[Path] = []
    for name in ("metrics", "figures"):
        block = outputs.get(name) or {"enabled": True, "dir": name}
        if not block.get("enabled", True) or block.get("dir") is None:
            continue
        leaves.append(sweep_dir / Path(str(block["dir"])))
    return tuple(leaves)


def _validate_sweep_destinations(
    sweep_dir: Path,
    children: Iterable[Path],
    *,
    config: Mapping[str, Any] | None = None,
) -> set[Path]:
    """Ensure reserved sweep report leaves stay inside the sweep and disjoint from
    metadata, locks, and child run directories."""
    sweep_dir = Path(sweep_dir)
    leaves = _sweep_report_leaves(sweep_dir, config=config)
    protected = {
        sweep_dir / name
        for name in (CONFIG_DIRNAME, SWEEP_MANIFEST_NAME, COMMANDS_NAME, LOCK_DIRNAME)
    }
    for child in children:
        protected.update((child, child.resolve().parent / LOCK_DIRNAME))
    reserved = {path.resolve() for path in protected}
    for path in (*protected, *leaves):
        for part in (path, *path.parents):
            if part.is_symlink():
                reserved.add(part.parent.resolve() / part.name)
    for leaf in leaves:
        target = validate_destructive_target(leaf, containment_root=sweep_dir)
        for occupied in reserved:
            if _overlaps(target, occupied):
                raise SatiError(f"sweep output destination {leaf} overlaps {occupied}")
        reserved.add(target)
    return reserved


def validate_prepared_sweep_destinations(
    sweep_dir: Path,
    children: Iterable[Path],
    *,
    replay: Resolution | None = None,
) -> set[Path]:
    """Validate prepared sweep report leaves, locks, and all child writable paths."""
    sweep_dir = Path(sweep_dir)
    child_dirs = tuple(children)
    leaves = _sweep_report_leaves(sweep_dir)
    reserved = _validate_sweep_destinations(sweep_dir, child_dirs)
    lock_dirs = {child.resolve().parent / LOCK_DIRNAME for child in child_dirs}
    child_paths = check_prepared_sweep_outputs(
        sweep_dir,
        root_type=RootConfig,
        command=TRAIN,
        replay=replay,
        reserved=(*leaves, sweep_dir / LOCK_DIRNAME, *lock_dirs),
    )
    return reserved.union(child_paths)


def _render_sweep_dir(
    composed: Mapping[str, Any], *, context: TemplateContext, cwd: Path | None
) -> tuple[Path, str]:
    """The sweep directory (absolute) and its rendering relative to ``output_root``."""
    try:
        rendered = resolve(
            composed,
            command=SWEEP_DIR_COMMAND,
            project=SATI_PROJECT,
            context=context,
            cwd=cwd,
            allow_sweep_block=True,
        )
    except ValidationError as exc:
        raise SatiError(_format_validation_error(exc)) from None
    assert rendered.target is not None
    sweep_dir = rendered.target
    root = Path(rendered.config.output_root).resolve()  # type: ignore[attr-defined]
    try:
        rel = sweep_dir.relative_to(root).as_posix()
    except ValueError:
        rel = sweep_dir.as_posix()
    return sweep_dir, rel


def _refuse_group_axes_on_fork(selections: Mapping[str, str]) -> dict[str, Any]:
    raise SatiError(
        "--fork-from composes from the parent's snapshot with no search path, so "
        f"group axes ({', '.join(sorted(selections))}) cannot be recomposed; sweep "
        "paths inside the block instead (for example sweep.axes.training.lr=[...])"
    )


def plan_sweep_run(
    composed: Mapping[str, Any],
    *,
    source: ConfigSource | None,
    file_path: Path | None = None,
    overrides: Sequence[str] = (),
    extra_dirs: Sequence[Path | str] = (),
    cwd: Path | None = None,
    argv_text: str = "",
    context: TemplateContext | None = None,
    parent: Mapping[str, Any] | None = None,
) -> SweepSession:
    """Preview a sweep (every Honbu check, nothing written, no dataset I/O)."""
    try:
        sweep_block_of(composed, root_type=RootConfig)
    except Exception as exc:
        message = str(exc)
        if "requires a name" in message:
            raise SatiError(
                "an active sweep requires a name, which names its directory; pass "
                "sweep.name=<name>"
            ) from None
        raise
    _refuse_owned_overrides(overrides)

    ctx = context if context is not None else TemplateContext.now()
    sweep_dir, rel = _render_sweep_dir(composed, context=ctx, cwd=cwd)
    escaped_rel = rel.replace("{", "{{").replace("}", "}}")
    child_template = f"{escaped_rel}/{{runtime.config_id}}"
    base = _assign_child_template(deepcopy(dict(composed)), child_template)

    compose_child: Callable[[Mapping[str, str]], dict[str, Any]]
    compose_without: Callable[[str], dict[str, Any]]
    if source in ("default", "file", None):
        built_child, built_without = sweep_composers(
            SATI_PROJECT.compose_spec,
            file_path=file_path if source == "file" else None,
            overrides=overrides,
            extra_dirs=extra_dirs,
            cwd=cwd,
        )

        def compose_child(selections: Mapping[str, str]) -> dict[str, Any]:
            return _assign_child_template(built_child(selections), child_template)

        compose_without = built_without
    else:
        compose_child = _refuse_group_axes_on_fork

        def compose_without(group: str) -> dict[str, Any]:
            return {}

    kwargs: dict[str, Any] = {
        "command": TRAIN,
        "sweep_target": SWEEP_TARGET,
        "project": SATI_PROJECT,
        "context": ctx,
        "cwd": cwd,
        "overrides": tuple(overrides),
        "extra_dirs": tuple(extra_dirs),
        "compose_child": compose_child,
        "compose_without": compose_without,
        "argv_text": argv_text,
        "argv_prefix": list(COMMANDS_ARGV_PREFIX),
        "parent": dict(parent) if parent is not None else None,
        "reserved_outputs": lambda child: (
            sweep_dir / LOCK_DIRNAME,
            child.resolve().parent / LOCK_DIRNAME,
        ),
    }
    try:
        preview = preview_sweep(base, **kwargs)
    except ValidationError as exc:
        raise SatiError(_format_validation_error(exc)) from None
    assert preview.sweep_resolution is not None
    _validate_sweep_destinations(
        preview.sweep_dir,
        (c.run_dir for c in preview.children if c.run_dir is not None),
        config=preview.sweep_resolution.portable.model_dump(mode="json"),
    )
    work = _work_from_preview(preview, load_sweep_index(preview.sweep_dir))
    return SweepSession(
        sweep_dir=preview.sweep_dir,
        preview=preview,
        work=work,
        base=base,
        prepare_kwargs=kwargs,
    )


def _work_from_preview(preview: SweepPreview, index: Mapping[str, Any] | None) -> SweepWork:
    active_before = {
        repr(entry.get("gate"))
        for entry in (index or {}).get("children", ())
        if entry.get("in_definition", True)
    }
    retired_before = {
        repr(entry.get("gate"))
        for entry in (index or {}).get("children", ())
        if not entry.get("in_definition", True)
    }
    new = preview.of("new")
    existing = preview.of("existing")
    newly_retired = tuple(
        c for c in preview.of("retired") if repr(c.gate_value) in active_before
    )
    restored = tuple(c for c in existing if repr(c.gate_value) in retired_before)
    fits = (*new, *(c for c in existing if c.state != "completed"))
    definition_changed = index is None or index.get("sweep_hash") != preview.sweep_hash
    return SweepWork(
        new=new,
        newly_retired=newly_retired,
        restored=restored,
        definition_changed=definition_changed,
        fits=tuple(fits),
    )


def session_from_sweep_dir(sweep_dir: Path) -> SweepSession:
    """Continue a prepared sweep from its directory, without recomposing anything."""
    status = scan_sweep(sweep_dir)
    validate_prepared_sweep_destinations(sweep_dir, (c.run_dir for c in status.children))
    fits = tuple(child for child in status.current if child.state != "completed")
    return SweepSession(
        sweep_dir=Path(sweep_dir),
        preview=None,
        work=SweepWork(fits=fits),
        status=status,
    )


def _product_cache_key(probe: RootConfig) -> str:
    return canonical_json(
        {
            "source": probe.data.source.model_dump(mode="json"),
            "prepared": probe.data.prepared.model_dump(mode="json"),
            "slicing": probe.slicing.model_dump(mode="json"),
            "prepared_cache_root": str(probe.prepared_cache_root),
        }
    )


def validate_sweep_prepared_products(session: SweepSession) -> int:
    """Validate a compatible prepared product for every active non-skipped child.

    Caches checks by equivalent ``(data.source, data.prepared.uri, slicing,
    prepared_cache_root)`` inputs so seed-only / lr-only / model-only variants
    validate once. Returns the number of unique product checks performed.
    """
    if session.base is None or session.preview is None:
        return 0
    block = sweep_block_of(session.base, root_type=RootConfig)
    if block is None:
        return 0
    cwd: Path | None = session.prepare_kwargs.get("cwd")
    base_dir = (cwd or Path.cwd()).resolve()
    compose_child = session.prepare_kwargs.get("compose_child")
    compose_without = session.prepare_kwargs.get("compose_without")
    overrides = session.prepare_kwargs.get("overrides", ())
    plan = plan_sweep(
        block,
        root_type=RootConfig,
        composed=session.base,
        overrides=overrides,
        compose_spec=SATI_PROJECT.compose_spec,
        compose_without=compose_without,
    )
    skipped_indices = {c.index for c in session.preview.of("skipped")}
    composed_groups: dict[tuple[tuple[str, str], ...], dict[str, Any]] = {}
    verified_keys: set[str] = set()

    for coordinate in plan.coordinates:
        if coordinate.index in skipped_indices:
            continue
        if coordinate.selections and compose_child is not None:
            gkey = tuple(sorted(coordinate.selections.items()))
            if gkey not in composed_groups:
                composed_groups[gkey] = compose_child(coordinate.selections)
            parent_cfg = deepcopy(composed_groups[gkey])
        else:
            parent_cfg = deepcopy(session.base)
        child_cfg = child_configuration(parent_cfg, coordinate)
        probe = _validate_probe(child_cfg)
        _absolutize_probe_paths(probe, base_dir)
        cache_key = _product_cache_key(probe)
        if cache_key in verified_keys:
            continue
        try:
            populated, _, _ = pre_resolve_prepared_identity(
                child_cfg,
                command=TRAIN,
                cwd=base_dir,
                replay=False,
            )
            checked = _validate_probe(populated)
            _absolutize_probe_paths(checked, base_dir)
            data_yaml = locate_data_yaml(checked)
            check_prepared_gate(data_yaml, checked)
        except Exception as exc:
            raise SatiError(
                f"prepared product validation failed for child #{coordinate.index} "
                f"{dict(coordinate.values)}: {exc}"
            ) from None
        verified_keys.add(cache_key)
    return len(verified_keys)


def stage_sweep(session: SweepSession) -> Preparation | None:
    """Validate prepared products, then prepare children, index, and ``commands.txt``."""
    if session.base is None:
        status = scan_sweep(session.sweep_dir)
        validate_prepared_sweep_destinations(
            session.sweep_dir, (c.run_dir for c in status.children)
        )
        write_commands(
            session.sweep_dir,
            status.current,  # type: ignore[arg-type]
            argv_prefix=list(COMMANDS_ARGV_PREFIX),
        )
        return None
    assert session.preview is not None
    assert session.preview.sweep_resolution is not None
    _validate_sweep_destinations(
        session.preview.sweep_dir,
        (c.run_dir for c in session.preview.children if c.run_dir is not None),
        config=session.preview.sweep_resolution.portable.model_dump(mode="json"),
    )
    validate_sweep_prepared_products(session)
    try:
        return prepare_sweep(session.base, **session.prepare_kwargs)
    except ValidationError as exc:
        raise SatiError(_format_validation_error(exc)) from None


@dataclass(frozen=True)
class ChildrenRun:
    """One execution pass: Honbu's result plus children held by another process."""

    result: ExecutionResult
    #: Outstanding children whose run lock another process currently holds.
    busy: tuple[Any, ...] = ()


def run_children(
    sweep_dir: Path,
    *,
    runner: RunChild | None = None,
    only: Sequence[int | str] | None = None,
) -> ChildrenRun:
    """Run every outstanding child sequentially, skipping any locked child."""
    status = scan_sweep(sweep_dir)
    validate_prepared_sweep_destinations(sweep_dir, (c.run_dir for c in status.children))
    inner = runner if runner is not None else subprocess_runner(runner_argv_prefix())
    busy: list[Any] = []

    def guarded(child: Any) -> Any:
        if run_is_locked(child.run_dir):
            busy.append(child)
            return None
        return inner(child)

    result = execute_sweep(sweep_dir, guarded, only=only)
    busy_indices = {child.index for child in busy}
    if busy_indices:
        result = ExecutionResult(
            ran=tuple(c for c in result.ran if c.index not in busy_indices),
            skipped=result.skipped,
            missing=result.missing,
            failed=result.failed,
        )
    return ChildrenRun(result=result, busy=tuple(busy))


# --- presenting a plan -------------------------------------------------------


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return json.dumps(value, sort_keys=True, default=str)


def _rel(path: Path | None, base: Path) -> str:
    if path is None:
        return "-"
    try:
        return path.relative_to(base).as_posix() or "."
    except ValueError:
        return str(path)


def work_summary(work: SweepWork) -> str:
    """One line saying what is left, separating fits from membership bookkeeping."""
    if work.nothing_outstanding:
        return "nothing outstanding: every active child is complete"
    parts = [f"{len(work.fits)} fit(s) outstanding" if work.fits else "no fits outstanding"]
    if work.new:
        parts.append(f"{len(work.new)} new")
    if work.newly_retired:
        parts.append(f"{len(work.newly_retired)} to retire")
    if work.restored:
        parts.append(f"{len(work.restored)} restored")
    if work.definition_changed and not (work.new or work.newly_retired or work.restored):
        parts.append("sweep definition changed")
    return "; ".join(parts)


def plan_rows(session: SweepSession) -> tuple[list[str], list[list[str]]]:
    """Header and rows: index, axis values, ``config_id``, run directory, disposition."""
    if session.preview is not None:
        labels = [axis.label for axis in session.preview.axes]
        children: list[tuple[int, Mapping[str, Any], Any, Path | None, str]] = []
        for child in session.preview.children:
            status = child.disposition
            if child.state is not None:
                status = f"{status} ({child.state})"
            elif child.reason is not None:
                status = f"{status}: {child.reason}"
            children.append((child.index, child.values, child.gate_value, child.run_dir, status))
    else:
        assert session.status is not None
        labels = []
        for child in session.status.children:
            for label in child.values:
                if label not in labels:
                    labels.append(label)
        children = [
            (
                child.index,
                child.values,
                child.gate_value,
                child.run_dir,
                ("existing" if child.in_definition else "retired") + f" ({child.state})",
            )
            for child in session.status.children
        ]
    header = ["#", *labels, "config_id", "run_dir", "disposition"]
    rows = [
        [
            str(index),
            *(_cell(values.get(label)) for label in labels),
            _cell(gate),
            _rel(run_dir, session.sweep_dir),
            status,
        ]
        for index, values, gate, run_dir, status in children
    ]
    return header, rows


def format_plan(session: SweepSession) -> str:
    """The plan as plain text, headed by counts per disposition and the work left."""
    header, rows = plan_rows(session)
    counts: dict[str, int] = {}
    for row in rows:
        disposition = row[-1].split(" ", 1)[0].rstrip(":")
        counts[disposition] = counts.get(disposition, 0) + 1
    order = ("new", "existing", "retired", "skipped")
    tally = ", ".join(f"{counts[d]} {d}" for d in order if counts.get(d))
    sweep_id = (
        session.preview.sweep_id
        if session.preview is not None
        else (session.status.sweep_id if session.status is not None else "")
    )
    lines = [
        f"sweep {sweep_id} -> {session.sweep_dir}",
        f"{len(rows)} children: {tally}",
        work_summary(session.work),
    ]
    if session.preview is not None:
        lines.append(
            "deferred to staging: " + ", ".join(DEFERRED_STAGING_CHECKS)
        )
    lines.append("")
    widths = [max(len(r[c]) for r in (header, *rows)) for c in range(len(header))]
    for row in (header, *rows):
        cells = [cell.ljust(width) for cell, width in zip(row[:-1], widths)]
        lines.append("  ".join([*cells, row[-1]]).rstrip())
    return "\n".join(lines)


def plan_payload(session: SweepSession) -> dict[str, Any]:
    """The plan as a JSON-ready mapping (``sati inspect config --format json``)."""
    preview = session.preview
    payload: dict[str, Any] = {
        "sweep_dir": str(session.sweep_dir),
        "deferred_checks": list(DEFERRED_STAGING_CHECKS) if preview is not None else [],
        "work": {
            "summary": work_summary(session.work),
            "fits_outstanding": len(session.work.fits),
            "new": len(session.work.new),
            "newly_retired": len(session.work.newly_retired),
            "restored": len(session.work.restored),
            "definition_changed": session.work.definition_changed,
            "nothing_outstanding": session.work.nothing_outstanding,
        },
    }
    if preview is not None:
        payload.update(
            {
                "sweep_id": preview.sweep_id,
                "sweep_hash": preview.sweep_hash,
                "gate": preview.gate,
                "axes": [
                    {
                        "label": axis.label,
                        "kind": axis.kind,
                        "paths": list(axis.paths),
                        "values": [option.value for option in axis.options],
                    }
                    for axis in preview.axes
                ],
                "children": [
                    {
                        "index": child.index,
                        "values": dict(child.values),
                        "config_id": child.gate_value,
                        "run_dir": str(child.run_dir) if child.run_dir is not None else None,
                        "disposition": child.disposition,
                        "state": child.state,
                        "reason": child.reason,
                    }
                    for child in preview.children
                ],
                "warnings": list(preview.warnings),
            }
        )
    return payload

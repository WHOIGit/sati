"""Thin Honbu config-loading adapters plus SATI's pre-resolve prepared-identity seam.

All Hydra composition, validation, pure hashing, templating, and path
resolution are delegated to :mod:`honbu.flow`. SATI adds only the narrow
pre-resolve seam required by ``prepare`` (and by ``train``/``eval`` when
``data.prepared.uri`` is omitted) so ``prepare_outputs.dir_template``
(``"{data.prepared.prepared_dataset_id}"``) can target and verify-reuse
``<prepared_cache_root>/<prepared_dataset_id>`` before opening a run.
Read-only inspection (``for_inspection=True``) never invokes this seam.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from honbu.core.markers import WILDCARD, ResolvedOnlyMarker, marked_field_paths
from honbu.errors import HonbuError, RefusalError
from honbu.flow import (
    CommandSpec,
    LoadedConfig,
    Manifest,
    Resolution,
    load_config,
    resolve as honbu_resolve,
)
from honbu.flow.compose import ConfigSource
from pydantic import ValidationError

from sati.config_schemas import CommandName, RootConfig, SlicingConfig
from sati.errors import SatiError
from sati.hashing import prepared_dataset_id
from sati.io import IngestedDataset
from sati.project import COMMAND_REGISTRY, PREPARE, SATI_PROJECT

PREPARED_REQUIRED_FILES = (
    Path("manifests/_metadata.json"),
    Path("manifests/fullframes.parquet"),
    Path("manifests/annotations.parquet"),
    Path("manifests/slices.parquet"),
    Path("manifests/slice_annotations.parquet"),
    Path("yolo/data.yaml"),
    Path("config/resolved.yaml"),
)


@dataclass(frozen=True)
class PreparedIdentity:
    """Dataset identities computed or read during pre-resolve."""

    dataset: IngestedDataset | None = None
    dataset_hash: str | None = None
    dataset_source: dict[str, Any] | None = None
    prepared_dataset_hash: str | None = None
    prepared_dataset_source: dict[str, Any] | None = None
    prepared_dataset_id: str | None = None
    class_map: dict[int, str] | None = None


def packaged_defaults_dir() -> Path:
    """Return the real filesystem directory of packaged SATI config defaults."""
    traversable = files("sati") / "config_defaults"
    path = Path(str(traversable))
    if not path.is_dir():
        raise SatiError(
            "packaged config defaults are not a real directory; "
            "SATI does not support zip-imported installs"
        )
    return path


def _authored(composed: Mapping[str, Any], dotted: str) -> bool:
    current: Any = composed
    for segment in dotted.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return False
        current = current[segment]
    return current is not None


def _authored_values_at(
    node: Any, path: Sequence[str], prefix: tuple[str, ...] = ()
) -> list[tuple[str, Any]]:
    if not path:
        return []
    head, *rest = path
    found: list[tuple[str, Any]] = []
    if head == WILDCARD:
        if isinstance(node, Mapping):
            for key, child in node.items():
                found.extend(_authored_values_at(child, rest, (*prefix, str(key))))
        elif isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                found.extend(_authored_values_at(child, rest, (*prefix, str(index))))
        return found
    if not isinstance(node, Mapping) or head not in node:
        return []
    value = node[head]
    here = (*prefix, head)
    if not rest:
        if value is not None:
            found.append((".".join(here), value))
        return found
    return _authored_values_at(value, rest, here)


def check_authored_invariants(composed: Mapping[str, Any], command: CommandSpec) -> None:
    """Enforce Honbu's authored-config guards prior to pre-resolve injection."""
    offenders: list[str] = []
    for path in marked_field_paths(RootConfig, ResolvedOnlyMarker):
        for dotted_path, _ in _authored_values_at(composed, path):
            offenders.append(dotted_path)
    if offenders:
        listed = ", ".join(sorted(offenders))
        raise RefusalError(
            f"resolved-only field(s) may not be authored: {listed}. "
            "Resolution populates these fields; omit them or pass --resolved "
            "when replaying a persisted resolved configuration."
        )
    if command.target is not None:
        spec = command.target
        if _authored(composed, spec.resolved) and _authored(composed, spec.template):
            raise RefusalError(
                f"{spec.resolved} and {spec.template} are both authored; supply one or "
                "the other. (A replayed resolved configuration legitimately carries "
                "both, and is exempt.)"
            )


def _format_validation_error(exc: ValidationError) -> str:
    """Format a Pydantic ``ValidationError`` into a concise user-facing refusal message."""
    lines: list[str] = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = str(err.get("msg", ""))
        lines.append(f"  {loc}: {msg}" if loc else f"  {msg}")
    if not lines:
        return str(exc)
    return "invalid configuration:\n" + "\n".join(lines)


def _validate_probe(mapping: Mapping[str, Any]) -> RootConfig:
    """Validate a composed mapping as ``RootConfig``, raising ``RefusalError`` on schema errors."""
    try:
        return RootConfig.model_validate(dict(mapping))
    except ValidationError as exc:
        raise RefusalError(_format_validation_error(exc)) from None


def _absolutize_probe_paths(probe: RootConfig, base: Path) -> None:
    for attr in ("uri", "split_file", "image_root"):
        value = getattr(probe.data.source, attr)
        if value is not None and not value.is_absolute():
            setattr(probe.data.source, attr, (base / value).resolve())
    if probe.data.prepared.uri is not None and not probe.data.prepared.uri.is_absolute():
        probe.data.prepared.uri = (base / probe.data.prepared.uri).resolve()
    if not probe.prepared_cache_root.is_absolute():
        probe.prepared_cache_root = (base / probe.prepared_cache_root).resolve()


def pre_resolve_prepared_identity(
    composed: Mapping[str, Any],
    *,
    command: CommandSpec,
    cwd: Path | None = None,
    replay: bool = False,
    slicing_override: SlicingConfig | None = None,
) -> tuple[dict[str, Any], PreparedIdentity, bool]:
    """Pre-resolve logical/prepared dataset identities outside pure Honbu ``resolve()``.

    Returns ``(resolve_mapping, prepared_identity, injected)``. When ``injected``
    is ``True``, ``resolve_mapping`` carries populated ``data.prepared.*`` fields
    (while the caller's ``composed`` mapping stays untouched for
    ``config/composed.yaml``). When ``slicing_override`` is provided and
    ``data.prepared.uri`` is omitted, the prepared identity and cache target are
    derived from ``slicing_override`` (e.g. a checkpoint's trained slicing) while
    preserving ``resolve_mapping["slicing"]`` at its runtime value.
    """
    base = (cwd or Path.cwd()).resolve()
    prepared = {}
    if replay:
        section = composed.get("data")
        if isinstance(section, Mapping) and isinstance(section.get("prepared"), Mapping):
            prepared = section["prepared"]
    # A pure planner may stage a training bundle before the dataset is available.
    # Resolve the missing product once at worker startup from the child's final inputs.
    if replay and (command.slug != "train" or prepared.get("uri") is not None):
        return (
            dict(composed),
            PreparedIdentity(
                dataset_hash=prepared.get("dataset_hash"),
                prepared_dataset_hash=prepared.get("prepared_dataset_hash"),
                prepared_dataset_id=prepared.get("prepared_dataset_id"),
            ),
            False,
        )

    if not replay:
        check_authored_invariants(composed, command)

    if command.slug not in {"prepare", "train", "eval"}:
        return dict(composed), PreparedIdentity(), False

    probe = _validate_probe(composed)
    _absolutize_probe_paths(probe, base)

    if command.slug == "prepare":
        from sati.dataset_identity import dataset_identity_sources, load_source_dataset

        dataset = load_source_dataset(probe)
        (
            logical_hash,
            logical_source,
            prepared_hash,
            prepared_source,
            prepared_id,
        ) = dataset_identity_sources(dataset, probe)
        populated = deepcopy(dict(composed))
        prepared_section = populated.setdefault("data", {}).setdefault("prepared", {})
        prepared_section["dataset_hash"] = logical_hash
        prepared_section["prepared_dataset_hash"] = prepared_hash
        prepared_section["prepared_dataset_id"] = prepared_id
        return (
            populated,
            PreparedIdentity(
                dataset=dataset,
                dataset_hash=logical_hash,
                dataset_source=logical_source,
                prepared_dataset_hash=prepared_hash,
                prepared_dataset_source=prepared_source,
                prepared_dataset_id=prepared_id,
                class_map=dict(dataset.class_map),
            ),
            True,
        )

    # train / eval
    if probe.data.prepared.uri is not None:
        manifests_dir = probe.data.prepared.uri / "manifests"
        if not (manifests_dir / "_metadata.json").is_file():
            return dict(composed), PreparedIdentity(), False
        from sati.manifests import read_metadata_sidecar

        metadata = read_metadata_sidecar(manifests_dir)
        logical_entry = metadata.hashes.get("dataset_hash")
        prepared_entry = metadata.hashes.get("prepared_dataset_hash")
        logical_hash = logical_entry.value if logical_entry is not None else None
        prepared_hash = prepared_entry.value if prepared_entry is not None else None
        prepared_id = prepared_dataset_id(prepared_hash) if prepared_hash is not None else None
        if logical_hash is None and prepared_hash is None:
            return dict(composed), PreparedIdentity(), False
        populated = deepcopy(dict(composed))
        prepared_section = populated.setdefault("data", {}).setdefault("prepared", {})
        if logical_hash is not None:
            prepared_section["dataset_hash"] = logical_hash
        if prepared_hash is not None:
            prepared_section["prepared_dataset_hash"] = prepared_hash
        if prepared_id is not None:
            prepared_section["prepared_dataset_id"] = prepared_id
        class_map = {int(k): v for k, v in metadata.class_mapping.items()}
        return (
            populated,
            PreparedIdentity(
                dataset_hash=logical_hash,
                dataset_source=logical_entry.source if logical_entry is not None else None,
                prepared_dataset_hash=prepared_hash,
                prepared_dataset_source=prepared_entry.source if prepared_entry is not None else None,
                prepared_dataset_id=prepared_id,
                class_map=class_map,
            ),
            True,
        )

    # train / eval with data.prepared.uri omitted: compute from raw source
    from sati.dataset_identity import dataset_identity_sources, load_source_dataset

    dataset = load_source_dataset(probe)
    probe_for_identity = (
        probe.model_copy(update={"slicing": slicing_override})
        if slicing_override is not None
        else probe
    )
    (
        logical_hash,
        logical_source,
        prepared_hash,
        prepared_source,
        prepared_id,
    ) = dataset_identity_sources(dataset, probe_for_identity)
    populated = deepcopy(dict(composed))
    prepared_section = populated.setdefault("data", {}).setdefault("prepared", {})
    computed = {
        "dataset_hash": logical_hash,
        "prepared_dataset_hash": prepared_hash,
        "prepared_dataset_id": prepared_id,
    }
    for key, value in computed.items():
        if replay and prepared_section.get(key) not in (None, value):
            raise RefusalError(f"training replay disagrees with recorded {key}")
    prepared_section.update(computed)
    prepare_mapping = populated
    if slicing_override is not None:
        prepare_mapping = deepcopy(populated)
        prepare_mapping["slicing"] = slicing_override.model_dump(mode="json")
    prepare_res = honbu_resolve(
        prepare_mapping,
        command=PREPARE,
        project=SATI_PROJECT,
        cwd=base,
        replay=True,
    )
    if prepare_res.target is not None:
        prepared_section["uri"] = str(prepare_res.target)
    return (
        populated,
        PreparedIdentity(
            dataset=dataset,
            dataset_hash=logical_hash,
            dataset_source=logical_source,
            prepared_dataset_hash=prepared_hash,
            prepared_dataset_source=prepared_source,
            prepared_dataset_id=prepared_id,
            class_map=dict(dataset.class_map),
        ),
        True,
    )


def prepared_product_reusable(target: Path, expected_prepared_hash: str | None) -> bool:
    """Verify an existing prepared dataset directory is completed and matches hashes.

    Reads Honbu's ``manifest.json`` (requiring ``state == "completed"`` and a
    matching ``prepared_dataset_hash``) and checks that required manifest,
    YOLO, and resolved-config files exist on disk.
    """
    if expected_prepared_hash is None:
        return False
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = Manifest.load(target)
    except (HonbuError, OSError, ValueError):
        return False
    if manifest.state != "completed":
        return False
    recorded = (manifest.data.get("hashes") or {}).get("prepared_dataset_hash")
    recorded_value = recorded.get("value") if isinstance(recorded, Mapping) else None
    if recorded_value != expected_prepared_hash:
        return False
    return all((target / rel).is_file() for rel in PREPARED_REQUIRED_FILES)


def training_replay_mapping(loaded: LoadedConfig, reference: Path | str | None) -> dict[str, Any]:
    """Rebase the active output tree when a bundled training run is replayed."""
    if not loaded.replay or loaded.prior_run is None or reference is None:
        return loaded.composed
    ref = Path(reference).resolve()
    target = loaded.prior_run
    if ref.is_file() and not ref.is_relative_to(target / "config"):
        return loaded.composed  # A loose worker YAML retains its configured target.
    mapping = deepcopy(loaded.composed)
    block = mapping.get("training_outputs")
    if not isinstance(block, dict) or not block.get("dir") or not mapping.get("output_root"):
        return mapping
    old = Path(block["dir"])
    root = Path(mapping["output_root"])
    old_target = (root / old).resolve()
    if old_target == target:
        return mapping
    for leaf in block.values():
        if isinstance(leaf, dict) and leaf.get("dir"):
            path = Path(leaf["dir"])
            if path.is_absolute() and path.is_relative_to(old_target):
                leaf["dir"] = str(target / path.relative_to(old_target))
    block["dir"] = str(target)
    if not target.is_relative_to(root.resolve()):
        # Limit resumed step cleanup to this run when it has left the original root.
        mapping["output_root"] = str(target)
    return mapping


def resolve_sati_config(
    *,
    command: CommandSpec,
    source: ConfigSource = "default",
    reference: Path | str | None = None,
    overrides: Sequence[str] = (),
    extra_dirs: Sequence[Path | str] = (),
    cwd: Path | None = None,
    existing_target: Path | None = None,
    for_inspection: bool = False,
) -> tuple[LoadedConfig, Resolution, PreparedIdentity]:
    """Load, optionally pre-resolve prepared identity, and resolve via Honbu."""
    loaded = load_config(
        source,
        reference,
        overrides=overrides,
        extra_dirs=extra_dirs,
        project=SATI_PROJECT,
        command=command,
        cwd=cwd,
    )
    mapping = training_replay_mapping(loaded, reference) if command.slug == "train" else loaded.composed
    if (
        not for_inspection
        and command.mode == "produce"
        and command.slug in {"prepare", "train", "eval"}
    ):
        resolve_mapping, identity, injected = pre_resolve_prepared_identity(
            mapping,
            command=command,
            cwd=cwd,
            replay=loaded.replay,
        )
        res = honbu_resolve(
            resolve_mapping,
            command=command,
            project=SATI_PROJECT,
            cwd=cwd,
            existing_target=existing_target,
            replay=loaded.replay or injected,
            overrides=loaded.overrides,
        )
        return loaded, res, identity

    res = honbu_resolve(
        mapping,
        command=command,
        project=SATI_PROJECT,
        cwd=cwd,
        existing_target=existing_target,
        replay=loaded.replay,
        overrides=loaded.overrides,
    )
    return loaded, res, PreparedIdentity()


def resolve_configuration(
    overrides: Sequence[str] = (),
    *,
    command: CommandName = "train",
    config_dirs: Sequence[Path | str] = (),
    config_file: Path | str | None = None,
    resolved: Path | str | None = None,
    fork_from: Path | str | None = None,
    base_dir: Path | None = None,
    for_inspection: bool = False,
) -> tuple[LoadedConfig, Resolution, PreparedIdentity]:
    """Convenience wrapper mapping source flags onto :func:`resolve_sati_config`."""
    from honbu.cli import select_config_source

    cmd_spec = COMMAND_REGISTRY.get(command)
    source, reference = select_config_source(
        config=config_file,
        resolved=resolved,
        fork_from=fork_from,
        accepted=cmd_spec.config_sources,
    )
    assert source is not None
    return resolve_sati_config(
        command=cmd_spec,
        source=source,
        reference=reference,
        overrides=overrides,
        extra_dirs=config_dirs,
        cwd=base_dir,
        for_inspection=for_inspection,
    )


def compose_and_resolve(
    overrides: Sequence[str] = (),
    *,
    command: CommandName = "infer",
    config_dirs: Sequence[Path | str] = (),
    config_file: Path | str | None = None,
    resolved: Path | str | None = None,
    fork_from: Path | str | None = None,
    base_dir: Path | None = None,
    run_id: str | None = None,
    for_inspection: bool = False,
) -> RootConfig:
    """Compose, validate, and resolve via Honbu, returning the absolute ``RootConfig``."""
    extra = list(overrides)
    if run_id is not None:
        extra.append(f"runtime.run_id={run_id}")
    _, res, _ = resolve_configuration(
        extra,
        command=command,
        config_dirs=config_dirs,
        config_file=config_file,
        resolved=resolved,
        fork_from=fork_from,
        base_dir=base_dir,
        for_inspection=for_inspection,
    )
    return res.config

"""Versioned canonical identity and compatibility hashes declared via Honbu.

All hash sources serialize through Honbu's frozen canonical JSON encoder
(``sha256:`` prefix) and rely on Honbu field markers (``PortablePath``,
``DIRECTIVE``, ``DERIVED``, ``TEMPLATED``) for structural exclusion.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from honbu import (
    ByteHash,
    FannedHash,
    FieldHash,
    HashRegistry,
    SourceHash,
    project_fields,
)
from honbu.core.canonical import (
    canonical_bytes,
    canonical_text,
    file_digest,
    hash_source as honbu_hash_source,
    sha256_bytes,
)
from honbu.core.identifiers import deterministic_id, fresh_seed

from sati.config_schemas import (
    AutoLevelPolicyConfig,
    CommandName,
    ModelConfig,
    RecombinationConfig,
    RootConfig,
    SlicingConfig,
    StartThenGeometricLevelPolicyConfig,
)
from sati.tiling import MERGE_STRATEGY_VERSIONS, merge_strategy

# Source versions (`version` field inside each non-config hash source).
# `config_hash` intentionally carries no version token (its identity is content).
DATASET_HASH_VERSION = "3"
PREPARED_DATASET_HASH_VERSION = "2"
TARGET_SCHEMA_HASH_VERSION = "2"
CLASS_MAPPING_HASH_VERSION = "2"
MODEL_CONFIG_HASH_VERSION = "3"
PREPROCESSING_HASH_VERSION = "4"
# Bumped to "5": prefer_whole_boxes and drop_tile_edge_boxes are now hashed
# unconditionally rather than omitted when False.
RECOMBINATION_HASH_VERSION = "5"
CHECKPOINT_HASH_VERSION = "1"
MODEL_HASH_VERSION = "2"
STRETCH_POLICY = "stretch-to-nominal-sharp-source/v2"


def canonical_json(obj: Any) -> str:
    """Serialize a canonical JSON string via Honbu's frozen canonical encoder."""
    return canonical_text(obj)


def sha256_of(canonical: str) -> str:
    return sha256_bytes(canonical.encode("utf-8"))


def hash_source(source: Mapping[str, Any]) -> str:
    return honbu_hash_source(source)


def file_hash(path: Path | str) -> str:
    return file_digest(Path(path))


def checkpoint_hash(path: Path | str) -> str:
    return file_hash(path)


def model_hash(path: Path | str) -> str:
    return hash_source(model_hash_full_source(path))


def model_hash_full_source(path: Path | str) -> dict[str, Any]:
    """Portable identity over a file or a sorted tree of relative file paths.

    Root names, timestamps, permissions, and empty directories are excluded.
    File contents are streamed by ``file_hash`` before canonical aggregation.
    """
    root = Path(path)
    if not root.is_dir():
        return {"version": MODEL_HASH_VERSION, "kind": "file", "byte_hash": file_hash(root)}
    files = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    return {
        "version": MODEL_HASH_VERSION,
        "kind": "directory",
        "files": [
            {"path": p.relative_to(root).as_posix(), "byte_hash": file_hash(p)}
            for p in files
        ],
    }


def fresh_run_id() -> str:
    return deterministic_id("seed", fresh_seed())


def config_id(config_digest: str) -> str:
    """Two-word deterministic config ID matching Honbu's ``{runtime.config_hash:coolname}``."""
    return deterministic_id("value", config_digest)


def prepared_dataset_id(prepared_digest: str) -> str:
    return deterministic_id("prepared_dataset_hash", prepared_digest)


# NOTE: `rendering` is intentionally absent from every entry below AND marked
# `DIRECTIVE` on `RootConfig`: rendering is downstream observation and cannot
# change detections, metrics, or result rows. Guarded by test.
#
# NOTE: `prediction` is intentionally absent from every entry below AND marked
# `DIRECTIVE` on `RootConfig` (deliberate deferred decision from
# `expose-backend-nms-params`). Values remain recorded in `config/resolved.yaml`.
# Guarded by test.
#
# NOTE: `experiment` is omitted here (and `experiment.name` is `DIRECTIVE`),
# and `training.device` is `DIRECTIVE`, so neither enters `config_hash`.
ACTIVE_BLOCKS: dict[CommandName, tuple[str, ...]] = {
    "prepare": ("task", "runtime", "data", "slicing"),
    "convert": ("task", "runtime", "data"),
    "train": ("task", "runtime", "data", "slicing", "model", "training"),
    "eval": (
        "task",
        "runtime",
        "data",
        "slicing",
        "recombination",
        "evaluation",
        "results",
    ),
    "infer": ("task", "runtime", "slicing", "recombination", "results"),
    "export": ("task", "runtime"),
}

# Retained alias for unhashed-block guard tests.
_ACTIVE_BLOCKS = ACTIVE_BLOCKS

CONFIG_HASH_SPEC = FieldHash(
    name="config_hash",
    include=ACTIVE_BLOCKS,
    version=None,
)


def config_hash_source(cfg: RootConfig, command: CommandName) -> dict[str, Any]:
    """Bare, command-aware projection of the config's pure behavioral fields.

    Delegates directly to Honbu's :func:`project_fields` over
    :data:`CONFIG_HASH_SPEC`, stripping ``PortablePath``, ``DIRECTIVE``,
    ``DERIVED``, and ``TEMPLATED`` fields automatically.
    """
    return project_fields(CONFIG_HASH_SPEC, {"config": cfg, "command": command})


def config_hash_full_source(cfg: RootConfig, command: CommandName) -> dict[str, Any]:
    return config_hash_source(cfg, command)


def config_hash(cfg: RootConfig, command: CommandName) -> str:
    return hash_source(config_hash_source(cfg, command))


def target_schema_hash_full_source(cfg: RootConfig) -> dict[str, Any]:
    return {
        "version": TARGET_SCHEMA_HASH_VERSION,
        "task": {"type": cfg.task.type},
        "target": {
            "structure": "class_id+bbox",
            "bbox_dtype": "float64",
            "box_format": "xyxy",
            "box_bounds": "half_open",
            "origin": "top_left",
        },
    }


def target_schema_hash(cfg: RootConfig) -> str:
    return hash_source(target_schema_hash_full_source(cfg))


def class_mapping_hash_full_source(class_mapping: Mapping[int, str]) -> dict[str, Any]:
    return {
        "version": CLASS_MAPPING_HASH_VERSION,
        "classes": [
            {"index": int(index), "name": str(name)}
            for index, name in class_mapping.items()
        ],
    }


def class_mapping_hash(class_mapping: Mapping[int, str]) -> str:
    return hash_source(class_mapping_hash_full_source(class_mapping))


def model_config_hash_full_source(model: ModelConfig) -> dict[str, Any]:
    return {
        "version": MODEL_CONFIG_HASH_VERSION,
        "model": {
            "architecture": model.architecture.model_dump(mode="json"),
            "input_shape": [model.imgsz, model.imgsz],
            "num_classes": model.num_classes,
        },
    }


def model_config_hash(model: ModelConfig) -> str:
    return hash_source(model_config_hash_full_source(model))


def level_policy_hash_source(slicing: SlicingConfig) -> dict[str, Any]:
    policy = slicing.level_policy
    if isinstance(policy, AutoLevelPolicyConfig):
        return {"kind": "auto", "downsample_factor": policy.downsample_factor}
    if isinstance(policy, StartThenGeometricLevelPolicyConfig):
        return {
            "kind": "start_then_geometric",
            "start_scale": policy.start_scale,
            "subsequent_downsample_factor": policy.subsequent_downsample_factor,
            "stop_when_long_side_lte_nominal": policy.stop_when_long_side_lte_nominal,
        }
    raise TypeError(f"unsupported level policy: {policy!r}")


def preprocessing_hash_full_source(
    slicing: SlicingConfig,
    level_stack_wh: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    return {
        "version": PREPROCESSING_HASH_VERSION,
        "nominal_slice_size": slicing.nominal_slice_size,
        "overlap_ratio": slicing.overlap_ratio,
        "level_policy": level_policy_hash_source(slicing),
        "max_levels": slicing.max_levels,
        "stretch_policy": STRETCH_POLICY,
        "image_format": slicing.image_format,
        "level_stack": (
            None
            if level_stack_wh is None
            else [{"w": width, "h": height} for width, height in level_stack_wh]
        ),
    }


def preprocessing_hash(
    slicing: SlicingConfig,
    level_stack_wh: list[tuple[int, int]] | None = None,
) -> str:
    return hash_source(preprocessing_hash_full_source(slicing, level_stack_wh))


def recombination_hash_full_source(
    recombination: RecombinationConfig,
    scope: Literal["level_merge", "final_merge"],
    *,
    strategy_name: str | None = None,
    strategy_version: int | None = None,
) -> dict[str, Any]:
    """Scope-aware source: within-level params on ``level_merge``, both on ``final_merge``.

    ``prefer_whole_boxes`` (both scopes) and ``drop_tile_edge_boxes``
    (``final_merge`` only) are hashed unconditionally.
    """
    if strategy_name is None:
        strategy_name, resolved_version = merge_strategy(recombination)
        if strategy_version is None:
            strategy_version = resolved_version
    elif strategy_version is None:
        strategy_version = MERGE_STRATEGY_VERSIONS[strategy_name]
    params: dict[str, Any] = {
        "confidence_threshold": recombination.confidence_threshold,
        "class_agnostic": recombination.class_agnostic,
        "match_metric": recombination.match_metric,
        "max_merge_growth": recombination.max_merge_growth,
        "within_level_threshold": recombination.within_level_threshold,
        "prefer_whole_boxes": recombination.prefer_whole_boxes,
    }
    if scope == "final_merge":
        params["cross_level_threshold"] = recombination.cross_level_threshold
        params["drop_tile_edge_boxes"] = recombination.drop_tile_edge_boxes
    return {
        "version": RECOMBINATION_HASH_VERSION,
        "strategy": strategy_name,
        "strategy_version": strategy_version,
        "scope": scope,
        "params": params,
    }


def recombination_hash(
    recombination: RecombinationConfig,
    scope: Literal["level_merge", "final_merge"],
    *,
    strategy_name: str | None = None,
    strategy_version: int | None = None,
) -> str:
    return hash_source(
        recombination_hash_full_source(
            recombination,
            scope,
            strategy_name=strategy_name,
            strategy_version=strategy_version,
        )
    )


def dataset_hash_full_source(
    fullframes: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    class_mapping: Mapping[int, str],
) -> dict[str, Any]:
    """Logical full-frame/annotation identity; no pixels or slice artifacts."""
    canonical_frames = [
        {
            "fullframe_id": row["fullframe_id"],
            "source_identity": Path(row["source_uri"]).name,
            "dataset_split": row["dataset_split"],
            "fullres_wh": list(row["fullres_wh"]),
            "color_mode": row["color_mode"],
        }
        for row in sorted(fullframes, key=lambda item: item["fullframe_id"])
    ]
    canonical_annotations = [
        {
            "fullframe_id": row["fullframe_id"],
            "ann_id": int(row["ann_id"]),
            "class_id": int(row["class_id"]),
            "bbox_xyxy": list(row["bbox_xyxy"]),
        }
        for row in sorted(
            annotations,
            key=lambda item: (item["fullframe_id"], int(item["ann_id"])),
        )
    ]
    return {
        "version": DATASET_HASH_VERSION,
        "fullframes": canonical_frames,
        "annotations": canonical_annotations,
        "class_indices": sorted(int(k) for k in class_mapping),
    }


def dataset_hash(
    fullframes: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    class_mapping: Mapping[int, str],
) -> str:
    return hash_source(dataset_hash_full_source(fullframes, annotations, class_mapping))


def prepared_dataset_hash_full_source(
    logical_dataset_hash: str,
    slicing: SlicingConfig,
) -> dict[str, Any]:
    return {
        "version": PREPARED_DATASET_HASH_VERSION,
        "dataset_hash": logical_dataset_hash,
        "preprocessing": preprocessing_hash_full_source(slicing),
        "target_gates": {
            "min_area_ratio": slicing.min_area_ratio,
            "size_gate_px": slicing.size_gate_px,
        },
        "materialization_schema_version": 2,
        "mode": "materialized_yolo",
    }


def prepared_dataset_hash(logical_dataset_hash: str, slicing: SlicingConfig) -> str:
    return hash_source(prepared_dataset_hash_full_source(logical_dataset_hash, slicing))


# --------------------------------------------------------------------------- #
# Honbu HashRegistry builders
# --------------------------------------------------------------------------- #


def _build_dataset_hash(ctx: Mapping[str, Any]) -> dict[str, Any] | None:
    if "dataset_source" in ctx and ctx["dataset_source"] is not None:
        return dict(ctx["dataset_source"])
    if "fullframes" in ctx and "annotations" in ctx and "class_mapping" in ctx:
        return dataset_hash_full_source(
            ctx["fullframes"],
            ctx["annotations"],
            ctx["class_mapping"],
        )
    return None


def _build_prepared_dataset_hash(ctx: Mapping[str, Any]) -> dict[str, Any] | None:
    if "prepared_dataset_source" in ctx and ctx["prepared_dataset_source"] is not None:
        return dict(ctx["prepared_dataset_source"])
    if "dataset_hash" in ctx and ctx["dataset_hash"] is not None:
        return prepared_dataset_hash_full_source(ctx["dataset_hash"], ctx["config"].slicing)
    return None


def _build_class_mapping_hash(ctx: Mapping[str, Any]) -> dict[str, Any] | None:
    mapping = ctx.get("class_mapping")
    if mapping is None:
        return None
    normalized = {int(k): str(v) for k, v in mapping.items()}
    return class_mapping_hash_full_source(normalized)


def _locate_init_checkpoint(ctx: Mapping[str, Any]) -> Path | None:
    explicit = ctx.get("init_checkpoint")
    if explicit is not None:
        candidate = Path(explicit)
        return candidate if candidate.is_file() else None
    cfg: RootConfig = ctx["config"]
    if cfg.model.weights.source != "checkpoint" or cfg.model.weights.uri is None:
        return None
    candidate = Path(cfg.model.weights.uri)
    return candidate if candidate.is_file() else None


def _locate_checkpoint(ctx: Mapping[str, Any]) -> Path | None:
    path = ctx.get("checkpoint")
    if path is None:
        return None
    candidate = Path(path)
    return candidate if candidate.is_file() else None


def _build_model_hash(ctx: Mapping[str, Any]) -> dict[str, Any] | None:
    path = ctx.get("model")
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.exists():
        return None
    return model_hash_full_source(candidate)


HASH_REGISTRY = HashRegistry(
    [
        # Pure (reads_inputs=False)
        CONFIG_HASH_SPEC,
        SourceHash(
            name="target_schema_hash",
            build=lambda ctx: target_schema_hash_full_source(ctx["config"]),
            reads_inputs=False,
        ),
        SourceHash(
            name="model_config_hash",
            build=lambda ctx: model_config_hash_full_source(ctx["config"].model),
            reads_inputs=False,
        ),
        SourceHash(
            name="preprocessing_hash",
            build=lambda ctx: preprocessing_hash_full_source(
                ctx.get("trained_slicing") or ctx["config"].slicing
            ),
            reads_inputs=False,
        ),
        SourceHash(
            name="effective_preprocessing_hash",
            build=lambda ctx: preprocessing_hash_full_source(ctx["config"].slicing),
            reads_inputs=False,
        ),
        FannedHash(
            name="recombination_hash",
            build=lambda ctx: {
                "level_merge": recombination_hash_full_source(
                    ctx["config"].recombination, "level_merge"
                ),
                "final_merge": recombination_hash_full_source(
                    ctx["config"].recombination, "final_merge"
                ),
            },
            reads_inputs=False,
        ),
        # Input-reading (Wave 2, reads_inputs=True)
        SourceHash(
            name="dataset_hash",
            build=_build_dataset_hash,
            reads_inputs=True,
        ),
        SourceHash(
            name="prepared_dataset_hash",
            build=_build_prepared_dataset_hash,
            reads_inputs=True,
        ),
        SourceHash(
            name="class_mapping_hash",
            build=_build_class_mapping_hash,
            reads_inputs=True,
        ),
        ByteHash(
            name="init_checkpoint_hash",
            locate=_locate_init_checkpoint,
            provenance="file_bytes",
        ),
        ByteHash(
            name="checkpoint_hash",
            locate=_locate_checkpoint,
            provenance="file_bytes",
        ),
        SourceHash(
            name="model_hash",
            build=_build_model_hash,
            provenance="artifact_content",
            reads_inputs=True,
        ),
    ],
    root_type=RootConfig,
)

__all__ = [
    "ACTIVE_BLOCKS",
    "CHECKPOINT_HASH_VERSION",
    "CLASS_MAPPING_HASH_VERSION",
    "CONFIG_HASH_SPEC",
    "DATASET_HASH_VERSION",
    "HASH_REGISTRY",
    "MODEL_CONFIG_HASH_VERSION",
    "MODEL_HASH_VERSION",
    "PREPARED_DATASET_HASH_VERSION",
    "PREPROCESSING_HASH_VERSION",
    "RECOMBINATION_HASH_VERSION",
    "STRETCH_POLICY",
    "TARGET_SCHEMA_HASH_VERSION",
    "_ACTIVE_BLOCKS",
    "canonical_bytes",
    "canonical_json",
    "checkpoint_hash",
    "class_mapping_hash",
    "class_mapping_hash_full_source",
    "config_hash",
    "config_hash_full_source",
    "config_hash_source",
    "config_id",
    "dataset_hash",
    "dataset_hash_full_source",
    "deterministic_id",
    "file_hash",
    "fresh_run_id",
    "hash_source",
    "level_policy_hash_source",
    "model_config_hash",
    "model_config_hash_full_source",
    "model_hash",
    "model_hash_full_source",
    "prepared_dataset_hash",
    "prepared_dataset_hash_full_source",
    "prepared_dataset_id",
    "preprocessing_hash",
    "preprocessing_hash_full_source",
    "recombination_hash",
    "recombination_hash_full_source",
    "sha256_of",
    "target_schema_hash",
    "target_schema_hash_full_source",
]

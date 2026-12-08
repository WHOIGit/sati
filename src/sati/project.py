"""Passive Honbu project spine for SATI.

Declares :data:`SATI_PROJECT`, :data:`HASH_REGISTRY`, :data:`COMMAND_REGISTRY`,
:data:`AUGMENT_COMMAND_REGISTRY`, :data:`MATERIALIZATION_SCOPES`, and re-exports
:class:`SatiError`. All schema, identity, hash, and command path contracts are
validated at import time.
"""

from __future__ import annotations

from honbu.flow import (
    CommandRegistry,
    CommandSpec,
    ComposeSpec,
    ProjectSpec,
    StepSpec,
    TargetSpec,
)
from honbu.materialize import MaterializationScope

from sati.config_schemas import RootConfig
from sati.errors import SatiError
from sati.hashing import HASH_REGISTRY

SATI_PROJECT = ProjectSpec(
    root_type=RootConfig,
    compose_spec=ComposeSpec(
        packaged="sati.config_defaults",
        local="configs",
        config_name="config",
        group_paths={
            "model.ultralytics": "model",
            "training.yolo_augment": "augmentation",
        },
    ),
    hashes=HASH_REGISTRY,
    write_cli_txt=True,
)

PREPARE = CommandSpec(
    name=("prepare",),
    mode="produce",
    target=TargetSpec(
        template="prepare_outputs.dir_template",
        resolved="prepare_outputs.dir",
        root="prepared_cache_root",
    ),
    hashes=(
        "config_hash",
        "target_schema_hash",
        "preprocessing_hash",
        "dataset_hash",
        "prepared_dataset_hash",
        "class_mapping_hash",
    ),
    config_sources=("default", "file", "resolved"),
)

CONVERT = CommandSpec(
    name=("convert",),
    mode="produce",
    target=TargetSpec(
        template="prepare_outputs.dir_template",
        resolved="prepare_outputs.dir",
        root="output_root",
    ),
    hashes=(
        "config_hash",
        "dataset_hash",
        "class_mapping_hash",
    ),
    config_sources=("default", "file", "resolved"),
)

TRAIN = CommandSpec(
    name=("train",),
    mode="produce",
    target=TargetSpec(
        template="training_outputs.dir_template",
        resolved="training_outputs.dir",
        root="output_root",
    ),
    hashes=(
        "config_hash",
        "target_schema_hash",
        "model_config_hash",
        "preprocessing_hash",
        "effective_preprocessing_hash",
        "recombination_hash",
        "dataset_hash",
        "prepared_dataset_hash",
        "class_mapping_hash",
        "init_checkpoint_hash",
        "checkpoint_hash",
    ),
    steps=(
        StepSpec("gate", scope=(), on_resume="restart"),
        StepSpec(
            "fit",
            scope=("training_outputs.backend.dir", "training_outputs.checkpoints.dir"),
            on_resume="continue",
        ),
        StepSpec("metrics", scope=("training_outputs.metrics.dir",), on_resume="restart"),
        StepSpec("eval", scope=("training_outputs.results.dir",), on_resume="restart"),
        StepSpec("figures", scope=("training_outputs.figures.dir",), on_resume="restart"),
    ),
    completion=None,
    config_sources=("default", "file", "resolved", "fork"),
    fork_artifact="best_checkpoint",
)

EVAL = CommandSpec(
    name=("eval",),
    mode="produce",
    target=TargetSpec(
        template="eval_outputs.dir_template",
        resolved="eval_outputs.dir",
        root="output_root",
    ),
    hashes=(
        "config_hash",
        "target_schema_hash",
        "model_config_hash",
        "preprocessing_hash",
        "effective_preprocessing_hash",
        "recombination_hash",
        "dataset_hash",
        "prepared_dataset_hash",
        "class_mapping_hash",
        "checkpoint_hash",
    ),
    config_sources=("default", "file", "resolved"),
)

INFER = CommandSpec(
    name=("infer",),
    mode="produce",
    target=TargetSpec(
        template="infer_outputs.dir_template",
        resolved="infer_outputs.dir",
        root="output_root",
    ),
    hashes=(
        "config_hash",
        "target_schema_hash",
        "model_config_hash",
        "preprocessing_hash",
        "effective_preprocessing_hash",
        "recombination_hash",
        "class_mapping_hash",
        "checkpoint_hash",
    ),
    config_sources=("default", "file", "resolved"),
)

EXPORT = CommandSpec(
    name=("export",),
    mode="produce",
    target=TargetSpec(
        template="export_outputs.dir_template",
        resolved="export_outputs.dir",
        root="output_root",
    ),
    hashes=(
        "config_hash",
        "target_schema_hash",
        "model_config_hash",
        "preprocessing_hash",
        "checkpoint_hash",
        "model_hash",
    ),
    config_sources=("default", "file", "resolved"),
)

EVAL_AUGMENT = CommandSpec(
    name=("eval",),
    mode="augment",
    target=TRAIN.target,
    augment_target=EVAL.target,
    scope=("eval_outputs",),
    hashes=EVAL.hashes,
    config_sources=("resolved",),
    advances_run=False,
)

INFER_AUGMENT = CommandSpec(
    name=("infer",),
    mode="augment",
    target=TRAIN.target,
    augment_target=INFER.target,
    scope=("infer_outputs",),
    hashes=INFER.hashes,
    config_sources=("resolved",),
    advances_run=False,
)

EXPORT_AUGMENT = CommandSpec(
    name=("export",),
    mode="augment",
    target=TRAIN.target,
    augment_target=EXPORT.target,
    scope=("export_outputs",),
    hashes=EXPORT.hashes,
    config_sources=("resolved",),
    advances_run=False,
)

COMMAND_REGISTRY = CommandRegistry(
    [PREPARE, CONVERT, TRAIN, EVAL, INFER, EXPORT],
    root_type=RootConfig,
    hashes=HASH_REGISTRY,
)

AUGMENT_COMMAND_REGISTRY = CommandRegistry(
    [EVAL_AUGMENT, INFER_AUGMENT, EXPORT_AUGMENT],
    root_type=RootConfig,
    hashes=HASH_REGISTRY,
)

MATERIALIZATION_SCOPES: dict[str, MaterializationScope] = {
    "minimal": MaterializationScope(
        name="minimal",
        roots=("config",),
        files=("rendering/style.toml",),
        exclude=("AGENTS.md",),
    ),
    "all": MaterializationScope(
        name="all",
        files=(".",),
        exclude=("AGENTS.md",),
    ),
}

__all__ = [
    "AUGMENT_COMMAND_REGISTRY",
    "COMMAND_REGISTRY",
    "CONVERT",
    "EVAL",
    "EVAL_AUGMENT",
    "EXPORT",
    "EXPORT_AUGMENT",
    "HASH_REGISTRY",
    "INFER",
    "INFER_AUGMENT",
    "MATERIALIZATION_SCOPES",
    "PREPARE",
    "SATI_PROJECT",
    "SatiError",
    "TRAIN",
]

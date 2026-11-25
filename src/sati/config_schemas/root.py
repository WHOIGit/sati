"""Strict SATI configuration schemas built on Honbu primitives.

The authored and resolved forms share one :class:`honbu.StrictModel` tree.
All filesystem paths carry Honbu's ``PortablePath`` (``PORTABLE_PATH``) marker,
directives carry ``DIRECTIVE``, and resolver-populated fields carry
``RESOLVED_ONLY`` / ``DERIVED`` so hashing, path absolutization, and comparison
remain type-driven with zero custom marker walkers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from honbu import (
    DERIVED,
    DIRECTIVE,
    IDENTITY,
    PORTABLE_PATH,
    RESOLVED_ONLY,
    TEMPLATED,
    ExperimentConfig as HonbuExperimentConfig,
    HashedRuntimeConfig,
    OutputBlock,
    OutputLeaf,
    PortablePath,
    ResolvedPath,
    ResolvedString,
    StrictModel,
    TemplatedIdentity,
    unmarked_path_fields,
    validate_root_contract,
)
from pydantic import Field, model_validator


class ExperimentConfig(HonbuExperimentConfig):
    """Names the family of runs a configuration belongs to.

    Marked ``DIRECTIVE`` so renaming an experiment family moves neither
    ``config_hash`` nor behavioral comparisons (harmonized with ``dojo``).
    """

    name: Annotated[str, DIRECTIVE] = Field(min_length=1)


class TaskConfig(StrictModel):
    # The coordinate convention (top-left, half-open xyxy) is a hard invariant,
    # captured as a versioned constant in target_schema_hash — not authored
    # config. Only the task type is a real selector (v1: object_detection).
    type: Literal["object_detection"] = "object_detection"


class SatiRuntimeConfig(HashedRuntimeConfig):
    """SATI runtime block inheriting Honbu's identity markers.

    Inherits ``run_id`` (``"{:coolname}"``), ``config_hash``
    (``FromHash("config_hash")``), ``config_id``
    (``"{runtime.config_hash:coolname}"``), and ``sweep_id`` with all Honbu
    markers intact, while pinning ``seed`` default to ``0`` and omitting
    ``command`` (which ``manifest.json`` owns per invocation).
    """

    seed: int = 0


# Backwards-convenient alias within SATI modules.
RuntimeConfig = SatiRuntimeConfig


class RawDataSourceConfig(StrictModel):
    format: Literal["coco", "yolo"]
    uri: PortablePath
    split_file: PortablePath | None = None
    image_root: PortablePath | None = None
    dataset_id: str | None = None

    @model_validator(mode="after")
    def _image_root_is_coco_only(self) -> "RawDataSourceConfig":
        if self.image_root is not None and self.format != "coco":
            raise ValueError("data.source.image_root is only supported for format=coco")
        return self


class PreparedDataConfig(StrictModel):
    uri: PortablePath | None = None
    dataset_hash: ResolvedString = None
    prepared_dataset_hash: ResolvedString = None
    prepared_dataset_id: Annotated[ResolvedString, IDENTITY] = None


class DataConfig(StrictModel):
    source: RawDataSourceConfig
    prepared: PreparedDataConfig = Field(default_factory=PreparedDataConfig)


class AutoLevelPolicyConfig(StrictModel):
    kind: Literal["auto"] = "auto"
    downsample_factor: float = Field(default=2.0, gt=1.0)


class StartThenGeometricLevelPolicyConfig(StrictModel):
    kind: Literal["start_then_geometric"] = "start_then_geometric"
    start_scale: float = Field(gt=0.0, le=1.0)
    subsequent_downsample_factor: float = Field(gt=1.0)
    stop_when_long_side_lte_nominal: bool = True


LevelPolicyConfig = Annotated[
    AutoLevelPolicyConfig | StartThenGeometricLevelPolicyConfig,
    Field(discriminator="kind"),
]


class SlicingConfig(StrictModel):
    level_policy: LevelPolicyConfig = Field(default_factory=AutoLevelPolicyConfig)
    nominal_slice_size: int = Field(default=1024, ge=1)
    overlap_ratio: float = Field(default=0.10, ge=0.0, lt=1.0)
    max_levels: int | None = Field(default=None, ge=1)
    min_area_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    size_gate_px: int = Field(default=16, ge=0)
    image_format: Literal["png", "jpeg"] = "png"

    @model_validator(mode="after")
    def _bounded_level_policy(self) -> "SlicingConfig":
        if (
            isinstance(self.level_policy, StartThenGeometricLevelPolicyConfig)
            and not self.level_policy.stop_when_long_side_lte_nominal
            and self.max_levels is None
        ):
            raise ValueError(
                "slicing.max_levels is required when level_policy does not stop "
                "at nominal size"
            )
        return self


class ModelArchitectureConfig(StrictModel):
    source: Literal["ultralytics"] = "ultralytics"
    name: str


class ModelWeightsConfig(StrictModel):
    """Weight initialization specification.

    ``uri`` carries ``PORTABLE_PATH`` so local checkpoint paths (converted to
    ``Path`` when ``source == "checkpoint"``) are absolutized by Honbu Phase 2
    and excluded from pure ``config_hash`` (their bytes are recorded separately
    in Wave 2 ``init_checkpoint_hash``). When ``source == "library"``, ``uri``
    stays a plain ``str`` (so Phase 2 never absolutizes library asset names like
    ``"yolo26n.pt"``), and the asset name is mirrored into ``library_name``
    (``RESOLVED_ONLY`` without ``DERIVED``) so ``FieldHash("config_hash")`` and
    behavioral comparisons track library weight selection automatically.
    """

    source: Literal["none", "library", "checkpoint"] = "library"
    uri: Annotated[str | Path | None, PORTABLE_PATH] = None
    library_name: Annotated[str | None, RESOLVED_ONLY] = None

    @model_validator(mode="after")
    def _validate_and_normalize(self) -> "ModelWeightsConfig":
        if self.source == "checkpoint":
            if not self.uri:
                raise ValueError("model.weights.uri is required when source=checkpoint")
            if not isinstance(self.uri, Path):
                object.__setattr__(self, "uri", Path(self.uri))
            object.__setattr__(self, "library_name", None)
        elif self.source == "none":
            if self.uri is not None:
                raise ValueError("model.weights.uri must be absent when source=none")
            object.__setattr__(self, "library_name", None)
        else:  # source == "library"
            if self.uri is not None:
                if isinstance(self.uri, Path):
                    object.__setattr__(self, "uri", str(self.uri))
                object.__setattr__(self, "library_name", str(self.uri))
            else:
                object.__setattr__(self, "library_name", None)
        return self


class ModelConfig(StrictModel):
    architecture: ModelArchitectureConfig
    weights: ModelWeightsConfig = Field(default_factory=ModelWeightsConfig)
    num_classes: int = Field(ge=1)
    imgsz: int | None = Field(default=None, ge=32)


class YoloAugmentConfig(StrictModel):
    """YOLO train-time augmentation knobs.

    SATI's default is **fully deactivated** augmentation: every knob defaults to
    its off-value, so training is deterministic unless an augmentation is
    explicitly requested. This deliberately breaks with Ultralytics' stock
    defaults (mosaic on, HSV/scale/erasing/flip active) — reproduce those by
    composing the packaged ``augmentation/ultralytics`` group. ``auto_augment``
    is classification-only in Ultralytics (a no-op for detection), so it has no
    off-value and stays ``None``.

    A per-knob ``null`` is still honored as "defer to Ultralytics' own default
    for this one knob" via :meth:`explicit_train_kwargs`.
    """

    hsv_h: float | None = Field(default=0.0, ge=0.0, le=1.0)
    hsv_s: float | None = Field(default=0.0, ge=0.0, le=1.0)
    hsv_v: float | None = Field(default=0.0, ge=0.0, le=1.0)
    translate: float | None = Field(default=0.0, ge=0.0, le=1.0)
    scale: float | None = Field(default=0.0, ge=0.0)
    flipud: float | None = Field(default=0.0, ge=0.0, le=1.0)
    fliplr: float | None = Field(default=0.0, ge=0.0, le=1.0)
    mosaic: float | None = Field(default=0.0, ge=0.0, le=1.0)
    close_mosaic: int | None = Field(default=0, ge=0)
    auto_augment: str | None = None
    erasing: float | None = Field(default=0.0, ge=0.0, le=1.0)

    def explicit_train_kwargs(self) -> dict:
        dump = self.model_dump()
        return {name: value for name, value in dump.items() if value is not None}


class TrainingConfig(StrictModel):
    epochs: int = Field(default=100, ge=1)
    batch: int = Field(default=16, ge=1)
    lr: float | None = Field(default=None, gt=0.0)
    # Hardware placement is a directive, not experiment behavior.
    device: Annotated[str | None, DIRECTIVE] = None
    patience: int | None = Field(default=None, ge=1)
    yolo_augment: YoloAugmentConfig = Field(default_factory=YoloAugmentConfig)


class RecombinationConfig(StrictModel):
    """Two-stage recombination: how boxes match, and what a match produces.

    ``method`` defaults to ``nms`` because merging has no measured advantage yet
    (design D16); ``greedy_nmm`` is selectable. ``max_merge_growth`` is inert
    under ``nms``. Thresholds are metric-neutral names on purpose — ``0.8`` is
    tuned for ``intersection_over_smaller``; an IoU config should set ``0.5``.
    Both ``prefer_whole_boxes`` and ``drop_tile_edge_boxes`` are hashed
    unconditionally.
    """

    method: Literal["nms", "greedy_nmm"] = "nms"
    match_metric: Literal[
        "intersection_over_union", "intersection_over_smaller"
    ] = "intersection_over_smaller"
    within_level_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    cross_level_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    max_merge_growth: float = Field(default=8.0, ge=1.0)
    confidence_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    class_agnostic: bool = True
    prefer_whole_boxes: bool = False
    drop_tile_edge_boxes: bool = False

    @model_validator(mode="after")
    def _drop_needs_prefer(self) -> "RecombinationConfig":
        if self.drop_tile_edge_boxes and not self.prefer_whole_boxes:
            raise ValueError(
                "recombination.drop_tile_edge_boxes requires recombination.prefer_whole_boxes"
            )
        return self


class PredictionConfig(StrictModel):
    """Per-slice NMS, applied by the backend before SATI sees any box.

    Deliberately **not hashed** (marked ``DIRECTIVE`` on :class:`RootConfig` and
    absent from every ``ACTIVE_BLOCKS`` entry): two runs differing only here
    carry equal identities and different detections. Guarded by a test; values
    remain recorded per run in ``config/resolved.yaml``.
    """

    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    agnostic_nms: bool = False


class EvaluationConfig(StrictModel):
    """Scoring knobs for ``sati eval``; they change metrics, never detections."""

    max_detections_per_frame: int = Field(default=1000, ge=1)


class ResultsConfig(StrictModel):
    cache_slice_predictions: bool = False


class RenderKindsConfig(StrictModel):
    """Which pipeline-state overlays to emit (infer-render-artifacts D1/D2)."""

    raw_level: bool = True
    level: bool = True
    raw_levels_stacked: bool = True
    levels_stacked: bool = True
    final: bool = True


class RenderingConfig(StrictModel):
    """Detection overlays: which images exist, not how they look (D5).

    Deliberately **not hashed** (marked ``DIRECTIVE`` on :class:`RootConfig` and
    absent from every ``ACTIVE_BLOCKS`` entry): rendering is downstream
    observation and never invalidates results.
    """

    enabled: bool = True
    kinds: RenderKindsConfig = Field(default_factory=RenderKindsConfig)
    style_config: PortablePath | None = None


class PrepareOutputsConfig(OutputBlock):
    dir_template: Annotated[str | None, DIRECTIVE] = "{data.prepared.prepared_dataset_id}"


class TrainingOutputsConfig(OutputBlock):
    dir_template: Annotated[str | None, DIRECTIVE] = (
        "{experiment.name}/{:timestamp}_{runtime.run_id}"
    )
    checkpoints: OutputLeaf = Field(default_factory=lambda: OutputLeaf(dir=Path("checkpoints")))
    metrics: OutputLeaf = Field(default_factory=lambda: OutputLeaf(dir=Path("metrics")))
    figures: OutputLeaf = Field(
        default_factory=lambda: OutputLeaf(enabled=True, dir=Path("figures"))
    )
    backend: OutputLeaf = Field(default_factory=lambda: OutputLeaf(dir=Path("backend")))


class EvalOutputsConfig(OutputBlock):
    dir_template: Annotated[str | None, DIRECTIVE] = (
        "{experiment.name}/{:timestamp}_{runtime.run_id}_eval"
    )
    results: OutputLeaf = Field(default_factory=lambda: OutputLeaf(dir=Path("results")))
    metrics: OutputLeaf = Field(default_factory=lambda: OutputLeaf(dir=Path("metrics")))
    figures: OutputLeaf = Field(
        default_factory=lambda: OutputLeaf(enabled=False, dir=Path("figures"))
    )
    artifacts: OutputLeaf = Field(
        default_factory=lambda: OutputLeaf(enabled=False, dir=Path("artifacts"))
    )


class InferOutputsConfig(OutputBlock):
    dir_template: Annotated[str | None, DIRECTIVE] = (
        "{experiment.name}/{:timestamp}_{runtime.run_id}_infer"
    )
    results: OutputLeaf = Field(default_factory=lambda: OutputLeaf(dir=Path("results")))
    figures: OutputLeaf = Field(
        default_factory=lambda: OutputLeaf(enabled=False, dir=Path("figures"))
    )
    artifacts: OutputLeaf = Field(
        default_factory=lambda: OutputLeaf(enabled=True, dir=Path("artifacts"))
    )


class ExportOutputsConfig(OutputBlock):
    dir_template: Annotated[str | None, DIRECTIVE] = (
        "{experiment.name}/{:timestamp}_{runtime.run_id}_export"
    )
    models: OutputLeaf = Field(default_factory=lambda: OutputLeaf(dir=Path("models")))


CommandName = Literal["prepare", "convert", "train", "eval", "infer", "export"]


class RootConfig(StrictModel):
    experiment: ExperimentConfig
    task: TaskConfig = Field(default_factory=TaskConfig)
    runtime: SatiRuntimeConfig = Field(default_factory=SatiRuntimeConfig)
    data: DataConfig
    slicing: SlicingConfig
    model: ModelConfig
    training: TrainingConfig
    recombination: RecombinationConfig
    prediction: Annotated[PredictionConfig, DIRECTIVE] = Field(default_factory=PredictionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    results: ResultsConfig = Field(default_factory=ResultsConfig)
    rendering: Annotated[RenderingConfig, DIRECTIVE] = Field(default_factory=RenderingConfig)
    output_root: PortablePath = Path("./runs")
    prepared_cache_root: PortablePath = Path("./.cache/prepared_datasets")
    prepare_outputs: PrepareOutputsConfig = Field(default_factory=PrepareOutputsConfig)
    training_outputs: TrainingOutputsConfig = Field(default_factory=TrainingOutputsConfig)
    eval_outputs: EvalOutputsConfig = Field(default_factory=EvalOutputsConfig)
    infer_outputs: InferOutputsConfig = Field(default_factory=InferOutputsConfig)
    export_outputs: ExportOutputsConfig = Field(default_factory=ExportOutputsConfig)

    @model_validator(mode="after")
    def _default_model_imgsz(self) -> "RootConfig":
        if self.model.imgsz is None:
            self.model.imgsz = self.slicing.nominal_slice_size
        return self

    def output_for(self, command: CommandName) -> OutputBlock:
        attribute = {
            "prepare": "prepare_outputs",
            "convert": "prepare_outputs",
            "train": "training_outputs",
            "eval": "eval_outputs",
            "infer": "infer_outputs",
            "export": "export_outputs",
        }[command]
        return getattr(self, attribute)


validate_root_contract(RootConfig)

__all__ = [
    "DERIVED",
    "DIRECTIVE",
    "IDENTITY",
    "PORTABLE_PATH",
    "RESOLVED_ONLY",
    "TEMPLATED",
    "AutoLevelPolicyConfig",
    "CommandName",
    "DataConfig",
    "EvalOutputsConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "ExportOutputsConfig",
    "InferOutputsConfig",
    "LevelPolicyConfig",
    "ModelArchitectureConfig",
    "ModelConfig",
    "ModelWeightsConfig",
    "OutputBlock",
    "OutputLeaf",
    "PortablePath",
    "PredictionConfig",
    "PrepareOutputsConfig",
    "PreparedDataConfig",
    "RawDataSourceConfig",
    "RecombinationConfig",
    "RenderKindsConfig",
    "RenderingConfig",
    "ResolvedPath",
    "ResolvedString",
    "ResultsConfig",
    "RootConfig",
    "RuntimeConfig",
    "SatiRuntimeConfig",
    "SlicingConfig",
    "StartThenGeometricLevelPolicyConfig",
    "StrictModel",
    "TaskConfig",
    "TemplatedIdentity",
    "TrainingConfig",
    "TrainingOutputsConfig",
    "YoloAugmentConfig",
    "unmarked_path_fields",
    "validate_root_contract",
]

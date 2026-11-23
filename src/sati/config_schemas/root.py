"""Strict SATI configuration schemas.

The authored and resolved forms share one Pydantic tree. Fields marked
``ResolvedOnlyMarker`` may be absent from authored YAML and are populated by
the resolver. All filesystem paths use ``SatiPath`` so path canonicalization
and resolution remain type-driven.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SatiPathMarker:
    """A field whose value is a filesystem path."""


class HashDerivedMarker:
    """A generated field excluded from behavioral config hashes."""


class ResolvedOnlyMarker:
    """A field populated by resolution rather than authored YAML."""


SATI_PATH = SatiPathMarker()
HASH_DERIVED = HashDerivedMarker()
RESOLVED_ONLY = ResolvedOnlyMarker()

SatiPath = Annotated[Path, SATI_PATH]
ResolvedString = Annotated[str | None, HASH_DERIVED, RESOLVED_ONLY]
ResolvedPath = Annotated[SatiPath | None, HASH_DERIVED, RESOLVED_ONLY]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ExperimentConfig(StrictModel):
    name: str = Field(min_length=1)


class TaskConfig(StrictModel):
    # The coordinate convention (top-left, half-open xyxy) is a hard invariant,
    # captured as a versioned constant in target_schema_hash — not authored
    # config. Only the task type is a real selector (v1: object_detection).
    type: Literal["object_detection"] = "object_detection"


class RuntimeConfig(StrictModel):
    seed: int = 0
    run_id: Annotated[str, HASH_DERIVED] = "{coolname:noseed}"
    config_id: ResolvedString = None
    command: ResolvedString = None
    config_hash: ResolvedString = None


class RawDataSourceConfig(StrictModel):
    format: Literal["coco", "yolo"]
    uri: SatiPath
    split_file: SatiPath | None = None
    image_root: SatiPath | None = None
    dataset_id: str | None = None

    @model_validator(mode="after")
    def _image_root_is_coco_only(self) -> "RawDataSourceConfig":
        if self.image_root is not None and self.format != "coco":
            raise ValueError("data.source.image_root is only supported for format=coco")
        return self


class PreparedDataConfig(StrictModel):
    uri: SatiPath | None = None
    dataset_hash: ResolvedString = None
    prepared_dataset_hash: ResolvedString = None
    prepared_dataset_id: ResolvedString = None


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
    source: Literal["none", "library", "checkpoint"] = "library"
    uri: str | None = None

    @model_validator(mode="after")
    def _validate_uri(self) -> "ModelWeightsConfig":
        if self.source == "checkpoint" and not self.uri:
            raise ValueError("model.weights.uri is required when source=checkpoint")
        if self.source == "none" and self.uri is not None:
            raise ValueError("model.weights.uri must be absent when source=none")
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
        # Forward every knob that carries a concrete value. ``None`` means
        # "defer to Ultralytics' own default for this knob" — never pass it
        # through (Ultralytics rejects ``knob=None`` for typed knobs, and
        # ``auto_augment`` is a detection no-op). Filtering by value (not
        # ``model_fields_set``) survives the resolver's dump→revalidate
        # round-trip, which marks every field as explicitly set.
        dump = self.model_dump()
        return {name: value for name, value in dump.items() if value is not None}


class TrainingConfig(StrictModel):
    epochs: int = Field(default=100, ge=1)
    batch: int = Field(default=16, ge=1)
    lr: float | None = Field(default=None, gt=0.0)
    device: str | None = None
    # Early stopping. Ultralytics exposes a single integer knob: stop after this
    # many epochs without val-fitness improvement. ``None`` defers to
    # Ultralytics' own default (100). A concrete value is behaviorally relevant
    # and so contributes to ``config_hash`` (unlike ``None``, which drops out
    # under ``exclude_none``).
    patience: int | None = Field(default=None, ge=1)
    yolo_augment: YoloAugmentConfig = Field(default_factory=YoloAugmentConfig)


class RecombinationConfig(StrictModel):
    """Two-stage recombination: how boxes match, and what a match produces.

    ``method`` defaults to ``nms`` because merging has no measured advantage yet
    (design D16); ``greedy_nmm`` is selectable. ``max_merge_growth`` is inert
    under ``nms``. Thresholds are metric-neutral names on purpose — ``0.8`` is
    tuned for ``intersection_over_smaller``; an IoU config should set ``0.5``.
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
    # When a cluster's top-scoring box is cut by an interior tile border, take
    # the geometry of the best member seen whole instead; if every member is
    # cut, take the growth-bounded cluster envelope. Score and class stay the
    # winner's. Hashed only when on, so existing identities are unchanged.
    prefer_whole_boxes: bool = False
    # After cross-level matching, drop final detections whose box is still cut
    # by an interior tile border. Requires prefer_whole_boxes: without it a cut
    # winner may have absorbed the whole box, and dropping it loses the object.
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

    These were previously left to the backend library's own defaults, so a
    behavioral input was absent from every config, every resolved artifact, and
    every hash — and an upstream default change could move detections with every
    digest unchanged. Defaults here reproduce Ultralytics' current values exactly,
    so adopting this block alone changes nothing; pinning them is what freezes
    SATI against that drift.

    Deliberately **not hashed**: ``prediction`` appears in no entry of
    ``hashing._ACTIVE_BLOCKS``, so two runs differing only here carry equal
    identities and different detections. That gap is accepted for now and is
    guarded by a test; the values are still recorded per run in
    ``config/resolved.yaml``.
    """

    iou: float = Field(default=0.7, ge=0.0, le=1.0)
    agnostic_nms: bool = False


class EvaluationConfig(StrictModel):
    """Scoring knobs for ``sati eval``; they change metrics, never detections.

    ``max_detections_per_frame`` is the COCOeval ``maxDets`` cap behind every
    reported AP. pycocotools' stock 100 silently caps recall on dense full
    frames (ichthyolith validation frames reach 420 GT boxes), so SATI
    defaults to 1000.
    """

    max_detections_per_frame: int = Field(default=1000, ge=1)


class ResultsConfig(StrictModel):
    cache_slice_predictions: bool = False


class RenderKindsConfig(StrictModel):
    """Which pipeline-state overlays to emit (infer-render-artifacts D1/D2).

    The five kinds are a 2x2 plus the final image: ``raw_level``/``level`` per
    level, ``raw_levels_stacked``/``levels_stacked`` across levels on the
    full-resolution canvas, and ``final``. Turning one off removes those files
    and nothing else -- rendering never feeds anything downstream.
    """

    raw_level: bool = True
    level: bool = True
    raw_levels_stacked: bool = True
    levels_stacked: bool = True
    final: bool = True


class RenderingConfig(StrictModel):
    """Detection overlays: which images exist, not how they look (D5).

    SATI owns structure -- the artifact set, layout, naming, canvas, and the
    confidence filter. Visual style, the label template, and output encoding
    belong to coconut-crab's own TOML, reached through ``style_config``; SATI
    does not re-validate its contents.

    Two gates, on purpose. ``enabled`` is the global switch; the per-command
    default lives on the ``artifacts`` output leaf, which is enabled for
    ``infer`` and disabled for ``eval`` (D8) exactly as ``figures`` already is.
    Rendering runs only when both are on.

    Deliberately **not hashed**: ``rendering`` appears in no entry of
    ``hashing._ACTIVE_BLOCKS``, because rendering cannot change a detection, a
    metric, or a result row -- so an overlay must not invalidate a result. That
    is a requirement of the ``detection-rendering`` capability, guarded by a
    test, and it is what makes ``style_config`` free to change.
    """

    enabled: bool = True
    kinds: RenderKindsConfig = Field(default_factory=RenderKindsConfig)
    style_config: SatiPath | None = None


class OutputLeafConfig(StrictModel):
    enabled: bool = True
    dir: SatiPath | None = None


class OutputBlockConfig(StrictModel):
    dir: SatiPath | None = None
    dir_template: str | None = None

    @model_validator(mode="after")
    def _has_dir_source(self) -> "OutputBlockConfig":
        if self.dir is None and self.dir_template is None:
            raise ValueError("an output block requires dir or dir_template")
        return self


class PrepareOutputsConfig(OutputBlockConfig):
    dir_template: str | None = "./.cache/prepared_datasets/{data.prepared.prepared_dataset_id}"


class TrainingOutputsConfig(OutputBlockConfig):
    dir_template: str | None = "{experiment.name}/{timestamp}_{runtime.run_id}"
    checkpoints: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(dir=Path("checkpoints"))
    )
    metrics: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(dir=Path("metrics"))
    )
    figures: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(enabled=True, dir=Path("figures"))
    )
    backend: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(dir=Path("backend"))
    )


class EvalOutputsConfig(OutputBlockConfig):
    dir_template: str | None = "{experiment.name}/{timestamp}_{runtime.run_id}_eval"
    results: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(dir=Path("results"))
    )
    metrics: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(dir=Path("metrics"))
    )
    figures: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(enabled=False, dir=Path("figures"))
    )
    # Overlays off by default for eval: it runs a whole split, and rendering every
    # frame's full level stack would silently produce hundreds of gigapixel JPEGs
    # and dominate runtime (D8).
    artifacts: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(enabled=False, dir=Path("artifacts"))
    )


class InferOutputsConfig(OutputBlockConfig):
    dir_template: str | None = "{experiment.name}/{timestamp}_{runtime.run_id}_infer"
    results: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(dir=Path("results"))
    )
    figures: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(enabled=False, dir=Path("figures"))
    )
    # On by default: `infer` runs over explicit ad-hoc imagery, usually one frame,
    # where looking at it is the whole point (D8).
    artifacts: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(enabled=True, dir=Path("artifacts"))
    )


class ExportOutputsConfig(OutputBlockConfig):
    dir_template: str | None = "{source_run_dir}/exports/{timestamp}_{runtime.run_id}"
    models: OutputLeafConfig = Field(
        default_factory=lambda: OutputLeafConfig(dir=Path("models"))
    )


CommandName = Literal["prepare", "convert", "train", "eval", "infer", "export"]


class RootConfig(StrictModel):
    experiment: ExperimentConfig
    task: TaskConfig = Field(default_factory=TaskConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    data: DataConfig
    slicing: SlicingConfig
    model: ModelConfig
    training: TrainingConfig
    recombination: RecombinationConfig
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    results: ResultsConfig = Field(default_factory=ResultsConfig)
    rendering: RenderingConfig = Field(default_factory=RenderingConfig)
    output_root: SatiPath = Path("./runs")
    prepare_outputs: PrepareOutputsConfig = Field(default_factory=PrepareOutputsConfig)
    training_outputs: TrainingOutputsConfig = Field(default_factory=TrainingOutputsConfig)
    eval_outputs: EvalOutputsConfig = Field(default_factory=EvalOutputsConfig)
    infer_outputs: InferOutputsConfig = Field(default_factory=InferOutputsConfig)
    export_outputs: ExportOutputsConfig = Field(default_factory=ExportOutputsConfig)

    def output_for(self, command: CommandName) -> OutputBlockConfig:
        attribute = {
            "prepare": "prepare_outputs",
            "convert": "prepare_outputs",
            "train": "training_outputs",
            "eval": "eval_outputs",
            "infer": "infer_outputs",
            "export": "export_outputs",
        }[command]
        return getattr(self, attribute)


def _annotation_has_marker(annotation: object, marker_type: type) -> bool:
    if get_origin(annotation) is Annotated:
        args = get_args(annotation)
        if any(isinstance(marker, marker_type) for marker in args[1:]):
            return True
        return _annotation_has_marker(args[0], marker_type)
    return any(_annotation_has_marker(arg, marker_type) for arg in get_args(annotation))


def _model_classes_in(annotation: object) -> list[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    out: list[type[BaseModel]] = []
    for arg in get_args(annotation):
        out.extend(_model_classes_in(arg))
    return out


def annotated_field_paths(
    model_cls: type[BaseModel],
    marker_type: type,
    _prefix: tuple[str, ...] = (),
) -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    for name, field in model_cls.model_fields.items():
        here = _prefix + (name,)
        if any(isinstance(marker, marker_type) for marker in field.metadata) or (
            _annotation_has_marker(field.annotation, marker_type)
        ):
            paths.append(here)
            continue
        for submodel in _model_classes_in(field.annotation):
            paths.extend(annotated_field_paths(submodel, marker_type, here))
    return paths


def _annotation_contains_type(annotation: object, target: type) -> bool:
    if annotation is target:
        return True
    if get_origin(annotation) is Annotated:
        return _annotation_contains_type(get_args(annotation)[0], target)
    return any(_annotation_contains_type(arg, target) for arg in get_args(annotation))


def bare_path_fields(
    model_cls: type[BaseModel],
    _prefix: tuple[str, ...] = (),
) -> list[tuple[str, ...]]:
    offenders: list[tuple[str, ...]] = []
    for name, field in model_cls.model_fields.items():
        here = _prefix + (name,)
        has_path = _annotation_contains_type(field.annotation, Path)
        has_marker = any(isinstance(marker, SatiPathMarker) for marker in field.metadata) or (
            _annotation_has_marker(field.annotation, SatiPathMarker)
        )
        if has_path and not has_marker:
            offenders.append(here)
        for submodel in _model_classes_in(field.annotation):
            offenders.extend(bare_path_fields(submodel, here))
    return offenders

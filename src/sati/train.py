"""Stock-Ultralytics training with canonical SATI artifacts and Honbu run steps."""

from __future__ import annotations

import csv
import json
import pickle
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any

import yaml
from honbu.flow import CONFIG_DIRNAME
from honbu.sweeps import CHILD_COORDINATE_NAME

from sati.backends import Backend, BackendTrainingArtifacts, UltralyticsBackend
from sati.checkpoints import (
    InferenceContract,
    build_inference_contract,
    extract_inference_contract,
    finalize_checkpoint,
    write_checkpoint_metadata,
)
from sati.config_schemas import RootConfig
from sati.errors import CheckpointContractError, MissingDependencyError, SatiError
from sati.hashing import prepared_dataset_hash, preprocessing_hash
from sati.manifests import FULLFRAMES_SCHEMA, read_manifest, read_metadata_sidecar

if TYPE_CHECKING:
    from honbu.flow import Run


class TrainRefusedError(SatiError):
    """A compatibility or resume gate failed before loading a model."""


def sweep_membership(run_dir: Path) -> tuple[str | None, str | None]:
    """Read ``(sweep_id, sweep_hash)`` from a sweep child's ``config/sweep.json``.

    Returns ``(None, None)`` for ordinary single runs.
    """
    path = Path(run_dir) / CONFIG_DIRNAME / CHILD_COORDINATE_NAME
    if not path.is_file():
        return None, None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(record, dict):
        return None, None
    sweep_id = record.get("sweep_id")
    sweep_hash = record.get("sweep_hash")
    return (
        str(sweep_id) if sweep_id is not None else None,
        str(sweep_hash) if sweep_hash is not None else None,
    )


def locate_data_yaml(cfg: RootConfig) -> Path:
    root = cfg.data.prepared.uri
    if root is None:
        raise TrainRefusedError("data.prepared.uri was not resolved")
    candidate = root / "yolo" / "data.yaml"
    if candidate.is_file():
        return candidate
    raise TrainRefusedError(
        f"no prepared dataset at {root}: expected <product>/yolo/data.yaml "
        "(run `sati prepare` first)"
    )


def check_prepared_gate(data_yaml: Path, cfg: RootConfig) -> None:
    spec = yaml.safe_load(data_yaml.read_text())
    expected = {
        "dataset_hash": cfg.data.prepared.dataset_hash,
        "prepared_dataset_hash": cfg.data.prepared.prepared_dataset_hash,
        "preprocessing_hash": preprocessing_hash(cfg.slicing),
    }
    observed = {
        "dataset_hash": spec.get("sati_dataset_hash"),
        "prepared_dataset_hash": spec.get("sati_prepared_dataset_hash"),
        "preprocessing_hash": spec.get("sati_preprocessing_hash"),
    }
    missing = [name for name, value in observed.items() if value is None]
    if missing:
        raise TrainRefusedError(
            f"{data_yaml} is not a current SATI-prepared tree; missing {', '.join(missing)}"
        )
    mismatches = [
        f"{name}: expected {expected[name]}, observed {observed[name]}"
        for name in expected
        if expected[name] is not None and expected[name] != observed[name]
    ]
    recomputed_prepared = prepared_dataset_hash(observed["dataset_hash"], cfg.slicing)
    if recomputed_prepared != observed["prepared_dataset_hash"]:
        mismatches.append(
            "prepared_dataset_hash (from cfg.slicing): "
            f"expected {recomputed_prepared}, observed {observed['prepared_dataset_hash']}"
        )
    if mismatches:
        raise TrainRefusedError(
            "prepared product compatibility mismatch — " + "; ".join(mismatches)
        )


def check_preprocessing_gate(data_yaml: Path, cfg: RootConfig) -> None:
    """Focused public gate retained under its descriptive v1 name."""
    check_prepared_gate(data_yaml, cfg)


_METRIC_NAMES = {
    "epoch": "epoch",
    "time": "time_seconds",
    "train/box_loss": "train.box_loss",
    "train/cls_loss": "train.class_loss",
    "train/dfl_loss": "train.dfl_loss",
    "metrics/precision(B)": "validation.precision",
    "metrics/recall(B)": "validation.recall",
    "metrics/mAP50(B)": "validation.map50",
    "metrics/mAP50-95(B)": "validation.map50_95",
    "val/box_loss": "validation.box_loss",
    "val/cls_loss": "validation.class_loss",
    "val/dfl_loss": "validation.dfl_loss",
}


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _read_fullframe_by_epoch(fullframe_csv: Path | None) -> tuple[list[str], dict[int, dict[str, Any]]]:
    if fullframe_csv is None or not fullframe_csv.is_file():
        return [], {}
    extra_cols: list[str] = []
    by_epoch: dict[int, dict[str, Any]] = {}
    with fullframe_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(line for line in handle if line.endswith("\n"))
        for raw in reader:
            cleaned = {
                k.strip(): (v.strip() if isinstance(v, str) else v)
                for k, v in raw.items()
                if k
            }
            ep_f = _parse_float(cleaned.get("epoch"))
            if ep_f is None:
                continue
            ep = int(ep_f)
            row_extra: dict[str, Any] = {}
            for key, val in cleaned.items():
                if key == "epoch" or val in (None, ""):
                    continue
                if key.startswith("fullframe."):
                    row_extra[key] = val
                    if key not in extra_cols:
                        extra_cols.append(key)
            by_epoch[ep] = row_extra
    return extra_cols, by_epoch


def normalize_epoch_metrics(
    native_csv: Path,
    destination: Path,
    *,
    fullframe_csv: Path | None = None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with native_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        native_fields = reader.fieldnames or []
    ff_path = (
        fullframe_csv
        if fullframe_csv is not None
        else (native_csv.parent / "fullframe_results.csv")
    )
    ff_cols, ff_by_epoch = _read_fullframe_by_epoch(ff_path)
    fields = [
        _METRIC_NAMES.get(field.strip(), f"ultralytics.{field.strip()}")
        for field in native_fields
    ]
    for col in ff_cols:
        if col not in fields:
            fields.append(col)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            mapped = {
                _METRIC_NAMES.get(key.strip(), f"ultralytics.{key.strip()}"): value
                for key, value in row.items()
                if key
            }
            ep_f = _parse_float(mapped.get("epoch"))
            if ep_f is not None and int(ep_f) in ff_by_epoch:
                mapped.update(ff_by_epoch[int(ep_f)])
            writer.writerow({col: mapped.get(col, "") for col in fields})
    return destination


def summarize_training_csv(
    native_csv: Path,
    *,
    fullframe_csv: Path | None = None,
    monitor: str | None = None,
    mode: str = "max",
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract live progress and best-epoch summary from Ultralytics ``results.csv``
    merged with optional per-epoch ``fullframe_results.csv``."""
    if not native_csv.is_file():
        return None, None
    with native_csv.open(newline="") as handle:
        raw_rows = [
            {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            for row in csv.DictReader(line for line in handle if line.endswith("\n"))
        ]
    if not raw_rows:
        return None, None

    ff_path = (
        fullframe_csv
        if fullframe_csv is not None
        else (native_csv.parent / "fullframe_results.csv")
    )
    _, ff_by_epoch = _read_fullframe_by_epoch(ff_path)

    normalized_rows: list[tuple[int, dict[str, float]]] = []
    for idx, raw in enumerate(raw_rows):
        ep_f = _parse_float(raw.get("epoch"))
        ep = int(ep_f) if ep_f is not None else idx
        metrics: dict[str, float] = {}
        for key, raw_val in raw.items():
            if key == "epoch":
                continue
            parsed = _parse_float(raw_val)
            if parsed is not None:
                metrics[_METRIC_NAMES.get(key, f"ultralytics.{key}")] = parsed
        if ep in ff_by_epoch:
            for key, raw_val in ff_by_epoch[ep].items():
                parsed = _parse_float(raw_val)
                if parsed is not None:
                    metrics[key] = parsed
        normalized_rows.append((ep, metrics))

    last_epoch = normalized_rows[-1][0]
    progress: dict[str, Any] = {"epoch": last_epoch, "epochs_completed": len(normalized_rows)}

    def _best_for(metric_name: str, metric_mode: str) -> tuple[int, dict[str, float]] | None:
        candidates = [(ep, m) for ep, m in normalized_rows if metric_name in m]
        if not candidates:
            return None
        if metric_mode == "min":
            return min(candidates, key=lambda item: item[1][metric_name])
        return max(candidates, key=lambda item: item[1][metric_name])

    best_entry: tuple[int, dict[str, float]] | None = None
    if monitor is not None:
        best_entry = _best_for(monitor, mode)
    if best_entry is None:
        for fallback in ("fullframe.mAP50_95", "validation.map50_95", "validation.map50"):
            best_entry = _best_for(fallback, "max")
            if best_entry is not None:
                break
    if best_entry is None:
        best_entry = normalized_rows[-1]

    best = {"epoch": best_entry[0], "metrics": best_entry[1]}
    return progress, best


@contextmanager
def _publish_training_progress(
    run: Run,
    native_csv: Path,
    *,
    monitor: str | None = None,
    mode: str = "max",
):
    """Observe the rank-zero epoch journal, including fits launched in DDP workers."""
    stop = Event()
    ff_csv = native_csv.parent / "fullframe_results.csv"

    def observe():
        stamp: tuple[int | None, int | None] | None = None
        while True:
            finished = stop.wait(1)
            try:
                cur_native = native_csv.stat().st_mtime_ns
            except FileNotFoundError:
                cur_native = None
            try:
                cur_ff = ff_csv.stat().st_mtime_ns
            except FileNotFoundError:
                cur_ff = None
            current = (cur_native, cur_ff)
            if cur_native is not None and current != stamp:
                progress, best = summarize_training_csv(
                    native_csv,
                    fullframe_csv=ff_csv,
                    monitor=monitor,
                    mode=mode,
                )
                if progress is not None and best is not None:
                    run.record_best(**best)
                    run.record_progress(progress)
                stamp = current
            if finished:
                return

    with ThreadPoolExecutor(max_workers=1) as executor:
        observer = executor.submit(observe)
        try:
            yield
        finally:
            stop.set()
            observer.result()


def copy_native_figures(native_root: Path, figures_root: Path) -> list[Path]:
    suffixes = {".png", ".jpg", ".jpeg", ".svg", ".webp"}
    destination = figures_root / "ultralytics"
    copied: list[Path] = []
    for source in sorted(native_root.rglob("*")):
        if not source.is_file() or source.suffix.lower() not in suffixes:
            continue
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / source.name
        shutil.copy2(source, target)
        copied.append(target)
    return copied


def canonical_last_checkpoint(cfg: RootConfig) -> Path:
    if cfg.training_outputs.checkpoints.dir is None:
        raise TrainRefusedError("training checkpoint directory is unresolved")
    metadata_path = cfg.training_outputs.checkpoints.dir / "checkpoint_metadata.json"
    if not metadata_path.is_file():
        raise TrainRefusedError("resume requires canonical checkpoint_metadata.json")
    metadata = json.loads(metadata_path.read_text())
    entry = metadata.get("checkpoints", {}).get("last")
    if not entry:
        raise TrainRefusedError("resume requires a canonical last checkpoint")
    checkpoint = cfg.training_outputs.checkpoints.dir / entry["path"]
    if not checkpoint.is_file():
        raise TrainRefusedError(f"resume checkpoint is missing: {checkpoint}")
    return checkpoint


def _resolve_resume_checkpoint(run: Run) -> Path | None:
    """Locate the prior run's ``last_checkpoint`` for ``fit`` continuation."""
    cfg: RootConfig = run.config
    if not cfg.checkpointing.resume_from_last:
        return None
    registered = run.artifact("last_checkpoint")
    if registered is not None:
        if not registered.is_file():
            raise TrainRefusedError(f"resume checkpoint is missing: {registered}")
        return registered

    ckpt_dir = cfg.training_outputs.checkpoints.dir
    if ckpt_dir is not None and (ckpt_dir / "checkpoint_metadata.json").is_file():
        return canonical_last_checkpoint(cfg)

    backend_dir = cfg.training_outputs.backend.dir
    if backend_dir is not None:
        native_last = backend_dir / "ultralytics" / "weights" / "last.pt"
        if native_last.is_file():
            return native_last

    # If `fit` started in an earlier invocation without producing any checkpoint,
    # refuse loudly rather than silently restarting from scratch.
    fit_starts = sum(
        1
        for entry in run.manifest.data.get("timeline", ())
        if entry.get("event") == "step:fit:started"
    )
    if fit_starts > 1:
        raise TrainRefusedError(
            "resume requires a registered last_checkpoint artifact or native Ultralytics "
            "weights/last.pt from the interrupted fit step"
        )
    return None


def _has_validation_fullframes(prepared_root: Path | None) -> bool:
    if prepared_root is None:
        return False
    fullframes_path = prepared_root / "manifests" / "fullframes.parquet"
    if not fullframes_path.is_file():
        return False
    table = read_manifest(fullframes_path, FULLFRAMES_SCHEMA)
    return any(row["dataset_split"] == "validation" for row in table.to_pylist())


def _load_or_build_eval_contract(
    best_path: Path,
    cfg: RootConfig,
    *,
    sweep_id: str | None,
    sweep_hash: str | None,
) -> InferenceContract | None:
    try:
        return extract_inference_contract(best_path)
    except (
        CheckpointContractError,
        MissingDependencyError,
        OSError,
        RuntimeError,
        EOFError,
        ValueError,
        pickle.UnpicklingError,
    ):
        if cfg.data.prepared.uri is None:
            return None
        manifests_dir = cfg.data.prepared.uri / "manifests"
        if not (manifests_dir / "_metadata.json").is_file():
            return None
        meta = read_metadata_sidecar(manifests_dir)
        class_mapping = {int(k): v for k, v in meta.class_mapping.items()}
        return build_inference_contract(
            cfg,
            class_mapping=class_mapping,
            command="train",
            sweep_id=sweep_id,
            sweep_hash=sweep_hash,
        )


def execute_train_run(
    run: Run,
    *,
    backend: Backend | None = None,
) -> tuple[Path, str]:
    """Execute ``sati train`` inside an open Honbu :class:`Run` with declared steps.

    Steps: ``gate`` (restart) -> ``fit`` (continue) -> ``metrics`` (restart) ->
    ``eval`` (restart, inapplicable when disabled or without validation frames) ->
    ``figures`` (restart, inapplicable when disabled).
    """
    cfg: RootConfig = run.config
    backend = backend or UltralyticsBackend()
    if cfg.training_outputs.backend.dir is None:
        raise RuntimeError("training_outputs.backend.dir was not resolved")
    native_root = cfg.training_outputs.backend.dir / "ultralytics"
    sweep_id, sweep_hash = sweep_membership(run.run_dir)

    if not run.skip("gate"):
        with run.step("gate"):
            data_yaml = locate_data_yaml(cfg)
            check_prepared_gate(data_yaml, cfg)

    best_path: Path | None = None
    best_hash: str | None = None
    eval_contract: InferenceContract | None = None
    fullframe_csv_path: Path | None = None

    if not run.skip("fit"):
        with run.step("fit"):
            data_yaml = locate_data_yaml(cfg)
            assert cfg.data.prepared.uri is not None
            prepared_metadata = read_metadata_sidecar(cfg.data.prepared.uri / "manifests")
            class_mapping = {
                int(index): name for index, name in prepared_metadata.class_mapping.items()
            }
            if cfg.model.ultralytics.weights.source == "checkpoint":
                run.complete_hash("init_checkpoint_hash")
            run.complete_hash("class_mapping_hash", inputs={"class_mapping": class_mapping})
            if "dataset_hash" in prepared_metadata.hashes:
                run.complete_hash(
                    "dataset_hash",
                    inputs={"dataset_source": prepared_metadata.hashes["dataset_hash"].source},
                )
            if "prepared_dataset_hash" in prepared_metadata.hashes:
                run.complete_hash(
                    "prepared_dataset_hash",
                    inputs={
                        "prepared_dataset_source": prepared_metadata.hashes[
                            "prepared_dataset_hash"
                        ].source
                    },
                )

            resume_from = _resolve_resume_checkpoint(run) if run.resuming else None
            if run.resuming and resume_from is None and native_root.exists():
                # Fresh restart (e.g. checkpointing.resume_from_last=false): clear stale
                # native backend state so Ultralytics does not increment to ultralytics2/.
                shutil.rmtree(native_root)
            with _publish_training_progress(
                run,
                native_root / "results.csv",
                monitor=cfg.checkpointing.monitor,
                mode=cfg.checkpointing.mode,
            ):
                native = backend.train(data_yaml, cfg, resume_from=resume_from)
            native_root = native.root
            fullframe_csv_path = native.fullframe_csv
            if cfg.training_outputs.checkpoints.dir is None:
                raise RuntimeError("training_outputs.checkpoints.dir was not resolved")
            contract = build_inference_contract(
                cfg,
                class_mapping=class_mapping,
                command="train",
                sweep_id=sweep_id,
                sweep_hash=sweep_hash,
            )
            eval_contract = contract
            canonical: dict[str, tuple[Path, str]] = {
                "best": finalize_checkpoint(
                    native.best,
                    role="best",
                    output_dir=cfg.training_outputs.checkpoints.dir,
                    contract=contract,
                ),
                "last": finalize_checkpoint(
                    native.last,
                    role="last",
                    output_dir=cfg.training_outputs.checkpoints.dir,
                    contract=contract,
                ),
            }
            if native.best_tile is not None and native.best_tile.is_file():
                canonical["best_tile"] = finalize_checkpoint(
                    native.best_tile,
                    role="best_tile",
                    output_dir=cfg.training_outputs.checkpoints.dir,
                    contract=contract,
                )
            if native.best_fullframe is not None and native.best_fullframe.is_file():
                canonical["best_fullframe"] = finalize_checkpoint(
                    native.best_fullframe,
                    role="best_fullframe",
                    output_dir=cfg.training_outputs.checkpoints.dir,
                    contract=contract,
                )
            write_checkpoint_metadata(
                cfg.training_outputs.checkpoints.dir,
                contract=contract,
                checkpoints=canonical,
            )
            best_path, best_hash = canonical["best"]
            last_path, _ = canonical["last"]
            run.record_artifact("best_checkpoint", best_path)
            run.record_artifact("last_checkpoint", last_path)
            if "best_tile" in canonical:
                run.record_artifact("best_tile_checkpoint", canonical["best_tile"][0])
            if "best_fullframe" in canonical:
                run.record_artifact("best_fullframe_checkpoint", canonical["best_fullframe"][0])
            run.complete_hash("checkpoint_hash", inputs={"checkpoint": best_path})

            progress_info, best_info = summarize_training_csv(
                native_root / "results.csv",
                fullframe_csv=native.fullframe_csv,
                monitor=cfg.checkpointing.monitor,
                mode=cfg.checkpointing.mode,
            )
            if progress_info is not None:
                if native.best_tile_epoch is not None:
                    progress_info["best_tile_epoch"] = native.best_tile_epoch
                if native.best_fullframe_epoch is not None:
                    progress_info["best_fullframe_epoch"] = native.best_fullframe_epoch
                if native.best_monitored_epoch is not None:
                    progress_info["best_monitored_epoch"] = native.best_monitored_epoch
                run.record_progress(progress_info)
            if best_info is not None:
                run.record_best(epoch=best_info["epoch"], metrics=best_info["metrics"])
    else:
        best_path = run.artifact("best_checkpoint")
        best_hash = run.hash("checkpoint_hash")

    if not run.skip("metrics"):
        if not cfg.training_outputs.metrics.enabled or cfg.training_outputs.metrics.dir is None:
            run.not_applicable("metrics", reason="training_outputs.metrics.enabled is false")
        else:
            with run.step("metrics"):
                native_csv = native_root / "results.csv"
                if native_csv.is_file():
                    if fullframe_csv_path is not None:
                        metrics_csv = normalize_epoch_metrics(
                            native_csv,
                            cfg.training_outputs.metrics.dir / "metrics.csv",
                            fullframe_csv=fullframe_csv_path,
                        )
                    else:
                        metrics_csv = normalize_epoch_metrics(
                            native_csv,
                            cfg.training_outputs.metrics.dir / "metrics.csv",
                        )
                    run.record_artifact("metrics_csv", metrics_csv)

    if not run.skip("eval"):
        if not cfg.training_outputs.results.enabled or cfg.training_outputs.results.dir is None:
            run.not_applicable("eval", reason="training_outputs.results.enabled is false")
        elif best_path is None:
            run.not_applicable("eval", reason="no best_checkpoint available")
        elif not _has_validation_fullframes(cfg.data.prepared.uri):
            run.not_applicable("eval", reason="prepared dataset has no validation frames")
        else:
            from sati.evaluation import execute_eval, flatten_fullframe_metrics

            with run.step("eval"):
                if eval_contract is None:
                    eval_contract = _load_or_build_eval_contract(
                        best_path,
                        cfg,
                        sweep_id=sweep_id,
                        sweep_hash=sweep_hash,
                    )
                eval_metrics_dir = (
                    cfg.training_outputs.metrics.dir
                    if cfg.training_outputs.metrics.enabled
                    and cfg.training_outputs.metrics.dir is not None
                    else cfg.training_outputs.results.dir
                )
                results_path, eval_metrics = execute_eval(
                    cfg,
                    checkpoint=best_path,
                    backend=backend,
                    contract=eval_contract,
                    sweep_id=sweep_id,
                    sweep_hash=sweep_hash,
                    results_dir=cfg.training_outputs.results.dir,
                    metrics_dir=eval_metrics_dir,
                    metrics_filename="eval_metrics.json",
                    render_artifacts=False,
                )
                run.record_artifact("results", results_path)
                run.record_artifact("eval_metrics", eval_metrics_dir / "eval_metrics.json")
                canonical_ff = flatten_fullframe_metrics(eval_metrics)
                prior_best = run.manifest.data.get("best") or {}
                prior_metrics = dict(prior_best.get("metrics") or {})
                callback_map50_95 = prior_metrics.get("fullframe.mAP50_95")
                prior_metrics.update(canonical_ff)
                best_epoch = prior_best.get("epoch")
                run.record_best(
                    epoch=int(best_epoch) if best_epoch is not None else 0,
                    metrics=prior_metrics,
                )
                event_payload: dict[str, Any] = {
                    "mAP50_95": canonical_ff.get("fullframe.mAP50_95"),
                    "mAP50": canonical_ff.get("fullframe.mAP50"),
                    "mAP75": canonical_ff.get("fullframe.mAP75"),
                }
                if isinstance(callback_map50_95, (int, float)) and isinstance(
                    canonical_ff.get("fullframe.mAP50_95"), (int, float)
                ):
                    event_payload["callback_mAP50_95"] = float(callback_map50_95)
                    event_payload["callback_delta_mAP50_95"] = float(
                        canonical_ff["fullframe.mAP50_95"] - float(callback_map50_95)
                    )
                run.record_event("eval:completed", **event_payload)

    if not run.skip("figures"):
        if not cfg.training_outputs.figures.enabled or cfg.training_outputs.figures.dir is None:
            run.not_applicable("figures", reason="training_outputs.figures.enabled is false")
        else:
            with run.step("figures"):
                copy_native_figures(native_root, cfg.training_outputs.figures.dir)

    if best_path is None or best_hash is None:
        raise TrainRefusedError("training run has no recorded best_checkpoint")
    return best_path, best_hash


def execute_train(
    cfg: RootConfig,
    backend: Backend | None = None,
    *,
    resume_from: Path | None = None,
) -> tuple[Path, str]:
    """Direct worker entry point (used by unit tests outside ``open_run``)."""
    backend = backend or UltralyticsBackend()
    data_yaml = locate_data_yaml(cfg)
    check_prepared_gate(data_yaml, cfg)
    assert cfg.data.prepared.uri is not None
    prepared_metadata = read_metadata_sidecar(cfg.data.prepared.uri / "manifests")
    class_mapping = {
        int(index): name for index, name in prepared_metadata.class_mapping.items()
    }
    native: BackendTrainingArtifacts = backend.train(
        data_yaml,
        cfg,
        resume_from=resume_from,
    )
    if cfg.training_outputs.checkpoints.dir is None:
        raise RuntimeError("training_outputs.checkpoints.dir was not resolved")
    contract = build_inference_contract(cfg, class_mapping=class_mapping, command="train")
    canonical: dict[str, tuple[Path, str]] = {
        "best": finalize_checkpoint(
            native.best,
            role="best",
            output_dir=cfg.training_outputs.checkpoints.dir,
            contract=contract,
        ),
        "last": finalize_checkpoint(
            native.last,
            role="last",
            output_dir=cfg.training_outputs.checkpoints.dir,
            contract=contract,
        ),
    }
    if native.best_tile is not None and native.best_tile.is_file():
        canonical["best_tile"] = finalize_checkpoint(
            native.best_tile,
            role="best_tile",
            output_dir=cfg.training_outputs.checkpoints.dir,
            contract=contract,
        )
    if native.best_fullframe is not None and native.best_fullframe.is_file():
        canonical["best_fullframe"] = finalize_checkpoint(
            native.best_fullframe,
            role="best_fullframe",
            output_dir=cfg.training_outputs.checkpoints.dir,
            contract=contract,
        )
    write_checkpoint_metadata(
        cfg.training_outputs.checkpoints.dir,
        contract=contract,
        checkpoints=canonical,
    )
    if cfg.training_outputs.metrics.enabled and cfg.training_outputs.metrics.dir is not None:
        native_csv = native.root / "results.csv"
        if native_csv.is_file():
            normalize_epoch_metrics(
                native_csv,
                cfg.training_outputs.metrics.dir / "metrics.csv",
                fullframe_csv=native.fullframe_csv,
            )
    if cfg.training_outputs.figures.enabled and cfg.training_outputs.figures.dir is not None:
        copy_native_figures(native.root, cfg.training_outputs.figures.dir)
    best_path, best_hash = canonical["best"]
    return best_path, best_hash

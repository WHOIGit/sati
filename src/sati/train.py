"""Stock-Ultralytics training with canonical SATI artifacts and Honbu run steps."""

from __future__ import annotations

import csv
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any

import yaml

from sati.backends import Backend, BackendTrainingArtifacts, UltralyticsBackend
from sati.checkpoints import (
    build_inference_contract,
    finalize_checkpoint,
    write_checkpoint_metadata,
)
from sati.config_schemas import RootConfig
from sati.errors import SatiError
from sati.hashing import prepared_dataset_hash, preprocessing_hash
from sati.manifests import read_metadata_sidecar

if TYPE_CHECKING:
    from honbu.flow import Run


class TrainRefusedError(SatiError):
    """A compatibility or resume gate failed before loading a model."""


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


def normalize_epoch_metrics(native_csv: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with native_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        native_fields = reader.fieldnames or []
    fields = [
        _METRIC_NAMES.get(field.strip(), f"ultralytics.{field.strip()}")
        for field in native_fields
    ]
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    _METRIC_NAMES.get(key.strip(), f"ultralytics.{key.strip()}"): value
                    for key, value in row.items()
                }
            )
    return destination


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def summarize_training_csv(
    native_csv: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract live progress and best-epoch summary from Ultralytics ``results.csv``."""
    if not native_csv.is_file():
        return None, None
    with native_csv.open(newline="") as handle:
        rows = [
            {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            for row in csv.DictReader(line for line in handle if line.endswith("\n"))
        ]
    if not rows:
        return None, None

    last_epoch_f = _parse_float(rows[-1].get("epoch"))
    last_epoch = int(last_epoch_f) if last_epoch_f is not None else len(rows) - 1
    progress: dict[str, Any] = {"epoch": last_epoch, "epochs_completed": len(rows)}

    # Prefer mAP50-95(B), else mAP50(B), else last row.
    score_col: str | None = None
    for candidate in ("metrics/mAP50-95(B)", "metrics/mAP50(B)"):
        if any(_parse_float(row.get(candidate)) is not None for row in rows):
            score_col = candidate
            break
    if score_col is not None:
        best_row = max(
            rows,
            key=lambda r: (
                val if (val := _parse_float(r.get(score_col))) is not None else float("-inf")
            ),
        )
    else:
        best_row = rows[-1]

    best_epoch_f = _parse_float(best_row.get("epoch"))
    best_epoch = int(best_epoch_f) if best_epoch_f is not None else last_epoch
    metrics: dict[str, float] = {}
    for key, raw_val in best_row.items():
        if key == "epoch":
            continue
        parsed = _parse_float(raw_val)
        if parsed is not None:
            metrics[_METRIC_NAMES.get(key, f"ultralytics.{key}")] = parsed
    best = {"epoch": best_epoch, "metrics": metrics}
    return progress, best


@contextmanager
def _publish_training_progress(run: Run, native_csv: Path):
    """Observe the rank-zero epoch journal, including fits launched in DDP workers."""
    stop = Event()

    def observe():
        stamp = None
        while True:
            finished = stop.wait(1)
            try:
                current = native_csv.stat().st_mtime_ns
            except FileNotFoundError:
                current = None
            if current is not None and current != stamp:
                progress, best = summarize_training_csv(native_csv)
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


def execute_train_run(
    run: Run,
    *,
    backend: Backend | None = None,
) -> tuple[Path, str]:
    """Execute ``sati train`` inside an open Honbu :class:`Run` with declared steps.

    Steps: ``gate`` (restart) -> ``fit`` (continue) -> ``metrics`` (restart) ->
    ``figures`` (restart, inapplicable when disabled).
    """
    cfg: RootConfig = run.config
    backend = backend or UltralyticsBackend()
    if cfg.training_outputs.backend.dir is None:
        raise RuntimeError("training_outputs.backend.dir was not resolved")
    native_root = cfg.training_outputs.backend.dir / "ultralytics"

    if not run.skip("gate"):
        with run.step("gate"):
            data_yaml = locate_data_yaml(cfg)
            check_prepared_gate(data_yaml, cfg)

    best_path: Path | None = None
    best_hash: str | None = None

    if not run.skip("fit"):
        with run.step("fit"):
            data_yaml = locate_data_yaml(cfg)
            assert cfg.data.prepared.uri is not None
            prepared_metadata = read_metadata_sidecar(cfg.data.prepared.uri / "manifests")
            class_mapping = {
                int(index): name for index, name in prepared_metadata.class_mapping.items()
            }
            if cfg.model.weights.source == "checkpoint":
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
            with _publish_training_progress(run, native_root / "results.csv"):
                native = backend.train(data_yaml, cfg, resume_from=resume_from)
            native_root = native.root
            if cfg.training_outputs.checkpoints.dir is None:
                raise RuntimeError("training_outputs.checkpoints.dir was not resolved")
            contract = build_inference_contract(cfg, class_mapping=class_mapping, command="train")
            canonical = {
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
            write_checkpoint_metadata(
                cfg.training_outputs.checkpoints.dir,
                contract=contract,
                checkpoints=canonical,
            )
            best_path, best_hash = canonical["best"]
            last_path, _ = canonical["last"]
            run.record_artifact("best_checkpoint", best_path)
            run.record_artifact("last_checkpoint", last_path)
            run.complete_hash("checkpoint_hash", inputs={"checkpoint": best_path})

            progress_info, best_info = summarize_training_csv(native_root / "results.csv")
            if progress_info is not None:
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
                    metrics_csv = normalize_epoch_metrics(
                        native_csv,
                        cfg.training_outputs.metrics.dir / "metrics.csv",
                    )
                    run.record_artifact("metrics_csv", metrics_csv)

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
    canonical = {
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
            )
    if cfg.training_outputs.figures.enabled and cfg.training_outputs.figures.dir is not None:
        copy_native_figures(native.root, cfg.training_outputs.figures.dir)
    best_path, best_hash = canonical["best"]
    return best_path, best_hash

"""``Backend`` protocol + the stock-ultralytics implementation (v1 §7).

Ultralytics is used **stock**: no `DetectionTrainer` subclass, no injected
dataset, no loss changes. It is imported lazily so every other SATI module
works without the ``[ultralytics]`` extra installed.

``predict`` receives nominal×nominal RGB uint8 arrays. Slice size equals the
model ``imgsz``, so ultralytics applies no letterbox and returned boxes are
already in emitted-slice pixels (the tripwire test guards this contract).

Per-slice NMS (``iou``, ``agnostic_nms``) is supplied by SATI rather than left to
Ultralytics' defaults. Those defaults (``iou=0.7``, class-aware) previously ran
invisibly ahead of recombination, so a library change could move detections with
no config or hash difference. ``config.prediction`` now pins them — see
DESIGN-DOC-v1 §7.

Augmentation: SATI defaults all ``training.yolo_augment.*`` knobs to off
(``0.0`` / ``0``; ``auto_augment`` stays ``None``). Explicit values override
those defaults, ``null`` defers a knob to Ultralytics' own default, and
composing ``augmentation/ultralytics`` reproduces stock Ultralytics
augmentation.
"""

from __future__ import annotations

import csv
import os
import shutil
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from sati.config_schemas import RootConfig

_NATIVE_VAL_METRIC_NAMES = {
    "metrics/precision(B)": "validation.precision",
    "metrics/recall(B)": "validation.recall",
    "metrics/mAP50(B)": "validation.map50",
    "metrics/mAP50-95(B)": "validation.map50_95",
    "val/box_loss": "validation.box_loss",
    "val/cls_loss": "validation.class_loss",
    "val/dfl_loss": "validation.dfl_loss",
}


@dataclass(frozen=True)
class SliceDetection:
    """One raw detection in emitted-slice pixels, as returned by ``predict``."""

    bbox_xyxy: tuple[float, float, float, float]
    score: float
    class_id: int


@dataclass(frozen=True)
class BackendTrainingArtifacts:
    root: Path
    best: Path
    last: Path
    best_tile: Path | None = None
    best_fullframe: Path | None = None
    fullframe_csv: Path | None = None
    best_monitored_epoch: int | None = None
    best_fullframe_epoch: int | None = None
    best_tile_epoch: int | None = None


class Backend(Protocol):
    def train(
        self,
        data_yaml: Path,
        cfg: RootConfig,
        *,
        resume_from: Path | None = None,
    ) -> BackendTrainingArtifacts:
        """Train over the materialized YOLO tree; return native artifacts."""
        ...

    def load(self, model_ref: Path | str) -> None:
        """Load weights for prediction."""
        ...

    def predict(
        self,
        slices: list[np.ndarray],
        *,
        imgsz: int,
        confidence_threshold: float,
        iou: float,
        agnostic_nms: bool,
        device: str | None = None,
    ) -> list[list[SliceDetection]]:
        """Per input slice, detections in emitted-slice pixels.

        ``iou`` and ``agnostic_nms`` are the backend's own per-slice NMS
        parameters. They are part of the contract rather than left to the
        library's defaults, so an upstream default change cannot move detections
        silently.
        """
        ...

    def export(self, checkpoint: Path | str, *, fmt: str, imgsz: int) -> Path:
        """Export a checkpoint to a deployment format; return the artifact path."""
        ...


def _is_better(value: float, best: float | None, mode: str) -> bool:
    if best is None:
        return True
    return value < best if mode == "min" else value > best


def _atomic_copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    shutil.copy2(source, tmp)
    os.replace(tmp, destination)


def _read_epoch_rows(csv_path: Path) -> list[dict[str, float | int]]:
    if not csv_path.is_file():
        return []
    rows: list[dict[str, float | int]] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            parsed: dict[str, float | int] = {}
            for key, val in raw.items():
                if not key or val is None or val == "":
                    continue
                if key == "epoch":
                    try:
                        parsed[key] = int(float(val))
                    except ValueError:
                        continue
                else:
                    try:
                        parsed[key] = float(val)
                    except ValueError:
                        continue
            if "epoch" in parsed:
                rows.append(parsed)
    return rows


def _write_epoch_rows(csv_path: Path, rows: list[dict[str, float | int]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = ["epoch"]
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, csv_path)


def _normalized_validator_metrics(validator: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    metrics_obj = getattr(validator, "metrics", None)
    results_dict = getattr(metrics_obj, "results_dict", None) if metrics_obj is not None else None
    if isinstance(results_dict, Mapping):
        for raw_key, raw_val in results_dict.items():
            if raw_key == "fitness":
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            out[_NATIVE_VAL_METRIC_NAMES.get(raw_key, f"ultralytics.{raw_key}")] = val
    loss_tensor = getattr(validator, "loss", None)
    dataloader = getattr(validator, "dataloader", None)
    if loss_tensor is not None and dataloader is not None and len(dataloader) > 0:
        try:
            mean_losses = (loss_tensor.detach().cpu() / len(dataloader)).tolist()
            for name, val in zip(
                ("validation.box_loss", "validation.class_loss", "validation.dfl_loss"),
                mean_losses,
            ):
                out[name] = float(val)
        except Exception:
            pass
    return out


class _EpochTracker:
    """Tracks per-epoch full-frame and monitored metrics via stock Ultralytics callbacks."""

    def __init__(
        self,
        *,
        cfg: RootConfig,
        evaluator: Any | None,
        native_root: Path,
        resuming: bool,
    ) -> None:
        self.cfg = cfg
        self.evaluator = evaluator
        self.native_root = native_root
        self.csv_path = native_root / "fullframe_results.csv"
        self.weights_dir = native_root / "weights"
        self.best_fullframe_path = self.weights_dir / "best_fullframe.pt"
        self.best_monitored_path = self.weights_dir / "best_monitored.pt"

        self.monitor = cfg.checkpointing.monitor
        self.mode = cfg.checkpointing.mode
        self._monitor_is_fullframe_default = (
            self.monitor == "fullframe.mAP50_95" and self.mode == "max"
        )
        self.rows: list[dict[str, float | int]] = (
            _read_epoch_rows(self.csv_path) if resuming else []
        )
        self.best_fullframe_score: float | None = None
        self.best_fullframe_epoch: int | None = None
        self.best_tile_score: float | None = None
        self.best_tile_epoch: int | None = None
        self.best_monitored_score: float | None = None
        self.best_monitored_epoch: int | None = None

        self._save_fullframe_next = False
        self._save_monitored_next = False
        self._restore_from_rows()

    def _restore_from_rows(self) -> None:
        for row in self.rows:
            epoch = int(row["epoch"])
            ff = row.get("fullframe.mAP50_95")
            if isinstance(ff, (int, float)) and _is_better(float(ff), self.best_fullframe_score, "max"):
                self.best_fullframe_score = float(ff)
                self.best_fullframe_epoch = epoch
            tile = row.get("validation.map50_95")
            if isinstance(tile, (int, float)) and _is_better(float(tile), self.best_tile_score, "max"):
                self.best_tile_score = float(tile)
                self.best_tile_epoch = epoch
            mon = row.get(self.monitor)
            if isinstance(mon, (int, float)) and _is_better(
                float(mon), self.best_monitored_score, self.mode
            ):
                self.best_monitored_score = float(mon)
                self.best_monitored_epoch = epoch

    def on_train_start(self, trainer: Any) -> None:
        if self.cfg.training.val_rect_pad:
            return
        test_loader = getattr(trainer, "test_loader", None)
        dataset = getattr(test_loader, "dataset", None)
        if dataset is None:
            return
        if hasattr(dataset, "rect"):
            dataset.rect = False
        batch_shapes = getattr(dataset, "batch_shapes", None)
        if batch_shapes is not None and self.cfg.model.imgsz is not None:
            try:
                batch_shapes[:] = int(self.cfg.model.imgsz)
            except Exception:
                pass
        if hasattr(test_loader, "reset"):
            test_loader.reset()

    def on_val_start(self, validator: Any) -> None:
        if not getattr(validator, "training", False):
            return
        if not self.cfg.training.val_amp:
            args = getattr(validator, "args", None)
            if args is not None and hasattr(args, "quantize"):
                args.quantize = None

    def on_val_end(self, validator: Any, *, model: Any) -> None:
        if not getattr(validator, "training", False):
            return
        trainer = getattr(model, "trainer", None)
        epoch = int(trainer.epoch) + 1 if trainer is not None else len(self.rows) + 1

        tile_metrics = _normalized_validator_metrics(validator)
        ff_metrics: dict[str, float] = {}
        if self.evaluator is not None:
            jdict = getattr(validator, "jdict", None) or ()
            class_map = getattr(validator, "class_map", None)
            ff_metrics = self.evaluator.evaluate_jdict(jdict, class_map=class_map)

        combined: dict[str, float | int] = {"epoch": epoch, **tile_metrics, **ff_metrics}
        self.rows = [r for r in self.rows if int(r["epoch"]) != epoch]
        self.rows.append(combined)
        _write_epoch_rows(self.csv_path, self.rows)

        self._save_fullframe_next = False
        self._save_monitored_next = False

        ff_val = ff_metrics.get("fullframe.mAP50_95")
        if ff_val is not None and _is_better(ff_val, self.best_fullframe_score, "max"):
            self.best_fullframe_score = ff_val
            self.best_fullframe_epoch = epoch
            self._save_fullframe_next = True

        tile_val = tile_metrics.get("validation.map50_95")
        if tile_val is not None and _is_better(tile_val, self.best_tile_score, "max"):
            self.best_tile_score = tile_val
            self.best_tile_epoch = epoch

        mon_val = combined.get(self.monitor)
        if isinstance(mon_val, (int, float)) and _is_better(
            float(mon_val), self.best_monitored_score, self.mode
        ):
            self.best_monitored_score = float(mon_val)
            self.best_monitored_epoch = epoch
            self._save_monitored_next = True

    def on_model_save(self, trainer: Any) -> None:
        last_ckpt = getattr(trainer, "last", None)
        if last_ckpt is None:
            return
        last_path = Path(last_ckpt)
        if not last_path.is_file():
            return
        if self._save_fullframe_next:
            _atomic_copy_file(last_path, self.best_fullframe_path)
            self._save_fullframe_next = False
        if self._save_monitored_next:
            if not self._monitor_is_fullframe_default:
                _atomic_copy_file(last_path, self.best_monitored_path)
            self._save_monitored_next = False


class UltralyticsBackend:
    """The one v1 backend: ultralytics, stock."""

    def __init__(self) -> None:
        self._model = None

    @staticmethod
    def _yolo(ref: str):
        try:
            from ultralytics import YOLO
        except ImportError as err:  # pragma: no cover - environment-dependent
            raise RuntimeError(
                "ultralytics is not installed; install the extra: pip install 'sati[ultralytics]'"
            ) from err
        return YOLO(ref)

    @staticmethod
    def _train_model_ref(cfg: RootConfig) -> str:
        weights = cfg.model.ultralytics.weights
        if weights.source == "none":
            return f"{cfg.model.ultralytics.architecture.name}.yaml"
        if weights.uri:
            return str(weights.uri)
        return f"{cfg.model.ultralytics.architecture.name}.pt"

    @staticmethod
    def _is_multi_gpu_ddp(device: str | None) -> bool:
        return bool(device and "," in str(device))

    @staticmethod
    def _strip_checkpoint_optimizer(path: Path) -> None:
        """Match Ultralytics's finalization of best.pt (replace model with EMA, drop optimizer)."""
        if not path.is_file():
            return
        try:
            from ultralytics.utils.torch_utils import strip_optimizer
        except ImportError:
            return
        try:
            strip_optimizer(path)
        except Exception:
            # Non-Ultralytics dummy checkpoints used in unit tests keep their bytes intact.
            return

    def train(
        self,
        data_yaml: Path,
        cfg: RootConfig,
        *,
        resume_from: Path | None = None,
    ) -> BackendTrainingArtifacts:
        model = self._yolo(str(resume_from) if resume_from else self._train_model_ref(cfg))
        if cfg.training_outputs.backend.dir is None:
            raise RuntimeError("training_outputs.backend.dir was not resolved")
        native_root = cfg.training_outputs.backend.dir / "ultralytics"
        if resume_from is None:
            for stale in (
                native_root / "fullframe_results.csv",
                native_root / "weights" / "best_fullframe.pt",
                native_root / "weights" / "best_monitored.pt",
            ):
                if stale.is_file():
                    stale.unlink()
        kwargs: dict[str, Any] = {
            "data": str(data_yaml),
            "imgsz": cfg.model.imgsz,
            "epochs": cfg.training.epochs,
            "batch": cfg.training.batch,
            "seed": cfg.runtime.seed,
            "project": str(cfg.training_outputs.backend.dir),
            "name": "ultralytics",
            "exist_ok": bool(resume_from),
        }
        if resume_from is not None:
            kwargs["resume"] = str(resume_from)
            # Ultralytics restores project/name from the checkpoint on resume.
            kwargs["save_dir"] = str(native_root)
        if cfg.training.lr is not None:
            kwargs["optimizer"] = "AdamW"
            kwargs["lr0"] = cfg.training.lr
        if cfg.training.device is not None:
            kwargs["device"] = cfg.training.device
        if cfg.training.patience is not None:
            kwargs["patience"] = cfg.training.patience
        kwargs.update(cfg.training.yolo_augment.explicit_train_kwargs())

        tracker: _EpochTracker | None = None
        if self._is_multi_gpu_ddp(cfg.training.device):
            warnings.warn(
                "multi-GPU DDP spawns a separate Ultralytics subprocess without Python "
                "callbacks; per-epoch full-frame validation is skipped during fit "
                "(post-fit canonical eval will still run on best_checkpoint).",
                stacklevel=2,
            )
        else:
            evaluator = None
            if cfg.data.prepared.uri is not None:
                from sati.evaluation import EpochFullframeEvaluator

                evaluator = EpochFullframeEvaluator.from_prepared(cfg.data.prepared.uri, cfg)
            tracker = _EpochTracker(
                cfg=cfg,
                evaluator=evaluator,
                native_root=native_root,
                resuming=resume_from is not None,
            )
            if evaluator is not None:
                kwargs["save_json"] = True
            if hasattr(model, "add_callback"):
                model.add_callback("on_train_start", tracker.on_train_start)
                model.add_callback("on_val_start", tracker.on_val_start)
                model.add_callback(
                    "on_val_end",
                    lambda validator: tracker.on_val_end(validator, model=model),
                )
                model.add_callback("on_model_save", tracker.on_model_save)

        model.train(**kwargs)
        best_tile = native_root / "weights" / "best.pt"
        last = native_root / "weights" / "last.pt"
        if not best_tile.is_file() or not last.is_file():
            raise RuntimeError(
                f"training finished but native checkpoints were not found under {native_root}"
            )
        best_fullframe = (
            tracker.best_fullframe_path
            if tracker is not None and tracker.best_fullframe_path.is_file()
            else None
        )
        best_monitored = (
            best_fullframe
            if tracker is not None and tracker._monitor_is_fullframe_default
            else (
                tracker.best_monitored_path
                if tracker is not None and tracker.best_monitored_path.is_file()
                else None
            )
        )
        if best_fullframe is not None:
            self._strip_checkpoint_optimizer(best_fullframe)
        if best_monitored is not None and best_monitored != best_fullframe:
            self._strip_checkpoint_optimizer(best_monitored)
        best = best_monitored or (
            best_fullframe
            if cfg.checkpointing.monitor.startswith("fullframe.") and best_fullframe is not None
            else best_tile
        )
        fullframe_csv = (
            tracker.csv_path if tracker is not None and tracker.csv_path.is_file() else None
        )
        return BackendTrainingArtifacts(
            root=native_root,
            best=best,
            last=last,
            best_tile=best_tile,
            best_fullframe=best_fullframe,
            fullframe_csv=fullframe_csv,
            best_monitored_epoch=tracker.best_monitored_epoch if tracker is not None else None,
            best_fullframe_epoch=tracker.best_fullframe_epoch if tracker is not None else None,
            best_tile_epoch=tracker.best_tile_epoch if tracker is not None else None,
        )

    def load(self, model_ref: Path | str) -> None:
        self._model = self._yolo(str(model_ref))

    def class_names(self) -> dict[int, str]:
        """Return loaded model's class-index → name map when available."""
        if self._model is None:
            return {}
        raw = getattr(self._model, "names", None)
        if isinstance(raw, Mapping):
            out: dict[int, str] = {}
            for k, v in raw.items():
                try:
                    out[int(k)] = str(v)
                except (TypeError, ValueError):
                    continue
            return dict(sorted(out.items()))
        if isinstance(raw, (list, tuple)):
            return {i: str(v) for i, v in enumerate(raw)}
        return {}

    def export(self, checkpoint: Path | str, *, fmt: str, imgsz: int) -> Path:
        # v1's all-square-slices rule pays off here: one fixed input shape, so
        # ONNX/TensorRT static shapes just work (§10)
        model = self._yolo(str(checkpoint))
        return Path(model.export(format=fmt, imgsz=imgsz))

    def predict(
        self,
        slices: list[np.ndarray],
        *,
        imgsz: int,
        confidence_threshold: float,
        iou: float,
        agnostic_nms: bool,
        device: str | None = None,
    ) -> list[list[SliceDetection]]:
        if self._model is None:
            raise RuntimeError("call load() before predict()")
        # ultralytics treats raw ndarrays as BGR (cv2 convention); SATI is RGB
        bgr = [cv2.cvtColor(s, cv2.COLOR_RGB2BGR) for s in slices]
        kwargs: dict[str, Any] = {
            "imgsz": imgsz,
            "conf": confidence_threshold,
            "iou": iou,
            "agnostic_nms": agnostic_nms,
            "verbose": False,
        }
        if device is not None and device != "auto":
            kwargs["device"] = device
        results = self._model.predict(bgr, **kwargs)
        out: list[list[SliceDetection]] = []
        for result in results:
            boxes = result.boxes
            detections = [
                SliceDetection(
                    bbox_xyxy=tuple(float(v) for v in xyxy),
                    score=float(conf),
                    class_id=int(cls),
                )
                for xyxy, conf, cls in zip(
                    boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
                )
            ]
            out.append(detections)
        return out

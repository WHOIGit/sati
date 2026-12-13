"""Portable checkpoint inference contracts and canonical finalization."""

from __future__ import annotations

import json
import os
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from sati import __version__
from sati.config_schemas import CommandName, RootConfig
from sati.errors import (
    CheckpointContractError,
    MissingDependencyError,
    PreprocessingOverrideRefused,
)
from sati.hashing import (
    checkpoint_hash,
    class_mapping_hash,
    class_mapping_hash_full_source,
    config_hash,
    model_config_hash,
    model_config_hash_full_source,
    preprocessing_hash,
    preprocessing_hash_full_source,
    recombination_hash_full_source,
    target_schema_hash,
    target_schema_hash_full_source,
)

CONTRACT_KEY = "sati_inference_contract"
CHECKPOINT_METADATA_NAME = "checkpoint_metadata.json"


class InferenceContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    sati_version: str
    source_run_id: str
    sweep_id: str | None = None
    sweep_hash: str | None = None
    config_hash: str
    model: dict[str, Any]
    slicing: dict[str, Any]
    recombination: dict[str, Any]
    class_mapping: dict[str, str]
    target_schema: dict[str, Any]
    hashes: dict[str, str]
    hash_sources: dict[str, Any]


def build_inference_contract(
    cfg: RootConfig,
    *,
    class_mapping: dict[int, str],
    command: CommandName = "train",
    sweep_id: str | None = None,
    sweep_hash: str | None = None,
) -> InferenceContract:
    return InferenceContract(
        schema_version=1,
        sati_version=__version__,
        source_run_id=cfg.runtime.run_id,
        sweep_id=sweep_id,
        sweep_hash=sweep_hash,
        config_hash=config_hash(cfg, command),
        model={
            "architecture": cfg.model.ultralytics.architecture.model_dump(mode="json"),
            "num_classes": cfg.model.num_classes,
            "imgsz": cfg.model.imgsz,
        },
        slicing=cfg.slicing.model_dump(mode="json"),
        recombination=cfg.recombination.model_dump(mode="json"),
        class_mapping={str(index): name for index, name in class_mapping.items()},
        target_schema=cfg.task.model_dump(mode="json"),
        hashes={
            "target_schema_hash": target_schema_hash(cfg),
            "class_mapping_hash": class_mapping_hash(class_mapping),
            "model_config_hash": model_config_hash(cfg.model),
            "preprocessing_hash": preprocessing_hash(cfg.slicing),
        },
        hash_sources={
            "target_schema_source": target_schema_hash_full_source(cfg),
            "class_mapping_source": class_mapping_hash_full_source(class_mapping),
            "model_config_source": model_config_hash_full_source(cfg.model),
            "preprocessing_source": preprocessing_hash_full_source(cfg.slicing),
            "level_merge_recombination_source": recombination_hash_full_source(
                cfg, "level_merge"
            ),
            "final_merge_recombination_source": recombination_hash_full_source(
                cfg, "final_merge"
            ),
        },
    )


def _torch():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - optional dependency boundary
        raise MissingDependencyError(
            "checkpoint finalization requires torch; install sati[ultralytics]"
        ) from error
    return torch


def embed_inference_contract(path: Path, contract: InferenceContract) -> None:
    torch = _torch()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise CheckpointContractError("Ultralytics checkpoint root must be a mapping")
    payload[CONTRACT_KEY] = contract.model_dump(mode="json")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def extract_inference_contract(path: Path | str) -> InferenceContract:
    torch = _torch()
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or CONTRACT_KEY not in payload:
        raise CheckpointContractError(
            "checkpoint lacks sati_inference_contract; produce a new canonical SATI checkpoint"
        )
    return InferenceContract.model_validate(payload[CONTRACT_KEY])


@dataclass(frozen=True)
class ResolvedInferenceModel:
    """Model artifact resolved for ``sati infer``.

    ``contract`` is present for canonical SATI checkpoints and SATI exports with
    an ``inference_config.yaml`` sidecar, and ``None`` for external Ultralytics
    models (which run with SATI defaults and emit ``warning``).
    """

    model_path: Path
    contract: InferenceContract | None
    class_mapping: dict[int, str]
    inferred_imgsz: int | None = None
    warning: str | None = None
    export_checkpoint_hash: str | None = None


def _normalize_class_names(raw: Any) -> dict[int, str]:
    if isinstance(raw, dict):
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


def _extract_imgsz(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int) and raw >= 1:
        return raw
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        if (
            all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in raw)
            and raw[0] == raw[1]
        ):
            return int(raw[0])
    return None


def _contract_from_sidecar(sidecar_path: Path) -> tuple[InferenceContract, dict[str, Any]]:
    raw = yaml.safe_load(sidecar_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise CheckpointContractError(f"invalid inference_config.yaml at {sidecar_path}")
    export_info = raw.get("export")
    if not isinstance(export_info, dict) or not export_info.get("artifact"):
        raise CheckpointContractError(
            f"{sidecar_path} is missing export.artifact metadata"
        )
    contract_payload = {k: v for k, v in raw.items() if k != "export"}
    contract = InferenceContract.model_validate(contract_payload)
    return contract, export_info


def resolve_inference_model(model_ref: Path | str) -> ResolvedInferenceModel:
    """Resolve a SATI checkpoint, SATI export sidecar/dir, or external Ultralytics model."""
    candidate = Path(model_ref).resolve()
    if not candidate.exists():
        raise CheckpointContractError(f"model does not exist: {candidate}")

    # 1. Directory input: look for SATI export sidecar (either directly or under models/).
    if candidate.is_dir():
        sidecar = next(
            (
                p
                for p in (
                    candidate / "inference_config.yaml",
                    candidate / "models" / "inference_config.yaml",
                )
                if p.is_file()
            ),
            None,
        )
        if sidecar is not None:
            contract, export_info = _contract_from_sidecar(sidecar)
            artifact = (sidecar.parent / str(export_info["artifact"])).resolve()
            if not artifact.exists():
                raise CheckpointContractError(
                    f"exported model artifact listed in {sidecar} does not exist: {artifact}"
                )
            return ResolvedInferenceModel(
                model_path=artifact,
                contract=contract,
                class_mapping={int(k): v for k, v in contract.class_mapping.items()},
                inferred_imgsz=_extract_imgsz(contract.model.get("imgsz")),
                export_checkpoint_hash=(
                    str(export_info["checkpoint_hash"])
                    if export_info.get("checkpoint_hash")
                    else None
                ),
            )
        # External directory-format model (e.g. OpenVINO/SavedModel without SATI sidecar).
        return ResolvedInferenceModel(
            model_path=candidate,
            contract=None,
            class_mapping={},
            inferred_imgsz=None,
            warning=(
                f"model {candidate.name!r} has no SATI inference contract; running in "
                "external Ultralytics mode using default inference settings"
            ),
        )

    # 2. File input with matching sibling inference_config.yaml (e.g. exported .onnx).
    sibling_sidecar = candidate.parent / "inference_config.yaml"
    if sibling_sidecar.is_file():
        try:
            contract, export_info = _contract_from_sidecar(sibling_sidecar)
        except Exception:
            contract, export_info = None, {}
        if contract is not None and str(export_info.get("artifact")) == candidate.name:
            return ResolvedInferenceModel(
                model_path=candidate,
                contract=contract,
                class_mapping={int(k): v for k, v in contract.class_mapping.items()},
                inferred_imgsz=_extract_imgsz(contract.model.get("imgsz")),
                export_checkpoint_hash=(
                    str(export_info["checkpoint_hash"])
                    if export_info.get("checkpoint_hash")
                    else None
                ),
            )

    # 3. PyTorch checkpoint (.pt / .pth): check for embedded SATI contract, else external.
    if candidate.suffix.lower() in {".pt", ".pth"}:
        try:
            contract = extract_inference_contract(candidate)
            return ResolvedInferenceModel(
                model_path=candidate,
                contract=contract,
                class_mapping={int(k): v for k, v in contract.class_mapping.items()},
                inferred_imgsz=_extract_imgsz(contract.model.get("imgsz")),
            )
        except CheckpointContractError as exc:
            if "lacks sati_inference_contract" not in str(exc):
                raise
        except MissingDependencyError:
            raise
        except Exception:
            # Non-pickle / unreadable checkpoint: defer load failure to the backend so
            # config validation errors surface before model loading.
            pass

        class_mapping: dict[int, str] = {}
        inferred_imgsz: int | None = None
        try:
            torch = _torch()
            payload = torch.load(candidate, map_location="cpu", weights_only=False)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            raw_names = payload.get("names")
            if raw_names is None:
                model_obj = payload.get("model") or payload.get("ema")
                raw_names = getattr(model_obj, "names", None)
            class_mapping = _normalize_class_names(raw_names)
            train_args = payload.get("train_args")
            if isinstance(train_args, dict):
                inferred_imgsz = _extract_imgsz(train_args.get("imgsz"))
        return ResolvedInferenceModel(
            model_path=candidate,
            contract=None,
            class_mapping=class_mapping,
            inferred_imgsz=inferred_imgsz,
            warning=(
                f"checkpoint {candidate.name!r} lacks sati_inference_contract; running in "
                "external Ultralytics mode using default inference settings"
            ),
        )

    # 4. Other external model artifact (e.g. plain .onnx / .engine / .torchscript).
    return ResolvedInferenceModel(
        model_path=candidate,
        contract=None,
        class_mapping={},
        inferred_imgsz=None,
        warning=(
            f"model {candidate.name!r} has no SATI inference contract; running in "
            "external Ultralytics mode using default inference settings"
        ),
    )


#: Slicing fields the checkpoint pins because they are model-coupled. The emitted
#: slice size derives ``model.imgsz``, so a divergence would cut tiles at one size
#: while telling the backend another; ``image_format`` has no infer-time effect at
#: all (it is read only when *writing* slice files during prepare) but is pinned so
#: that two runs over identical pixels cannot carry different effective hashes.
PINNED_SLICING_FIELDS = ("nominal_slice_size", "image_format")

#: Slicing fields that are pure runtime geometry: the pyramid is planned per frame
#: from these, emitted slices stay ``nominal_slice_size`` px regardless, and the
#: backend call is unchanged in shape. Overridable at infer/eval time; pinned on
#: export, where the portable config must describe the trained pyramid.
GEOMETRY_SLICING_FIELDS = ("overlap_ratio", "level_policy", "max_levels")


def apply_inference_contract(
    cfg: RootConfig,
    checkpoint: Path | str | None = None,
    *,
    contract: InferenceContract | None = None,
    pin_geometry: bool = False,
    command: CommandName | None = None,
) -> InferenceContract:
    """Reconstruct checkpoint-pinned model/preprocessing fields.

    Only the model-coupled subset is restored from the contract. Slice geometry
    (:data:`GEOMETRY_SLICING_FIELDS`) is left at its resolved value so infer/eval
    can re-slice an existing checkpoint with a different pyramid; a divergence in
    :data:`PINNED_SLICING_FIELDS` raises instead.

    ``pin_geometry=True`` restores geometry from the contract as well, for
    ``export``, whose portable inference config must describe the trained pyramid
    (D7). Because the override is then inert, it warns rather than dropping it
    silently (D8).
    """
    from sati.config_schemas import (
        ModelArchitectureConfig,
        ModelConfig,
        SlicingConfig,
        UltralyticsModelConfig,
    )
    from sati.hashing import config_hash as calculate_config_hash, config_id

    if contract is None:
        if checkpoint is None:
            raise CheckpointContractError("either checkpoint or contract must be supplied")
        contract = extract_inference_contract(checkpoint)

    # Rebuild the contract's own view of itself *before* touching ``cfg``, so the
    # verifications below compare two independently stored things — the contract's
    # fields against the contract's digests. Hashing values just assigned to ``cfg``
    # from those same fields is a tautology that can never fail (D5).
    contract_slicing = SlicingConfig.model_validate(contract.slicing)
    contract_architecture = ModelArchitectureConfig.model_validate(
        contract.model["architecture"]
    )
    contract_model = ModelConfig(
        ultralytics=UltralyticsModelConfig(architecture=contract_architecture),
        num_classes=int(contract.model["num_classes"]),
        imgsz=int(contract.model["imgsz"]),
    )
    if model_config_hash(contract_model) != contract.hashes.get("model_config_hash"):
        raise CheckpointContractError("checkpoint model_config_hash failed verification")
    if preprocessing_hash(contract_slicing) != contract.hashes.get("preprocessing_hash"):
        raise CheckpointContractError("checkpoint preprocessing_hash failed verification")
    contract_class_mapping = {int(k): v for k, v in contract.class_mapping.items()}
    if class_mapping_hash(contract_class_mapping) != contract.hashes.get("class_mapping_hash"):
        raise CheckpointContractError("checkpoint class_mapping_hash failed verification")

    # ``cfg.task`` is never restored from the contract, so this stays a genuine
    # compatibility check on the run's own task rather than a self-comparison.
    if target_schema_hash(cfg) != contract.hashes["target_schema_hash"]:
        raise CheckpointContractError(
            "checkpoint target_schema_hash is incompatible with this SATI task"
        )

    for name in PINNED_SLICING_FIELDS:
        resolved, pinned = getattr(cfg.slicing, name), getattr(contract_slicing, name)
        if resolved != pinned:
            raise PreprocessingOverrideRefused(name, resolved, pinned)

    cfg.model.ultralytics.architecture = contract_architecture
    cfg.model.num_classes = contract_model.num_classes
    cfg.model.imgsz = contract_model.imgsz
    if pin_geometry:
        ignored = [
            name
            for name in GEOMETRY_SLICING_FIELDS
            if getattr(cfg.slicing, name) != getattr(contract_slicing, name)
        ]
        if ignored:
            warnings.warn(
                "export describes the trained pyramid: ignoring slice-geometry override "
                f"of {', '.join('slicing.' + name for name in ignored)}. The exported "
                "inference config records the checkpoint's own geometry.",
                stacklevel=2,
            )
        cfg.slicing = contract_slicing

    if command is not None:
        digest = calculate_config_hash(cfg, command)
        cfg.runtime.config_hash = digest
        cfg.runtime.config_id = config_id(digest)
    return contract


def _copy_or_link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def finalize_checkpoint(
    source: Path,
    *,
    role: str,
    output_dir: Path,
    contract: InferenceContract,
) -> tuple[Path, str]:
    staging = output_dir / f".{role}.staging.pt"
    output_dir.mkdir(parents=True, exist_ok=True)
    _copy_or_link(source, staging)
    embed_inference_contract(staging, contract)
    digest = checkpoint_hash(staging)
    destination = output_dir / f"{role}.{digest.removeprefix('sha256:')[:6]}.pt"
    os.replace(staging, destination)
    return destination, digest


def write_checkpoint_metadata(
    directory: Path,
    *,
    contract: InferenceContract,
    checkpoints: dict[str, tuple[Path, str]],
) -> Path:
    path = directory / CHECKPOINT_METADATA_NAME
    payload = {
        "schema_version": 1,
        "contract": contract.model_dump(mode="json"),
        "checkpoints": {
            role: {"path": artifact.name, "checkpoint_hash": digest}
            for role, (artifact, digest) in checkpoints.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    return path


def read_checkpoint_metadata(path: Path | str) -> dict[str, Any]:
    candidate = Path(path)
    if candidate.is_dir():
        candidate = candidate / CHECKPOINT_METADATA_NAME
    return json.loads(candidate.read_text())

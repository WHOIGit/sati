"""Shared base for user-facing SATI refusals.

A ``SatiError`` subclasses :class:`honbu.errors.HonbuError`: bad input, an unmet
precondition, or an invalid configuration — not an internal bug. Every CLI
command wraps execution in :func:`honbu.cli.exit_on_refusal`, turning any
``SatiError`` or Honbu refusal into a clean exit code ``1`` without a traceback
(and emitting structured JSON errors when ``--format json`` is active).

This module imports only :mod:`honbu.errors` so the CLI can reference the base
without pulling image/backend modules into startup.
"""

from __future__ import annotations

from honbu.errors import HonbuError


class SatiError(HonbuError):
    """User-facing refusal handled by the CLI as a clean exit (code 1)."""


class CheckpointContractError(SatiError, ValueError):
    """A checkpoint lacks a valid, verified SATI inference contract."""


class MissingDependencyError(SatiError, RuntimeError):
    """An optional or runtime dependency required by the invoked operation is missing."""


class PreprocessingOverrideRefused(SatiError):
    """A model-coupled preprocessing field disagrees with the checkpoint.

    Raised when the resolved ``slicing.nominal_slice_size`` or
    ``slicing.image_format`` differs from the value recorded in the checkpoint's
    inference contract. These two fields are pinned because the emitted slice
    size derives ``model.imgsz``: cutting tiles at one size while telling the
    backend another is a defect, not an experiment. The remaining slice geometry
    (level policy, overlap ratio, level cap) is overridable at infer/eval time.

    Refusal here is by value, not by override provenance — an authored config
    that disagrees with its checkpoint is as much an incompatibility as an inline
    override, and both stop the run.
    """

    def __init__(self, field_name: str, resolved: object, contract: object) -> None:
        super().__init__(
            f"slicing.{field_name} is pinned by the checkpoint's inference contract: "
            f"resolved {resolved!r}, contract {contract!r}. This field is model-coupled "
            f"and cannot be overridden at infer/eval/export time; override "
            f"slicing.level_policy, slicing.overlap_ratio, or slicing.max_levels instead, "
            f"or train a checkpoint at the slice size you want."
        )
        self.field_name = field_name
        self.resolved = resolved
        self.contract = contract


__all__ = [
    "CheckpointContractError",
    "MissingDependencyError",
    "PreprocessingOverrideRefused",
    "SatiError",
]

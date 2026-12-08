"""Torch-free advisory file locks for training targets, released on close."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, cast

from honbu.core.targets import MANIFEST_NAME, validate_destructive_target
from honbu.errors import RefusalError
from honbu.flow import Resolution, Run, open_run
from honbu.sweeps.outputs import writable_dirs

from sati.config_schemas import RootConfig
from sati.errors import SatiError
from sati.project import SATI_PROJECT

LOCK_DIRNAME = ".sati-locks"


def _try_lock(handle: BinaryIO, *, length: int = 1) -> bool:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, length)
        except OSError:
            return False
        return True

    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _file_is_locked(path: Path, *, length: int = 1) -> bool:
    try:
        handle = path.open("r+b")
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return False
    with handle:
        return not _try_lock(handle, length=length)


def _in_lock_dir(path: Path) -> bool:
    return any(os.path.normcase(part) == LOCK_DIRNAME for part in path.parts)


def _lock_path(run_dir: Path) -> Path:
    return run_dir.parent / LOCK_DIRNAME / run_dir.name


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """Hold the canonical target's sibling lock through prepare, fit, eval, and close."""
    target = run_dir.resolve()
    if _in_lock_dir(target):
        raise SatiError(
            f"training target uses the reserved lock directory {LOCK_DIRNAME}: {target}"
        )
    lock_path = _lock_path(target)
    if lock_path.resolve().is_relative_to(target):
        raise SatiError(f"lock path must stay outside the training target: {lock_path}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the inode after release so concurrent openers always lock the same file,
    # even while Honbu clears the run directory under --clobber.
    with lock_path.open("a+b") as handle:
        if not _try_lock(handle):
            raise SatiError(
                f"{target} is in use by another sati process; wait for it to "
                "finish (or stop it) before resuming this run"
            )
        yield


def run_is_locked(run_dir: Path) -> bool:
    """Probe existing locks without creating directories or lock files."""
    target = run_dir.resolve()
    return _file_is_locked(_lock_path(target))


@contextmanager
def open_training_run(
    resolution: Resolution,
    *,
    composed: Mapping[str, Any],
    argv_text: str,
    clobber: bool,
    resume: bool,
    parent: Mapping[str, Any] | None = None,
) -> Iterator[Run]:
    """Open Honbu's run while holding the target's advisory lock through final manifest write."""
    target = resolution.target
    if target is None:
        raise SatiError("training requires a run directory")
    if resume and clobber:
        raise SatiError("clobber and resume are mutually exclusive; choose one")
    if resume:
        if not (target / MANIFEST_NAME).is_file():
            raise RefusalError(f"nothing to resume in {target}")
    else:
        output_root = cast(RootConfig, resolution.config).output_root
        validate_destructive_target(target, containment_root=output_root)
    lock_dir = _lock_path(target.resolve()).parent.resolve()
    for directory in writable_dirs(resolution.config, resolution.command):
        leaf = directory.resolve()
        if _in_lock_dir(leaf) or leaf.is_relative_to(lock_dir) or lock_dir.is_relative_to(leaf):
            raise SatiError(f"training output overlaps a reserved lock directory: {leaf}")
    with run_lock(target), open_run(
        resolution,
        composed=composed,
        project=SATI_PROJECT,
        argv_text=argv_text,
        clobber=clobber,
        resume=resume,
        parent=parent,
    ) as run:
        yield run

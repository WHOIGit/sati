"""Tests for the standalone ``sati-synth`` CLI entrypoint and import boundary."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from synth_dataset_builder import cli as synth_cli


def test_sati_synth_help_exits_zero_and_default_reports_design_doc(capsys):
    with pytest.raises(SystemExit) as excinfo:
        synth_cli.main(["--help"])
    assert excinfo.value.code == 0
    help_out = capsys.readouterr().out
    assert "sati-synth" in help_out
    assert "DESIGN-DOC-SYNTH" in help_out

    code = synth_cli.main([])
    assert code == 1
    err_out = capsys.readouterr().err
    assert "DESIGN-DOC-SYNTH" in err_out


def test_synth_dataset_builder_has_zero_sati_imports():
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "synth_dataset_builder"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files

    offenders: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "sati" or alias.name.startswith("sati."):
                        offenders.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "sati" or mod.startswith("sati."):
                    offenders.append(f"{path.name}: from {mod} import ...")
    assert offenders == []

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, synth_dataset_builder.cli as c; "
                "assert not any(m == 'sati' or m.startswith('sati.') for m in sys.modules); "
                "c.main(['--help'])"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "sati-synth" in proc.stdout

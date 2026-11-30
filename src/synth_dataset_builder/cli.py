"""Minimal CLI entry point for ``sati-synth`` (DESIGN-DOC-SYNTH)."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build the ``sati-synth`` command-line argument parser."""
    return argparse.ArgumentParser(
        prog="sati-synth",
        description=(
            "Standalone procedural synthetic dataset builder and SATI diagnostic "
            "stress suite (DESIGN-DOC-SYNTH)."
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``sati-synth`` console script."""
    parser = build_parser()
    parser.parse_args(argv)
    print(
        "sati-synth: the synthetic dataset builder pipeline specified in "
        "DESIGN-DOC-SYNTH is not implemented yet.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

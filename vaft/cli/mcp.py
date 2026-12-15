"""``vaft mcp``: serve VAFT's discovery tools (and, on opt-in, its workflow-execution tools) to an MCP client over stdio.

Equivalent to ``python -m vaft.mcp``.  Register it with a client, for example
``claude mcp add vaft -- vaft mcp``.  Needs ``pip install 'vaft[mcp]'``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable


def _parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="vaft mcp",
        description=(
            "Run the local VAFT MCP server on stdio (help topics, formula/process catalogs, "
            "validation checks, plots, packaged samples, boundaries; read-only). With "
            "VAFT_MCP_EXECUTION=1 and VAFT_EXECUTION_DIR it also plans, submits, follows and "
            "compares registered workflow runs through VAFT's execution backends and policy. "
            "Needs: pip install 'vaft[mcp]'."
        ),
    )


def main(argv: Iterable[str] | None = None) -> int:
    _parser().parse_args(list(argv) if argv is not None else None)
    from vaft.mcp.server import main as serve

    return serve()


__all__ = ["main"]

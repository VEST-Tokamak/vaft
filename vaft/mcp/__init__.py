"""A local Model Context Protocol server over VAFT discovery and, on opt-in, workflow execution.

MCP clients (Claude Code, Codex and others) can ask this server what VAFT can
do -- help topics, the formula and process catalogs, validation checks, the
plot registry and its declared data paths, packaged reference shots and the
operational-boundary registry -- and pull bounded numerical views of the
packaged reference data through VAFT's own extraction layer.

    pip install 'vaft[mcp]'
    python -m vaft.mcp            # or: vaft mcp   (stdio transport)

It is an adapter, not a second API: every answer comes from an existing VAFT
function.  The read tools write nothing, contact no server, run no solver or
pipeline and execute no caller-supplied code.  The execution tools
(:mod:`vaft.mcp._execution`, registered only with ``VAFT_MCP_EXECUTION=1``)
plan, submit, follow and compare runs of registered workflows through
:mod:`vaft.code` backends and their execution policy -- never an arbitrary
command.  Importing :mod:`vaft.mcp` does not
import the ``mcp`` SDK; :func:`build_server` does.
"""

from __future__ import annotations

from importlib import import_module

__all__ = ["build_server", "main"]


def __getattr__(name: str):
    if name in __all__:
        value = getattr(import_module(".server", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

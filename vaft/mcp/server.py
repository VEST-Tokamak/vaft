"""The stdio MCP server: VAFT's tools registered with the ``mcp`` SDK.

The read tools are always there. The execution tools (plan, submit, follow,
cancel and compare workflow runs; :mod:`vaft.mcp._execution`) are registered
only when the server's user opts in with ``VAFT_MCP_EXECUTION=1`` and
``VAFT_EXECUTION_DIR``; each tool carries the MCP annotations of what it
actually does.

The SDK is imported only inside :func:`build_server` and :func:`main`, so this
module (and the API reference that imports it) works on an installation
without ``vaft[mcp]``.

Two things keep the stdio transport intact.  Tools run in a worker thread,
one at a time, so a slow extraction never blocks the protocol's event loop.
And :func:`main` moves the JSON-RPC stream onto a private duplicate of file
descriptor 1 and points descriptor 1 at stderr: a ``print`` from Python, C or
Fortran code that VAFT calls lands in stderr instead of corrupting the stream.
"""

from __future__ import annotations

import functools
import inspect
import io
import os
import sys
import threading
import traceback
import typing
from typing import Any

from vaft._help._registry import NAME, REFERENCE_MACHINE, TAGLINE

__all__ = ["INSTRUCTIONS", "build_server", "instructions", "main", "registered_tools"]

_DISCOVERY = (
    f"{TAGLINE} {REFERENCE_MACHINE} Start with "
    "get_capabilities. Formulas, processes, validation checks, plots and boundaries "
    "each have a search/list tool and a describe tool; get_plot_requirements gives "
    "the data paths a plot reads; extract_plot_data returns bounded numbers from a "
    "packaged reference shot (list_samples). Datasets (a shot, or a local artifact) "
    "are inspected with inspect_dataset, inspect_data_path, list_equilibrium_times and "
    "get_equilibrium_summary; slices are matched by time, never by index. Campaign "
    "results (equilibrium states, kinetic profiles, transport, stability, Z_eff, "
    "confinement, operating space) are atlas tables: list_atlas_tables, then "
    "describe_atlas_table for units, rules and caveats before query_atlas_table. "
    "Every result reports what it shortened under 'truncated'."
)

READ_ONLY_NOTE = " Nothing here writes data, runs a solver or executes code."

#: The instructions of the default, read-only server.
INSTRUCTIONS = f"Read-only access to {NAME}. " + _DISCOVERY + READ_ONLY_NOTE

EXECUTION_NOTE = (
    " Execution tools are enabled: list_workflows and describe_workflow name what can run; "
    "validate_workflow_config and plan_workflow check a run and return a plan id and digest; "
    "submit_workflow launches a plan only with its digest, through a VAFT execution backend whose "
    "policy (limits, approvals, audit) may refuse it; get_execution_status, get_resource_usage, "
    "get_execution_logs and inspect_failures follow it; cancel_execution stops one this server "
    "submitted; compare_execution_results and get_benchmark_report judge results. Registered "
    "workflows and their run keys only -- no arbitrary commands. The discovery tools above are "
    "read-only; plan_workflow writes a plan record, submit_workflow and resume_workflow start "
    "solvers, cancel_execution stops work."
)


def instructions(execution: bool) -> str:
    """The server's instructions for the tool set it registers."""
    if not execution:
        return INSTRUCTIONS
    return f"Access to {NAME}: read tools, and workflow execution tools the server's user enabled. " + (
        _DISCOVERY + EXECUTION_NOTE
    )


_INSTALL_HINT = "the VAFT MCP server needs the MCP SDK: pip install 'vaft[mcp]'"

#: VAFT, Matplotlib and the loaders are not written for concurrent calls.
_CALL_LOCK = threading.Lock()


def _resolved_signature(function) -> inspect.Signature:
    """``function``'s signature with its string annotations evaluated where it was defined."""
    hints = typing.get_type_hints(function)
    signature = inspect.signature(function)
    return signature.replace(
        parameters=[p.replace(annotation=hints.get(p.name, p.annotation)) for p in signature.parameters.values()],
        return_annotation=hints.get("return", signature.return_annotation),
    )


def _description(function) -> str:
    text = inspect.getdoc(function) or ""
    if function.__name__ == "extract_plot_data":
        from ._tools import extraction_option_names

        try:
            names = extraction_option_names()
        except Exception as error:  # noqa: BLE001 - the description must not stop the server
            names = (f"(unavailable here: {type(error).__name__})",)
        text += "\n\nAllowed options keys: " + ", ".join(names) + "."
    return text


def _threaded(function, tool_error):
    """An async tool running ``function`` in a worker thread, VAFT errors made tool errors."""
    import anyio

    from ._tools import _message, _redacted

    def guarded(**kwargs: Any):
        with _CALL_LOCK:
            try:
                return function(**kwargs)
            except (LookupError, ValueError, TypeError, FileNotFoundError) as error:
                raise tool_error(_redacted(_message(error))) from None
            except Exception as error:  # noqa: BLE001 - FastMCP would format it unredacted
                # An unexpected failure (OSError, RuntimeError, a VAFT bug): the class and
                # the redacted message reach the client, the traceback stays on stderr.
                traceback.print_exc(file=sys.stderr)
                raise tool_error(_redacted(f"{type(error).__name__}: {_message(error)}")) from None

    @functools.wraps(function)
    async def call(**kwargs: Any):
        return await anyio.to_thread.run_sync(functools.partial(guarded, **kwargs))

    call.__signature__ = _resolved_signature(function)
    return call


_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}


def registered_tools(environ=None) -> list[tuple[Any, dict[str, bool]]]:
    """``(function, annotations)`` for every tool the server registers in this environment."""
    from ._execution import EXECUTION_TOOLS, execution_enabled
    from ._tools import TOOLS

    tools = [(function, dict(_READ_ONLY)) for function in TOOLS]
    if execution_enabled(environ):
        tools += [(function, dict(annotations)) for function, annotations in EXECUTION_TOOLS]
    return tools


def build_server():
    """A ``FastMCP`` server named ``vaft``: the read tools, and the execution tools when enabled."""
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError as error:
        raise ImportError(f"{_INSTALL_HINT} ({error})") from error

    from ._execution import execution_enabled

    server = FastMCP("vaft", instructions=instructions(execution_enabled()), log_level="WARNING")
    for function, hints in registered_tools():
        server.add_tool(
            _threaded(function, ToolError),
            name=function.__name__,
            title=function.__name__.replace("_", " ").capitalize(),
            description=_description(function),
            annotations=ToolAnnotations(**hints),
        )
    return server


def _protocol_stdout() -> io.TextIOWrapper:
    """Keep the real stdout for the protocol and send everything else on fd 1 to stderr."""
    sys.stdout.flush()
    protocol = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return io.TextIOWrapper(os.fdopen(protocol, "wb"), encoding="utf-8")


async def _serve(server, stdout: io.TextIOWrapper) -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    async with stdio_server(stdout=anyio.wrap_file(stdout)) as (read_stream, write_stream):
        # What FastMCP.run_stdio_async does, with the protected stream.
        await server._mcp_server.run(
            read_stream, write_stream, server._mcp_server.create_initialization_options()
        )


def main(argv: list[str] | None = None) -> int:
    """Serve VAFT over stdio until the client closes the stream."""
    del argv  # no options yet; kept so ``vaft mcp`` and ``python -m vaft.mcp`` share a signature
    os.environ.setdefault("MPLBACKEND", "Agg")  # never open a window from a tool call
    try:
        server = build_server()
    except ImportError as error:
        print(f"vaft mcp: {error}", file=sys.stderr)
        return 1
    import anyio

    anyio.run(_serve, server, _protocol_stdout())
    return 0

"""``python -m vaft.mcp``: run the VAFT MCP server on stdio (read tools; execution tools on opt-in)."""

from vaft.mcp.server import main

raise SystemExit(main())

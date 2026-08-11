"""MCP connectors — reaching enterprise systems without hard-wiring them.

MCP is what keeps the orchestration layer independent of where a system lives.
The agent calls a typed tool; the MCP server on the other side owns the
credentials and the transport. Two consequences that matter in an enterprise
setting:

  * The orchestrator never holds credentials for the systems it drives. A
    server hosted on a different cloud authenticates with its own managed
    identity, and the orchestrator only ever sees the structured result.
  * A connector written once is reusable by every team's agents, which is the
    difference between an integration and a platform.

`tool_filter` is an allowlist, and it is deliberate. An MCP server exposes
whatever its authors decided to expose, and it can change on their release
schedule, not yours. Naming the tools you accept means a newly added
`delete_records` does not silently become reachable by your agent.

Nothing here is imported by `agent.py` — attach a toolset to an agent's `tools`
list only once the server is actually reachable, or the agent fails to start.
"""

from __future__ import annotations

import os

from google.adk.tools.mcp_tool import (
    McpToolset,
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from mcp import StdioServerParameters


def local_filesystem_toolset(root: str) -> McpToolset:
    """A locally spawned MCP server, over stdio.

    Useful for development and for connectors that wrap a CLI. The server runs
    as a child process, so its permissions are the ones you launch it with —
    scope `root` tightly.
    """
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command="npx",
                args=["-y", "@modelcontextprotocol/server-filesystem", root],
            ),
            timeout=20,
        ),
        tool_filter=["read_file", "list_directory"],  # no write tools over stdio here
    )


def remote_toolset(url: str, token: str | None = None) -> McpToolset:
    """A remote MCP server over streamable HTTP.

    This is the shape an internal system takes when it is hosted elsewhere —
    a different cloud, a different team, a different release cycle. The token
    is attached to the transport, not passed through the model: the agent never
    sees it, so no prompt can extract it.
    """
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=url,
            headers=headers,
            timeout=30,
        ),
        tool_filter=["search_records", "get_record"],
        tool_name_prefix="crm",  # avoids collisions when several servers are attached
    )


def toolsets_from_env() -> list[McpToolset]:
    """Attach only the connectors this environment actually has.

    Returns an empty list when nothing is configured, which is what lets the
    demo run standalone.
    """
    toolsets: list[McpToolset] = []

    if root := os.getenv("MCP_FILESYSTEM_ROOT"):
        toolsets.append(local_filesystem_toolset(root))

    if url := os.getenv("MCP_REMOTE_URL"):
        toolsets.append(remote_toolset(url, os.getenv("MCP_REMOTE_TOKEN")))

    return toolsets

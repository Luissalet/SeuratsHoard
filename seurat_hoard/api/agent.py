"""/api/agent/* - the bridge used by mcp_server.py (Bearer token from <DATA_DIR>/mcp-token)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from ..agent_tools import AGENT_INSTRUCTIONS, call_tool, tool_catalog
from ..hoard_link import agentkit
from ..studio import TOOLS as STUDIO_TOOLS
from .deps import services


def _tools():
    return tool_catalog() + agentkit.tool_catalog(STUDIO_TOOLS)


def _call(name: str, arguments: dict[str, Any], request: Request) -> Any:
    if any(tool.name == name for tool in STUDIO_TOOLS):
        return agentkit.call_tool(STUDIO_TOOLS, services(request), name, arguments)
    return call_tool(services(request), name, arguments)


router = APIRouter()
router.include_router(agentkit.make_agent_router(tools_fn=_tools, call_fn=_call, token_fn=lambda request: services(request).token,
                                        instructions=AGENT_INSTRUCTIONS, app_name="seurat"))

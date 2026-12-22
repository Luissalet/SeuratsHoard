"""/api/agent/* - the bridge used by mcp_server.py (Bearer token from <DATA_DIR>/mcp-token)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse

from ..agent_tools import AGENT_INSTRUCTIONS, LINK_HEALTH, call_tool, tool_catalog
from ..hoard_link import agentkit
from ..hoard_link.tokens import check_bearer
from ..studio import TOOLS as STUDIO_TOOLS
from .deps import services


def _tools():
    return tool_catalog() + agentkit.tool_catalog(STUDIO_TOOLS)


def _call(name: str, arguments: dict[str, Any], request: Request) -> Any:
    if any(tool.name == name for tool in STUDIO_TOOLS):
        return agentkit.call_tool(STUDIO_TOOLS, services(request), name, arguments)
    return call_tool(services(request), name, arguments)


async def route_link_health(request: Request, call_next):
    """Answer the passive probe before the shared audit and skills hooks."""
    path = request.url.path
    canonical = "/api/agent/call"
    if request.method != "POST" or path not in (canonical, canonical + "/"):
        return await call_next(request)
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type and media_type != "application/json" and not (
        media_type.startswith("application/") and media_type.endswith("+json")
    ):
        return await call_next(request)
    try:
        body = await request.json()
    except ValueError:
        return await call_next(request)
    if not isinstance(body, dict) or body.get("name") != LINK_HEALTH:
        return await call_next(request)

    if not check_bearer(request.headers.get("authorization"), services(request).token):
        return JSONResponse({"error": "Invalid MCP token.", "code": "unauthorized"}, status_code=401)
    if path != canonical:
        return RedirectResponse(request.url.replace(path=canonical), status_code=307)
    if body.get("arguments") not in (None, {}):
        return JSONResponse({"error": "Link health takes no arguments.", "code": "invalid_arguments"}, status_code=400)
    return JSONResponse(_call(LINK_HEALTH, {}, request))


router = APIRouter()
router.include_router(agentkit.make_agent_router(tools_fn=_tools, call_fn=_call, token_fn=lambda request: services(request).token,
                                        instructions=AGENT_INSTRUCTIONS, app_name="seurat",
                                        proposals=lambda request: services(request).proposals))

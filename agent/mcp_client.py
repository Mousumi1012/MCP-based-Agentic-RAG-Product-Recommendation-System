import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MCP_SERVER_PATH = PROJECT_ROOT / "mcp_server" / "product_server.py"


def _decode_tool_result(result: Any) -> Any:
    """
    MCP tool results may come back as structured content or text content.
    This helper converts the response into normal Python data.
    """

    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured

    content = getattr(result, "content", None)

    if not content:
        return result

    first_item = content[0]
    text = getattr(first_item, "text", None)

    if text is None:
        return first_item

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


async def _call_mcp_tool_async(tool_name: str, arguments: dict | None = None) -> Any:
    """
    Starts the product MCP server, calls one tool, and returns the result.
    """

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            result = await session.call_tool(
                tool_name,
                arguments or {},
            )

            return _decode_tool_result(result)


def call_mcp_tool(tool_name: str, arguments: dict | None = None) -> Any:
    """
    Synchronous wrapper so agent.py can call MCP tools easily.
    """

    return asyncio.run(_call_mcp_tool_async(tool_name, arguments))
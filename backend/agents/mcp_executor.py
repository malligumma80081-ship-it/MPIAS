import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent


class MCPToolExecutor:

    def __init__(self):
        self.stack = AsyncExitStack()
        self.session = None

    async def connect(self):
        project_root = Path(__file__).resolve().parents[3]

        server_script = (
            project_root
            / "backend"
            / "mcp_server"
            / "server.py"
        )

        if not server_script.exists():
            raise FileNotFoundError(
                f"MCP server not found: {server_script}"
            )

        params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_script)],
            env=None,
        )
        read_stream, write_stream = await self.stack.enter_async_context(
            stdio_client(params)
        )
        self.session = await self.stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self.session.initialize()
    async def execute(self, tool_name: str, payload: dict) -> dict:
        if self.session is None:
            raise RuntimeError("MCP client is not connected.")
        response = await self.session.call_tool(
            tool_name,
            arguments=payload
        )
        if response.is_error:
            raise RuntimeError(f"MCP tool failed: {tool_name}")
        output = []
        for item in response.content:
            if isinstance(item, TextContent):
                try:
                    output.append(json.loads(item.text))
                except json.JSONDecodeError:
                    output.append({"text": item.text})
        return {
            "tool": tool_name,
            "content": output,
        }
    async def close(self):
        await self.stack.aclose()
        self.session = None
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server_params = StdioServerParameters(
    command=sys.executable,
    args=["-m", "backend.mcp_server.server"],
    env=None
)

async def main():

    async with stdio_client(server_params) as (
        read_stream,
        write_stream
    ), ClientSession(
        read_stream,
        write_stream
    ) as session:

        await session.initialize()

        # Discover tools
        tools_result = await session.list_tools()

        print("\nAVAILABLE MPIAS TOOLS")

        for tool in tools_result.tools:
            print(
                tool.name,
                "-",
                tool.description
            )

        # Test NLP tool
        result = await session.call_tool(
            "clinical_text_analysis",
            {
                "clinical_text": (
                    "The fictional study reported "
                    "a fasting glucose measurement."
                )
            }
        )

        print("\nNLP TOOL RESPONSE")

        for content in result.content:
            text = getattr(content, "text", None)
            if text is not None:
                print(text)

if __name__ == "__main__":
    asyncio.run(main())
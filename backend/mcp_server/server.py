
import sys
from pathlib import Path

# --------------------------------------------------
# 1. Configure project root for Python imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------
# 2. Import MCP server
# --------------------------------------------------

from mcp.server.mcpserver import MCPServer

# --------------------------------------------------
# 3. Import MPIAS MCP tools
# --------------------------------------------------
from backend.mcp_server.tools.ann_tools import register_ann_tools
from backend.mcp_server.tools.cnn_tools import register_cnn_tools
from backend.mcp_server.tools.nlp_tools import register_nlp_tools
from backend.mcp_server.tools.rag_tools import register_rag_tools

# --------------------------------------------------
# 4. Initialize MCP server
# --------------------------------------------------

mcp = MCPServer("MPIAS Medical Research Server")


# --------------------------------------------------
# 5. Register all tools
# --------------------------------------------------

def register_all_tools():

    register_ann_tools(mcp)

    register_cnn_tools(mcp)

    register_nlp_tools(mcp)

    register_rag_tools(mcp)


# --------------------------------------------------
# 6. Start MCP server
# --------------------------------------------------

register_all_tools()


if __name__ == "__main__":

    print("Starting MPIAS Medical Research MCP Server...")

    print(f"Project root: {PROJECT_ROOT}")

    mcp.run(transport="stdio")

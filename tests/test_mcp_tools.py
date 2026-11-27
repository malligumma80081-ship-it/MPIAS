import sys
from pathlib import Path

from backend.mcp_server.tools.ann_tools import register_ann_tools
from backend.mcp_server.tools.cnn_tools import register_cnn_tools
from backend.mcp_server.tools.nlp_tools import register_nlp_tools
from backend.mcp_server.tools.rag_tools import register_rag_tools

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

class FakeMCP:

    def __init__(self):
        self.tools = {}

    def tool(self):
        def decorator(function):
            self.tools[function.__name__] = function
            return function

        return decorator

def test_all_tools_registered():

    fake_mcp = FakeMCP()

    register_ann_tools(fake_mcp)
    register_cnn_tools(fake_mcp)
    register_nlp_tools(fake_mcp)
    register_rag_tools(fake_mcp)

    expected = {
        "ann_diabetes_prediction",
        "cnn_chest_xray_analysis",
        "clinical_text_analysis",
        "medical_evidence_search"
    }

    assert expected.issubset(
        set(fake_mcp.tools.keys())
    )

def test_empty_nlp_input():

    fake_mcp = FakeMCP()
    register_nlp_tools(fake_mcp)

    result = fake_mcp.tools["clinical_text_analysis"]("")

    assert result["status"] == "ERROR"
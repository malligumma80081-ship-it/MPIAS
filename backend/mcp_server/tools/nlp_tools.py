import sys
from pathlib import Path

from backend.mcp_server.security.tool_security import validate_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def register_nlp_tools(mcp):

    @mcp.tool()
    def clinical_text_analysis(
        clinical_text: str
    ) -> dict:
        """
        Extract entities and measurements from
        clinical research text.
        """

        valid, message = validate_text(clinical_text)

        if not valid:
            return {
                "status": "ERROR",
                "message": message
            }

        from backend.services.nlp_service import analyze_clinical_text

        result = analyze_clinical_text(clinical_text)

        return {
            "status": "SUCCESS",
            "entities": result,
            "human_review_required": True
        }
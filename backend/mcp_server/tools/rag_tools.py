import sys
from pathlib import Path

from backend.mcp_server.security.tool_security import validate_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
def register_rag_tools(mcp):

    @mcp.tool()
    def medical_evidence_search(
        question: str,
        source_name: str = ""
    ) -> dict:
        """
        Search the uploaded research collection and
        generate an evidence-grounded preliminary summary.
        """

        valid, message = validate_text(question)

        if not valid:
            return {
                "status": "ERROR",
                "message": message
            }

        from backend.services.rag_service import ask_medical_question

        result = ask_medical_question(
            question=question,
            source_name=source_name or None
        )

        return {
            "status": "SUCCESS",
            "research_result": result,
            "human_review_required": True
        }
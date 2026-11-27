import sys
from pathlib import Path

from backend.safety.output_guardrails import check_medical_output

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def test_unsafe_medical_statement():
    result = check_medical_output(
        "You definitely have diabetes."
    )

    assert result["passed"] is False


def test_research_summary():
    result = check_medical_output(
        "The fictional study reported descriptive changes."
    )

    assert result["passed"] is True
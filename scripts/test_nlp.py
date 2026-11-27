
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.services.nlp_service import (
    analyze_clinical_text,
)

clinical_text = """
Patient reports fever and persistent cough.

Medical history includes diabetes.

Current medication is Metformin 500 mg twice daily.

Recorded glucose is 160 mg/dL.
"""


result = analyze_clinical_text(
    clinical_text,
    use_transformer=False,
)


print(
    json.dumps(
        result,
        indent=4,
    )
)

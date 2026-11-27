
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.nlp.transformers.biomedical_ner import (
    extract_biomedical_entities,
)

text = (
    "Patient has diabetes and reports fever. "
    "Medication recorded: Metformin 500 mg."
)


print("Input:")
print(text)


entities = extract_biomedical_entities(
    text
)


print("\nBiomedical entities:")

for entity in entities:

    print(entity)

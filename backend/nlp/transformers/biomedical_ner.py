
from functools import lru_cache

from transformers import pipeline

MODEL_NAME = "d4data/biomedical-ner-all"


@lru_cache(maxsize=1)
def load_biomedical_ner():

    return pipeline(
        task="token-classification",
        model=MODEL_NAME,
        aggregation_strategy="simple",
    )


def extract_biomedical_entities(text: str):

    ner_pipeline = load_biomedical_ner()

    predictions = ner_pipeline(text)

    entities = []

    for item in predictions:

        entities.append({

            "text": item["word"],

            "label": item["entity_group"],

            "score": round(
                float(item["score"]),
                4,
            ),

            "start": item["start"],

            "end": item["end"],

            "source": "biomedical_transformer",

        })

    return entities

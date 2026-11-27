
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import (
    precision_recall_fscore_support,
)

from backend.nlp.extraction.medical_ner import (
    extract_entities,
)

BASE_DIR = Path(__file__).resolve().parents[3]

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "clinical_text"
    / "ner_test.json"
)


def evaluate_ner():

    with open(
        DATA_PATH,
        encoding="utf-8",
    ) as file:

        dataset = json.load(file)

    y_true = []

    y_pred = []

    entity_types = [
        "SYMPTOM",
        "DISEASE",
        "MEDICATION",
    ]

    for sample in dataset:

        text = sample["text"]

        expected = {
            (item["text"].lower(), item["label"])
            for item in sample["entities"]
        }

        predicted = {
            (item["text"].lower(), item["label"])
            for item in extract_entities(text)
        }

        # Evaluate exact text + label matches
        for entity in expected | predicted:

            y_true.append(
                int(entity in expected)
            )

            y_pred.append(
                int(entity in predicted)
            )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            zero_division=0,
        )
    )

    report = {

        "exact_entity_precision": float(precision),

        "exact_entity_recall": float(recall),

        "exact_entity_f1": float(f1),

        "evaluation_samples": len(dataset),

        "entity_types": entity_types,

    }

    print(
        json.dumps(
            report,
            indent=4,
        )
    )

    output_path = (
        BASE_DIR
        / "docs"
        / "nlp"
        / "ner_evaluation.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    return report


if __name__ == "__main__":

    evaluate_ner()

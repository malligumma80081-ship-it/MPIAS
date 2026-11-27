
import datetime
import json
from pathlib import Path


def save_model_metadata(
    model_name: str,
    version: str,
    model_path: str,
    metrics: dict,
    dataset_version: str,
):
    path = Path(model_path)

    if not path.exists():
        raise FileNotFoundError(path)

    metadata = {
        "model_name": model_name,
        "version": version,
        "model_path": str(path),
        "dataset_version": dataset_version,
        "metrics": metrics,
        "created_at": datetime.datetime.now(
            datetime.UTC
        ).isoformat(),
        "purpose": "Research and educational evaluation",
        "clinical_use_approved": False,
    }

    output_dir = Path("experiments") / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{version}_metadata.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    return output_file
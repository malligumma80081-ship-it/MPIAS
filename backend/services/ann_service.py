
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from backend.models.ann_model import MedicalANN
from backend.services.preprocessing import (
    FEATURES,
    clean_features,
    transform_features,
)

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "trained_models"

MODEL_PATH = MODEL_DIR / "ann_model.pth"

PREPROCESSOR_PATH = (
    MODEL_DIR / "ann_preprocessor.joblib"
)

METADATA_PATH = (
    MODEL_DIR / "ann_metadata.json"
)

@lru_cache(maxsize=1)
def load_ann_artifacts():

    required_files = [
        MODEL_PATH,
        PREPROCESSOR_PATH,
        METADATA_PATH,
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required model artifact missing: {path}"
            )

    device = torch.device("cpu")

    model = MedicalANN(
        input_features=len(FEATURES)
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.eval()

    preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    with open(
        METADATA_PATH,
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    return (
        model,
        preprocessor,
        metadata,
    )

def predict_diabetes_risk(payload: dict):

    model, preprocessor, metadata = (
        load_ann_artifacts()
    )

    input_df = pd.DataFrame(
        [
            {
                "preg": payload["pregnancies"],
                "plas": payload["glucose"],
                "pres": payload["blood_pressure"],
                "skin": payload["skin_thickness"],
                "insu": payload["insulin"],
                "mass": payload["bmi"],
                "pedi": payload[
                    "diabetes_pedigree_function"
                ],
                "age": payload["age"],
            }
        ]
    )

    cleaned = clean_features(input_df)

    scaled = transform_features(
        cleaned,
        preprocessor["imputer"],
        preprocessor["scaler"],
    )

    tensor = torch.tensor(
        np.asarray(scaled),
        dtype=torch.float32,
    )

    with torch.no_grad():

        logits = model(tensor)

        score = torch.sigmoid(
            logits
        ).item()

    threshold = float(
        metadata["threshold"]
    )

    predicted_class = int(
        score >= threshold
    )

    return {
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "predicted_class": predicted_class,
        "model_score": round(score, 4),
        "threshold": round(threshold, 4),
        "disclaimer": (
            "Experimental research output only. "
            "Not a medical diagnosis or clinical "
            "risk assessment."
        ),
    }
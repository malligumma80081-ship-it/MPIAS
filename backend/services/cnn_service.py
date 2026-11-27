
import json
from functools import lru_cache
from pathlib import Path

import PIL
import torch
from torchvision import transforms

from backend.models.cnn_model import MedicalCNN

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "trained_models"

MODEL_PATH = MODEL_DIR / "cnn_model.pth"

METADATA_PATH = MODEL_DIR / "cnn_metadata.json"

CLASSES = ["NORMAL", "PNEUMONIA"]

IMAGE_TRANSFORM = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

@lru_cache(maxsize=1)
def load_cnn_artifacts():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "CNN model weights are missing."
        )

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            "CNN metadata is missing."
        )

    model = MedicalCNN(
        num_classes=2
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.eval()

    with open(
        METADATA_PATH,
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    return model, metadata

def predict_image(image: PIL.Image.Image): # type: ignore

    model, metadata = load_cnn_artifacts()

    if image.width < 64 or image.height < 64:

        raise ValueError(
            "Image dimensions are too small."
        )

    if image.width > 10000 or image.height > 10000:

        raise ValueError(
            "Image dimensions exceed the supported limit."
        )

    image = PIL.ImageOps.exif_transpose( # type: ignore
        image
    ).convert("RGB")

    tensor = IMAGE_TRANSFORM(
        image
    ).unsqueeze(0)

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

    scores = {
        CLASSES[i]: round(
            float(probabilities[i]),
            4,
        )
        for i in range(len(CLASSES))
    }

    predicted_index = int(
        probabilities.argmax().item()
    )

    return {

        "model_name": metadata["model_name"],

        "model_version": metadata["version"],

        "predicted_class": CLASSES[predicted_index],

        "class_scores": scores,

        "disclaimer": (
            "Experimental research classification only. "
            "Not a medical diagnosis. Requires qualified "
            "clinical interpretation."
        ),
    }
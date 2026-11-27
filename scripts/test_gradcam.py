
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms

from backend.models.cnn_model import MedicalCNN
from backend.services.gradcam import GradCAM

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR / "trained_models" / "cnn_model.pth"
)

IMAGE_DIR = (
    BASE_DIR
    / "datasets"
    / "images"
    / "chest_xray"
    / "test"
    / "PNEUMONIA"
)

image_paths = list(IMAGE_DIR.glob("*.jpeg"))

if not image_paths:

    image_paths = list(IMAGE_DIR.glob("*.jpg"))

if not image_paths:

    raise FileNotFoundError(
        "No test image found."
    )

image_path = image_paths[0]

image = Image.open(
    image_path
).convert("RGB")

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

tensor = transform(image).unsqueeze(0) # type: ignore

model = MedicalCNN(num_classes=2)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )
)

model.eval()

gradcam = GradCAM(
    model,
    model.features[-1].block[0], # type: ignore
)

try:

    heatmap = gradcam.generate(tensor)

finally:

    gradcam.close()

plt.figure(figsize=(8, 6))

plt.imshow(image.resize((224, 224)))

plt.imshow(
    heatmap,
    cmap="jet",
    alpha=0.4,
)

plt.axis("off")

plt.title("Grad-CAM Research Visualization")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "docs" / "cnn_gradcam.png"
)

plt.close()

print("Grad-CAM saved successfully.")
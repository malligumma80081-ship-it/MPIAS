
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    roc_curve,
)

from backend.models.ann_model import MedicalANN
from backend.services.data_loader import load_and_split_data

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "trained_models"

model = MedicalANN()

model.load_state_dict(
    torch.load(
        MODEL_DIR / "ann_model.pth",
        map_location="cpu",
        weights_only=True,
    )
)

model.eval()

data = load_and_split_data()

X_test = data["X_test"]

y_test = data["y_test"]

with open(
    MODEL_DIR / "ann_metadata.json",
    encoding="utf-8",
) as file:

    metadata = json.load(file)

threshold = metadata["threshold"]

X_tensor = torch.tensor(
    X_test,
    dtype=torch.float32,
)

with torch.no_grad():

    probabilities = torch.sigmoid(
        model(X_tensor)
    ).numpy().ravel()

predictions = (
    probabilities >= threshold
).astype(int)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"],
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("ANN Confusion Matrix")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "docs" / "ann_confusion_matrix.png"
)

plt.close()

# ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities,
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {roc_auc:.3f}",
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ANN ROC Curve")

plt.legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / "docs" / "ann_roc_curve.png"
)

plt.close()

print("Evaluation visualizations saved.")

print("Confusion matrix:", cm)

print("ROC-AUC:", roc_auc)
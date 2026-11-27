
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from backend.models.cnn_model import MedicalCNN
from backend.services.image_loader import (
    get_image_loaders,
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "trained_models"

device = torch.device("cpu")

# Load model
model = MedicalCNN(num_classes=2)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "cnn_model.pth",
        map_location=device,
        weights_only=True,
    )
)

model.eval()

_, _, test_loader, classes = get_image_loaders()

y_true = []

y_pred = []

y_scores = []

# Inference
with torch.no_grad():

    for images, labels in test_loader:

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        predictions = logits.argmax(
            dim=1
        )

        y_true.extend(
            labels.numpy().tolist()
        )

        y_pred.extend(
            predictions.numpy().tolist()
        )

        y_scores.extend(
            probabilities[:, 1].numpy().tolist()
        )

# Classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=classes,
    output_dict=True,
    zero_division=0,
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=classes,
        zero_division=0,
    )
)

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes,
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("CNN Confusion Matrix")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "docs" / "cnn_confusion_matrix.png"
)

plt.close()

# ROC curve
auc_score = roc_auc_score(
    y_true,
    y_scores,
)

fpr, tpr, _ = roc_curve(
    y_true,
    y_scores,
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {auc_score:.3f}",
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("CNN ROC Curve")

plt.legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / "docs" / "cnn_roc_curve.png"
)

plt.close()

# Save evaluation results
results = {

    "classification_report": report,

    "roc_auc": float(auc_score),

    "confusion_matrix": cm.tolist(),
}

with open(
    MODEL_DIR / "cnn_evaluation.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        results,
        file,
        indent=4,
    )

print("\nCNN evaluation completed.")

print("ROC-AUC:", auc_score)

import json
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.models.ann_model import MedicalANN
from backend.services.data_loader import load_and_split_data
from backend.services.preprocessing import FEATURES

# -------------------------------------------------
# 1. CONFIGURATION
# -------------------------------------------------

MODEL_DIR = BASE_DIR / "trained_models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MODEL_PATH = MODEL_DIR / "ann_model.pth"

PREPROCESSOR_PATH = (
    MODEL_DIR / "ann_preprocessor.joblib"
)

METADATA_PATH = (
    MODEL_DIR / "ann_metadata.json"
)

SEED = 42

BATCH_SIZE = 32

EPOCHS = 100

LEARNING_RATE = 0.001

PATIENCE = 10

# -------------------------------------------------
# 2. REPRODUCIBILITY
# -------------------------------------------------

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

# -------------------------------------------------
# 3. LOAD DATASET
# -------------------------------------------------

data = load_and_split_data()

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# -------------------------------------------------
# 4. CONVERT TO PYTORCH TENSORS
# -------------------------------------------------

def make_dataset(X, y):

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
    )

    y_tensor = torch.tensor(
        y.reshape(-1, 1),
        dtype=torch.float32,
    )

    return TensorDataset(
        X_tensor,
        y_tensor,
    )

train_dataset = make_dataset(
    X_train,
    y_train,
)

val_dataset = make_dataset(
    X_val,
    y_val,
)

test_dataset = make_dataset(
    X_test,
    y_test,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# -------------------------------------------------
# 5. INITIALIZE ANN
# -------------------------------------------------

model = MedicalANN(
    input_features=len(FEATURES),
    dropout=0.30,
).to(device)

# Handle class imbalance using training labels only
positive_count = max(
    int(y_train.sum()),
    1,
)

negative_count = len(y_train) - positive_count

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=device,
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight,
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001,
)

# -------------------------------------------------
# 6. VALIDATION FUNCTION
# -------------------------------------------------

def calculate_validation_loss():

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(device)

            y_batch = y_batch.to(device)

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch,
            )

            total_loss += (
                loss.item() * len(X_batch)
            )

    return total_loss / len(val_dataset)

# -------------------------------------------------
# 7. TRAINING LOOP
# -------------------------------------------------

best_val_loss = float("inf")

epochs_without_improvement = 0

history = {
    "train_loss": [],
    "val_loss": [],
}

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)

        y_batch = y_batch.to(device)

        # Reset previous gradients
        optimizer.zero_grad()

        # Forward propagation
        logits = model(X_batch)

        # Calculate loss
        loss = criterion(
            logits,
            y_batch,
        )

        # Backpropagation
        loss.backward()

        # Update network weights
        optimizer.step()

        running_loss += (
            loss.item() * len(X_batch)
        )

    train_loss = (
        running_loss / len(train_dataset)
    )

    val_loss = calculate_validation_loss()

    history["train_loss"].append(train_loss)

    history["val_loss"].append(val_loss)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )

    # Early stopping and best model checkpoint
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH,
        )

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping triggered.")

        break

# -------------------------------------------------
# 8. LOAD BEST MODEL
# -------------------------------------------------

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True,
)

model.load_state_dict(state_dict)

model.eval()

# -------------------------------------------------
# 9. GET PREDICTION PROBABILITIES
# -------------------------------------------------

def predict_probabilities(X):

    tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.sigmoid(
            logits
        )

    return probabilities.cpu().numpy().ravel()

val_probabilities = predict_probabilities(
    X_val
)

# -------------------------------------------------
# 10. SELECT THRESHOLD ON VALIDATION DATA
# -------------------------------------------------

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        y_val,
        val_probabilities,
    )
)

if len(thresholds) == 0:

    best_threshold = 0.5

else:

    denominator = (
        precision_values[:-1]
        + recall_values[:-1]
    )

    f1_values = np.divide(
        2 * precision_values[:-1] * recall_values[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )

    best_threshold = float(
        thresholds[np.argmax(f1_values)]
    )

print(
    "\nSelected validation threshold:",
    round(best_threshold, 4),
)

# -------------------------------------------------
# 11. FINAL TEST EVALUATION
# -------------------------------------------------

test_probabilities = predict_probabilities(
    X_test
)

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

metrics = {

    "accuracy": float(
        accuracy_score(
            y_test,
            test_predictions,
        )
    ),

    "precision": float(
        precision_score(
            y_test,
            test_predictions,
            zero_division=0,
        )
    ),

    "recall": float(
        recall_score(
            y_test,
            test_predictions,
            zero_division=0,
        )
    ),

    "f1_score": float(
        f1_score(
            y_test,
            test_predictions,
            zero_division=0,
        )
    ),

    "roc_auc": float(
        roc_auc_score(
            y_test,
            test_probabilities,
        )
    ),

    "confusion_matrix": (
        confusion_matrix(
            y_test,
            test_predictions,
        ).tolist()
    ),
}

print("\nFINAL TEST RESULTS")

for name, value in metrics.items():

    print(f"{name}: {value}")

# -------------------------------------------------
# 12. SAVE PREPROCESSING OBJECTS
# -------------------------------------------------

joblib.dump(
    {
        "imputer": data["imputer"],
        "scaler": data["scaler"],
    },
    PREPROCESSOR_PATH,
)

# -------------------------------------------------
# 13. SAVE METADATA
# -------------------------------------------------

metadata = {

    "model_name": "MedicalANN",

    "model_version": "1.0.0",

    "input_features": FEATURES,

    "input_feature_count": len(FEATURES),

    "architecture": [
        8,
        64,
        32,
        16,
        1,
    ],

    "threshold": best_threshold,

    "device": str(device),

    "metrics": metrics,

    "validation_loss": best_val_loss,
}

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
    )

# Save loss history
with open(
    MODEL_DIR / "ann_training_history.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        history,
        file,
        indent=4,
    )

print("\nANN TRAINING COMPLETED")

print("Model:", MODEL_PATH)

print("Preprocessor:", PREPROCESSOR_PATH)

print("Metadata:", METADATA_PATH)
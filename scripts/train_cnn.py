
# import json
# import random
# from pathlib import Path

# import numpy as np
# import torch
# from sklearn.model_selection import train_test_split
# from torch import nn
# from torch.utils.data import (
#     DataLoader,
#     Subset,
# )
# from torchvision import datasets

# from backend.models.cnn_model import MedicalCNN
# from backend.services.image_loader import (
#     BATCH_SIZE,
#     DATA_DIR,
#     eval_transform,
#     train_transform,
# )

# # ----------------------------------------
# # CONFIGURATION
# # ----------------------------------------

# BASE_DIR = Path(__file__).resolve().parents[1]

# MODEL_DIR = BASE_DIR / "trained_models"

# MODEL_DIR.mkdir(
#     parents=True,
#     exist_ok=True,
# )

# MODEL_PATH = MODEL_DIR / "cnn_model.pth"

# METADATA_PATH = MODEL_DIR / "cnn_metadata.json"

# SEED = 42

# EPOCHS = 15

# PATIENCE = 4

# LEARNING_RATE = 0.0005

# NUM_WORKERS = 0

# # ----------------------------------------
# # REPRODUCIBILITY
# # ----------------------------------------

# random.seed(SEED)

# np.random.seed(SEED)

# torch.manual_seed(SEED)

# device = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )

# print("Training device:", device)

# # ----------------------------------------
# # DATASET SPLIT
# # ----------------------------------------

# train_augmented = datasets.ImageFolder(
#     DATA_DIR / "train",
#     transform=train_transform,
# )

# train_evaluation = datasets.ImageFolder(
#     DATA_DIR / "train",
#     transform=eval_transform,
# )

# test_dataset = datasets.ImageFolder(
#     DATA_DIR / "test",
#     transform=eval_transform,
# )

# if train_augmented.classes != ["NORMAL", "PNEUMONIA"]:
#     raise ValueError("Unexpected class mapping.")

# if test_dataset.classes != train_augmented.classes:
#     raise ValueError("Train/test class mapping mismatch.")

# targets = np.array(
#     train_augmented.targets
# )

# indices = np.arange(
#     len(targets)
# )

# train_indices, val_indices = train_test_split(
#     indices,
#     test_size=0.15,
#     random_state=SEED,
#     stratify=targets,
# )

# train_dataset = Subset(
#     train_augmented,
#     train_indices,
# )

# val_dataset = Subset(
#     train_evaluation,
#     val_indices,
# )

# train_loader = DataLoader(
#     train_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=True,
#     num_workers=NUM_WORKERS,
#     pin_memory=torch.cuda.is_available(),
# )

# val_loader = DataLoader(
#     val_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=False,
#     num_workers=NUM_WORKERS,
# )

# test_loader = DataLoader(
#     test_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=False,
#     num_workers=NUM_WORKERS,
# )

# # ----------------------------------------
# # CLASS WEIGHTS
# # ----------------------------------------

# class_counts = np.bincount(
#     targets[train_indices],
#     minlength=2,
# )

# class_weights = (
#     len(train_indices)
#     /
#     (2.0 * class_counts)
# )

# weights = torch.tensor(
#     class_weights,
#     dtype=torch.float32,
#     device=device,
# )

# # ----------------------------------------
# # MODEL
# # ----------------------------------------

# model = MedicalCNN(
#     num_classes=2,
#     dropout=0.40,
# ).to(device)

# criterion = nn.CrossEntropyLoss(
#     weight=weights,
# )

# optimizer = torch.optim.AdamW(
#     model.parameters(),
#     lr=LEARNING_RATE,
#     weight_decay=0.0001,
# )

# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#     optimizer,
#     mode="min",
#     factor=0.5,
#     patience=2,
# )

# # ----------------------------------------
# # TRAINING FUNCTION
# # ----------------------------------------

# def train_one_epoch():

#     model.train()

#     total_loss = 0.0

#     for images, labels in train_loader:

#         images = images.to(device)

#         labels = labels.to(device)

#         optimizer.zero_grad()

#         logits = model(images)

#         loss = criterion(
#             logits,
#             labels,
#         )

#         loss.backward()

#         optimizer.step()

#         total_loss += (
#             loss.item() * images.size(0)
#         )

#     return total_loss / len(train_dataset)

# # ----------------------------------------
# # VALIDATION FUNCTION
# # ----------------------------------------

# def validate():

#     model.eval()

#     total_loss = 0.0

#     correct = 0

#     with torch.no_grad():

#         for images, labels in val_loader:

#             images = images.to(device)

#             labels = labels.to(device)

#             logits = model(images)

#             loss = criterion(
#                 logits,
#                 labels,
#             )

#             total_loss += (
#                 loss.item() * images.size(0)
#             )

#             predictions = logits.argmax(
#                 dim=1
#             )

#             correct += (
#                 predictions == labels
#             ).sum().item()

#     val_loss = (
#         total_loss / len(val_dataset)
#     )

#     val_accuracy = (
#         correct / len(val_dataset)
#     )

#     return val_loss, val_accuracy

# # ----------------------------------------
# # TRAINING LOOP
# # ----------------------------------------

# best_val_loss = float("inf")

# epochs_without_improvement = 0

# history = {
#     "train_loss": [],
#     "val_loss": [],
#     "val_accuracy": [],
# }

# for epoch in range(EPOCHS):

#     train_loss = train_one_epoch()

#     val_loss, val_accuracy = validate()

#     scheduler.step(val_loss)

#     history["train_loss"].append(
#         train_loss
#     )

#     history["val_loss"].append(
#         val_loss
#     )

#     history["val_accuracy"].append(
#         val_accuracy
#     )

#     print(
#         f"Epoch {epoch + 1}/{EPOCHS} | "
#         f"Train Loss: {train_loss:.4f} | "
#         f"Val Loss: {val_loss:.4f} | "
#         f"Val Accuracy: {val_accuracy:.4f}"
#     )

#     if val_loss < best_val_loss:

#         best_val_loss = val_loss

#         epochs_without_improvement = 0

#         torch.save(
#             model.state_dict(),
#             MODEL_PATH,
#         )

#     else:

#         epochs_without_improvement += 1

#     if epochs_without_improvement >= PATIENCE:

#         print("Early stopping activated.")

#         break

# # ----------------------------------------
# # SAVE BEST MODEL METADATA
# # ----------------------------------------

# metadata = {

#     "model_name": "MedicalCNN",

#     "version": "1.0.0",

#     "classes": train_augmented.classes,

#     "image_size": 224,

#     "architecture": "CustomCNN",

#     "normalization_mean": [
#         0.485, 0.456, 0.406
#     ],

#     "normalization_std": [
#         0.229, 0.224, 0.225
#     ],

#     "device": str(device),

#     "best_validation_loss": best_val_loss,
# }

# with open(
#     METADATA_PATH,
#     "w",
#     encoding="utf-8",
# ) as file:

#     json.dump(
#         metadata,
#         file,
#         indent=4,
#     )

# with open(
#     MODEL_DIR / "cnn_training_history.json",
#     "w",
#     encoding="utf-8",
# ) as file:

#     json.dump(
#         history,
#         file,
#         indent=4,
#     )

# print("\nCNN TRAINING COMPLETED")

# print("Saved model:", MODEL_PATH)


import gc
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from backend.models.cnn_model import MedicalCNN
from backend.services.image_loader import (
    DATA_DIR,
    eval_transform,
    train_transform,
)

# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "trained_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "cnn_model.pth"
METADATA_PATH = MODEL_DIR / "cnn_metadata.json"
HISTORY_PATH = MODEL_DIR / "cnn_training_history.json"

SEED = 42
EPOCHS = 1
PATIENCE = 2
LEARNING_RATE = 0.0005

# Low-memory configuration
BATCH_SIZE = 1
NUM_WORKERS = 0

# ----------------------------------------
# REPRODUCIBILITY
# ----------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if device.type == "cpu":
    torch.set_num_threads(2)

print("Training device:", device)
print("Batch size:", BATCH_SIZE)

# ----------------------------------------
# DATASET
# ----------------------------------------

train_augmented = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform,
)

train_evaluation = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=eval_transform,
)

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=eval_transform,
)

EXPECTED_CLASSES = ["NORMAL", "PNEUMONIA"]

if train_augmented.classes != EXPECTED_CLASSES:
    raise ValueError(
        f"Unexpected class mapping: {train_augmented.classes}"
    )

if test_dataset.classes != train_augmented.classes:
    raise ValueError("Train/test class mapping mismatch.")

targets = np.array(train_augmented.targets)
indices = np.arange(len(targets))

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.15,
    random_state=SEED,
    stratify=targets,
)

train_dataset = Subset(
    train_augmented,
    train_indices,
)

val_dataset = Subset(
    train_evaluation,
    val_indices,
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))

# ----------------------------------------
# DATALOADERS
# ----------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)

# ----------------------------------------
# CLASS WEIGHTS
# ----------------------------------------

class_counts = np.bincount(
    targets[train_indices],
    minlength=2,
)

class_weights = (
    len(train_indices) / (2 * class_counts)
)

weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device,
)

# ----------------------------------------
# MODEL
# ----------------------------------------

model = MedicalCNN(
    num_classes=2,
    dropout=0.40,
).to(device)

criterion = nn.CrossEntropyLoss(
    weight=weights,
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2,
)

# ----------------------------------------
# TRAINING FUNCTION
# ----------------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0.0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        if (batch_index + 1) % 100 == 0:
            print(
                f"  Processed {batch_index + 1}/"
                f"{len(train_loader)} batches"
            )

        del images, labels, logits, loss

    return total_loss / len(train_dataset)


# ----------------------------------------
# VALIDATION FUNCTION
# ----------------------------------------

def validate():

    model.eval()

    total_loss = 0.0
    correct = 0

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            del images, labels, logits, loss

    val_loss = total_loss / len(val_dataset)
    val_accuracy = correct / len(val_dataset)

    return val_loss, val_accuracy


# ----------------------------------------
# TRAINING LOOP
# ----------------------------------------

best_val_loss = float("inf")
epochs_without_improvement = 0

history = {
    "train_loss": [],
    "val_loss": [],
    "val_accuracy": [],
}

for epoch in range(EPOCHS):

    print(f"\nStarting epoch {epoch + 1}/{EPOCHS}")

    train_loss = train_one_epoch()

    val_loss, val_accuracy = validate()

    scheduler.step(val_loss)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH,
        )

        print("Best model saved.")

    else:

        epochs_without_improvement += 1

    gc.collect()

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping activated.")
        break


# ----------------------------------------
# SAVE METADATA
# ----------------------------------------

metadata = {
    "model_name": "MedicalCNN",
    "version": "1.0.0",
    "classes": train_augmented.classes,
    "image_size": 224,
    "architecture": "CustomCNN",
    "normalization_mean": [
        0.485, 0.456, 0.406
    ],
    "normalization_std": [
        0.229, 0.224, 0.225
    ],
    "device": str(device),
    "batch_size": BATCH_SIZE,
    "best_validation_loss": best_val_loss,
}

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(metadata, file, indent=4)

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(history, file, indent=4)

print("\nCNN TRAINING COMPLETED")
print("Saved model:", MODEL_PATH)
print("Saved metadata:", METADATA_PATH)
print("Saved history:", HISTORY_PATH)

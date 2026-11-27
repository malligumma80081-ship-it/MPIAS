
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "datasets"
    / "images"
    / "chest_xray"
)

IMAGE_SIZE = 224

BATCH_SIZE = 16

NUM_WORKERS = 0

# ImageNet normalization for pretrained ResNet50
MEAN = [0.485, 0.456, 0.406]

STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomRotation(
        degrees=5
    ),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.02, 0.02),
        scale=(0.95, 1.05),
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=MEAN,
        std=STD,
    ),
])

eval_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=MEAN,
        std=STD,
    ),
])

def get_image_loaders():

    train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=eval_transform,
    )

    # Ensure identical class-to-index mapping
    expected_classes = ["NORMAL", "PNEUMONIA"]

    if train_dataset.classes != expected_classes:
        raise ValueError(
            f"Unexpected class mapping: {train_dataset.classes}"
        )

    if (
        val_dataset.classes != train_dataset.classes
        or test_dataset.classes != train_dataset.classes
    ):
        raise ValueError(
            "Train, validation and test class mappings differ."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes,
    )

import torch

from backend.services.image_loader import (
    get_image_loaders,
)

train_loader, val_loader, test_loader, classes = (
    get_image_loaders()
)

print("Classes:", classes)

print("Training batches:", len(train_loader))

print("Validation batches:", len(val_loader))

print("Testing batches:", len(test_loader))

images, labels = next(iter(train_loader))

print("\nImage tensor shape:", images.shape)

print("Label tensor shape:", labels.shape)

print("Image dtype:", images.dtype)

print("Labels:", labels)

assert images.ndim == 4

assert images.shape[1:] == (3, 224, 224)

assert labels.ndim == 1

assert torch.isfinite(images).all()

print("\nImage pipeline working successfully!")
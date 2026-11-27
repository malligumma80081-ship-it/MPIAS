
import torch

from backend.models.cnn_model import MedicalCNN

model = MedicalCNN(
    num_classes=2
)

dummy_input = torch.randn(
    4,
    3,
    224,
    224,
)

output = model(dummy_input)

print("Input shape:", dummy_input.shape)

print("Output shape:", output.shape)

print("Trainable parameters:")

print(
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)

assert output.shape == (4, 2)

print("\nCNN architecture verified!")
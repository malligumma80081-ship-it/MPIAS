
from torch import nn
from torchvision.models import (
    ResNet50_Weights,
    resnet50,
)


def build_resnet50(
    num_classes=2,
    pretrained=True,
):

    weights = (
        ResNet50_Weights.DEFAULT
        if pretrained
        else None
    )

    model = resnet50(
        weights=weights
    )

    # Freeze pretrained backbone initially
    for parameter in model.parameters():

        parameter.requires_grad = False

    # Replace classification head
    input_features = model.fc.in_features

    model.fc = nn.Sequential( # type: ignore

        nn.Dropout(0.30),

        nn.Linear(
            input_features,
            num_classes,
        ),
    )

    return model
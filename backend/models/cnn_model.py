
from torch import nn


class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),
        )

    def forward(self, x):

        return self.block(x)

class MedicalCNN(nn.Module):

    def __init__(
        self,
        num_classes=2,
        dropout=0.40,
    ):

        super().__init__()

        self.features = nn.Sequential(

            # 3 -> 32
            ConvBlock(3, 32),

            # 32 -> 64
            ConvBlock(32, 64),

            # 64 -> 128
            ConvBlock(64, 128),

            # 128 -> 256
            ConvBlock(128, 256),
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(dropout),

            nn.Linear(
                256,
                num_classes,
            ),
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x
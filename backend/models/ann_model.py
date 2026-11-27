
import torch
from torch import nn


class MedicalANN(nn.Module):

    def __init__(
        self,
        input_features: int = 8,
        dropout: float = 0.30,
    ):

        super().__init__()

        self.network = nn.Sequential(

            # Input: 8 -> 64
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout),

            # 64 -> 32
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),

            # 32 -> 16
            nn.Linear(32, 16),
            nn.ReLU(),

            # 16 -> 1
            nn.Linear(16, 1),
        )

    def forward(self, x):

        # Returns raw logits
        return self.network(x)

    def predict_proba(self, x):

        self.eval()

        with torch.no_grad():

            logits = self.forward(x)

            probabilities = torch.sigmoid(
                logits
            )

        return probabilities
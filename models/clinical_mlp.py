"""MLP encoder for the existing preprocessed clinical feature vector."""
import torch.nn as nn

class ClinicalEncoder(nn.Module):
    """
    Encodes tabular clinical features into a dense embedding.

    Input:
        (B, num_clinical_features)

    Output:
        (B, clinical_embedding_dim)

    Purpose:
        Transform heterogeneous clinical variables into a compact
        latent representation that can be fused with MRI features.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=128,
        dropout=0.3,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.encoder(x)

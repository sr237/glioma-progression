"""Lightweight 3D CNN encoder for the eight MRI and segmentation channels."""
import torch
import torch.nn as nn
IN_CHANNELS = 8
CNN_OUT_DIM = 128

class CNN3DEncoder(nn.Module):
    """Shared volumetric encoder for one MRI examination.

    Input is ``(B, 8, D, H, W)``: four normalized MRI modalities followed
    by four binary mask channels (labels 1 through 4). The same encoder is
    applied to every timepoint in a patient's sequence.
    """

    def __init__(self, in_channels: int = IN_CHANNELS, out_dim: int = CNN_OUT_DIM):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.projection = nn.Linear(64, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected (B,C,D,H,W), got shape {tuple(x.shape)}")
        return self.projection(self.features(x).flatten(1))

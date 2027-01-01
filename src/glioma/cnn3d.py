"""3D ResNet-18 matching the MedicalNet layout (type A shortcuts, dilated late stages)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def conv3(in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1) -> nn.Conv3d:
    return nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=dilation,
                     dilation=dilation, bias=False)


class BasicBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.conv1 = conv3(in_ch, out_ch, stride, dilation)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = conv3(out_ch, out_ch, 1, dilation)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.stride = stride
        self.out_ch = out_ch

    def shortcut(self, x: torch.Tensor) -> torch.Tensor:
        """Parameter-free type A shortcut: subsample, then zero-pad channels."""
        if self.stride != 1:
            x = F.avg_pool3d(x, kernel_size=1, stride=self.stride)
        extra = self.out_ch - x.shape[1]
        if extra > 0:
            x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, extra))
        return x

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


def stage(in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        BasicBlock3D(in_ch, out_ch, stride, dilation),
        BasicBlock3D(out_ch, out_ch, 1, dilation),
    )


class MedicalNet3D(nn.Module):
    """Input (N, 1, D, H, W); output (N, 512)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        self.layer1 = stage(64, 64)
        self.layer2 = stage(64, 128, stride=2)
        self.layer3 = stage(128, 256, dilation=2)
        self.layer4 = stage(256, 512, dilation=4)

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x.mean(dim=(2, 3, 4))


def load_medicalnet(weights_path: str | Path) -> MedicalNet3D:
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith("conv_seg.")}
    network = MedicalNet3D()
    network.load_state_dict(state, strict=True)
    return network

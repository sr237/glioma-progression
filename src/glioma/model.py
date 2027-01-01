"""Small time-aware Cox network used for image and neural comparator variants."""

from __future__ import annotations

import torch
from torch import nn


class TimeAwareCox(nn.Module):
    def __init__(self, n_tab: int, img_dim: int = 2048, hidden: int = 32,
                 use_image: bool = True, use_tab: bool = True, use_gaps: bool = True):
        super().__init__()
        self.use_image = use_image
        self.use_tab = use_tab
        self.use_gaps = use_gaps
        if not use_image and not use_tab:
            raise ValueError("At least one input branch must be enabled")
        self.projection = nn.Sequential(nn.Dropout(0.25), nn.Linear(img_dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden + 1, hidden, batch_first=True)
        width = (hidden if use_image else 0) + (n_tab if use_tab else 0)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(width, 1))

    def forward(self, img, gaps, tab):
        pieces = []
        if self.use_image:
            gap_input = gaps if self.use_gaps else torch.zeros_like(gaps)
            sequence = torch.cat([self.projection(img), gap_input.unsqueeze(-1)], dim=-1)
            _, hidden = self.gru(sequence)
            pieces.append(hidden[-1])
        if self.use_tab:
            pieces.append(tab)
        return self.head(torch.cat(pieces, dim=1)).squeeze(-1)

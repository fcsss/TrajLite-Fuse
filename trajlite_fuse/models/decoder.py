from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .common import InvertedDepthwiseBlock


class BaseDecoder(nn.Module):
    """Decode a complete full-resolution luminance result."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        main_channels = base_channels * 2
        self.half_decoder = nn.Sequential(
            nn.Conv2d(main_channels + base_channels * 2, base_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            InvertedDepthwiseBlock(base_channels, kernel_size=5),
        )
        self.full_decoder = nn.Sequential(
            nn.Conv2d(base_channels + 2, base_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_channels, 1, 3, padding=1),
        )

    def forward(
        self,
        base_feature: torch.Tensor,
        infrared_detail: torch.Tensor,
        visible_detail: torch.Tensor,
        infrared: torch.Tensor,
        visible_y: torch.Tensor,
    ) -> torch.Tensor:
        up = F.interpolate(base_feature, size=infrared_detail.shape[-2:], mode="bilinear", align_corners=False)
        half = self.half_decoder(torch.cat((up, infrared_detail, visible_detail), dim=1))
        full = F.interpolate(half, size=infrared.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.full_decoder(torch.cat((full, infrared, visible_y), dim=1))
        return torch.sigmoid(logits)

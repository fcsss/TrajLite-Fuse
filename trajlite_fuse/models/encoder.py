from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .common import ChannelGate, InvertedDepthwiseBlock


@dataclass
class EncoderFeatures:
    detail: torch.Tensor
    main: torch.Tensor
    scene: torch.Tensor


class ModalityStem(nn.Module):
    def __init__(self, in_channels: int, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModalityAdaptiveSharedEncoder(nn.Module):
    """Modality-specific stems followed by a shared lightweight trunk."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        self.ir_stem = ModalityStem(1, base_channels)
        self.vi_stem = ModalityStem(1, base_channels)
        self.ir_embedding = nn.Parameter(torch.zeros(1, base_channels, 1, 1))
        self.vi_embedding = nn.Parameter(torch.zeros(1, base_channels, 1, 1))
        self.shared_detail = InvertedDepthwiseBlock(base_channels, kernel_size=5)
        self.to_main = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, base_channels * 2),
            nn.SiLU(inplace=True),
            InvertedDepthwiseBlock(base_channels * 2, kernel_size=5),
        )
    def _encode(self, x: torch.Tensor, stem: nn.Module, embedding: torch.Tensor) -> EncoderFeatures:
        detail = self.shared_detail(stem(x) + embedding)
        main = self.to_main(detail)
        # Keep the documented stride-8 encoder view without a second learned
        # scene branch.  The authoritative scene state is derived from B_hat
        # by MotionAlignedSceneBase, so a learned to_scene path was dead code.
        scene = F.avg_pool2d(main, kernel_size=2, stride=2)
        return EncoderFeatures(detail, main, scene)

    def forward(self, infrared: torch.Tensor, visible_y: torch.Tensor):
        return (
            self._encode(infrared, self.ir_stem, self.ir_embedding),
            self._encode(visible_y, self.vi_stem, self.vi_embedding),
        )


class BaseFeatureBuilder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.GroupNorm(1, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            ChannelGate(channels),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, infrared: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((infrared, visible, (infrared - visible).abs()), dim=1))

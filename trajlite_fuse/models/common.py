from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ChannelGate(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class InvertedDepthwiseBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 2, kernel_size: int = 5):
        super().__init__()
        hidden = channels * expansion
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size, padding=padding, groups=hidden, bias=False),
            nn.GroupNorm(1, hidden),
            nn.SiLU(inplace=True),
            ChannelGate(hidden),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def normalized_base_grid(
    batch: int, height: int, width: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)


def warp_with_flow(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp with normalized `(dx, dy)` flow."""
    if flow.shape[-2:] != x.shape[-2:]:
        flow = F.interpolate(flow, size=x.shape[-2:], mode="bilinear", align_corners=False)
    grid = normalized_base_grid(x.shape[0], x.shape[2], x.shape[3], x.device, x.dtype)
    return F.grid_sample(
        x,
        grid + flow.permute(0, 2, 3, 1),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )

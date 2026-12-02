from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def paste_rois(
    rois: torch.Tensor, boxes: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Map each ROI back to the full canvas with one batched grid sample."""
    batch, tracks = boxes.shape[:2]
    dtype, device = rois.dtype, rois.device
    ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    center = boxes[..., None, None, :2]
    size = boxes[..., None, None, 2:4].clamp_min(1e-4)
    global_points = torch.stack((xx, yy), dim=-1)
    local = (global_points - center) / (size * 0.5)
    grid = local.reshape(batch * tracks, height, width, 2)
    source = rois.reshape(
        batch * tracks, rois.shape[2], rois.shape[3], rois.shape[4]
    )
    pasted = F.grid_sample(
        source, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return pasted.reshape(batch, tracks, rois.shape[2], height, width)


class NormalizedTrackToPixel(nn.Module):
    def __init__(self, max_pixel_residual: float = 0.06):
        super().__init__()
        self.max_pixel_residual = max_pixel_residual

    def forward(
        self,
        base: torch.Tensor,
        residual_roi: torch.Tensor,
        mask_roi: torch.Tensor,
        boxes: torch.Tensor,
        alpha: torch.Tensor,
        valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        height, width = base.shape[-2:]
        residual_roi = residual_roi.clamp(
            -self.max_pixel_residual, self.max_pixel_residual
        )
        residual = paste_rois(residual_roi, boxes, height, width)
        masks = paste_rois(mask_roi.clamp(0, 1), boxes, height, width)
        raw = (
            alpha[..., None, None, None]
            * valid[..., None, None, None].to(base.dtype)
            * masks
        )
        denominator = 1.0 + raw.sum(dim=1, keepdim=True)
        weights = raw / denominator
        correction = (weights * residual).sum(dim=1)
        fused = (base + correction).clamp(0, 1)
        return {
            "fused": fused,
            "correction": correction,
            "weights": weights,
            "weight_sum": weights.sum(dim=1),
            "full_masks": masks,
            "full_residuals": residual,
        }

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .states import TrackState


def gather_tracks(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    view = indices.shape + (1,) * (tensor.ndim - 2)
    expand = indices.shape + tensor.shape[2:]
    return tensor.gather(1, indices.view(view).expand(expand))


def _roi_grid(boxes: torch.Tensor, output_size: int) -> torch.Tensor:
    coords = torch.linspace(
        -0.5, 0.5, output_size, device=boxes.device, dtype=boxes.dtype
    )
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    local = torch.stack((xx, yy), dim=-1)
    centers = boxes[..., None, None, :2]
    sizes = boxes[..., None, None, 2:4].clamp_min(1e-3)
    return (centers + local * sizes).clamp(0, 1).mul(2).sub(1)


def batched_roi_sample(
    feature: torch.Tensor, boxes: torch.Tensor, output_size: int
) -> torch.Tensor:
    """Vectorized BxR ROI sampling with no Python loop over tracks."""
    batch, tracks = boxes.shape[:2]
    batch_ids = (
        torch.arange(batch, device=feature.device)[:, None]
        .expand(batch, tracks)
        .reshape(-1)
    )
    source = feature.index_select(0, batch_ids)
    grid = _roi_grid(boxes, output_size).reshape(
        batch * tracks, output_size, output_size, 2
    )
    sampled = F.grid_sample(
        source, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return sampled.reshape(
        batch, tracks, feature.shape[1], output_size, output_size
    )


def matching_roi_sample(
    feature_per_track: torch.Tensor, boxes: torch.Tensor, output_size: int
) -> torch.Tensor:
    batch, tracks = boxes.shape[:2]
    source = feature_per_track.reshape(
        batch * tracks, 1, feature_per_track.shape[-2], feature_per_track.shape[-1]
    )
    grid = _roi_grid(boxes, output_size).reshape(
        batch * tracks, output_size, output_size, 2
    )
    sampled = F.grid_sample(
        source, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return sampled.reshape(batch, tracks, 1, output_size, output_size)


class LowRankFiLM(nn.Module):
    def __init__(self, channels: int, token_dim: int, rank: int = 4):
        super().__init__()
        self.channels = channels
        self.rank = rank
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.SiLU(inplace=True),
        )
        self.modulation = nn.Linear(token_dim, channels * 2 + rank)
        self.low_down = nn.Conv2d(channels, rank, 1, bias=False)
        self.low_up = nn.Conv2d(rank, channels, 1, bias=False)

    def forward(self, content: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:
        batch, tracks, channels, height, width = content.shape
        flat = content.reshape(batch * tracks, channels, height, width)
        hidden = self.body(flat).reshape(batch, tracks, channels, height, width)
        modulation = self.modulation(identity)
        gamma, beta, coefficients = torch.split(
            modulation, (channels, channels, self.rank), dim=-1
        )
        low = self.low_down(flat).reshape(
            batch, tracks, self.rank, height, width
        )
        low = low * torch.tanh(coefficients)[..., None, None]
        low = self.low_up(low.reshape(batch * tracks, self.rank, height, width))
        low = low.reshape(batch, tracks, channels, height, width)
        return (
            (1.0 + 0.1 * torch.tanh(gamma)[..., None, None]) * hidden
            + 0.1 * torch.tanh(beta)[..., None, None]
            + low
        )


class EvidenceGroundedLocalRefiner(nn.Module):
    """All decoded content comes from current IR, VI, and base feature ROIs."""

    def __init__(
        self,
        channels: int,
        token_dim: int = 96,
        roi_size: int = 12,
        max_pixel_residual: float = 0.06,
        low_rank: int = 4,
    ):
        super().__init__()
        self.roi_size = roi_size
        self.max_pixel_residual = max_pixel_residual
        self.mixer = nn.Sequential(
            nn.Linear(channels * 3 + token_dim, token_dim),
            nn.SiLU(inplace=True),
            nn.Linear(token_dim, 3),
        )
        self.modulated_body = LowRankFiLM(channels, token_dim, low_rank)
        self.mask_head = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
        )
        self.residual_head = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 1, 3, padding=1),
        )

    def forward(
        self,
        infrared: torch.Tensor,
        visible: torch.Tensor,
        base_feature: torch.Tensor,
        tracks: TrackState,
        coarse_masks: torch.Tensor,
        selected_indices: torch.Tensor,
        selected_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        boxes = gather_tracks(tracks.geometry.value[..., :4], selected_indices)
        identities = gather_tracks(tracks.identity.embedding, selected_indices)
        alpha = gather_tracks(tracks.writable_alpha, selected_indices)
        status_active = gather_tracks(tracks.active, selected_indices)
        valid = selected_valid & status_active

        local_ir = batched_roi_sample(infrared, boxes, self.roi_size)
        local_vi = batched_roi_sample(visible, boxes, self.roi_size)
        local_base = batched_roi_sample(base_feature, boxes, self.roi_size)
        pooled = torch.cat(
            (
                local_ir.mean((-1, -2)),
                local_vi.mean((-1, -2)),
                local_base.mean((-1, -2)),
                identities,
            ),
            dim=-1,
        )
        mix_weights = torch.softmax(self.mixer(pooled), dim=-1)
        content = (
            mix_weights[..., 0, None, None, None] * local_ir
            + mix_weights[..., 1, None, None, None] * local_vi
            + mix_weights[..., 2, None, None, None] * local_base
        )
        hidden = self.modulated_body(content, identities)
        selected_coarse = gather_tracks(coarse_masks, selected_indices)
        coarse_roi = matching_roi_sample(selected_coarse, boxes, self.roi_size)
        batch, count, channels, height, width = hidden.shape
        mask_logits = self.mask_head(
            torch.cat((hidden, content, coarse_roi), 2).reshape(
                batch * count, channels * 2 + 1, height, width
            )
        )
        residual_logits = self.residual_head(
            torch.cat((hidden, local_base), 2).reshape(
                batch * count, channels * 2, height, width
            )
        )
        fine_mask = torch.sigmoid(mask_logits).reshape(
            batch, count, 1, height, width
        )
        residual = self.max_pixel_residual * torch.tanh(residual_logits)
        residual = residual.reshape(batch, count, 1, height, width)
        valid5 = valid[..., None, None, None].to(residual.dtype)
        return {
            "boxes": boxes,
            "alpha": alpha * valid.to(alpha.dtype),
            "valid": valid,
            "mix_weights": mix_weights,
            "fine_mask_roi": fine_mask * valid5,
            "residual_roi": residual * valid5,
        }

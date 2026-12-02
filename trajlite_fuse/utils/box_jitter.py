"""Training-only box perturbations, separate from supervised target geometry."""
from __future__ import annotations

import math

import torch


def jitter_observation_boxes(
    boxes: torch.Tensor,
    valid: torch.Tensor,
    center_std: float = 0.02,
    size_std: float = 0.05,
    relative_center_std: float = 0.10,
    min_size: float = 0.01,
) -> torch.Tensor:
    """Perturb normalized cx/cy/w/h without mutating boxes or padded entries.

    Center noise has std min(center_std, relative_center_std * box_width/height).
    These are Gaussian standard deviations, not hard bounds on each draw.
    Detach the noise scale so box-size prediction cannot learn through it.
    """
    if any(not math.isfinite(v) or v < 0 for v in
           (center_std, size_std, relative_center_std)):
        raise ValueError("Box jitter standard deviations must be finite and non-negative")
    if not math.isfinite(min_size) or not 0 < min_size < 1:
        raise ValueError("Box jitter min_size must lie in (0, 1)")
    if boxes.shape[-1] != 4 or valid.shape != boxes.shape[:-1]:
        raise ValueError("Expected boxes [...,4] and matching valid mask")
    if center_std == 0 and size_std == 0:
        return boxes
    scale = (boxes[..., 2:4].detach() * relative_center_std).clamp(0, center_std)
    center_noise = scale * torch.randn_like(boxes[..., :2])
    size_noise = size_std * torch.randn_like(boxes[..., 2:4])
    perturbed = torch.cat(
        ((boxes[..., :2] + center_noise).clamp(0, 1),
         (boxes[..., 2:4] * (1 + size_noise)).clamp(min_size, 1)), dim=-1,
    )
    return torch.where(valid[..., None], perturbed, boxes)

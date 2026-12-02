from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class ProposalHead(nn.Module):
    """Current-frame center proposals; no learned or random object queries."""

    def __init__(
        self,
        channels: int,
        token_dim: int,
        top_n: int = 10,
        score_threshold: float = 0.25,
        min_size: float = 0.04,
        fp32_scores: bool = False,
        suppress_before_peaks: bool = False,
        isolate_auxiliary_gradients: bool = False,
    ):
        super().__init__()
        self.top_n = top_n
        self.score_threshold = score_threshold
        if not math.isfinite(min_size) or not 0 < min_size < 0.5:
            raise ValueError("proposal min_size must lie in (0, 0.5)")
        self.min_size = float(min_size)
        self.fp32_scores = bool(fp32_scores)
        # Legacy default preserves old checkpoint evaluation protocols.
        self.suppress_before_peaks = bool(suppress_before_peaks)
        self.isolate_auxiliary_gradients = bool(isolate_auxiliary_gradients)
        self.trunk = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.SiLU(inplace=True),
        )
        self.objectness = nn.Conv2d(channels, 1, 1)
        self.size = nn.Conv2d(channels, 2, 1)
        self.identity = nn.Conv2d(channels, token_dim, 1)

    @staticmethod
    def _gather_map(feature: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        flat = feature.flatten(2).transpose(1, 2)
        return flat.gather(1, indices[..., None].expand(-1, -1, flat.shape[-1]))

    def forward(
        self,
        infrared: torch.Tensor,
        visible: torch.Tensor,
        temporary_base: torch.Tensor,
        covered_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        feature = self.trunk(torch.cat((infrared, visible, temporary_base), 1))
        if self.fp32_scores:
            # Preserve small score differences before sigmoid/peak selection.
            # The same learned 1x1 head is used; trunk and other heads keep AMP.
            with torch.autocast(device_type=feature.device.type, enabled=False):
                logits = F.conv2d(feature.float(), self.objectness.weight.float(),
                                  self.objectness.bias.float())
        else:
            logits = self.objectness(feature)
        probability = torch.sigmoid(logits)
        peak_input = probability
        if self.suppress_before_peaks and covered_mask is not None:
            peak_input = probability * (1.0 - covered_mask.clamp(0, 1))
        peaks = peak_input.eq(F.max_pool2d(peak_input, 3, stride=1, padding=1))
        score_map = peak_input * peaks
        if not self.suppress_before_peaks and covered_mask is not None:
            score_map = score_map * (1.0 - covered_mask.clamp(0, 1))

        batch, _, height, width = score_map.shape
        count = min(self.top_n, height * width)
        scores, indices = score_map.flatten(1).topk(count, dim=1)
        x = (indices.remainder(width).to(feature.dtype) + 0.5) / width
        y = (torch.div(indices, width, rounding_mode="floor").to(feature.dtype) + 0.5) / height
        # Same forward values/heads. During discovery recovery, auxiliary
        # regression/identity heads learn without dominating the shared trunk.
        auxiliary_feature = feature.detach() if self.isolate_auxiliary_gradients else feature
        size_logits = self.size(auxiliary_feature)
        sizes = self.min_size + (0.5 - self.min_size) * torch.sigmoid(self._gather_map(size_logits, indices))
        boxes = torch.cat((x[..., None], y[..., None], sizes), dim=-1)
        offsets = torch.tensor(
            [
                (-0.25, -0.25), (0.0, -0.25), (0.25, -0.25),
                (-0.25, 0.0), (0.0, 0.0), (0.25, 0.0),
                (-0.25, 0.25), (0.0, 0.25), (0.25, 0.25),
            ],
            device=feature.device,
            dtype=feature.dtype,
        )
        roi_points = (
            boxes[..., None, :2] + offsets[None, None] * boxes[..., None, 2:4]
        ).clamp(0, 1)
        identity_samples = F.grid_sample(
            self.identity(auxiliary_feature),
            roi_points.mul(2).sub(1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        identities = F.normalize(
            identity_samples.permute(0, 2, 3, 1).mean(dim=2), dim=-1
        )
        return {
            "objectness_logits": logits,
            "objectness": probability,
            "scores": scores,
            "boxes": boxes,
            "identities": identities,
            "valid": scores >= self.score_threshold,
            # Current-frame training output only; never retained in stream state.
            "size_logits": size_logits,
            "size_min": self.min_size,
        }

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .common import InvertedDepthwiseBlock, warp_with_flow


class MotionAlignedSceneBase(nn.Module):
    def __init__(
        self,
        channels: int,
        max_flow: float = 0.15,
        scene_cut_threshold: float = 0.65,
        enable_alignment: bool = True,
    ):
        super().__init__()
        self.max_flow = max_flow
        self.scene_cut_threshold = scene_cut_threshold
        self.enable_alignment = enable_alignment
        self.down = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.offset = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 2, 3, padding=1),
        )
        self.confidence = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.SiLU(inplace=True),
            InvertedDepthwiseBlock(channels, kernel_size=5),
        )

    def current_scene(self, temporary_base: torch.Tensor) -> torch.Tensor:
        return self.down(temporary_base)

    def detect_scene_cut(self, previous: torch.Tensor | None, current: torch.Tensor) -> torch.Tensor:
        if previous is None or self.scene_cut_threshold <= 0:
            return torch.zeros(current.shape[0], device=current.device, dtype=torch.bool)
        if previous.shape[-2:] != current.shape[-2:]:
            previous = F.interpolate(previous, size=current.shape[-2:], mode="bilinear", align_corners=False)
        change = (previous - current).abs().flatten(1).mean(1)
        return change > self.scene_cut_threshold

    def forward(
        self,
        temporary_base: torch.Tensor,
        current_scene: torch.Tensor,
        previous_scene: torch.Tensor | None,
        object_mask: torch.Tensor,
        force_reset: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        reset = torch.zeros(
            current_scene.shape[0], device=current_scene.device, dtype=torch.bool
        )
        if previous_scene is None:
            previous_scene = current_scene
            reset.fill_(True)
        elif previous_scene.shape[-2:] != current_scene.shape[-2:]:
            previous_scene = F.interpolate(
                previous_scene, size=current_scene.shape[-2:], mode="bilinear", align_corners=False
            )
        if force_reset is not None:
            reset = reset | force_reset
        reset4 = reset[:, None, None, None]
        previous_scene = torch.where(reset4, current_scene, previous_scene)

        if self.enable_alignment:
            flow = self.max_flow * torch.tanh(self.offset(torch.cat((previous_scene, current_scene), 1)))
            aligned = warp_with_flow(previous_scene, flow)
        else:
            flow = torch.zeros(
                current_scene.shape[0],
                2,
                current_scene.shape[2],
                current_scene.shape[3],
                device=current_scene.device,
                dtype=current_scene.dtype,
            )
            aligned = previous_scene
        flow = torch.where(reset4, torch.zeros_like(flow), flow)
        aligned = torch.where(reset4, current_scene, aligned)
        confidence = torch.sigmoid(
            self.confidence(torch.cat((aligned, current_scene, (aligned - current_scene).abs()), 1))
        )
        object_mask = F.interpolate(object_mask, size=current_scene.shape[-2:], mode="bilinear", align_corners=False)
        scene_mask = (1.0 - object_mask.clamp(0, 1)) * confidence
        scene_mask = torch.where(reset4, torch.zeros_like(scene_mask), scene_mask)
        gate = torch.sigmoid(self.gate(torch.cat((aligned, current_scene), 1)))
        history_mix = (1.0 - gate) * aligned + gate * current_scene
        updated = scene_mask * history_mix + (1.0 - scene_mask) * current_scene
        updated = torch.where(reset4, current_scene, updated)
        up = F.interpolate(updated, size=temporary_base.shape[-2:], mode="bilinear", align_corners=False)
        base_feature = self.fuse(torch.cat((temporary_base, up), 1))
        return {
            "base_feature": base_feature,
            "scene_state": updated,
            "flow": flow,
            "align_confidence": confidence,
            # This mask weights the temporal supervision.  Its value must match
            # the history-update mask, but the temporal error must not be able
            # to reduce itself by driving alignment confidence (or the object
            # exclusion mask) towards zero.  Confidence remains learnable via
            # ``updated`` and ``base_feature`` above.
            "scene_mask": scene_mask.detach(),
        }

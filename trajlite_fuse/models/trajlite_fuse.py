from __future__ import annotations

from typing import Any
import math

import torch
from torch import nn

from trajlite_fuse.utils.color import visible_luminance
from trajlite_fuse.utils.box_jitter import jitter_observation_boxes

from .decoder import BaseDecoder
from .encoder import BaseFeatureBuilder, ModalityAdaptiveSharedEncoder
from .local_refiner import EvidenceGroundedLocalRefiner
from .proposal_head import ProposalHead
from .scene_base import MotionAlignedSceneBase
from .states import LifecycleStatus, StreamingState, TrackState
from .track_to_pixel import NormalizedTrackToPixel
from .trajectory_bank import TrajectoryBank, render_soft_boxes


class TrajLiteFuse(nn.Module):
    def __init__(
        self,
        base_channels: int = 32,
        token_dim: int = 96,
        max_track_memory: int = 16,
        refine_budget: int = 4,
        proposal_topn: int = 10,
        proposal_threshold: float = 0.25,
        local_sample_points: int = 8,
        roi_size: int = 12,
        dormant_reactivate_interval: int = 4,
        dormant_ttl: int = 24,
        max_pixel_residual: float = 0.06,
        scene_cut_threshold: float = 0.65,
        base_only: bool = False,
        tracking_no_writeback: bool = False,
        current_object_token: bool = False,
        persistent_trajectory: bool = True,
        enable_lifecycle: bool = True,
        enable_local_refiner: bool = True,
        enable_normalized_writeback: bool = True,
        oracle_gt_tracks: bool = False,
        enable_scene_alignment: bool = True,
        enable_dormant_reactivation: bool = True,
        proposal_min_size: float = 0.04,
        track_min_size: float = 0.02,
        proposal_fp32_scores: bool = False,
        proposal_suppress_before_peaks: bool = False,
        track_size_dynamics: dict | None = None,
        proposal_isolate_auxiliary_gradients: bool = False,
        detach_bank_proposal_measurements: bool = False,
        low_exist_termination: dict | None = None,
        track_center_dynamics: dict | None = None,
        exist_threshold: float = 0.35,
        visible_threshold: float = 0.35,
        **forbidden_or_unused: Any,
    ):
        super().__init__()
        forbidden = {
            "use_explicit_reliability",
            "use_micro_moe",
            "use_event_router",
            "use_random_object_queries",
        }
        enabled_forbidden = [
            key for key in forbidden if bool(forbidden_or_unused.get(key, False))
        ]
        if enabled_forbidden:
            raise ValueError(
                "Method-forbidden options cannot be enabled: "
                + ", ".join(sorted(enabled_forbidden))
            )
        if refine_budget > max_track_memory:
            raise ValueError("refine_budget cannot exceed max_track_memory")
        self.base_channels = base_channels
        self.token_dim = token_dim
        self.max_track_memory = max_track_memory
        self.refine_budget = refine_budget
        self.proposal_topn = proposal_topn
        self.base_only = base_only
        self.tracking_no_writeback = tracking_no_writeback
        self.current_object_token = current_object_token
        self.persistent_trajectory = persistent_trajectory
        self.enable_lifecycle = enable_lifecycle
        self.enable_local_refiner = enable_local_refiner
        self.enable_normalized_writeback = enable_normalized_writeback
        self.oracle_gt_tracks = oracle_gt_tracks
        self.enable_dormant_reactivation = enable_dormant_reactivation
        self.detach_bank_proposal_measurements = bool(detach_bank_proposal_measurements)

        main_channels = base_channels * 2
        self.encoder = ModalityAdaptiveSharedEncoder(base_channels)
        self.base_builder = BaseFeatureBuilder(main_channels)
        self.proposal_head = ProposalHead(
            main_channels, token_dim, proposal_topn, proposal_threshold, proposal_min_size,
            fp32_scores=proposal_fp32_scores,
            suppress_before_peaks=proposal_suppress_before_peaks,
            isolate_auxiliary_gradients=proposal_isolate_auxiliary_gradients,
        )
        self.trajectory_bank = TrajectoryBank(
            main_channels,
            token_dim,
            max_track_memory,
            refine_budget,
            local_sample_points,
            dormant_ttl,
            dormant_reactivate_interval,
            low_exist_termination=low_exist_termination,
            min_size=track_min_size,
            size_dynamics=track_size_dynamics,
            center_dynamics=track_center_dynamics,
            exist_threshold=exist_threshold,
            visible_threshold=visible_threshold,
        )
        self.scene_base = MotionAlignedSceneBase(
            main_channels,
            scene_cut_threshold=scene_cut_threshold,
            enable_alignment=enable_scene_alignment,
        )
        self.decoder = BaseDecoder(base_channels)
        self.local_refiner = EvidenceGroundedLocalRefiner(
            main_channels, token_dim, roi_size, max_pixel_residual
        )
        self.composer = NormalizedTrackToPixel(max_pixel_residual)

    def initial_state(
        self,
        batch_size: int,
        spatial_size: tuple[int, int],
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> StreamingState:
        height, width = spatial_size
        scene = torch.zeros(
            batch_size,
            self.base_channels * 2,
            (height + 7) // 8,
            (width + 7) // 8,
            device=device,
            dtype=dtype,
        )
        tracks = self.trajectory_bank.empty_state(
            batch_size, torch.device(device), dtype
        )
        return StreamingState(scene, tracks, 0)

    def reset_state(
        self,
        batch_size: int,
        spatial_size: tuple[int, int],
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> StreamingState:
        return self.initial_state(batch_size, spatial_size, device, dtype)

    @staticmethod
    def _covered_mask(
        previous: TrackState | None, height: int, width: int, reference: torch.Tensor
    ) -> torch.Tensor:
        if previous is None:
            return reference.new_zeros(reference.shape[0], 1, height, width)
        masks = render_soft_boxes(previous.geometry.value[..., :4], height, width)
        occupied = previous.lifecycle.status.eq(int(LifecycleStatus.ACTIVE))
        return (
            masks * occupied[..., None, None].to(masks.dtype)
        ).sum(1, keepdim=True).clamp(0, 1)

    @staticmethod
    def _slice_oracle(
        oracle: dict[str, torch.Tensor] | None, index: int
    ) -> dict[str, torch.Tensor] | None:
        if oracle is None:
            return None
        result = {}
        for key, value in oracle.items():
            result[key] = value[:, index] if torch.is_tensor(value) and value.ndim >= 3 else value
        return result

    def stream_step(
        self,
        infrared: torch.Tensor,
        visible: torch.Tensor,
        state: StreamingState | None = None,
        oracle: dict[str, torch.Tensor] | None = None,
        use_oracle: bool | None = None,
        proposal_box_jitter_std: float = 0.0,
    ) -> dict[str, Any]:
        if not math.isfinite(proposal_box_jitter_std) or proposal_box_jitter_std < 0:
            raise ValueError("proposal_box_jitter_std must be finite and non-negative")
        if proposal_box_jitter_std and not self.training:
            raise ValueError("Proposal box jitter is training-only")
        if infrared.ndim != 4 or visible.ndim != 4:
            raise ValueError("stream_step expects [B,C,H,W] inputs")
        if infrared.shape[1] != 1:
            raise ValueError("Infrared input must be single-channel")
        visible_y = visible_luminance(visible)
        ir_features, vi_features = self.encoder(infrared, visible_y)
        temporary_base = self.base_builder(ir_features.main, vi_features.main)
        current_scene = self.scene_base.current_scene(temporary_base)
        previous_scene = (
            state.scene if state is not None and state.frame_index > 0 else None
        )
        previous_tracks = state.tracks if state is not None else None
        frame_index = state.frame_index if state is not None else 0
        scene_cut = self.scene_base.detect_scene_cut(previous_scene, current_scene)

        if self.base_only:
            tracks = self.trajectory_bank.empty_state(
                infrared.shape[0], infrared.device, infrared.dtype
            )
            main_height, main_width = temporary_base.shape[-2:]
            proposals = {
                "objectness_logits": temporary_base.new_zeros(
                    infrared.shape[0], 1, main_height, main_width
                ),
                "objectness": temporary_base.new_zeros(
                    infrared.shape[0], 1, main_height, main_width
                ),
                "scores": temporary_base.new_zeros(
                    infrared.shape[0], self.proposal_topn
                ),
                "boxes": temporary_base.new_zeros(
                    infrared.shape[0], self.proposal_topn, 4
                ),
                "identities": temporary_base.new_zeros(
                    infrared.shape[0], self.proposal_topn, self.token_dim
                ),
                "valid": torch.zeros(
                    infrared.shape[0],
                    self.proposal_topn,
                    device=infrared.device,
                    dtype=torch.bool,
                ),
            }
            track_output = {
                "state": tracks,
                "coarse_masks": temporary_base.new_zeros(
                    infrared.shape[0], self.max_track_memory, main_height, main_width
                ),
                "object_union": temporary_base.new_zeros(
                    infrared.shape[0], 1, main_height, main_width
                ),
                "selected_indices": torch.zeros(
                    infrared.shape[0],
                    self.refine_budget,
                    device=infrared.device,
                    dtype=torch.long,
                ),
                "selected_valid": torch.zeros(
                    infrared.shape[0],
                    self.refine_budget,
                    device=infrared.device,
                    dtype=torch.bool,
                ),
                "selected_scores": temporary_base.new_zeros(
                    infrared.shape[0], self.refine_budget
                ),
                "ir_observation": temporary_base.new_zeros(
                    infrared.shape[0], self.max_track_memory, temporary_base.shape[1]
                ),
                "vi_observation": temporary_base.new_zeros(
                    infrared.shape[0], self.max_track_memory, temporary_base.shape[1]
                ),
                "identity_candidate": temporary_base.new_zeros(
                    infrared.shape[0], self.max_track_memory, self.token_dim
                ),
                "reactivation_logits": temporary_base.new_zeros(
                    infrared.shape[0], self.max_track_memory
                ),
                "reactivation_eligible": torch.zeros(
                    infrared.shape[0],
                    self.max_track_memory,
                    device=infrared.device,
                    dtype=torch.bool,
                ),
            }
        else:
            if self.current_object_token or not self.persistent_trajectory:
                previous_tracks = None
            covered = self._covered_mask(
                previous_tracks,
                temporary_base.shape[-2],
                temporary_base.shape[-1],
                temporary_base,
            )
            proposals = self.proposal_head(
                ir_features.main, vi_features.main, temporary_base, covered
            )
            # Keep raw predictions intact for supervision/diagnostics. Only the
            # bank's birth/reactivation observations receive geometric noise.
            observed_proposals = proposals
            if proposal_box_jitter_std:
                observed_proposals = dict(proposals)
                observed_proposals["boxes"] = jitter_observation_boxes(
                    proposals["boxes"], proposals["valid"],
                    center_std=proposal_box_jitter_std,
                    size_std=2.0 * proposal_box_jitter_std,
                    min_size=min(0.01, self.proposal_head.min_size),
                )
            if self.detach_bank_proposal_measurements:
                observed_proposals = dict(observed_proposals)
                for key in ("boxes", "scores"):
                    observed_proposals[key] = observed_proposals[key].detach()
                # Preserve the proposal identity-head learning path.
            oracle_enabled = self.oracle_gt_tracks if use_oracle is None else use_oracle
            track_output = self.trajectory_bank(
                ir_features.main,
                vi_features.main,
                observed_proposals,
                previous_tracks,
                frame_index,
                reset=scene_cut,
                oracle=oracle if oracle_enabled else None,
                enable_reactivation=self.enable_dormant_reactivation,
            )
            tracks = track_output["state"]
        if not self.enable_lifecycle:
            occupied = tracks.lifecycle.status.eq(
                int(LifecycleStatus.ACTIVE)
            ) | tracks.lifecycle.status.eq(int(LifecycleStatus.DORMANT))
            tracks.lifecycle.status = torch.where(
                occupied,
                torch.full_like(tracks.lifecycle.status, int(LifecycleStatus.ACTIVE)),
                tracks.lifecycle.status,
            )
            tracks.lifecycle.p_exist = torch.where(
                occupied, torch.ones_like(tracks.lifecycle.p_exist), tracks.lifecycle.p_exist
            )
            tracks.lifecycle.p_visible = torch.where(
                occupied, torch.ones_like(tracks.lifecycle.p_visible), tracks.lifecycle.p_visible
            )

        scene_output = self.scene_base(
            temporary_base,
            current_scene,
            previous_scene,
            track_output["object_union"],
            force_reset=scene_cut,
        )
        base = self.decoder(
            scene_output["base_feature"],
            ir_features.detail,
            vi_features.detail,
            infrared,
            visible_y,
        )

        local_output = None
        compose_output = None
        writeback_enabled = (
            not self.base_only
            and not self.tracking_no_writeback
            and self.enable_local_refiner
            and self.enable_normalized_writeback
        )
        if writeback_enabled:
            local_output = self.local_refiner(
                ir_features.main,
                vi_features.main,
                scene_output["base_feature"],
                tracks,
                track_output["coarse_masks"],
                track_output["selected_indices"],
                track_output["selected_valid"],
            )
            compose_output = self.composer(
                base,
                local_output["residual_roi"],
                local_output["fine_mask_roi"],
                local_output["boxes"],
                local_output["alpha"],
                local_output["valid"],
            )
            fused = compose_output["fused"]
        else:
            fused = base

        new_state = StreamingState(
            scene_output["scene_state"], tracks, frame_index + 1
        )
        return {
            "fused": fused,
            "base": base,
            "state": new_state,
            "proposals": proposals,
            "tracks": track_output,
            "scene": scene_output,
            "local": local_output,
            "composition": compose_output,
            "scene_cut": scene_cut,
        }

    def forward(
        self,
        infrared: torch.Tensor,
        visible: torch.Tensor,
        state: StreamingState | None = None,
        oracle: dict[str, torch.Tensor] | None = None,
        oracle_probability: float | None = None,
        detach_between_frames: bool = False,
        proposal_box_jitter_std: float = 0.0,
    ) -> dict[str, Any]:
        if infrared.ndim == 4:
            return self.stream_step(
                infrared, visible, state, oracle, use_oracle=self.oracle_gt_tracks,
                proposal_box_jitter_std=proposal_box_jitter_std,
            )
        if infrared.ndim != 5 or visible.ndim != 5:
            raise ValueError("Inputs must be [B,T,C,H,W] or [B,C,H,W]")
        if infrared.shape[:2] != visible.shape[:2] or infrared.shape[-2:] != visible.shape[-2:]:
            raise ValueError("IR and visible clips must share batch, time, and spatial dimensions")
        frames = []
        current_state = state
        for index in range(infrared.shape[1]):
            oracle_frame = self._slice_oracle(oracle, index)
            if oracle_probability is None:
                use_oracle = self.oracle_gt_tracks
            else:
                use_oracle = oracle_frame is not None and bool(
                    torch.rand((), device=infrared.device) < oracle_probability
                )
            output = self.stream_step(
                infrared[:, index],
                visible[:, index],
                current_state,
                oracle_frame,
                use_oracle=use_oracle,
                proposal_box_jitter_std=proposal_box_jitter_std,
            )
            frames.append(output)
            current_state = output["state"]
            if detach_between_frames:
                current_state = current_state.detach()
        return {
            "fused": torch.stack([item["fused"] for item in frames], dim=1),
            "base": torch.stack([item["base"] for item in frames], dim=1),
            "state": current_state,
            "frames": frames,
        }

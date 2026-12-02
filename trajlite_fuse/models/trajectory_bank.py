from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .lifecycle import LifecycleManager
from .states import LifecycleStatus, TrackState


def render_soft_boxes(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Render normalized `(cx,cy,w,h)` boxes as differentiable soft masks."""
    dtype, device = boxes.dtype, boxes.device
    ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    cx, cy, bw, bh = boxes.unbind(-1)
    dx = (xx - cx[..., None, None]) / bw.clamp_min(1.0 / width)[..., None, None]
    dy = (yy - cy[..., None, None]) / bh.clamp_min(1.0 / height)[..., None, None]
    return torch.exp(-6.0 * (dx.square() + dy.square()))


class TrajectoryBank(nn.Module):
    def __init__(
        self,
        channels: int,
        token_dim: int = 96,
        capacity: int = 16,
        refine_budget: int = 4,
        local_sample_points: int = 8,
        dormant_ttl: int = 24,
        reactivate_interval: int = 4,
        reactivate_threshold: float = 0.45,
        min_size: float = 0.02,
        size_dynamics: dict | None = None,
        low_exist_termination: dict | None = None,
        center_dynamics: dict | None = None,
        exist_threshold: float = 0.35,
        visible_threshold: float = 0.35,
    ):
        super().__init__()
        self.token_dim = token_dim
        if not 0 < min_size < 0.8:
            raise ValueError("track min_size must lie in (0, 0.8)")
        self.min_size = float(min_size)
        self.size_dynamics = dict(size_dynamics or {})
        self.center_dynamics = dict(center_dynamics or {})
        allowed_center = {'enabled', 'velocity_update_rate', 'max_correction_ratio', 'max_velocity_ratio'}
        if set(self.center_dynamics) - allowed_center:
            raise ValueError('Unknown center dynamics option')
        if not isinstance(self.center_dynamics.get('enabled', False), bool):
            raise ValueError('Center dynamics enabled must be boolean')
        for key, default in (('velocity_update_rate', .25), ('max_correction_ratio', .5), ('max_velocity_ratio', 1.5)):
            value = float(self.center_dynamics.get(key, default))
            if not math.isfinite(value) or value <= 0 or (key == 'velocity_update_rate' and value > 1):
                raise ValueError(f'Invalid center dynamics {key}')
            self.center_dynamics[key] = value
        if set(self.size_dynamics) - {"enabled", "damping", "max_velocity_ratio", "max_correction_ratio"}:
            raise ValueError("Unknown size dynamics option")
        for key, default in (("damping", .5), ("max_velocity_ratio", .05), ("max_correction_ratio", .05)):
            value = float(self.size_dynamics.get(key, default))
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"Invalid size dynamics {key}")
        self.capacity = capacity
        self.refine_budget = min(refine_budget, capacity)
        self.local_sample_points = local_sample_points
        self.reactivate_interval = reactivate_interval
        self.reactivate_threshold = reactivate_threshold
        self.observation = nn.Sequential(
            nn.Linear(channels * 3, token_dim),
            nn.SiLU(inplace=True),
            nn.Linear(token_dim, token_dim),
        )
        self.sample_offset = nn.Linear(token_dim, local_sample_points * 2)
        self.geometry_head = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.SiLU(inplace=True),
            nn.Linear(token_dim, 4),
        )
        self.identity_head = nn.Linear(token_dim, token_dim)
        self.lifecycle_head = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.SiLU(inplace=True),
            nn.Linear(token_dim, 3),
        )
        self.mask_confidence = nn.Linear(token_dim, 1)
        self.lifecycle = LifecycleManager(
            dormant_ttl=dormant_ttl,
            exist_threshold=float(exist_threshold),
            visible_threshold=float(visible_threshold),
            **(low_exist_termination or {}),
        )

    def empty_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> TrackState:
        return TrackState.empty(batch_size, self.capacity, self.token_dim, device, dtype)

    def _sample_observations(
        self,
        feature: torch.Tensor,
        geometry: torch.Tensor,
        learned_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read all K tracks with one grid_sample call per modality."""
        batch, tracks = geometry.shape[:2]
        count = self.local_sample_points
        angles = torch.arange(count, device=feature.device, dtype=feature.dtype)
        angles = angles * (2.0 * math.pi / max(1, count))
        ring = torch.stack((angles.cos(), angles.sin()), dim=-1)
        centers = geometry[..., :2].unsqueeze(-2)
        radius = 0.35 * geometry[..., 2:4].unsqueeze(-2).clamp_min(0.01)
        sampling_pattern = ring[None, None]
        if learned_offset is not None:
            sampling_pattern = sampling_pattern + 0.25 * torch.tanh(learned_offset)
        points = (centers + radius * sampling_pattern).clamp(0, 1)
        grid = points.mul(2).sub(1)
        sampled = F.grid_sample(
            feature, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        return sampled.permute(0, 2, 3, 1).mean(dim=2)

    @staticmethod
    def _reset_batches(state: TrackState, reset: torch.Tensor) -> TrackState:
        if not reset.any():
            return state
        empty = TrackState.empty(
            state.geometry.value.shape[0],
            state.geometry.value.shape[1],
            state.identity.embedding.shape[-1],
            state.geometry.value.device,
            state.geometry.value.dtype,
        )
        mask2 = reset[:, None]
        mask3 = reset[:, None, None]
        state.geometry.value = torch.where(mask3, empty.geometry.value, state.geometry.value)
        state.identity.embedding = torch.where(mask3, empty.identity.embedding, state.identity.embedding)
        state.identity.track_id = torch.where(mask2, empty.identity.track_id, state.identity.track_id)
        for name in (
            "p_exist",
            "p_visible",
            "observation_confidence",
            "status",
            "age",
            "dormant_age",
            "low_exist_age",
        ):
            setattr(
                state.lifecycle,
                name,
                torch.where(mask2, getattr(empty.lifecycle, name), getattr(state.lifecycle, name)),
            )
        return state

    def _oracle_update(
        self,
        previous: TrackState,
        infrared: torch.Tensor,
        visible: torch.Tensor,
        oracle: dict[str, torch.Tensor],
    ) -> tuple[TrackState, torch.Tensor, torch.Tensor, torch.Tensor]:
        boxes = oracle["boxes"]
        ids = oracle["ids"]
        valid = oracle.get("valid", ids.ge(0))
        visibility = oracle.get("visibility", valid.to(boxes.dtype))
        state = previous.clone()
        occupied = previous.lifecycle.status.eq(int(LifecycleStatus.ACTIVE)) | previous.lifecycle.status.eq(
            int(LifecycleStatus.DORMANT)
        )
        raw_prediction = (
            previous.geometry.value[..., :4] + previous.geometry.value[..., 4:8]
        )
        predicted_box = torch.cat(
            (
                raw_prediction[..., :2].clamp(0, 1),
                raw_prediction[..., 2:4].clamp(self.min_size, 0.8),
            ),
            dim=-1,
        )
        state.geometry.value = torch.cat(
            (predicted_box, previous.geometry.value[..., 4:8]), dim=-1
        )
        absent_dormant_age = torch.where(
            occupied,
            previous.lifecycle.dormant_age + 1,
            previous.lifecycle.dormant_age,
        )
        should_terminate = occupied & (absent_dormant_age > self.lifecycle.dormant_ttl)
        state.lifecycle.status = torch.where(
            occupied,
            torch.full_like(
                previous.lifecycle.status, int(LifecycleStatus.DORMANT)
            ),
            previous.lifecycle.status,
        )
        state.lifecycle.status = torch.where(
            should_terminate,
            torch.full_like(
                state.lifecycle.status, int(LifecycleStatus.TERMINATED)
            ),
            state.lifecycle.status,
        )
        state.lifecycle.p_exist = torch.where(
            occupied,
            previous.lifecycle.p_exist * 0.98,
            previous.lifecycle.p_exist,
        )
        state.lifecycle.p_visible = torch.where(
            occupied,
            torch.zeros_like(previous.lifecycle.p_visible),
            previous.lifecycle.p_visible,
        )
        state.lifecycle.observation_confidence = torch.where(
            occupied,
            torch.zeros_like(previous.lifecycle.observation_confidence),
            previous.lifecycle.observation_confidence,
        )
        state.lifecycle.age = torch.where(
            occupied, previous.lifecycle.age + 1, previous.lifecycle.age
        )
        state.lifecycle.dormant_age = absent_dormant_age
        for batch_index in range(boxes.shape[0]):
            used: set[int] = set()
            object_indices = (
                valid[batch_index].nonzero(as_tuple=False).flatten().tolist()
            )
            known_ids = {
                int(track_id)
                for track_id, is_occupied in zip(
                    previous.identity.track_id[batch_index].tolist(),
                    occupied[batch_index].tolist(),
                )
                if is_occupied and int(track_id) >= 0
            }
            # Preserve known identities before allocating slots to new IDs.
            object_indices.sort(
                key=lambda index: (
                    int(ids[batch_index, index]) not in known_ids,
                    index,
                )
            )
            for object_index in object_indices[: self.capacity]:
                identity_id = int(ids[batch_index, object_index])
                old_match = previous.identity.track_id[batch_index].new_zeros(
                    (0, 1)
                )
                if identity_id >= 0:
                    old_match = (
                        previous.identity.track_id[batch_index].eq(identity_id)
                        & occupied[batch_index]
                    ).nonzero(as_tuple=False)
                old_slot = int(old_match.flatten()[0].item()) if old_match.numel() else -1
                if old_slot >= 0 and old_slot not in used:
                    slot = old_slot
                else:
                    available = [
                        index
                        for index in range(self.capacity)
                        if index not in used
                        and int(state.lifecycle.status[batch_index, index])
                        in (
                            int(LifecycleStatus.EMPTY),
                            int(LifecycleStatus.TERMINATED),
                        )
                    ]
                    if not available:
                        available = [
                            index for index in range(self.capacity) if index not in used
                        ]
                    if not available:
                        break
                    slot = min(
                        available,
                        key=lambda index: float(
                            state.lifecycle.p_exist[batch_index, index].detach()
                        ),
                    )
                used.add(slot)
                box = boxes[batch_index, object_index].clamp(0, 1)
                state.geometry.value[batch_index, slot, :4] = box
                same_identity = (
                    identity_id >= 0
                    and bool(occupied[batch_index, slot])
                    and int(previous.identity.track_id[batch_index, slot])
                    == identity_id
                )
                if same_identity:
                    state.geometry.value[batch_index, slot, 4:8] = (
                        box - previous.geometry.value[batch_index, slot, :4]
                    )
                    state.identity.embedding[batch_index, slot] = previous.identity.embedding[
                        batch_index, slot
                    ]
                    state.lifecycle.age[batch_index, slot] = (
                        previous.lifecycle.age[batch_index, slot] + 1
                    )
                else:
                    # Reusing a slot for a different object must not carry
                    # stale motion, identity, or age into the Oracle path.
                    state.geometry.value[batch_index, slot, 4:8] = 0
                    state.identity.embedding[batch_index, slot] = 0
                    state.lifecycle.age[batch_index, slot] = 1
                state.identity.track_id[batch_index, slot] = identity_id
                vis = visibility[batch_index, object_index].clamp(0, 1)
                state.lifecycle.p_exist[batch_index, slot] = 1.0
                state.lifecycle.p_visible[batch_index, slot] = vis
                state.lifecycle.observation_confidence[batch_index, slot] = vis
                state.lifecycle.status[batch_index, slot] = (
                    int(LifecycleStatus.ACTIVE)
                    if float(vis) >= self.lifecycle.visible_threshold
                    else int(LifecycleStatus.DORMANT)
                )
                state.lifecycle.dormant_age[batch_index, slot] = 0
                state.lifecycle.low_exist_age[batch_index, slot] = 0
        geometry = state.geometry.value[..., :4]
        learned_offset = self.sample_offset(state.identity.embedding).reshape(
            boxes.shape[0], self.capacity, self.local_sample_points, 2
        )
        ir_obs = self._sample_observations(infrared, geometry, learned_offset)
        vi_obs = self._sample_observations(visible, geometry, learned_offset)
        candidate = F.normalize(
            self.identity_head(self.observation(torch.cat((ir_obs, vi_obs, (ir_obs - vi_obs).abs()), -1))),
            dim=-1,
        )
        occupied = (
            state.lifecycle.status.eq(int(LifecycleStatus.ACTIVE))
            | state.lifecycle.status.eq(int(LifecycleStatus.DORMANT))
        )[..., None]
        has_history = state.identity.embedding.norm(dim=-1, keepdim=True).gt(0)
        update_gate = (
            state.lifecycle.p_exist
            * state.lifecycle.p_visible
            * state.lifecycle.observation_confidence
        )[..., None]
        blended = F.normalize(
            (1.0 - update_gate) * state.identity.embedding
            + update_gate * candidate,
            dim=-1,
        )
        updated_identity = torch.where(has_history, blended, candidate)
        state.identity.embedding = torch.where(
            occupied, updated_identity, state.identity.embedding
        )
        return state, ir_obs, vi_obs, candidate

    def _predict_update(
        self,
        previous: TrackState,
        proposals: dict[str, torch.Tensor],
        infrared: torch.Tensor,
        visible: torch.Tensor,
        frame_index: int,
        enable_reactivation: bool,
        reactivation_details: dict | None = None,
    ) -> tuple[
        TrackState,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        old_box = previous.geometry.value[..., :4]
        velocity = previous.geometry.value[..., 4:8]
        stable_center = self.center_dynamics.get('enabled', False)
        if stable_center:
            # Bound implausible motion in target units, but do NOT decay a
            # valid constant velocity merely because another frame elapsed.
            center_limit = old_box[..., 2:4].detach().clamp_min(self.min_size) * self.center_dynamics.get('max_velocity_ratio', 1.5)
            velocity = torch.cat((velocity[..., :2].clamp(-center_limit, center_limit), velocity[..., 2:]), -1)
        stable_size = self.size_dynamics.get("enabled", False)
        if stable_size:
            limit = old_box[..., 2:4].clamp_min(self.min_size) * self.size_dynamics.get("max_velocity_ratio", .05)
            size_velocity = velocity[..., 2:4].clamp(-limit, limit) * self.size_dynamics.get("damping", .5)
            velocity = torch.cat((velocity[..., :2], size_velocity), -1)
        raw_prediction = old_box + velocity
        predicted_box = torch.cat(
            (
                raw_prediction[..., :2].clamp(0, 1),
                raw_prediction[..., 2:4].clamp(self.min_size, 0.8),
            ),
            dim=-1,
        )
        learned_offset = self.sample_offset(previous.identity.embedding).reshape(
            infrared.shape[0], self.capacity, self.local_sample_points, 2
        )
        ir_obs = self._sample_observations(infrared, predicted_box, learned_offset)
        vi_obs = self._sample_observations(visible, predicted_box, learned_offset)
        observation = self.observation(torch.cat((ir_obs, vi_obs, (ir_obs - vi_obs).abs()), -1))
        old_identity = previous.identity.embedding
        life_logits = self.lifecycle_head(torch.cat((observation, old_identity), -1))
        p_exist, p_visible, q_obs = torch.sigmoid(life_logits).unbind(-1)
        if reactivation_details is not None:
            # Loss-only snapshot at the observation's geometry/identity, BEFORE
            # discrete reacquisition/birth can replace either. Never stream it.
            supervised_state = previous.detach().clone()
            supervised_state.geometry.value = torch.cat((predicted_box.detach(), velocity.detach()), -1)
            supervised_state.lifecycle.age = previous.lifecycle.age + 1
            supervised_state.lifecycle.p_exist = p_exist
            supervised_state.lifecycle.p_visible = p_visible
            reactivation_details['lifecycle_head_state'] = supervised_state
        state = self.lifecycle.transition(previous, p_exist, p_visible, q_obs)

        delta = 0.10 * torch.tanh(
            self.geometry_head(torch.cat((observation, old_identity), -1))
        )
        if stable_center:
            # Smooth target-relative cap on the EXISTING calibrated correction.
            # Near zero its derivative is one; unlike rescaling head logits,
            # this does not shrink all inherited small corrections by box size.
            correction_limit = predicted_box[..., 2:4].detach().clamp_min(self.min_size) * self.center_dynamics.get('max_correction_ratio', .5)
            center_delta = correction_limit * torch.tanh(delta[..., :2] / correction_limit)
            delta = torch.cat((center_delta, delta[..., 2:]), -1)
        if stable_size:
            # Same four-output head and additive p_vis update, but size is
            # measured relative to the target, not as a fraction of the image.
            relative_scale = predicted_box[..., 2:4].detach() * self.size_dynamics.get("max_correction_ratio", .05) / .10
            delta = torch.cat((delta[..., :2], delta[..., 2:4] * relative_scale), -1)
        raw_updated_box = predicted_box + p_visible[..., None] * delta
        updated_box = torch.cat(
            (
                raw_updated_box[..., :2].clamp(0, 1),
                raw_updated_box[..., 2:4].clamp(self.min_size, 0.8),
            ),
            dim=-1,
        )
        next_velocity = updated_box - old_box
        if stable_center:
            rate = self.center_dynamics.get('velocity_update_rate', .25)
            center_velocity = velocity[..., :2] + rate * (next_velocity[..., :2] - velocity[..., :2])
            # Only a currently Active observation updates the motion estimate.
            # Dormant prediction retains motion; explicit reacquisition below
            # resets a measurement jump rather than treating it as velocity.
            center_velocity = torch.where(state.active[..., None], center_velocity, velocity[..., :2])
            center_limit = updated_box[..., 2:4].detach().clamp_min(self.min_size) * self.center_dynamics.get('max_velocity_ratio', 1.5)
            next_velocity = torch.cat((center_velocity.clamp(-center_limit, center_limit), next_velocity[..., 2:]), -1)
        if stable_size:
            limit = updated_box[..., 2:4].detach() * self.size_dynamics.get("max_velocity_ratio", .05)
            next_velocity = torch.cat((next_velocity[..., :2], next_velocity[..., 2:4].clamp(-limit, limit)), -1)
        state.geometry.value = torch.cat((updated_box, next_velocity), -1)
        identity_candidate = F.normalize(self.identity_head(observation), dim=-1)
        update_gate = (p_exist * p_visible * q_obs)[..., None]
        blended = F.normalize(
            (1.0 - update_gate) * old_identity + update_gate * identity_candidate,
            dim=-1,
        )
        occupied = previous.lifecycle.status.ne(int(LifecycleStatus.EMPTY))[
            ..., None
        ] & previous.lifecycle.status.ne(int(LifecycleStatus.TERMINATED))[..., None]
        state.identity.embedding = torch.where(occupied, blended, old_identity)

        reactivation_logits = infrared.new_zeros(infrared.shape[0], self.capacity)
        reactivation_eligible = torch.zeros(
            infrared.shape[0],
            self.capacity,
            device=infrared.device,
            dtype=torch.bool,
        )
        used_proposals = [set() for _ in range(infrared.shape[0])]
        reactivated = torch.zeros_like(reactivation_eligible)
        if (
            enable_reactivation
            and self.reactivate_interval > 0
            and frame_index % self.reactivate_interval == 0
        ):
            reactivation_eligible = state.lifecycle.status.eq(
                int(LifecycleStatus.DORMANT)
            )
            for batch_index in range(infrared.shape[0]):
                valid_proposals = proposals["valid"][batch_index]
                if not valid_proposals.any():
                    continue
                proposal_ids = proposals["identities"][batch_index]
                for slot_tensor in state.lifecycle.status[batch_index].eq(
                    int(LifecycleStatus.DORMANT)
                ).nonzero(as_tuple=False):
                    slot = int(slot_tensor)
                    available_proposals = valid_proposals.clone()
                    if used_proposals[batch_index]:
                        used_indices = torch.tensor(
                            sorted(used_proposals[batch_index]),
                            device=available_proposals.device,
                            dtype=torch.long,
                        )
                        available_proposals[used_indices] = False
                    if not available_proposals.any():
                        break
                    similarity = F.cosine_similarity(
                        state.identity.embedding[batch_index, slot][None],
                        proposal_ids,
                        dim=-1,
                    )
                    distance = (
                        proposals["boxes"][batch_index, :, :2]
                        - state.geometry.value[batch_index, slot, :2]
                    ).norm(dim=-1)
                    match_score = (
                        similarity
                        - distance
                        + 0.25 * proposals["scores"][batch_index]
                    )
                    match_score = match_score.masked_fill(
                        ~available_proposals, -1e4
                    )
                    best_score, best_index = match_score.max(dim=0)
                    reactivation_logits[batch_index, slot] = best_score
                    if reactivation_details is not None:
                        # Current-frame evidence for loss labels only, not stream state.
                        reactivation_details['reactivation_candidate_valid'][batch_index, slot] = True
                        reactivation_details['reactivation_candidate_boxes'][batch_index, slot] = proposals['boxes'][batch_index, best_index].detach()
                    if float(best_score.detach()) >= self.reactivate_threshold:
                        proposal_index = int(best_index)
                        used_proposals[batch_index].add(proposal_index)
                        reactivated[batch_index, slot] = True
                        state.lifecycle.status[batch_index, slot] = int(LifecycleStatus.ACTIVE)
                        score = proposals["scores"][batch_index, best_index]
                        new_exist = torch.maximum(
                            state.lifecycle.p_exist[batch_index, slot], score
                        )
                        p_exist = state.lifecycle.p_exist.clone()
                        p_exist[batch_index, slot] = new_exist
                        state.lifecycle.p_exist = p_exist
                        p_visible = state.lifecycle.p_visible.clone()
                        p_visible[batch_index, slot] = score
                        state.lifecycle.p_visible = p_visible
                        observation_confidence = (
                            state.lifecycle.observation_confidence.clone()
                        )
                        observation_confidence[batch_index, slot] = score
                        state.lifecycle.observation_confidence = observation_confidence
                        geometry = state.geometry.value.clone()
                        geometry[batch_index, slot, :4] = proposals["boxes"][
                            batch_index, best_index
                        ]
                        if stable_size or stable_center:
                            # A proposal reacquisition is a measurement jump,
                            # not a one-frame velocity observation. Reinitialize
                            # motion; subsequent visible frames estimate it.
                            geometry[batch_index, slot, 4:8] = 0
                        state.geometry.value = geometry
                        state.lifecycle.dormant_age[batch_index, slot] = 0
                        state.lifecycle.low_exist_age[batch_index, slot] = 0

        # Proposal-seeded births into empty or terminated slots.
        for batch_index in range(infrared.shape[0]):
            available = (
                state.lifecycle.status[batch_index].eq(int(LifecycleStatus.EMPTY))
                | state.lifecycle.status[batch_index].eq(int(LifecycleStatus.TERMINATED))
            ).nonzero(as_tuple=False).flatten().tolist()
            if not available:
                continue
            for proposal_index in range(proposals["boxes"].shape[1]):
                if (
                    not bool(proposals["valid"][batch_index, proposal_index])
                    or proposal_index in used_proposals[batch_index]
                    or not available
                ):
                    continue
                score = proposals["scores"][batch_index, proposal_index]
                birth_threshold = max(
                    self.lifecycle.exist_threshold,
                    self.lifecycle.visible_threshold,
                )
                if float(score.detach()) < birth_threshold:
                    continue
                center = proposals["boxes"][batch_index, proposal_index, :2]
                active_boxes = state.geometry.value[batch_index, state.active[batch_index], :4]
                if active_boxes.numel():
                    covered = (
                        (center - active_boxes[:, :2]).abs()
                        <= active_boxes[:, 2:4] * 0.5
                    ).all(dim=-1).any()
                    if bool(covered):
                        continue
                slot = available.pop(0)
                used_proposals[batch_index].add(proposal_index)
                geometry = state.geometry.value.clone()
                geometry[batch_index, slot, :4] = proposals["boxes"][
                    batch_index, proposal_index
                ]
                geometry[batch_index, slot, 4:] = 0
                state.geometry.value = geometry
                identity = state.identity.embedding.clone()
                identity[batch_index, slot] = proposals["identities"][
                    batch_index, proposal_index
                ]
                state.identity.embedding = identity
                state.identity.track_id[batch_index, slot] = -1
                p_exist = state.lifecycle.p_exist.clone()
                p_exist[batch_index, slot] = score
                state.lifecycle.p_exist = p_exist
                p_visible = state.lifecycle.p_visible.clone()
                p_visible[batch_index, slot] = score
                state.lifecycle.p_visible = p_visible
                observation_confidence = state.lifecycle.observation_confidence.clone()
                observation_confidence[batch_index, slot] = score
                state.lifecycle.observation_confidence = observation_confidence
                state.lifecycle.status[batch_index, slot] = int(LifecycleStatus.ACTIVE)
                state.lifecycle.age[batch_index, slot] = 1
                state.lifecycle.dormant_age[batch_index, slot] = 0
                state.lifecycle.low_exist_age[batch_index, slot] = 0

        # Births and reactivations can move a slot far from its predicted
        # location.  Refresh current evidence at the final geometry before
        # coarse-mask confidence and deterministic Top-B scoring consume it.
        learned_offset = self.sample_offset(state.identity.embedding).reshape(
            infrared.shape[0], self.capacity, self.local_sample_points, 2
        )
        ir_obs = self._sample_observations(
            infrared, state.geometry.value[..., :4], learned_offset
        )
        vi_obs = self._sample_observations(
            visible, state.geometry.value[..., :4], learned_offset
        )
        observation = self.observation(
            torch.cat((ir_obs, vi_obs, (ir_obs - vi_obs).abs()), -1)
        )
        identity_candidate = F.normalize(
            self.identity_head(observation), dim=-1
        )
        if reactivated.any():
            update_gate = (
                state.lifecycle.p_exist
                * state.lifecycle.p_visible
                * state.lifecycle.observation_confidence
            )[..., None]
            blended = F.normalize(
                (1.0 - update_gate) * state.identity.embedding
                + update_gate * identity_candidate,
                dim=-1,
            )
            state.identity.embedding = torch.where(
                reactivated[..., None], blended, state.identity.embedding
            )
        return (
            state,
            ir_obs,
            vi_obs,
            identity_candidate,
            reactivation_logits,
            reactivation_eligible,
        )

    def select_for_refinement(
        self,
        state: TrackState,
        ir_observation: torch.Tensor,
        vi_observation: torch.Tensor,
        identity_candidate: torch.Tensor,
        coarse_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cross = (ir_observation - vi_observation).abs().mean(-1)
        temporal = 1.0 - F.cosine_similarity(
            identity_candidate, state.identity.embedding, dim=-1
        )
        motion = state.geometry.value[..., 4:8].norm(dim=-1)
        mask_mean = coarse_masks.flatten(2).mean(-1)
        mask_uncertainty = 4.0 * mask_mean * (1.0 - mask_mean)
        objectness = state.lifecycle.observation_confidence
        difficulty = state.writable_alpha * (
            cross + temporal + motion + mask_uncertainty + objectness
        )
        difficulty = difficulty.masked_fill(~state.active, -torch.inf)
        scores, indices = difficulty.topk(self.refine_budget, dim=1)
        valid = torch.isfinite(scores) & scores.gt(0)
        return indices, valid, torch.where(valid, scores, torch.zeros_like(scores))

    def forward(
        self,
        infrared: torch.Tensor,
        visible: torch.Tensor,
        proposals: dict[str, torch.Tensor],
        previous: TrackState | None,
        frame_index: int,
        reset: torch.Tensor | None = None,
        oracle: dict[str, torch.Tensor] | None = None,
        enable_reactivation: bool = True,
    ) -> dict[str, torch.Tensor | TrackState]:
        if previous is None:
            previous = self.empty_state(
                infrared.shape[0], infrared.device, infrared.dtype
            )
        if reset is not None:
            previous = self._reset_batches(previous.clone(), reset)
        reactivation_details = {
            'reactivation_candidate_valid': torch.zeros_like(previous.active),
            'reactivation_candidate_boxes': torch.zeros_like(previous.geometry.value[..., :4]),
        }
        if oracle is not None:
            state, ir_obs, vi_obs, identity_candidate = self._oracle_update(
                previous, infrared, visible, oracle
            )
            reactivation_logits = infrared.new_zeros(infrared.shape[0], self.capacity)
            reactivation_eligible = previous.lifecycle.status.eq(
                int(LifecycleStatus.DORMANT)
            )
        else:
            (
                state,
                ir_obs,
                vi_obs,
                identity_candidate,
                reactivation_logits,
                reactivation_eligible,
            ) = self._predict_update(
                previous,
                proposals,
                infrared,
                visible,
                frame_index,
                enable_reactivation,
                reactivation_details,
            )

        coarse_masks = render_soft_boxes(
            state.geometry.value[..., :4], infrared.shape[-2], infrared.shape[-1]
        )
        mask_token = 0.5 * (identity_candidate + state.identity.embedding)
        mask_scale = torch.sigmoid(self.mask_confidence(mask_token)).squeeze(-1)
        coarse_masks = coarse_masks * mask_scale[..., None, None]
        valid_object = state.active.to(coarse_masks.dtype)
        union = (
            coarse_masks
            * valid_object[..., None, None]
            * state.lifecycle.p_visible[..., None, None]
        ).sum(1, keepdim=True).clamp(0, 1)
        selected, selected_valid, selected_scores = self.select_for_refinement(
            state, ir_obs, vi_obs, identity_candidate, coarse_masks
        )
        return {
            "state": state,
            **reactivation_details,
            "coarse_masks": coarse_masks,
            "object_union": union,
            "selected_indices": selected,
            "selected_valid": selected_valid,
            "selected_scores": selected_scores,
            "ir_observation": ir_obs,
            "vi_observation": vi_obs,
            "identity_candidate": identity_candidate,
            "reactivation_logits": reactivation_logits,
            "reactivation_eligible": reactivation_eligible,
        }

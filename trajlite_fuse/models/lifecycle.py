from __future__ import annotations

import torch

from .states import LifecycleStatus, TrackState


class LifecycleManager:
    """Deterministic Active/Dormant/Terminated state transitions."""

    def __init__(
        self,
        exist_threshold: float = 0.35,
        visible_threshold: float = 0.35,
        dormant_ttl: int = 24,
        low_exist_threshold: float = 0.2,
        low_exist_patience: int = 0,
    ):
        self.exist_threshold = exist_threshold
        self.visible_threshold = visible_threshold
        self.dormant_ttl = dormant_ttl
        if not 0 <= low_exist_threshold <= exist_threshold:
            raise ValueError('Low-existence threshold must lie between zero and Active threshold')
        if not isinstance(low_exist_patience, int) or low_exist_patience < 0:
            raise ValueError('Low-existence patience must be a nonnegative integer')
        self.low_exist_threshold = low_exist_threshold
        self.low_exist_patience = low_exist_patience

    def transition(
        self,
        previous: TrackState,
        p_exist: torch.Tensor,
        p_visible: torch.Tensor,
        observation_confidence: torch.Tensor,
    ) -> TrackState:
        result = previous.clone()
        old_status = previous.lifecycle.status
        was_active = old_status.eq(int(LifecycleStatus.ACTIVE))
        occupied = was_active | old_status.eq(int(LifecycleStatus.DORMANT))
        # Dormant tracks may only return to Active through the explicit,
        # low-frequency proposal matcher.  The local lifecycle head can make
        # an Active track dormant, but must not bypass reactivation.
        active = was_active & (p_exist >= self.exist_threshold) & (
            p_visible >= self.visible_threshold
        )
        dormant = occupied & ~active
        dormant_age = torch.where(
            dormant,
            previous.lifecycle.dormant_age + 1,
            torch.zeros_like(previous.lifecycle.dormant_age),
        )
        # Zero patience preserves legacy checkpoints' transition policy.
        low_exist_age = torch.where(
            occupied & (p_exist < self.low_exist_threshold) & (self.low_exist_patience > 0),
            previous.lifecycle.low_exist_age + 1,
            torch.zeros_like(previous.lifecycle.low_exist_age),
        )
        terminated = occupied & (dormant_age > self.dormant_ttl)
        if self.low_exist_patience > 0:
            terminated = terminated | (occupied & (low_exist_age >= self.low_exist_patience))
        status = torch.where(
            active,
            torch.full_like(old_status, int(LifecycleStatus.ACTIVE)),
            old_status,
        )
        status = torch.where(
            dormant,
            torch.full_like(status, int(LifecycleStatus.DORMANT)),
            status,
        )
        status = torch.where(
            terminated,
            torch.full_like(status, int(LifecycleStatus.TERMINATED)),
            status,
        )
        result.lifecycle.p_exist = torch.where(occupied, p_exist, result.lifecycle.p_exist)
        result.lifecycle.p_visible = torch.where(occupied, p_visible, result.lifecycle.p_visible)
        result.lifecycle.observation_confidence = torch.where(
            occupied, observation_confidence, result.lifecycle.observation_confidence
        )
        result.lifecycle.status = status
        result.lifecycle.age = torch.where(
            occupied, previous.lifecycle.age + 1, previous.lifecycle.age
        )
        result.lifecycle.dormant_age = dormant_age
        result.lifecycle.low_exist_age = low_exist_age
        return result

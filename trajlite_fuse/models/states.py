from __future__ import annotations

from dataclasses import dataclass, fields
from enum import IntEnum

import torch


class LifecycleStatus(IntEnum):
    EMPTY = 0
    ACTIVE = 1
    DORMANT = 2
    TERMINATED = 3


@dataclass
class GeometryState:
    """Normalized box and motion: (cx, cy, w, h, vx, vy, vw, vh)."""

    value: torch.Tensor


@dataclass
class IdentityState:
    embedding: torch.Tensor
    track_id: torch.Tensor


@dataclass
class LifecycleState:
    p_exist: torch.Tensor
    p_visible: torch.Tensor
    observation_confidence: torch.Tensor
    status: torch.Tensor
    age: torch.Tensor
    dormant_age: torch.Tensor
    low_exist_age: torch.Tensor


@dataclass
class TrackState:
    geometry: GeometryState
    identity: IdentityState
    lifecycle: LifecycleState

    @classmethod
    def empty(
        cls,
        batch_size: int,
        capacity: int,
        token_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "TrackState":
        return cls(
            geometry=GeometryState(torch.zeros(batch_size, capacity, 8, device=device, dtype=dtype)),
            identity=IdentityState(
                torch.zeros(batch_size, capacity, token_dim, device=device, dtype=dtype),
                torch.full((batch_size, capacity), -1, device=device, dtype=torch.long),
            ),
            lifecycle=LifecycleState(
                p_exist=torch.zeros(batch_size, capacity, device=device, dtype=dtype),
                p_visible=torch.zeros(batch_size, capacity, device=device, dtype=dtype),
                observation_confidence=torch.zeros(batch_size, capacity, device=device, dtype=dtype),
                status=torch.full(
                    (batch_size, capacity),
                    int(LifecycleStatus.EMPTY),
                    device=device,
                    dtype=torch.long,
                ),
                age=torch.zeros(batch_size, capacity, device=device, dtype=torch.long),
                dormant_age=torch.zeros(batch_size, capacity, device=device, dtype=torch.long),
                low_exist_age=torch.zeros(batch_size, capacity, device=device, dtype=torch.long),
            ),
        )

    def detach(self) -> "TrackState":
        return _map_track(self, lambda tensor: tensor.detach())

    def to(self, *args, **kwargs) -> "TrackState":
        return _map_track(self, lambda tensor: tensor.to(*args, **kwargs))

    def clone(self) -> "TrackState":
        return _map_track(self, lambda tensor: tensor.clone())

    @property
    def active(self) -> torch.Tensor:
        return self.lifecycle.status.eq(int(LifecycleStatus.ACTIVE))

    @property
    def writable_alpha(self) -> torch.Tensor:
        return (
            self.lifecycle.p_exist
            * self.lifecycle.p_visible
            * self.lifecycle.observation_confidence
            * self.active.to(self.lifecycle.p_exist.dtype)
        )


def _map_dataclass(instance, fn):
    values = {}
    for item in fields(instance):
        value = getattr(instance, item.name)
        values[item.name] = fn(value) if torch.is_tensor(value) else _map_dataclass(value, fn)
    return type(instance)(**values)


def _map_track(state: TrackState, fn) -> TrackState:
    return _map_dataclass(state, fn)


@dataclass
class StreamingState:
    scene: torch.Tensor
    tracks: TrackState
    frame_index: int = 0

    def detach(self) -> "StreamingState":
        return StreamingState(self.scene.detach(), self.tracks.detach(), self.frame_index)

    def to(self, *args, **kwargs) -> "StreamingState":
        return StreamingState(self.scene.to(*args, **kwargs), self.tracks.to(*args, **kwargs), self.frame_index)

    def clone(self) -> "StreamingState":
        return StreamingState(self.scene.clone(), self.tracks.clone(), self.frame_index)

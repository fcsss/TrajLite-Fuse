from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str | Path,
    model,
    ema,
    optimizer,
    scheduler,
    scaler,
    config: dict,
    stage: int,
    stage_step: int,
    global_step: int,
    best_metric: float,
    bad_evaluations: int,
    validation_loss_baselines: dict[str, float] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "ema_model": ema.model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "config": config,
            "stage": stage,
            "stage_step": stage_step,
            "global_step": global_step,
            "best_metric": best_metric,
            "bad_evaluations": bad_evaluations,
            "validation_loss_baselines": validation_loss_baselines or {},
        },
        temporary,
    )
    temporary.replace(target)


def load_checkpoint(path: str | Path, map_location: Any = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=True)

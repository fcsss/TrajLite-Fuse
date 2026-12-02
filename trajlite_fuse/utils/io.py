from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def save_tensor_image(tensor: torch.Tensor, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    array = tensor.detach().float().cpu().clamp(0, 1).squeeze().numpy()
    Image.fromarray(np.rint(array * 255.0).astype(np.uint8)).save(target)


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
):
    from trajlite_fuse.models import TrajLiteFuse

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint.get("config", checkpoint.get("cfg", {}))
    model_config = config.get("model", checkpoint.get("model_config"))
    if not isinstance(model_config, dict):
        raise RuntimeError("Checkpoint does not contain model configuration")
    model = TrajLiteFuse(**model_config).to(device)
    key = "ema_model" if use_ema and "ema_model" in checkpoint else "model"
    if key not in checkpoint:
        raise ValueError(f"This checkpoint does not contain the requested weights: {key}")
    model.load_state_dict(checkpoint[key], strict=True)
    return model, checkpoint

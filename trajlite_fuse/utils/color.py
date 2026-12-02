from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def visible_luminance(visible: torch.Tensor) -> torch.Tensor:
    if visible.shape[-3] == 1:
        return visible
    if visible.shape[-3] != 3:
        raise ValueError(f"Visible input must have 1 or 3 channels, got {visible.shape[-3]}")
    red, green, blue = visible.unbind(dim=-3)
    return (0.299 * red + 0.587 * green + 0.114 * blue).unsqueeze(-3)


def restore_visible_chroma(
    fused_y: torch.Tensor | np.ndarray, visible_rgb: np.ndarray
) -> np.ndarray:
    """Return RGB uint8 using fused Y and current visible Cb/Cr."""
    if torch.is_tensor(fused_y):
        fused = fused_y.detach().float().cpu().squeeze().numpy()
    else:
        fused = np.asarray(fused_y, dtype=np.float32).squeeze()
    visible = Image.fromarray(visible_rgb.astype(np.uint8)).convert("YCbCr")
    _, cb, cr = visible.split()
    fused_image = Image.fromarray(
        np.clip(np.rint(fused * 255.0), 0, 255).astype(np.uint8)
    )
    if fused_image.size != visible.size:
        fused_image = fused_image.resize(visible.size, Image.Resampling.BILINEAR)
    return np.asarray(Image.merge("YCbCr", (fused_image, cb, cr)).convert("RGB"))

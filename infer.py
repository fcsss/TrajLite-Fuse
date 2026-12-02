"""Fuse paired IR/visible video frames in chronological order."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from trajlite_fuse.pairs import scan_paired_sequences
from trajlite_fuse.utils import load_checkpoint_model, restore_visible_chroma, save_tensor_image


def read_pair(ir_path, vi_path):
    with Image.open(ir_path) as src:
        ir = src.convert("L")
    with Image.open(vi_path) as src:
        vi = src.convert("RGB")
    if ir.size != vi.size:
        ir = ir.resize(vi.size, Image.Resampling.BILINEAR)
    infrared = torch.from_numpy(np.asarray(ir, dtype=np.float32) / 255.0)[None, None]
    visible = torch.from_numpy(np.asarray(vi, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return infrared, visible, np.asarray(vi)


def pad8(tensor):
    h, w = tensor.shape[-2:]
    return F.pad(tensor, (0, -w % 8, 0, -h % 8), mode="replicate") if h % 8 or w % 8 else tensor


@torch.inference_mode()
def run(model, ir_dir, vi_dir, output, device, *, grayscale=False, max_frames=0):
    pairs, issues = scan_paired_sequences(ir_dir, vi_dir)
    if issues or not pairs:
        raise ValueError(f"Incomplete, empty or ambiguous input sequences: {dict(issues)}")
    if max_frames < 0:
        raise ValueError("max_frames cannot be negative")
    output.mkdir(parents=True, exist_ok=False)
    model.eval()
    for sequence, frames in pairs.items():
        directory = output if sequence == "__root__" else output / sequence
        directory.mkdir(exist_ok=True)
        state = None
        selected = frames[:max_frames] if max_frames else frames
        for ir_file, vi_file in selected:
            ir, vi, rgb = read_pair(ir_file, vi_file)
            h, w = ir.shape[-2:]
            ir, vi = pad8(ir.to(device)), pad8(vi.to(device))
            with torch.autocast(device_type=device.type, enabled=device.type=="cuda"):
                pred = model.stream_step(ir, vi, state)
            state = pred["state"].detach()
            y = pred["fused"][..., :h, :w]
            dest = directory / (ir_file.stem + ".png")
            if grayscale:
                save_tensor_image(y, dest)
            else:
                Image.fromarray(restore_visible_chroma(y, rgb)).save(dest, compress_level=6)
        print(f"{sequence}: {len(selected)} frames")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--infrared", type=Path, required=True)
    p.add_argument("--visible", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--checkpoint", type=Path, default=Path("weights/full.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--grayscale", action="store_true", help="Save fused Y instead of RGB")
    p.add_argument("--max-frames", type=int, default=0, help="Per sequence; 0 means all")
    a = p.parse_args()
    device = torch.device(a.device)
    model, _ = load_checkpoint_model(a.checkpoint, device)
    run(model, a.infrared, a.visible, a.output, device, grayscale=a.grayscale, max_frames=a.max_frames)


if __name__ == "__main__":
    main()

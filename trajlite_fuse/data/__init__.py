from __future__ import annotations

from collections import Counter
import math

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .paired_video import PairedVideoDataset


def build_dataset(config: dict, split: str):
    split_config = dict(config.get(split, {}))
    dataset_type = split_config.pop("type", config.get("type", "paired"))
    common = config.get("common", {})
    options = {**common, **split_config}
    if dataset_type == "paired":
        return PairedVideoDataset(**options)
    raise ValueError(f"Unknown dataset type: {dataset_type}")


def sequence_sampling_weights(
    dataset: PairedVideoDataset, power: float
) -> torch.Tensor:
    """Return clip weights that temper long-sequence over-representation.

    ``power=0`` preserves uniform clip sampling. ``power=1`` gives every
    sequence equal total probability, while intermediate values provide a
    conservative compromise.
    """

    if not math.isfinite(power) or not 0.0 <= power <= 1.0:
        raise ValueError(
            f"loader.sequence_sampling_power must be in [0, 1], got {power}"
        )
    counts = Counter(sequence for sequence, _ in dataset.index)
    return torch.tensor(
        [counts[sequence] ** (-power) for sequence, _ in dataset.index],
        dtype=torch.double,
    )


def build_loader(config: dict, split: str, train: bool) -> DataLoader:
    dataset = build_dataset(config, split)
    loader_config = dict(config.get("loader", {}))
    batch_size = int(loader_config.get("batch_size", 1))
    # Opt-in independent RNGs keep paired experiments on identical input streams,
    # regardless of RNG consumption by model-side diagnostic work.
    loader_seed = loader_config.get("seed")
    sampler_generator = worker_generator = None
    if loader_seed is not None:
        sampler_generator = torch.Generator().manual_seed(int(loader_seed))
        worker_generator = torch.Generator().manual_seed(int(loader_seed) + 1)
    sampling_power = float(loader_config.get("sequence_sampling_power", 0.0))
    if not math.isfinite(sampling_power) or not 0.0 <= sampling_power <= 1.0:
        raise ValueError(
            "loader.sequence_sampling_power must be in [0, 1], "
            f"got {sampling_power}"
        )
    sampler = None
    if loader_config.get("hard_clip_manifest"):
        raise ValueError("External hard-clip manifests are not part of the released sampler")
    if train and sampling_power > 0:
        if not isinstance(dataset, PairedVideoDataset):
            raise ValueError(
                "loader.sequence_sampling_power is supported only for paired "
                "video datasets"
            )
        weights = sequence_sampling_weights(dataset, sampling_power)
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(dataset),
            replacement=True,
            generator=sampler_generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=int(loader_config.get("num_workers", 0)),
        pin_memory=bool(loader_config.get("pin_memory", False)),
        drop_last=train and len(dataset) >= batch_size,
        generator=worker_generator,
    )


__all__ = [
    "PairedVideoDataset",
    "build_dataset",
    "build_loader",
    "sequence_sampling_weights",
]

"""Match IR/visible images by sequence and frame stem before inference."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def natural_key(path: Path) -> list[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def _sequence_dirs(root: Path) -> dict[str, Path]:
    directories = {item.name: item for item in root.iterdir() if item.is_dir()}
    if directories:
        return directories
    return {"__root__": root}


def scan_paired_sequences(
    infrared_root: Path, visible_root: Path
) -> tuple[dict[str, list[tuple[Path, Path]]], dict[str, list[str]]]:
    ir_sequences = _sequence_dirs(infrared_root)
    vi_sequences = _sequence_dirs(visible_root)
    paired: dict[str, list[tuple[Path, Path]]] = {}
    issues: dict[str, list[str]] = defaultdict(list)
    for sequence in sorted(set(ir_sequences) | set(vi_sequences)):
        if sequence not in ir_sequences:
            issues["missing_ir_sequence"].append(sequence)
            continue
        if sequence not in vi_sequences:
            issues["missing_vi_sequence"].append(sequence)
            continue
        def by_stem(directory: Path, modality: str):
            mapping = {}
            for item in directory.iterdir():
                if not item.is_file() or item.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if item.stem in mapping:
                    issues["duplicate_frame"].append(f"{sequence}/{modality}/{item.stem}")
                mapping[item.stem] = item
            return mapping

        ir_by_stem = by_stem(ir_sequences[sequence], "ir")
        vi_by_stem = by_stem(vi_sequences[sequence], "vi")
        for stem in sorted(set(ir_by_stem) - set(vi_by_stem)):
            issues["missing_vi_frame"].append(f"{sequence}/{stem}")
        for stem in sorted(set(vi_by_stem) - set(ir_by_stem)):
            issues["missing_ir_frame"].append(f"{sequence}/{stem}")
        common = sorted(
            set(ir_by_stem) & set(vi_by_stem),
            key=lambda stem: natural_key(Path(stem)),
        )
        if common and all(stem.isdigit() for stem in common):
            numbers = [int(stem) for stem in common]
            for previous, current in zip(numbers, numbers[1:]):
                if current != previous + 1:
                    issues["non_contiguous_frame"].append(
                        f"{sequence}/{previous}->{current}"
                    )
        if common:
            paired[sequence] = [(ir_by_stem[name], vi_by_stem[name]) for name in common]
    return paired, dict(issues)

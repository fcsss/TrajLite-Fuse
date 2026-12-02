from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


from trajlite_fuse.pairs import scan_paired_sequences


def scan_sequence_first_sequences(
    root: Path, infrared_subdir: str, visible_subdir: str
) -> tuple[dict[str, list[tuple[Path, Path]]], dict[str, list[str]]]:
    """Scan ``root/sequence/{infrared,visible}`` without copying the data."""

    paired: dict[str, list[tuple[Path, Path]]] = {}
    issues: dict[str, list[str]] = defaultdict(list)
    for sequence_root in sorted(item for item in root.iterdir() if item.is_dir()):
        infrared_root = sequence_root / infrared_subdir
        visible_root = sequence_root / visible_subdir
        if not infrared_root.is_dir():
            issues["missing_ir_sequence"].append(sequence_root.name)
            continue
        if not visible_root.is_dir():
            issues["missing_vi_sequence"].append(sequence_root.name)
            continue
        sequence_pairs, sequence_issues = scan_paired_sequences(
            infrared_root, visible_root
        )
        pairs = sequence_pairs.get("__root__")
        if pairs:
            paired[sequence_root.name] = pairs
        for issue, values in sequence_issues.items():
            issues[issue].extend(
                f"{sequence_root.name}/{value}" for value in values
            )
    return paired, dict(issues)


class AnnotationStore:
    def __init__(
        self,
        path: str | Path | None,
        bbox_format: str = "xywh",
        frame_index_base: int = 0,
        mot_annotation_file: str | None = None,
        mot_min_confidence: float | None = None,
    ):
        self.path = Path(path).expanduser() if path else None
        self.bbox_format = bbox_format
        self.frame_index_base = int(frame_index_base)
        self.mot_annotation_file = mot_annotation_file
        self.mot_min_confidence = mot_min_confidence
        self.records: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.mot_records: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        if self.path is not None:
            self._load()

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Annotation path does not exist: {self.path}")
        if self.path.is_dir():
            if self.mot_annotation_file:
                for sequence_root in sorted(
                    item for item in self.path.iterdir() if item.is_dir()
                ):
                    file = sequence_root / self.mot_annotation_file
                    if file.is_file():
                        self._load_mot(sequence_root.name, file)
            else:
                for file in sorted(self.path.glob("*.txt")):
                    self._load_mot(file.stem, file)
        elif self.path.suffix.lower() == ".json":
            self._load_json(self.path)
        elif self.path.suffix.lower() == ".txt":
            self._load_mot("__root__", self.path)
        else:
            raise ValueError("Annotations must be JSON, MOT TXT, or a directory of MOT TXT files")

    def _load_mot(self, sequence: str, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            values = [part.strip() for part in line.split(",")]
            if len(values) < 6:
                continue
            confidence = float(values[6]) if len(values) > 6 else 1.0
            if (
                self.mot_min_confidence is not None
                and confidence < self.mot_min_confidence
            ):
                continue
            frame, identity = int(float(values[0])), int(float(values[1]))
            bbox = [float(value) for value in values[2:6]]
            visibility = float(values[8]) if len(values) > 8 else 1.0
            # MOTChallenge frame numbers are one-based by definition.  Store
            # them in the dataset's zero-based temporal coordinate.
            self.mot_records[(sequence, frame - 1)].append(
                {"id": identity, "bbox": bbox, "visibility": visibility, "format": "xywh"}
            )

    def _load_json(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "sequences" in payload:
            payload = payload["sequences"]
        if isinstance(payload, list):
            for record in payload:
                sequence = str(record.get("sequence", "__root__"))
                frame = str(record["frame"])
                objects = record.get("objects", record.get("annotations", []))
                self.records[(sequence, Path(frame).stem)].extend(objects)
            return
        if not isinstance(payload, dict):
            raise ValueError("Unsupported JSON annotation structure")
        for sequence, frames in payload.items():
            if isinstance(frames, dict) and "frames" in frames:
                frames = frames["frames"]
            if isinstance(frames, list):
                for frame_record in frames:
                    frame = str(frame_record["frame"])
                    self.records[(str(sequence), Path(frame).stem)].extend(
                        frame_record.get("objects", frame_record.get("annotations", []))
                    )
            elif isinstance(frames, dict):
                for frame, objects in frames.items():
                    self.records[(str(sequence), Path(str(frame)).stem)].extend(objects)

    def get(self, sequence: str, frame_path: Path, frame_number: int) -> list[dict[str, Any]]:
        mot_key = (sequence, frame_number)
        if mot_key in self.mot_records:
            return self.mot_records[mot_key]
        keys = (
            (sequence, frame_path.stem),
            (sequence, frame_path.name),
            (sequence, str(frame_number + self.frame_index_base)),
        )
        for key in keys:
            if key in self.records:
                return self.records[key]
        return []


class PairedVideoDataset(Dataset):
    """Continuous IR/VI clips with optional boxes, IDs, and visibility."""

    def __init__(
        self,
        root: str | Path,
        ir_subdir: str = "IR",
        vi_subdir: str = "VI",
        annotation_path: str | Path | None = None,
        clip_length: int = 8,
        stride: int = 1,
        image_size: list[int] | tuple[int, int] = (320, 320),
        visible_channels: int = 1,
        max_objects: int = 32,
        bbox_format: str = "xywh",
        horizontal_flip: float = 0.0,
        strict_pairs: bool = True,
        allow_short_sequences: bool = False,
        annotation_frame_base: int = 0,
        sequence_names: list[str] | tuple[str, ...] | None = None,
        sequence_first: bool = False,
        mot_annotation_file: str | None = None,
        mot_min_confidence: float | None = None,
        **_: Any,
    ):
        if _.get("target_crop"):
            raise ValueError("The released training recipe uses full frames, not target crops")
        self.root = Path(root).expanduser()
        self.ir_root = self.root / ir_subdir
        self.vi_root = self.root / vi_subdir
        if not sequence_first and (
            not self.ir_root.is_dir() or not self.vi_root.is_dir()
        ):
            raise FileNotFoundError(
                f"Expected paired roots: {self.ir_root} and {self.vi_root}"
            )
        self.clip_length = int(clip_length)
        self.stride = max(1, int(stride))
        self.height, self.width = map(int, image_size)
        self.visible_channels = visible_channels
        self.max_objects = max_objects
        self.horizontal_flip = horizontal_flip
        self.strict_pairs = strict_pairs
        self.annotations = AnnotationStore(
            annotation_path,
            bbox_format,
            annotation_frame_base,
            mot_annotation_file,
            mot_min_confidence,
        )
        self.bbox_format = bbox_format
        if sequence_first:
            self.sequences, self.pair_issues = scan_sequence_first_sequences(
                self.root, ir_subdir, vi_subdir
            )
        else:
            self.sequences, self.pair_issues = scan_paired_sequences(
                self.ir_root, self.vi_root
            )
        if strict_pairs and any(self.pair_issues.values()):
            summary = {key: len(value) for key, value in self.pair_issues.items()}
            raise RuntimeError(f"Unpaired IR/VI data: {summary}")
        if sequence_names is not None:
            requested = [str(name) for name in sequence_names]
            missing = sorted(set(requested) - set(self.sequences))
            if missing:
                raise ValueError(
                    f"Requested sequence(s) not found under {self.root}: {missing}"
                )
            self.sequences = {
                name: self.sequences[name]
                for name in requested
            }
        self.index: list[tuple[str, int]] = []
        for sequence, pairs in self.sequences.items():
            if len(pairs) < self.clip_length:
                if allow_short_sequences and pairs:
                    self.index.append((sequence, 0))
                continue
            starts = list(range(0, len(pairs) - self.clip_length + 1, self.stride))
            if starts[-1] != len(pairs) - self.clip_length:
                starts.append(len(pairs) - self.clip_length)
            self.index.extend((sequence, start) for start in starts)
        if not self.index:
            raise RuntimeError("No valid continuous clips found")

    def __len__(self) -> int:
        return len(self.index)

    def _read(self, path: Path, channels: int) -> tuple[torch.Tensor, tuple[int, int]]:
        image = Image.open(path)
        original = (image.height, image.width)
        image = image.convert("RGB" if channels == 3 else "L")
        image = image.resize((self.width, self.height), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        if channels == 1:
            array = array[..., None]
        return torch.from_numpy(array).permute(2, 0, 1), original

    def _objects(
        self,
        sequence: str,
        frame_path: Path,
        frame_number: int,
        original_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        boxes = torch.zeros(self.max_objects, 4, dtype=torch.float32)
        ids = torch.full((self.max_objects,), -1, dtype=torch.long)
        visibility = torch.zeros(self.max_objects, dtype=torch.float32)
        valid = torch.zeros(self.max_objects, dtype=torch.bool)
        height, width = original_size
        records = self.annotations.get(sequence, frame_path, frame_number)
        index = 0
        for record in records:
            if index >= self.max_objects:
                break
            bbox = torch.tensor(record["bbox"], dtype=torch.float32)
            bbox_format = record.get("format", self.bbox_format)
            normalized = bool(record.get("normalized", float(bbox.max()) <= 1.5))
            if bbox_format.lower() in {"xywh", "mot"}:
                x1, y1, box_width, box_height = bbox
                x2, y2 = x1 + box_width, y1 + box_height
            elif bbox_format.lower() == "xyxy":
                x1, y1, x2, y2 = bbox
            elif bbox_format.lower() == "cxcywh":
                center_x, center_y, box_width, box_height = bbox
                x1, y1 = center_x - box_width * 0.5, center_y - box_height * 0.5
                x2, y2 = center_x + box_width * 0.5, center_y + box_height * 0.5
            else:
                raise ValueError(f"Unknown bbox format: {bbox_format}")

            bound_width = 1.0 if normalized else float(width)
            bound_height = 1.0 if normalized else float(height)
            x1 = x1.clamp(0, bound_width)
            x2 = x2.clamp(0, bound_width)
            y1 = y1.clamp(0, bound_height)
            y2 = y2.clamp(0, bound_height)
            clipped_width = x2 - x1
            clipped_height = y2 - y1
            if clipped_width <= 0 or clipped_height <= 0:
                continue
            boxes[index] = torch.stack(
                (
                    (x1 + x2) * 0.5 / bound_width,
                    (y1 + y2) * 0.5 / bound_height,
                    clipped_width / bound_width,
                    clipped_height / bound_height,
                )
            )
            ids[index] = int(record.get("id", record.get("track_id", -1)))
            if "occluded" in record:
                visibility[index] = 1.0 - float(record["occluded"])
            else:
                visibility[index] = float(record.get("visibility", 1.0))
            valid[index] = True
            index += 1
        return boxes, ids, visibility, valid

    def __getitem__(self, item: int) -> dict[str, Any]:
        sequence, start = self.index[item]
        pairs = self.sequences[sequence]
        selected = [
            pairs[min(start + offset, len(pairs) - 1)]
            for offset in range(self.clip_length)
        ]
        do_flip = random.random() < self.horizontal_flip
        ir_frames, vi_frames = [], []
        all_boxes, all_ids, all_visibility, all_valid = [], [], [], []
        names = []
        for offset, (ir_path, vi_path) in enumerate(selected):
            infrared, original_size = self._read(ir_path, 1)
            visible, visible_size = self._read(vi_path, self.visible_channels)
            if self.strict_pairs and visible_size != original_size:
                raise RuntimeError(
                    "Paired IR/VI frame dimensions differ: "
                    f"{ir_path}={original_size}, {vi_path}={visible_size}"
                )
            boxes, ids, visibility, valid = self._objects(
                sequence, ir_path, start + offset, original_size
            )
            if do_flip:
                infrared = infrared.flip(-1)
                visible = visible.flip(-1)
                boxes[:, 0] = torch.where(valid, 1.0 - boxes[:, 0], boxes[:, 0])
            ir_frames.append(infrared)
            vi_frames.append(visible)
            all_boxes.append(boxes)
            all_ids.append(ids)
            all_visibility.append(visibility)
            all_valid.append(valid)
            names.append(ir_path.name)
        result = {
            "ir": torch.stack(ir_frames),
            "vi": torch.stack(vi_frames),
            "boxes": torch.stack(all_boxes),
            "ids": torch.stack(all_ids),
            "visibility": torch.stack(all_visibility),
            "valid": torch.stack(all_valid),
            "sequence": sequence,
            "frames": names,
        }
        return result

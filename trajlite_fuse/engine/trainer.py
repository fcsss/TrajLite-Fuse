from __future__ import annotations

import json
import hashlib
import math
import random
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from trajlite_fuse.data import PairedVideoDataset, build_loader
from trajlite_fuse.losses import TrajLiteFuseObjective
from trajlite_fuse.models import TrajLiteFuse
from trajlite_fuse.utils.box_jitter import jitter_observation_boxes

from .checkpoint import load_checkpoint, save_checkpoint
from .ema import ModelEMA


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {name}")
    return torch.device(name)


def _to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _slice_time(batch: dict, start: int, end: int) -> dict:
    time_length = batch["ir"].shape[1]
    return {
        key: (
            value[:, start:end]
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == time_length
            else value
        )
        for key, value in batch.items()
    }


class FourStageTrainer:
    """One-launch four-stage trainer with stateful chunks and stage recovery."""

    def __init__(self, config: dict):
        self.config = config
        train_config = config["train"]
        self.device = _device(train_config.get("device", "auto"))
        seed = int(train_config.get("seed", 7))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        self.output_dir = Path(train_config.get("output_dir", "runs/trajlite_fuse"))
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model = TrajLiteFuse(**config["model"]).to(self.device)
        self.criterion = TrajLiteFuseObjective(config.get("loss", {}).get("weights"),
                                             config.get("loss", {}).get("tracking_supervision"),
                                             config.get("loss", {}).get("temporal_gt_exclusion")).to(
            self.device
        )
        self.ema = ModelEMA(self.model, float(train_config.get("ema_decay", 0.999))).to(
            self.device
        )
        amp_enabled = bool(train_config.get("amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        self.grad_clip = float(train_config.get("grad_clip", 1.0))
        self.end_stage = int(train_config.get("end_stage", 4))
        if self.end_stage not in (1, 2, 3, 4):
            raise ValueError(f"train.end_stage must be 1..4, got {self.end_stage}")
        self.stage = 1
        self.stage_step = 0
        self.global_step = 0
        self.best_metric = math.inf
        self.bad_evaluations = 0
        self.resume_payload: dict | None = None
        self.last_validation_domains: dict[str, dict] = {}
        self.validation_loss_baselines: dict[str, float] = {}

        data = config["data"]
        self.fusion_train_loader = build_loader(data["fusion"], "train", True)
        if self.end_stage >= 2:
            if "tracking" not in data:
                raise ValueError(
                    "Stages 2-4 require an explicit data.tracking dataset with "
                    "boxes, IDs, and visibility. Use train.end_stage=1 while "
                    "tracking labels are unavailable."
                )
            self.tracking_train_loader = build_loader(
                data["tracking"], "train", True
            )
            tracking_dataset = self.tracking_train_loader.dataset
            if isinstance(tracking_dataset, PairedVideoDataset):
                annotations = tracking_dataset.annotations
                if not annotations.records and not annotations.mot_records:
                    raise ValueError(
                        "Stages 2-4 cannot train from an unannotated paired "
                        "dataset. Supply tracking annotations or set "
                        "train.end_stage=1."
                    )
        else:
            self.tracking_train_loader = self.fusion_train_loader
        if "validation" not in data:
            raise ValueError(
                "data.validation must be explicit; silently validating on the "
                "training sequences would leak the training split"
            )
        validation_config = data["validation"]
        separate_validation = any(
            name in validation_config for name in ("fusion", "tracking")
        )
        if separate_validation:
            if "fusion" not in validation_config:
                raise ValueError(
                    "data.validation.fusion is required for Stage 1 validation"
                )
            if self.end_stage >= 2 and "tracking" not in validation_config:
                raise ValueError(
                    "data.validation.tracking is required for Stages 2-4 validation"
                )
            self.validation_loaders = {
                "fusion": build_loader(
                    validation_config["fusion"], "val", False
                )
            }
            if "tracking" in validation_config:
                self.validation_loaders["tracking"] = build_loader(
                    validation_config["tracking"], "val", False
                )
        else:
            shared_loader = build_loader(validation_config, "val", False)
            self.validation_loaders = {
                "fusion": shared_loader,
                "tracking": shared_loader,
            }
        # Compatibility alias for callers inspecting Stage 1 validation.
        self.validation_loader = self.validation_loaders["fusion"]
        self._validate_validation_overlap()
        self.fusion_iterator: Iterator = iter(self.fusion_train_loader)
        self.tracking_iterator: Iterator = iter(self.tracking_train_loader)
        self._original_flags = {
            "base_only": self.model.base_only,
            "tracking_no_writeback": self.model.tracking_no_writeback,
        }
        resume = train_config.get("resume")
        initialize_from = train_config.get("initialize_from")
        if resume and initialize_from:
            raise ValueError(
                "train.resume and train.initialize_from are mutually exclusive"
            )
        if resume is True:
            automatic = self.checkpoint_dir / "last.pt"
            resume = automatic if automatic.exists() else None
        if resume:
            self._load_resume(resume)
        elif initialize_from:
            self._load_initial_weights(initialize_from)
        if self.stage > self.end_stage:
            raise ValueError(
                f"Checkpoint resumes at Stage {self.stage}, beyond "
                f"train.end_stage={self.end_stage}"
            )

    @staticmethod
    def _paired_paths(loader) -> set[Path]:
        dataset = loader.dataset
        if not isinstance(dataset, PairedVideoDataset):
            return set()
        return {
            infrared.resolve()
            for pairs in dataset.sequences.values()
            for infrared, _ in pairs
        }

    def _validate_validation_overlap(self) -> None:
        if bool(self.config["train"].get("allow_validation_overlap", False)):
            return
        training = self._paired_paths(self.fusion_train_loader)
        training.update(self._paired_paths(self.tracking_train_loader))
        for domain, loader in self.validation_loaders.items():
            overlap = training & self._paired_paths(loader)
            if overlap:
                example = min(overlap, key=str)
                raise RuntimeError(
                    f"Training/{domain} validation frame overlap detected "
                    f"({len(overlap)} frame(s)); example: {example}. "
                    "Split paired data by whole sequence, or explicitly set "
                    "train.allow_validation_overlap=true for a diagnostic run."
                )

    def _validation_domains(self, stage: int) -> list[tuple[str, object, bool, float]]:
        if stage == 1:
            return [("fusion", self.validation_loaders["fusion"], True, 1.0)]
        if stage in (2, 3):
            return [("tracking", self.validation_loaders["tracking"], False, 1.0)]
        ratio = float(self.config["train"].get("fusion_tracking_ratio", 2))
        return [
            ("fusion", self.validation_loaders["fusion"], True, ratio),
            ("tracking", self.validation_loaders["tracking"], False, 1.0),
        ]

    def _next_batch(self, kind: str) -> dict:
        loader = (
            self.fusion_train_loader
            if kind == "fusion"
            else self.tracking_train_loader
        )
        iterator_name = f"{kind}_iterator"
        iterator = getattr(self, iterator_name)
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(loader)
            setattr(self, iterator_name, iterator)
            return next(iterator)

    def _crop_for_stage(self, batch: dict, stage: int, kind: str) -> dict:
        stage_config = self._stage_config(stage)
        if stage == 4:
            key = f"{kind}_clip_length"
        else:
            key = "clip_length"
        requested = stage_config.get(key)
        if requested is None:
            return batch
        requested = int(requested)
        available = int(batch["ir"].shape[1])
        prefix = int(stage_config.get("state_prefix_frames", 0)) if stage == 4 else 0
        if prefix < 0:
            raise ValueError("state_prefix_frames must not be negative")
        if prefix:
            if self.model.oracle_gt_tracks:
                raise ValueError("State-prefix training must use predicted, not Oracle, tracks")
            # Both arms read exactly this clip: cold ignores the prefix; warm
            # initializes state from it. No independent temporal random crop.
            if available != requested + prefix:
                raise ValueError("State-prefix clips must contain exactly prefix + supervised frames")
            if not batch.get("sequence") or not batch.get("frames"):
                raise ValueError("State-prefix experiment requires auditable paired sequence/frame metadata")
            trace = {"sequence": batch["sequence"], "frames": batch["frames"],
                     "prefix_frames": prefix, "supervised_frames": requested}
            for name, start, end in (("prefix", 0, prefix), ("supervised", prefix, available)):
                digest = hashlib.sha256()
                for key in ("ir", "vi", "boxes", "ids", "visibility", "valid"):
                    tensor = batch.get(key)
                    if torch.is_tensor(tensor):
                        value = tensor[:, start:end].detach().cpu().contiguous().numpy()
                        digest.update(key.encode())
                        digest.update(str((value.shape, str(value.dtype))).encode())
                        digest.update(memoryview(value).cast("B"))
                trace[name + "_sha256"] = digest.hexdigest()
            return dict(batch, _state_prefix_frames=prefix,
                        _state_prefix_enabled=bool(stage_config.get("state_prefix_enabled", False)),
                        _state_prefix_audit=trace)
        if available < requested:
            raise ValueError(
                f"Stage {stage} requests {requested} frames from a "
                f"{kind} clip containing only {available}"
            )
        if available == requested:
            return batch
        start = int(torch.randint(available - requested + 1, ()).item())
        return _slice_time(batch, start, start + requested)

    @staticmethod
    def _erase_object(
        tensor: torch.Tensor,
        batch_index: int,
        time_index: int,
        box: torch.Tensor,
    ) -> None:
        height, width = tensor.shape[-2:]
        center_x, center_y, box_width, box_height = box.tolist()
        x1 = max(0, min(width - 1, int((center_x - box_width * 0.5) * width)))
        x2 = max(x1 + 1, min(width, int((center_x + box_width * 0.5) * width)))
        y1 = max(0, min(height - 1, int((center_y - box_height * 0.5) * height)))
        y2 = max(y1 + 1, min(height, int((center_y + box_height * 0.5) * height)))
        frame = tensor[batch_index, time_index]
        fill = frame.mean(dim=(-2, -1), keepdim=True)
        frame[:, y1:y2, x1:x2] = fill

    @staticmethod
    def _translate_frame(frame: torch.Tensor, shift_y: int, shift_x: int) -> torch.Tensor:
        translated = torch.roll(frame, shifts=(shift_y, shift_x), dims=(-2, -1))
        if shift_y > 0:
            translated[..., :shift_y, :] = 0
        elif shift_y < 0:
            translated[..., shift_y:, :] = 0
        if shift_x > 0:
            translated[..., :, :shift_x] = 0
        elif shift_x < 0:
            translated[..., :, shift_x:] = 0
        return translated

    def _augment_stage2(self, batch: dict) -> dict:
        settings = self._stage_config(2).get("augmentation", {})
        if not settings or not bool(settings.get("enabled", True)):
            return batch
        required = ("boxes", "visibility", "valid")
        if not all(key in batch for key in required):
            return batch
        augmented = {
            key: (
                value.clone()
                if torch.is_tensor(value)
                and key in {"ir", "vi", "boxes", "visibility", "valid"}
                else value
            )
            for key, value in batch.items()
        }
        infrared = augmented["ir"]
        visible = augmented["vi"]
        boxes = augmented["boxes"]
        visibility = augmented["visibility"]
        valid = augmented["valid"]
        batch_size, time_length = infrared.shape[:2]

        camera_probability = float(settings.get("camera_motion_probability", 0.0))
        maximum_shift = float(settings.get("max_camera_shift", 0.03))
        for batch_index in range(batch_size):
            if float(torch.rand(())) >= camera_probability or time_length < 2:
                continue
            sign_x = -1 if bool(torch.randint(2, ())) else 1
            sign_y = -1 if bool(torch.randint(2, ())) else 1
            max_x = max(1, round(infrared.shape[-1] * maximum_shift))
            max_y = max(1, round(infrared.shape[-2] * maximum_shift))
            for time_index in range(time_length):
                fraction = time_index / (time_length - 1)
                shift_x = round(sign_x * max_x * fraction)
                shift_y = round(sign_y * max_y * fraction)
                infrared[batch_index, time_index] = self._translate_frame(
                    infrared[batch_index, time_index], shift_y, shift_x
                )
                visible[batch_index, time_index] = self._translate_frame(
                    visible[batch_index, time_index], shift_y, shift_x
                )
                boxes[batch_index, time_index, :, 0] += (
                    shift_x / infrared.shape[-1]
                )
                boxes[batch_index, time_index, :, 1] += (
                    shift_y / infrared.shape[-2]
                )
            inside = (
                boxes[batch_index, ..., 0].ge(0)
                & boxes[batch_index, ..., 0].le(1)
                & boxes[batch_index, ..., 1].ge(0)
                & boxes[batch_index, ..., 1].le(1)
            )
            valid[batch_index] &= inside
            visibility[batch_index] *= inside.to(visibility.dtype)
            boxes[batch_index, ..., :2].clamp_(0, 1)

        degrade_probability = float(
            settings.get("single_modality_degradation_probability", 0.0)
        )
        for batch_index in range(batch_size):
            if float(torch.rand(())) >= degrade_probability:
                continue
            target = infrared if bool(torch.randint(2, ())) else visible
            length = max(1, time_length // 3)
            start = int(torch.randint(time_length - length + 1, ()))
            degraded = target[batch_index, start : start + length]
            target[batch_index, start : start + length] = (
                0.45 * degraded + 0.03 * torch.randn_like(degraded)
            ).clamp(0, 1)

        def choose_object(batch_index: int) -> int | None:
            candidates = valid[batch_index].any(dim=0).nonzero(
                as_tuple=False
            ).flatten()
            if not candidates.numel():
                return None
            return int(candidates[torch.randint(candidates.numel(), ())])

        def choose_identity(batch_index: int) -> int | None:
            # Annotation slots are frame-local; only GT IDs persist in time.
            # Without IDs, skip temporal target augmentation rather than guess.
            ids = augmented.get("ids")
            if ids is None:
                return None
            candidates = ids[batch_index][valid[batch_index] & ids[batch_index].ge(0)].unique()
            if not candidates.numel():
                return None
            return int(candidates[torch.randint(candidates.numel(), ())])

        def identity_slot(batch_index: int, time_index: int, identity: int) -> int | None:
            matches = (valid[batch_index, time_index]
                       & augmented["ids"][batch_index, time_index].eq(identity)).nonzero().flatten()
            if matches.numel() > 1:
                raise ValueError("Temporal augmentation requires unique valid GT IDs within each frame")
            return int(matches[0]) if matches.numel() else None

        occlusion_probability = float(
            settings.get("continuous_occlusion_probability", 0.0)
        )
        for batch_index in range(batch_size):
            identity = choose_identity(batch_index)
            if (
                identity is None
                or float(torch.rand(())) >= occlusion_probability
            ):
                continue
            length = max(1, time_length // 3)
            if time_length > length + 1:
                start = int(torch.randint(1, time_length - length, ()))
            else:
                start = 0
            for time_index in range(start, start + length):
                object_index = identity_slot(batch_index, time_index, identity)
                if object_index is None:
                    continue
                box = boxes[batch_index, time_index, object_index]
                self._erase_object(infrared, batch_index, time_index, box)
                self._erase_object(visible, batch_index, time_index, box)
                visibility[batch_index, time_index, object_index] = 0

        dropout_probability = float(
            settings.get("observation_dropout_probability", 0.0)
        )
        for batch_index in range(batch_size):
            object_index = choose_object(batch_index)
            if (
                object_index is None
                or float(torch.rand(())) >= dropout_probability
            ):
                continue
            valid_times = valid[batch_index, :, object_index].nonzero(
                as_tuple=False
            ).flatten()
            time_index = int(valid_times[torch.randint(valid_times.numel(), ())])
            box = boxes[batch_index, time_index, object_index]
            self._erase_object(infrared, batch_index, time_index, box)
            self._erase_object(visible, batch_index, time_index, box)
            visibility[batch_index, time_index, object_index] = 0

        boundary_probability = float(
            settings.get("boundary_exit_probability", 0.0)
        )
        for batch_index in range(batch_size):
            identity = choose_identity(batch_index)
            if (
                identity is None
                or float(torch.rand(())) >= boundary_probability
            ):
                continue
            length = max(1, time_length // 4)
            times = (
                range(length)
                if bool(torch.randint(2, ()))
                else range(time_length - length, time_length)
            )
            for time_index in times:
                object_index = identity_slot(batch_index, time_index, identity)
                if object_index is None:
                    continue
                box = boxes[batch_index, time_index, object_index]
                self._erase_object(infrared, batch_index, time_index, box)
                self._erase_object(visible, batch_index, time_index, box)
                valid[batch_index, time_index, object_index] = False
                visibility[batch_index, time_index, object_index] = 0

        return augmented

    def _load_resume(self, path: str | Path) -> None:
        payload = load_checkpoint(path, self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.ema.model.load_state_dict(
            payload.get("ema_model", payload["model"]), strict=True
        )
        self.stage = int(payload.get("stage", 1))
        self.stage_step = int(payload.get("stage_step", 0))
        self.global_step = int(payload.get("global_step", 0))
        self.best_metric = float(payload.get("best_metric", math.inf))
        self.bad_evaluations = int(payload.get("bad_evaluations", 0))
        validation_changed = (
            self._validation_protocol(payload.get("config", {}))
            != self._validation_protocol(self.config)
        )
        self.validation_loss_baselines = {
            str(key): float(value)
            for key, value in payload.get(
                "validation_loss_baselines", {}
            ).items()
        }
        if validation_changed:
            # Losses from different validation domains are not comparable.
            # Keep the model/optimizer progress but restart early-stop comparison.
            self.best_metric = math.inf
            self.bad_evaluations = 0
            self.validation_loss_baselines = {}
        if (
            self.stage_step > 0
            and self._uses_relative_validation_score(self.stage)
            and not self._has_validation_baseline(self.stage)
        ):
            raise ValueError(
                "Cannot resume a relative-validation stage from a nonzero "
                "step without its stage-start baselines. Resume the saved "
                "stage-start checkpoint or restart this stage from the "
                "previous stage-best weights."
            )
        self.resume_payload = payload
        print(
            f"[resume] {path}: stage={self.stage} stage_step={self.stage_step} "
            f"global_step={self.global_step}"
        )
        if validation_changed:
            print("[resume] validation protocol changed; early-stop state reset")

    @staticmethod
    def _validation_protocol(config: dict) -> dict:
        train = config.get("train", {})
        return {
            "validation": config.get("data", {}).get("validation"),
            "validation_batches": train.get("validation_batches"),
            "validation_score": train.get("validation_score"),
            "fusion_tracking_ratio": train.get("fusion_tracking_ratio", 2),
            "loss": config.get("loss", {}),
            "model": config.get("model", {}),
        }

    def _load_initial_weights(self, path: str | Path) -> None:
        """Warm-start model and EMA weights without restoring training progress."""
        payload = load_checkpoint(path, self.device)
        source_key = "ema_model" if "ema_model" in payload else "model"
        initial_state = payload[source_key]
        self.model.load_state_dict(initial_state, strict=True)
        self.ema.model.load_state_dict(initial_state, strict=True)
        print(f"[initialize] {path}: source={source_key} stage=1 stage_step=0")

    def _stage_config(self, stage: int) -> dict:
        config = self.config["train"]["stages"][f"stage{stage}"]
        if stage == 2 and config.get("proposal_curriculum", {}).get("enabled", False):
            config = deepcopy(config)
            factor = self._stage2_curriculum_factor()
            augmentation = config.get("augmentation", {})
            for key in augmentation:
                if key.endswith("_probability") or key in {"box_jitter_std", "max_camera_shift"}:
                    augmentation[key] = float(augmentation[key]) * factor
            if factor == 0:
                augmentation["enabled"] = False
            separated = int(config["proposal_curriculum"].get("bank_only_steps", 0))
            start = int(config["proposal_curriculum"].get("warmup_steps", 0))
            if self.stage_step < start and config['proposal_curriculum'].get('uncapped_proposal_phase', False):
                # Isolated discovery has no bank-loss interference. Keep
                # ordinary global gradient clipping, but let box regression
                # train the shared proposal representation at its loss weight.
                config.pop('proposal_trunk_gradient_cap', None)
            if separated and start <= self.stage_step < start + separated:
                config.pop("proposal_trunk_gradient_cap", None)
        return config

    def _stage2_curriculum_factor(self) -> float:
        settings = self.config["train"]["stages"]["stage2"].get("proposal_curriculum", {})
        warmup = int(settings.get("warmup_steps", 0))
        ramp = int(settings.get("ramp_steps", 0))
        if warmup < 1 or ramp < 1:
            raise ValueError("Proposal curriculum requires positive warmup_steps/ramp_steps")
        if self.stage_step < warmup:
            return 0.0
        return min(1.0, (self.stage_step - warmup + 1) / ramp)

    def _apply_stage2_curriculum(self, stage: int) -> None:
        stage2 = self.config["train"]["stages"].get("stage2", {})
        settings = stage2.get("proposal_curriculum", {})
        bank_ramp = stage2.get("bank_loss_ramp")
        if bank_ramp is not None:
            if settings.get("enabled", False):
                raise ValueError("bank_loss_ramp cannot be combined with a freezing curriculum")
            start, steps = float(bank_ramp["start_factor"]), bank_ramp["steps"]
            if not math.isfinite(start) or not 0 < start <= 1 or type(steps) is not int or steps < 1:
                raise ValueError("bank_loss_ramp requires start_factor in (0,1] and positive integer steps")
            if int(stage2.get("min_steps", stage2["max_steps"])) < steps:
                raise ValueError("bank_loss_ramp must finish before the stopping budget")
            self.criterion.weights = {**self.criterion.DEFAULT_WEIGHTS, **self.config.get("loss", {}).get("weights", {})}
            if stage == 3:
                self.criterion.weights['fine_mask'] = float(self._stage_config(3).get('fine_mask_weight', self.criterion.weights['fine_mask']))
            self.criterion.tracking_supervision = dict(self.config.get("loss", {}).get("tracking_supervision", {}))
            if stage == 2:
                factor = start + (1 - start) * min(1., self.stage_step / steps)
                for name in ("coarse_mask", "identity", "lifecycle", "reactivation"):
                    self.criterion.weights[name] *= factor
                self.criterion.tracking_supervision["bank_box_weight"] = factor * float(self.criterion.tracking_supervision.get("bank_box_weight", 1.))
            return  # No frozen-bank phase; no augmentation or proposal-loss changes.
        if not settings.get("enabled", False):
            return
        base_supervision = dict(self.config.get("loss", {}).get("tracking_supervision", {}))
        if not base_supervision.get("enabled", False) or 2 not in base_supervision.get("stages", [2, 4]):
            raise ValueError("Proposal curriculum requires corrected Stage2 proposal supervision")
        warmup, ramp = settings.get("warmup_steps", 0), settings.get("ramp_steps", 0)
        if not isinstance(warmup, int) or not isinstance(ramp, int) or warmup < 1 or ramp < 1:
            raise ValueError("Proposal curriculum lengths must be positive integers")
        if int(stage2.get("min_steps", stage2["max_steps"])) < warmup + ramp:
            raise ValueError("Stage2 checkpoint selection must follow the full proposal curriculum")
        self.criterion.weights = {**self.criterion.DEFAULT_WEIGHTS, **self.config.get("loss", {}).get("weights", {})}
        if stage == 3:
            self.criterion.weights['fine_mask'] = float(self._stage_config(3).get('fine_mask_weight', self.criterion.weights['fine_mask']))
        self.criterion.tracking_supervision = base_supervision
        if stage != 2:
            return  # Later stages use their original losses and trainable roots.
        factor = self._stage2_curriculum_factor()
        for name in ("coarse_mask", "identity", "lifecycle", "reactivation"):
            self.criterion.weights[name] *= factor
        self.criterion.tracking_supervision["bank_box_weight"] = factor * float(base_supervision.get("bank_box_weight", 1.0))
        for name, parameter in self.model.named_parameters():
            root = name.split(".", 1)[0]
            if root == "trajectory_bank":
                parameter.requires_grad_(factor > 0)
            elif root == "encoder" and settings.get("freeze_encoder", True):
                parameter.requires_grad_(False)
        bank_only = int(settings.get("bank_only_steps", 0))
        if bank_only:
            if bank_only < ramp or int(stage2['min_steps']) < warmup + bank_only:
                raise ValueError('Separated Stage2 needs bank_only_steps >= ramp and selection after both phases')
            phase = ('proposal' if self.stage_step < warmup else
                     'bank' if self.stage_step < warmup + bank_only else 'joint')
            # A fixed proposal head is not a fixed candidate representation
            # if its shared encoder changes underneath it. Opt-in encoder
            # adaptation resumes in joint training without resetting Adam.
            if not settings.get('freeze_encoder', True):
                for parameter in self.model.encoder.parameters():
                    parameter.requires_grad_(phase != 'bank')
            for name, parameter in self.model.proposal_head.named_parameters():
                # Identity features must learn in the bank phase even while
                # objectness/size/trunk (candidate localization) stay fixed.
                parameter.requires_grad_(phase != 'bank' or name.startswith('identity.'))
            if getattr(self, '_stage2_logged_phase', None) != phase:
                self._log({'event':'stage2_training_phase','phase':phase,'stage_step':self.stage_step})
                self._stage2_logged_phase = phase

    def _configure_stage(self, stage: int):
        stage_settings = self._stage_config(stage)
        if hasattr(self, 'criterion'):
            self.criterion.stage3_support_aligned = bool(stage_settings.get('support_aligned_targets', False)) if stage == 3 else False
            # Stage-local weighting must not leak into resumed Stage4 training.
            self.criterion.weights = {
                **TrajLiteFuseObjective.DEFAULT_WEIGHTS,
                **self.config.get('loss', {}).get('weights', {}),
            }
            if stage == 3 and 'fine_mask_weight' in stage_settings:
                weight = float(stage_settings['fine_mask_weight'])
                if not math.isfinite(weight) or weight <= 0:
                    raise ValueError('Stage3 fine_mask_weight must be finite and positive')
                self.criterion.weights['fine_mask'] = weight
        enabled_roots = {
            1: {"encoder", "base_builder", "scene_base", "decoder"},
            2: {"encoder", "proposal_head", "trajectory_bank"},
            3: {"encoder", "trajectory_bank", "local_refiner", "composer"},
            4: {
                "encoder",
                "base_builder",
                "scene_base",
                "decoder",
                "proposal_head",
                "trajectory_bank",
                "local_refiner",
                "composer",
            },
        }[stage]
        if stage == 3 and stage_settings.get('freeze_trajectory_bank', False):
            enabled_roots.discard('trajectory_bank')
        if stage == 3 and stage_settings.get('freeze_encoder', False):
            enabled_roots.discard('encoder')
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(name.split(".", 1)[0] in enabled_roots)
        self.model.base_only = stage == 1 or self._original_flags["base_only"]
        self.model.tracking_no_writeback = (
            stage == 2 or self._original_flags["tracking_no_writeback"]
        )
        self.ema.model.base_only = self.model.base_only
        self.ema.model.tracking_no_writeback = self.model.tracking_no_writeback

        stage_config = self._stage_config(stage)
        default_lr = float(stage_config.get("lr", 1e-4))
        lr_by_root = stage_config.get("lr_by_module", {})
        groups: dict[float, list[torch.nn.Parameter]] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            root = name.split(".", 1)[0]
            learning_rate = float(lr_by_root.get(root, default_lr))
            groups.setdefault(learning_rate, []).append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {"params": parameters, "lr": learning_rate}
                for learning_rate, parameters in groups.items()
            ],
            weight_decay=float(
                self.config.get("optimizer", {}).get("weight_decay", 1e-4)
            ),
        )
        max_steps = int(stage_config["max_steps"])
        warmup = max(1, int(max_steps * float(stage_config.get("warmup_fraction", 0.05))))

        def schedule(step: int):
            if step < warmup:
                return max(1e-3, (step + 1) / warmup)
            progress = (step - warmup) / max(1, max_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        separated = stage_config.get('proposal_curriculum', {}) if stage == 2 else {}
        if separated.get('bank_only_steps', 0):
            boundary = int(separated['warmup_steps']) + int(separated['bank_only_steps'])
            scale = float(separated.get('joint_proposal_lr_scale', .1))
            if not 0 < scale <= 1:
                raise ValueError('joint_proposal_lr_scale must be in (0,1]')
            proposal_ids = {id(p) for p in self.model.proposal_head.parameters()}
            bank_ids = {id(p) for p in self.model.trajectory_bank.parameters()}
            lambdas = []
            for group in optimizer.param_groups:
                ids = {id(p) for p in group['params']}
                is_proposal = bool(ids & proposal_ids)
                if is_proposal and ids & bank_ids:
                    raise ValueError('Separated Stage2 requires distinct proposal/bank learning rates')
                lambdas.append(lambda step, is_proposal=is_proposal:
                    schedule(step) * (scale if is_proposal and step >= boundary else 1.))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        if self.resume_payload is not None and int(
            self.resume_payload.get("stage", -1)
        ) == stage:
            if self.resume_payload.get("optimizer"):
                optimizer.load_state_dict(self.resume_payload["optimizer"])
            if self.resume_payload.get("scheduler"):
                scheduler.load_state_dict(self.resume_payload["scheduler"])
            if self.resume_payload.get("scaler"):
                self.scaler.load_state_dict(self.resume_payload["scaler"])
            self.resume_payload = None
        # Build optimizer groups before temporarily freezing the bank so its
        # parameters remain available when the Stage2 curriculum opens them.
        self._apply_stage2_curriculum(stage)
        return optimizer, scheduler

    def _autocast(self):
        if self.device.type == "cuda" and self.scaler.is_enabled():
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _oracle_probability(self, stage: int) -> float | None:
        if stage != 3:
            return None
        fraction = self.stage_step / self._stage3_curriculum_steps()
        if fraction < 0.3:
            return 0.8
        if fraction < 0.7:
            return 0.5
        return 0.2

    def _stage3_curriculum_steps(self) -> int:
        stage_config = self._stage_config(3)
        max_steps = int(stage_config["max_steps"])
        curriculum_steps = int(
            stage_config.get("oracle_curriculum_steps", max_steps)
        )
        if curriculum_steps <= 0 or curriculum_steps > max_steps:
            raise ValueError(
                "Stage 3 oracle_curriculum_steps must be in [1, max_steps], "
                f"got {curriculum_steps} with max_steps={max_steps}"
            )
        return curriculum_steps

    @staticmethod
    def _sample_oracle_clip_probability(probability: float | None) -> float | None:
        """Resolve scheduled sampling once for a complete Stage-3 clip.

        The model's existing probability interface samples once per frame.  A
        returned value of exactly 0 or 1 keeps the selected source fixed for
        the whole clip, so predicted clips free-run from their own inherited
        state instead of alternating between GT and predicted state.
        """
        if probability is None:
            return None
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"Oracle probability must be in [0, 1], got {probability}"
            )
        if probability == 0.0 or probability == 1.0:
            return probability
        return 1.0 if float(torch.rand(())) < probability else 0.0

    def _minimum_stage_steps(self, stage: int) -> int:
        stage_config = self._stage_config(stage)
        minimum = int(stage_config["min_steps"])
        maximum = int(stage_config["max_steps"])
        if stage == 3:
            minimum = max(minimum, self._stage3_curriculum_steps())
        if minimum > maximum:
            raise ValueError(
                f"Stage {stage} effective min_steps={minimum} exceeds "
                f"max_steps={maximum}"
            )
        return minimum

    def _stage_checkpoint_eligible(self, stage: int) -> bool:
        if stage == 2 and self.config['train']['stages']['stage2'].get('save_best_before_min_steps', False):
            return True
        return self.stage_step >= self._minimum_stage_steps(stage)

    @staticmethod
    def _oracle(batch: dict) -> dict | None:
        keys = ("boxes", "ids", "visibility", "valid")
        return {key: batch[key] for key in keys} if all(key in batch for key in keys) else None

    def _backward_and_step(
        self,
        loss: torch.Tensor,
        optimizer,
        scheduler,
    ) -> None:
        if not bool(torch.isfinite(loss.detach()).all()):
            raise FloatingPointError(
                f"Non-finite training loss at stage={self.stage} "
                f"stage_step={self.stage_step} global_step={self.global_step}"
            )
        self.scaler.scale(loss).backward()
        if self.grad_clip > 0:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self._scaler_step(optimizer, scheduler)
        self.ema.update(self.model)

    def _scaler_step(self, optimizer, scheduler) -> None:
        scale_before = self.scaler.get_scale()
        self.scaler.step(optimizer)
        self.scaler.update()
        optimizer.zero_grad(set_to_none=True)
        # GradScaler skips optimizer.step() after detecting non-finite
        # gradients. Keep the LR schedule at the same update in that case.
        if self.scaler.get_scale() >= scale_before:
            scheduler.step()

    def _standard_step(self, batch: dict, stage: int, optimizer, scheduler) -> dict:
        batch = _to_device(batch, self.device)
        optimizer.zero_grad(set_to_none=True)
        prefix = int(batch.get("_state_prefix_frames", 0))
        initial_state = None
        prefix_enabled = bool(batch.get("_state_prefix_enabled", False))
        if prefix:
            if stage != 4 or prefix >= batch["ir"].shape[1]:
                raise ValueError("Invalid Stage4 state-prefix batch")
            if prefix_enabled:
                # This state belongs only to this same-sequence sample.
                # Prefix image outputs are discarded; no history pixel cache.
                devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices), torch.no_grad(), self._autocast():
                    for time_index in range(prefix):
                        prefix_output = self.model.stream_step(
                            batch["ir"][:, time_index], batch["vi"][:, time_index],
                            initial_state, use_oracle=False,
                        )
                        initial_state = prefix_output["state"].detach()
                    del prefix_output
            batch = _slice_time(batch, prefix, batch["ir"].shape[1])
        scheduled_oracle_probability = self._oracle_probability(stage)
        oracle_probability = (
            self._sample_oracle_clip_probability(scheduled_oracle_probability)
            if stage == 3
            else scheduled_oracle_probability
        )
        oracle = self._oracle(batch)
        if stage == 3 and oracle is not None:
            oracle = dict(oracle)
            boxes = oracle["boxes"]
            settings = self._stage_config(3).get("augmentation", {})
            oracle["boxes"] = jitter_observation_boxes(
                boxes, oracle.get("valid", oracle["ids"].ge(0)),
                center_std=float(settings.get("box_jitter_std", 0.02)),
                size_std=float(settings.get("box_size_jitter_std", 0.05)),
                relative_center_std=float(settings.get("box_relative_center_std", 0.10)),
            )
        with self._autocast():
            outputs = self.model(
                batch["ir"],
                batch["vi"],
                state=initial_state,
                oracle=oracle,
                oracle_probability=oracle_probability,
            )
            losses = self.criterion(
                outputs,
                batch,
                stage,
                fusion_only=stage == 1 or bool(batch.get("_fusion_only", False)),
            )
            total = losses["total"]
        self._backward_and_step(total, optimizer, scheduler)
        result = {key: float(value.detach()) for key, value in losses.items()}
        frames = outputs.get("frames", [])
        scene_masks = [
            frame["scene"]["scene_mask"].detach().float().mean()
            for frame in frames[1:]
            if frame.get("scene") is not None
            and frame["scene"].get("scene_mask") is not None
        ]
        result["_scene_mask_mean"] = (
            float(torch.stack(scene_masks).mean()) if scene_masks else 0.0
        )
        result["_writeback_abs_mean"] = float(
            (outputs["fused"].detach().float() - outputs["base"].detach().float())
            .abs()
            .mean()
        )
        if stage == 3:
            result["_oracle_schedule_probability"] = float(
                scheduled_oracle_probability
            )
            result["_oracle_clip_used"] = float(oracle_probability == 1.0)
        return result

    def _chunked_stage2_step(self, batch: dict, optimizer, scheduler) -> dict:
        batch = _to_device(batch, self.device)
        chunk_length = int(self._stage_config(2).get("chunk_length", 8))
        time_length = batch["ir"].shape[1]
        expected_chunks = self._stage_config(2).get("num_chunks")
        if (
            expected_chunks is not None
            and time_length != chunk_length * int(expected_chunks)
        ):
            raise ValueError(
                "Stage 2 stateful training requires exactly "
                f"{int(expected_chunks)}x{chunk_length} frames, got {time_length}"
            )
        chunks = [
            (start, min(start + chunk_length, time_length))
            for start in range(0, time_length, chunk_length)
        ]
        optimizer.zero_grad(set_to_none=True)
        state = None
        aggregate: dict[str, float] = {}
        # Bounded, loss-only identity bindings survive chunk detach, but are
        # fresh for every sampled sequence batch and never enter model state.
        supervision_state: dict = {}
        augmentation = self._stage_config(2).get("augmentation", {})
        proposal_jitter = (
            float(augmentation.get("box_jitter_std", 0.0))
            if augmentation.get("enabled", True) else 0.0
        )
        for start, end in chunks:
            chunk = _slice_time(batch, start, end)
            with self._autocast():
                outputs = self.model(
                    chunk["ir"], chunk["vi"], state=state, detach_between_frames=False,
                    proposal_box_jitter_std=proposal_jitter,
                )
                localization_balance = self._stage_config(2).get("localization_gradient_balance")
                losses = self.criterion(outputs, chunk, 2, supervision_state=supervision_state,
                                        return_proposal_box=localization_balance is not None)
                chunk_weight = (end - start) / time_length
                scaled_loss = losses["total"] * chunk_weight
            if not bool(torch.isfinite(scaled_loss.detach()).all()):
                raise FloatingPointError(
                    "Non-finite Stage 2 training loss at "
                    f"stage_step={self.stage_step} global_step={self.global_step} "
                    f"chunk={start}:{end}"
                )
            balance = self._stage_config(2).get("proposal_trunk_gradient_cap")
            if localization_balance is not None:
                if balance is not None:
                    raise ValueError("Choose one Stage2 shared-gradient policy, not both")
                self._backward_stage2_localization_balanced(
                    scaled_loss,
                    losses["objectness"] * self.criterion.weights["objectness"] * chunk_weight,
                    losses["proposal_box_component"] * self.criterion.weights["box"] * chunk_weight,
                    localization_balance,
                )
            elif balance is None:
                self.scaler.scale(scaled_loss).backward()
            else:
                self._backward_stage2_proposal_balanced(
                    scaled_loss, losses["objectness"] * self.criterion.weights["objectness"] * chunk_weight,
                    float(balance),
                )
            state = outputs["state"].detach()
            for key, value in losses.items():
                aggregate[key] = aggregate.get(key, 0.0) + float(
                    value.detach()
                ) * chunk_weight
        if self.grad_clip > 0:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self._scaler_step(optimizer, scheduler)
        self.ema.update(self.model)
        return aggregate

    def _backward_stage2_localization_balanced(self, total, objectness, proposal_box, settings):
        """Opt-in training allocation: discovery box and bank no longer share one cap.

        Output-head/bank gradients and the six losses remain unchanged. On each
        shared module, bound direct box gradient by objectness, then bound the
        remaining bank gradient by the resulting localization gradient. This is
        an experimental optimization policy, not a claim of better validation.
        """
        box_cap, bank_cap = float(settings["box_cap"]), float(settings["bank_cap"])
        if any(not math.isfinite(v) or not 0 < v <= 1 for v in (box_cap, bank_cap)):
            raise ValueError("Localization gradient caps must be in (0,1]")
        if self.model.proposal_head.isolate_auxiliary_gradients:
            raise ValueError("Localization balancing requires enabled auxiliary gradients")
        groups = [("proposal_trunk", [p for p in self.model.proposal_head.trunk.parameters() if p.requires_grad])]
        encoder = getattr(self.model, "encoder", None)
        if encoder is not None:
            groups.append(("encoder", [p for p in encoder.parameters() if p.requires_grad]))
        groups = [(name, ps) for name, ps in groups if ps]
        if not groups or groups[0][0] != "proposal_trunk":
            raise ValueError("Localization balancing requires a trainable proposal trunk")
        parameters = [p for _, ps in groups for p in ps]
        previous = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
        def gradient(loss):
            values = torch.autograd.grad(self.scaler.scale(loss), parameters, retain_graph=True, allow_unused=True)
            return [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(parameters, values)]
        obj, box = gradient(objectness), gradient(proposal_box)
        self.scaler.scale(total).backward()
        bank = [(torch.zeros_like(p) if p.grad is None else p.grad.detach()) - (0 if old is None else old) - o - b
                for p, old, o, b in zip(parameters, previous, obj, box)]
        def norm(values):
            return torch.stack([v.float().square().sum() for v in values]).sum().sqrt()
        start, replacements, records = 0, [], []
        for name, ps in groups:
            end = start + len(ps)
            o, b, a = obj[start:end], box[start:end], bank[start:end]
            on, bn, an = norm(o), norm(b), norm(a)
            if not bool(torch.isfinite(on) & torch.isfinite(bn) & torch.isfinite(an)):
                return  # Preserve raw gradients for the existing AMP skip logic.
            bf = (box_cap * on / bn.clamp_min(1e-30)).clamp(max=1.)
            loc = [g + bf.to(h.dtype) * h for g, h in zip(o, b)]
            ln = norm(loc)
            af = (bank_cap * ln / an.clamp_min(1e-30)).clamp(max=1.)
            replacements.extend(g + af.to(h.dtype) * h for g, h in zip(loc, a))
            scale = self.scaler.get_scale()
            records.append({"event": "localization_gradient_balance", "module": name,
                            "stage_step": self.stage_step, "objectness_norm": float(on) / scale,
                            "proposal_box_norm": float(bn) / scale, "bank_norm": float(an) / scale,
                            "box_scale": float(bf), "bank_scale": float(af)})
            start = end
        for p, old, value in zip(parameters, previous, replacements):
            p.grad = (0 if old is None else old) + value
        for record in records:
            self._log(record)

    def _backward_stage2_proposal_balanced(self, total, objectness, cap):
        """Training-only auxiliary cap on each shared discovery feature module.

        Keep every output-head/bank gradient from the unchanged full objective.
        Bound only the *combined* non-objectness trunk gradient relative to
        objectness, per chunk, before normal AMP unscale/global clipping.
        No persistent gradient buffers or inference-time behavior are added.
        """
        if not math.isfinite(cap) or not 0 < cap <= 1:
            raise ValueError("proposal_trunk_gradient_cap must be in (0, 1]")
        if self.model.proposal_head.isolate_auxiliary_gradients:
            raise ValueError("Balanced proposal learning requires auxiliary trunk gradients enabled")
        trunk = [p for p in self.model.proposal_head.trunk.parameters() if p.requires_grad]
        if not trunk:
            raise ValueError("Balanced proposal learning requires a trainable proposal trunk")
        groups = [("proposal_trunk", trunk)]
        encoder = getattr(self.model, "encoder", None)
        encoder_parameters = [] if encoder is None else [p for p in encoder.parameters() if p.requires_grad]
        if encoder_parameters:
            groups.append(("encoder", encoder_parameters))
        parameters = [p for _, group in groups for p in group]
        previous = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
        obj = torch.autograd.grad(self.scaler.scale(objectness), parameters, retain_graph=True, allow_unused=True)
        obj = [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(parameters, obj)]
        self.scaler.scale(total).backward()
        auxiliary = [(torch.zeros_like(p) if p.grad is None else p.grad.detach())
                     - (0 if old is None else old) - g for p, old, g in zip(parameters, previous, obj)]
        slices = []
        start = 0
        for name, group in groups:
            end = start + len(group)
            obj_norm = torch.stack([g.float().square().sum() for g in obj[start:end]]).sum().sqrt()
            aux_norm = torch.stack([g.float().square().sum() for g in auxiliary[start:end]]).sum().sqrt()
            slices.append((name, start, end, obj_norm, aux_norm))
            start = end
        if not all(bool(torch.isfinite(on) & torch.isfinite(an)) for _, _, _, on, an in slices):
            # Leave original nonfinite gradients for GradScaler's skip logic.
            return
        scale = self.scaler.get_scale()
        for name, start, end, obj_norm, aux_norm in slices:
            factor = (cap * obj_norm / aux_norm.clamp_min(1e-30)).clamp(max=1.)
            for p, old, g, aux in zip(parameters[start:end], previous[start:end], obj[start:end], auxiliary[start:end]):
                p.grad = (0 if old is None else old) + g + factor.to(aux.dtype) * aux
            self._log({"event": name + "_gradient_balance", "stage_step": self.stage_step,
                       "objectness_norm": float(obj_norm) / scale,
                       "auxiliary_norm_before": float(aux_norm) / scale,
                       "auxiliary_scale": float(factor), "cap": cap})

    def _validation_batch_limit(
        self, domain: str, loader, max_batches: int | None
    ) -> int:
        if max_batches is not None:
            return int(max_batches)
        settings = self.config["train"].get("validation_batches", len(loader))
        if isinstance(settings, dict):
            return int(settings.get(domain, len(loader)))
        return int(settings)

    def _uses_relative_validation_score(self, stage: int) -> bool:
        settings = self.config["train"].get("validation_score", {})
        stages = {int(value) for value in settings.get("stages", [4])}
        return (
            settings.get("mode", "raw_domain_loss")
            == "relative_stage_start"
            and stage in stages
        )

    def _has_validation_baseline(self, stage: int) -> bool:
        return all(
            f"stage{stage}/{domain}" in self.validation_loss_baselines
            for domain, *_ in self._validation_domains(stage)
        )

    def _validation_score(
        self, stage: int, domain_results: dict[str, dict]
    ) -> float:
        default_weights = {
            domain: float(weight)
            for domain, _, _, weight in self._validation_domains(stage)
        }
        if not self._uses_relative_validation_score(stage):
            numerator = sum(
                default_weights[domain] * float(result["loss"])
                for domain, result in domain_results.items()
            )
            return numerator / max(sum(default_weights.values()), 1.0)

        settings = self.config["train"].get("validation_score", {})
        configured_weights = settings.get("domain_weights", {})
        weights = {
            domain: float(configured_weights.get(domain, default_weights[domain]))
            for domain in domain_results
        }
        weighted_total = 0.0
        total_weight = 0.0
        for domain, result in domain_results.items():
            key = f"stage{stage}/{domain}"
            loss = float(result["loss"])
            baseline = self.validation_loss_baselines.setdefault(
                key, max(loss, 1e-12)
            )
            weight = weights[domain]
            weighted_total += weight * loss / max(baseline, 1e-12)
            total_weight += weight
        return weighted_total / max(total_weight, 1.0)

    @torch.no_grad()
    def _evaluate_validation_domain(
        self,
        stage: int,
        domain: str,
        loader,
        fusion_only: bool,
        max_batches: int | None,
    ) -> float:
        total = 0.0
        count = 0
        maximum = self._validation_batch_limit(domain, loader, max_batches)
        for batch in loader:
            batch = _to_device(batch, self.device)
            outputs = self.ema.model(
                batch["ir"], batch["vi"], oracle=self._oracle(batch)
            )
            losses = self.criterion(
                outputs,
                batch,
                stage,
                fusion_only=fusion_only,
            )
            batch_total = float(losses["total"])
            if not math.isfinite(batch_total):
                raise FloatingPointError(
                    "Non-finite validation loss at "
                    f"stage={stage} domain={domain} batch={count}"
                )
            total += batch_total
            count += 1
            if count >= maximum:
                break
        metric = total / max(1, count)
        if not math.isfinite(metric):
            raise FloatingPointError(
                f"Non-finite validation metric at stage={stage} domain={domain}"
            )
        return metric

    @torch.no_grad()
    def evaluate(self, stage: int, max_batches: int | None = None) -> float:
        self.ema.model.eval()
        domain_results: dict[str, dict] = {}
        for domain, loader, fusion_only, weight in self._validation_domains(stage):
            loss = self._evaluate_validation_domain(
                stage, domain, loader, fusion_only, max_batches
            )
            domain_results[domain] = {"loss": loss}
        self.model.train()
        self.last_validation_domains = domain_results
        metric = self._validation_score(stage, domain_results)
        if not math.isfinite(metric):
            raise FloatingPointError(f"Non-finite validation metric at stage={stage}")
        return metric

    def _save(
        self,
        name: str,
        optimizer,
        scheduler,
        stage: int | None = None,
        stage_step: int | None = None,
    ):
        save_checkpoint(
            self.checkpoint_dir / name,
            self.model,
            self.ema,
            optimizer,
            scheduler,
            self.scaler,
            self.config,
            self.stage if stage is None else stage,
            self.stage_step if stage_step is None else stage_step,
            self.global_step,
            self.best_metric,
            self.bad_evaluations,
            self.validation_loss_baselines,
        )

    def _log(self, record: dict) -> None:
        with (self.output_dir / "train_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save_requested_stop(self, optimizer, scheduler) -> Path | None:
        request = self.config["train"].get("stop_request_file")
        if not request or not Path(request).is_file():
            return None
        filename = f"stage{self.stage}_stopped_step{self.stage_step:06d}.pt"
        self._save(filename, optimizer, scheduler)
        self._log({"event": "cooperative_stop", "stage": self.stage,
                   "stage_step": self.stage_step, "request": str(request)})
        print(f"[stopped] Saved {filename}; requested by this run's controller")
        return self.checkpoint_dir / filename

    def train(self) -> Path:
        for stage in range(self.stage, self.end_stage + 1):
            self.stage = stage
            stage_config = self._stage_config(stage)
            optimizer, scheduler = self._configure_stage(stage)
            has_relative_baseline = (
                self._uses_relative_validation_score(stage)
                and self._has_validation_baseline(stage)
            )
            if self.stage_step == 0 and not has_relative_baseline:
                self.best_metric = math.inf
                self.bad_evaluations = 0
            if (
                self.stage_step == 0
                and self._uses_relative_validation_score(stage)
                and not self._has_validation_baseline(stage)
            ):
                # Register the unmodified stage input as a valid candidate and
                # normalize later domain losses to this pre-training baseline.
                self.best_metric = self.evaluate(stage)
                self.bad_evaluations = 0
                self._save(f"stage{stage}_start.pt", optimizer, scheduler)
                self._save(f"stage{stage}_best.pt", optimizer, scheduler)
                self._log(
                    {
                        "event": "validation_baseline",
                        "stage": stage,
                        "stage_step": 0,
                        "global_step": self.global_step,
                        "score": self.best_metric,
                        "domains": self.last_validation_domains,
                        "loss_baselines": dict(self.validation_loss_baselines),
                    }
                )
                print(
                    f"[stage {stage} baseline] score={self.best_metric:.5f}"
                )
            min_steps = self._minimum_stage_steps(stage)
            schedule_steps = int(stage_config["max_steps"])
            max_steps = int(
                stage_config.get("stop_after_step", schedule_steps)
            )
            if max_steps <= 0 or max_steps > schedule_steps:
                raise ValueError(
                    f"Stage {stage} stop_after_step must be in "
                    f"[1, max_steps={schedule_steps}], got {max_steps}"
                )
            eval_interval = int(stage_config["eval_interval"])
            patience = int(stage_config["patience"])
            min_delta = float(stage_config.get("min_delta", 0.0))
            curriculum_summary = (
                f" oracle_curriculum={self._stage3_curriculum_steps()}"
                if stage == 3
                else ""
            )
            print(
                f"[stage {stage}] start={self.stage_step} min={min_steps} "
                f"max={max_steps} schedule_max={schedule_steps}"
                f"{curriculum_summary}"
            )
            self.model.train()
            while self.stage_step < max_steps:
                stopped = self._save_requested_stop(optimizer, scheduler)
                if stopped is not None:
                    return stopped
                if stage == 4:
                    ratio = int(self.config["train"].get("fusion_tracking_ratio", 2))
                    tracking_step = self.stage_step % (ratio + 1) == ratio
                    batch_kind = "tracking" if tracking_step else "fusion"
                    batch = self._next_batch(batch_kind)
                    batch["_fusion_only"] = not tracking_step
                elif stage == 2:
                    batch_kind = "tracking"
                    batch = self._next_batch(batch_kind)
                else:
                    batch_kind = "tracking" if stage == 3 else "fusion"
                    batch = self._next_batch(batch_kind)
                batch = self._crop_for_stage(batch, stage, batch_kind)
                if stage == 2:
                    self._apply_stage2_curriculum(stage)
                    batch = self._augment_stage2(batch)
                    losses = self._chunked_stage2_step(batch, optimizer, scheduler)
                else:
                    losses = self._standard_step(batch, stage, optimizer, scheduler)
                self.stage_step += 1
                self.global_step += 1
                record = {
                    "event": "train",
                    "stage": stage,
                    "stage_step": self.stage_step,
                    "global_step": self.global_step,
                    "total": losses.get("total"),
                    "losses": {
                        key: value
                        for key, value in losses.items()
                        if not key.startswith("_")
                    },
                    "batch_kind": batch_kind,
                }
                health = (
                    {
                        "scene_mask_mean": losses["_scene_mask_mean"],
                        "writeback_abs_mean": losses["_writeback_abs_mean"],
                    }
                    if "_scene_mask_mean" in losses
                    else {}
                )
                if health:
                    record["health"] = health
                if stage == 2 and stage_config.get("proposal_curriculum", {}).get("enabled", False):
                    record["stage2_curriculum"] = {
                        "bank_weight": self.criterion.tracking_supervision.get("bank_box_weight", 1.0),
                        "encoder_frozen": bool(stage_config["proposal_curriculum"].get("freeze_encoder", True)),
                    }
                if "_state_prefix_audit" in batch:
                    record["sample_trace"] = batch["_state_prefix_audit"]
                    record["state_prefix_enabled"] = batch["_state_prefix_enabled"]
                if stage == 3:
                    record.update(
                        {
                            "oracle_schedule_probability": losses[
                                "_oracle_schedule_probability"
                            ],
                            "oracle_clip_used": bool(
                                losses["_oracle_clip_used"]
                            ),
                        }
                    )
                self._log(record)
                if self.stage_step % int(self.config["train"].get("log_interval", 10)) == 0:
                    print(
                        f"[stage {stage} step {self.stage_step}] "
                        f"loss={losses.get('total', float('nan')):.5f}"
                    )
                if self.stage_step % eval_interval == 0 or self.stage_step == max_steps:
                    metric = self.evaluate(stage)
                    checkpoint_eligible = self._stage_checkpoint_eligible(stage)
                    self._log(
                        {
                            "event": "validation",
                            "stage": stage,
                            "stage_step": self.stage_step,
                            "global_step": self.global_step,
                            "loss": metric,
                            "domains": self.last_validation_domains,
                            "checkpoint_eligible": checkpoint_eligible,
                        }
                    )
                    improved = (
                        checkpoint_eligible
                        and metric < self.best_metric - min_delta
                    )
                    if checkpoint_eligible:
                        if improved:
                            self.best_metric = metric
                            self.bad_evaluations = 0
                            self._save(
                                f"stage{stage}_best.pt", optimizer, scheduler
                            )
                        else:
                            self.bad_evaluations += 1
                    self._save("last.pt", optimizer, scheduler)
                    if bool(
                        self.config["train"].get(
                            "save_eval_checkpoints", False
                        )
                    ):
                        self._save(
                            f"stage{stage}_step{self.stage_step:06d}.pt",
                            optimizer,
                            scheduler,
                        )
                    print(
                        f"[stage {stage} eval] loss={metric:.5f} "
                        f"best={self.best_metric:.5f} "
                        f"bad={self.bad_evaluations}/{patience} "
                        f"checkpoint_eligible={checkpoint_eligible}"
                    )
                    if self.stage_step >= min_steps and self.bad_evaluations >= patience:
                        break

            # Final-step validation can request a pause too. Do not mistake
            # that for stage completion just because the loop budget ended.
            stopped = self._save_requested_stop(optimizer, scheduler)
            if stopped is not None:
                return stopped
            best_path = self.checkpoint_dir / f"stage{stage}_best.pt"
            if not best_path.exists():
                self.best_metric = self.evaluate(stage)
                stopped = self._save_requested_stop(optimizer, scheduler)
                if stopped is not None:
                    return stopped
                self._save(best_path.name, optimizer, scheduler)
            best = load_checkpoint(best_path, self.device)
            # Validation is performed with EMA weights, so those are the
            # actual stage-best parameters that must seed the next stage.
            self.model.load_state_dict(best["ema_model"], strict=True)
            self.ema.model.load_state_dict(best["ema_model"], strict=True)
            print(f"[stage {stage}] restored {best_path.name}")
            self.stage_step = 0
            self.best_metric = math.inf
            self.bad_evaluations = 0
            if stage < 4:
                self._save(
                    "last.pt",
                    optimizer=None,
                    scheduler=None,
                    stage=stage + 1,
                    stage_step=0,
                )
        self.model.base_only = self._original_flags["base_only"]
        self.model.tracking_no_writeback = self._original_flags[
            "tracking_no_writeback"
        ]
        self.ema.model.base_only = self.model.base_only
        self.ema.model.tracking_no_writeback = self.model.tracking_no_writeback
        if self.end_stage == 4:
            checkpoint_name = "final.pt"
            checkpoint_stage = 4
        else:
            checkpoint_name = f"stage{self.end_stage}_pretrained.pt"
            checkpoint_stage = self.end_stage + 1
        self._save(
            checkpoint_name,
            optimizer=None,
            scheduler=None,
            stage=checkpoint_stage,
            stage_step=0,
        )
        target = self.checkpoint_dir / checkpoint_name
        print(f"[done] checkpoint: {target}")
        return target

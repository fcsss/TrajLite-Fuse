from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from trajlite_fuse.models.common import warp_with_flow
from trajlite_fuse.models.states import LifecycleStatus
from trajlite_fuse.models.trajectory_bank import render_soft_boxes
from trajlite_fuse.utils.color import visible_luminance


def image_gradient(image: torch.Tensor) -> torch.Tensor:
    dx = F.pad(image[..., :, 1:] - image[..., :, :-1], (0, 1, 0, 0))
    dy = F.pad(image[..., 1:, :] - image[..., :-1, :], (0, 0, 0, 1))
    return torch.sqrt(dx.square() + dy.square() + 1e-8)


def positive_local_contrast(image: torch.Tensor, window: int = 7) -> torch.Tensor:
    """Positive local contrast used to preserve current-frame IR saliency."""
    if window < 1 or window % 2 == 0:
        raise ValueError("Local-contrast window must be a positive odd integer")
    height, width = image.shape[-2:]
    flat = image.reshape(-1, image.shape[-3], height, width)
    padding = window // 2
    padded = F.pad(flat, (padding, padding, padding, padding), mode="replicate")
    local_mean = F.avg_pool2d(padded, window, stride=1)
    return F.relu(flat - local_mean).reshape_as(image)


def masked_mean_absolute_error(
    current: torch.Tensor, aligned: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Area-normalized masked L1 with no gradient path through the mask."""
    with torch.autocast(device_type=current.device.type, enabled=False):
        safe_mask = mask.detach().float()
        absolute_error = (current.float() - aligned.float()).abs()
        return (safe_mask * absolute_error).sum() / safe_mask.sum().clamp_min(1.0)


def ssim_map(
    first: torch.Tensor, second: torch.Tensor, window: int = 7
) -> torch.Tensor:
    padding = window // 2
    mu_x = F.avg_pool2d(first, window, stride=1, padding=padding)
    mu_y = F.avg_pool2d(second, window, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(first.square(), window, 1, padding) - mu_x.square()
    sigma_y = F.avg_pool2d(second.square(), window, 1, padding) - mu_y.square()
    sigma_xy = F.avg_pool2d(first * second, window, 1, padding) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return 1.0 - score.clamp(-1, 1)


def ssim_loss(first: torch.Tensor, second: torch.Tensor, window: int = 7) -> torch.Tensor:
    return ssim_map(first, second, window).mean()


def sigmoid_focal_loss(
    logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0,
    balanced: bool = False,
    hard_negative_ratio: int = 0,
    hard_negative_mix: float = 1.0,
    ignore_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if not math.isfinite(hard_negative_mix) or not 0 <= hard_negative_mix <= 1:
        raise ValueError("hard_negative_mix must be finite and within [0, 1]")
    probability = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = probability * targets + (1 - probability) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    terms = alpha_t * (1 - p_t).pow(gamma) * bce
    if ignore_mask is not None:
        if ignore_mask.shape != targets.shape or ignore_mask.dtype != torch.bool:
            raise ValueError('Focal ignore_mask must be boolean and match targets')
        # Positive centers always retain supervision, including overlapping GT.
        keep = ~ignore_mask | targets.gt(0.5)
        terms, targets = terms[keep], targets[keep]
        if not terms.numel():
            return logits.sum() * 0
    if balanced:
        positive = targets.gt(0.5)
        negative = ~positive
        # Keep the focal formula, but do not dilute a few positive centers
        # across every image cell. Empty-target frames retain negative learning.
        if positive.any():
            if not negative.any():
                return terms[positive].mean()
            negatives = terms[negative]
            if hard_negative_ratio > 0:
                count = min(negatives.numel(), hard_negative_ratio * int(positive.sum()))
                hard = negatives.topk(count).values
                if hard_negative_mix < 1.0:
                    # Mix means of existing focal terms, not new supervision.
                    # All-negative mean includes the hard subset as well.
                    negative_mean = hard_negative_mix * hard.mean() + (1 - hard_negative_mix) * negatives.mean()
                    return 0.5 * (terms[positive].mean() + negative_mean)
                negatives = hard
            return 0.5 * (terms[positive].mean() + negatives.mean())
    return terms.mean()


def dice_loss(probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = probability.flatten(1)
    target = target.flatten(1)
    overlap = 2 * (probability * target).sum(1) + 1.0
    denominator = probability.sum(1) + target.sum(1) + 1.0
    return (1.0 - overlap / denominator).mean()


def probability_binary_cross_entropy(
    probability: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Probability-form BCE evaluated in FP32 outside CUDA autocast."""
    with torch.autocast(device_type=probability.device.type, enabled=False):
        safe_probability = probability.float().clamp(1e-6, 1.0 - 1e-6)
        return F.binary_cross_entropy(safe_probability, target.float())


def _corners(box: torch.Tensor) -> torch.Tensor:
    half = box[..., 2:4] * 0.5
    return torch.cat((box[..., :2] - half, box[..., :2] + half), -1)


def generalized_iou_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = _corners(prediction)
    truth = _corners(target)
    inter_lt = torch.maximum(pred[..., :2], truth[..., :2])
    inter_rb = torch.minimum(pred[..., 2:], truth[..., 2:])
    inter = (inter_rb - inter_lt).clamp_min(0).prod(-1)
    area_pred = (pred[..., 2:] - pred[..., :2]).clamp_min(0).prod(-1)
    area_truth = (truth[..., 2:] - truth[..., :2]).clamp_min(0).prod(-1)
    union = area_pred + area_truth - inter
    iou = inter / union.clamp_min(1e-8)
    enclosing_lt = torch.minimum(pred[..., :2], truth[..., :2])
    enclosing_rb = torch.maximum(pred[..., 2:], truth[..., 2:])
    enclosing = (enclosing_rb - enclosing_lt).clamp_min(0).prod(-1)
    giou = iou - (enclosing - union) / enclosing.clamp_min(1e-8)
    return (1.0 - giou).mean()


def supervised_contrastive_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    if embeddings.shape[0] < 2:
        return embeddings.sum() * 0
    embeddings = F.normalize(embeddings, dim=-1)
    logits = embeddings @ embeddings.T / temperature
    self_mask = torch.eye(logits.shape[0], device=logits.device, dtype=torch.bool)
    label_equal = labels[:, None].eq(labels[None])
    if label_equal.ndim > 2:
        label_equal = label_equal.all(dim=-1)
    positive = label_equal & ~self_mask
    if not positive.any():
        return embeddings.sum() * 0
    logits = logits.masked_fill(self_mask, -1e4)
    log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    counts = positive.sum(1)
    valid = counts.gt(0)
    return -(
        (log_probability * positive).sum(1)[valid] / counts[valid].clamp_min(1)
    ).mean()


class TrajLiteFuseObjective(nn.Module):
    DEFAULT_WEIGHTS = {
        "intensity": 1.0,
        "gradient": 2.0,
        "structure": 1.0,
        "scene_temporal": 0.2,
        "objectness": 1.0,
        "box": 2.0,
        "coarse_mask": 1.0,
        "fine_mask": 1.0,
        "identity": 0.2,
        "lifecycle": 0.5,
        "reactivation": 0.2,
        "object_fusion": 1.0,
        "background_invariance": 0.5,
        "residual": 0.05,
        "mask_tv": 0.01,
    }

    def __init__(self, weights: dict[str, float] | None = None,
                 tracking_supervision: dict | None = None,
                 temporal_gt_exclusion: dict | None = None):
        super().__init__()
        self.weights = {**self.DEFAULT_WEIGHTS, **(weights or {})}
        self.tracking_supervision = dict(tracking_supervision or {})
        self.temporal_gt_exclusion = dict(temporal_gt_exclusion or {})
        if set(self.temporal_gt_exclusion) - {"enabled"}:
            raise ValueError("Unknown temporal GT exclusion options")
        if not isinstance(self.temporal_gt_exclusion.get("enabled", False), bool):
            raise ValueError("temporal_gt_exclusion.enabled must be boolean")
        settings = self.tracking_supervision
        unknown = set(settings) - {"enabled", "stages", "min_match_iou", "identity_confirmation_iou", "proposal_box_weight", "bank_box_weight", "balanced_objectness", "objectness_hard_negative_ratio", "objectness_hard_negative_mix", "identity_aware_reactivation", "gate_unbound_box_regression", "matched_coarse_mask", "pre_reactivation_lifecycle", "objectness_center_tolerance", "objectness_soft_center"}
        if unknown:
            raise ValueError(f"Unknown tracking supervision options: {sorted(unknown)}")
        if not isinstance(settings.get('objectness_center_tolerance', False), bool):
            raise ValueError('objectness_center_tolerance must be boolean')
        soft = settings.get('objectness_soft_center', {})
        if not isinstance(soft, dict) or set(soft) - {'enabled', 'sigma_min', 'sigma_max', 'box_fraction'}:
            raise ValueError('Invalid objectness_soft_center options')
        if not isinstance(soft.get('enabled', False), bool):
            raise ValueError('objectness_soft_center.enabled must be boolean')
        lo, hi, fraction = (float(soft.get(k, v)) for k,v in
                            (('sigma_min', .5), ('sigma_max', .75), ('box_fraction', 1/6)))
        # Only exact centers exceed .5: preserve balanced focal positive counts.
        if not all(math.isfinite(v) for v in (lo,hi,fraction)) or not 0 < lo <= hi < .849 or fraction <= 0:
            raise ValueError('Soft-center sigmas must satisfy 0 < min <= max < .849 and fraction > 0')
        if soft.get('enabled', False) and settings.get('objectness_center_tolerance', False):
            raise ValueError('Soft labels and center-ignore policy must not be combined')
        for key, default in (("min_match_iou", 0.1), ("proposal_box_weight", 1.0), ("bank_box_weight", 1.0)):
            value = float(settings.get(key, default))
            if not math.isfinite(value) or value < 0 or (key == "min_match_iou" and value > 1):
                raise ValueError(f"Invalid {key}")
        minimum = float(settings.get("min_match_iou", .1))
        confirmation = float(settings.get("identity_confirmation_iou", minimum))
        if not math.isfinite(confirmation) or not minimum <= confirmation <= 1:
            raise ValueError("identity_confirmation_iou must lie in [min_match_iou, 1]")
        if set(settings.get("stages", [2, 4])) - {2, 4}:
            raise ValueError("Tracking supervision changes apply only to Stage2/4")
        ratio = settings.get("objectness_hard_negative_ratio", 0)
        if not isinstance(ratio, int) or ratio < 0:
            raise ValueError("objectness_hard_negative_ratio must be a nonnegative integer")
        if ratio and not settings.get("balanced_objectness", True):
            raise ValueError("Hard negative selection requires balanced_objectness")
        mix = float(settings.get("objectness_hard_negative_mix", 1.0))
        if not math.isfinite(mix) or not 0 <= mix <= 1:
            raise ValueError("objectness_hard_negative_mix must be finite and within [0, 1]")
        if mix != 1.0 and (not ratio or not settings.get("balanced_objectness", True)):
            raise ValueError("Negative mixture requires balanced_objectness and a positive hard negative ratio")

    @staticmethod
    def _pairwise_box_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        a, b = _corners(first.float()), _corners(second.float())
        intersection = (torch.minimum(a[:, None, 2:], b[None, :, 2:])
                        - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp_min(0).prod(-1)
        union = first.float()[:, 2:].prod(-1)[:, None] + second.float()[:, 2:].prod(-1)[None] - intersection
        return intersection / union.clamp_min(1e-8)

    @staticmethod
    def _proposal_box_loss(proposals: dict, boxes: torch.Tensor,
                           valid: torch.Tensor) -> torch.Tensor:
        """Existing L1+GIoU at visible GT centers, independent of discrete births."""
        logits = proposals["size_logits"]
        height, width = logits.shape[-2:]
        if not valid.any():
            return logits.sum() * 0
        b, n = valid.nonzero(as_tuple=True)
        target = boxes[b, n]
        x = (target[:, 0] * width).long().clamp(0, width-1)
        y = (target[:, 1] * height).long().clamp(0, height-1)
        minimum = float(proposals["size_min"])
        sizes = minimum + (0.5-minimum) * logits[b, :, y, x].sigmoid()
        # Cells shared by multiple GT retain all size targets; there is no
        # order-dependent overwrite. The collision limitation is unchanged.
        centers = torch.stack(((x+0.5)/width, (y+0.5)/height), -1).to(sizes.dtype)
        prediction = torch.cat((centers, sizes), -1)
        return F.l1_loss(prediction, target) + generalized_iou_loss(prediction, target)

    def _quality_matched_tracks(self, state, boxes, ids, visibility, valid,
                                supervision_state: dict):
        """Loss-only bounded slot/GT bindings; never fed to model forward/state.

        Current-frame quality gates weak regression/lifecycle/identity labels.
        An optional stricter threshold confirms a NEW persistent identity only;
        it does not remove weak geometric learning or reassign confirmed IDs.
        Confirmed identities retain existence through labelled occlusion.
        """
        geometry, embedding = state.geometry.value[..., :4], state.identity.embedding
        occupied = state.active | state.lifecycle.status.eq(int(LifecycleStatus.DORMANT))
        bindings = supervision_state.get("ids")
        if bindings is None or bindings.shape != state.identity.track_id.shape:
            bindings = torch.full_like(state.identity.track_id, -1)
        bindings = bindings.clone()
        bindings[~occupied | state.lifecycle.age.le(1)] = -1
        known_oracle = state.identity.track_id.ge(0) & occupied
        bindings[known_oracle] = state.identity.track_id[known_oracle]
        life, vis = torch.zeros_like(state.lifecycle.p_exist), torch.zeros_like(state.lifecycle.p_visible)
        predicted, targets, embeddings, labels, batches = [], [], [], [], []
        minimum = float(self.tracking_supervision.get("min_match_iou", .1))
        confirmation = float(self.tracking_supervision.get("identity_confirmation_iou", minimum))
        matched_indices = torch.full_like(state.identity.track_id, -1)
        for b in range(boxes.shape[0]):
            objects = valid[b].nonzero().flatten().tolist()
            slots = occupied[b].nonzero().flatten().tolist()
            if not objects or not slots:
                continue
            iou = self._pairwise_box_iou(geometry[b], boxes[b]).detach()
            costs = (1-iou + torch.cdist(geometry[b].float(), boxes[b].float(), p=1).detach()).cpu().tolist()
            ious = iou.cpu().tolist()
            by_id = {int(ids[b,j]): j for j in objects if int(ids[b,j]) >= 0}
            matches, used_slots, used_objects = [], set(), set()
            reserved = set()
            for s in slots:
                identity = int(bindings[b,s])
                if identity < 0:
                    continue
                reserved.add(s)  # An absent known ID cannot silently become another ID.
                j = by_id.get(identity)
                if j is not None and j not in used_objects:
                    matches.append((s,j,True))
                    used_slots.add(s)
                    used_objects.add(j)
            candidates = sorted((costs[s][j],s,j) for s in slots if s not in reserved
                                for j in objects if j not in used_objects and float(visibility[b,j])>0
                                and (not self.tracking_supervision.get("gate_unbound_box_regression", False)
                                     or ious[s][j] >= minimum))
            for _,s,j in candidates:
                if s not in used_slots and j not in used_objects:
                    matches.append((s,j,False))
                    used_slots.add(s)
                    used_objects.add(j)
            for s,j,known in matches:
                quality = ious[s][j] >= minimum
                accepted = known or quality
                if accepted:
                    matched_indices[b,s] = j
                    life[b,s] = 1
                    vis[b,s] = visibility[b,j]
                    # A weak bootstrap pair must not permanently reserve a GT
                    # ID and suppress a later accurate observation. Once truly
                    # confirmed, keep the ID through drift/occlusion as before.
                    if int(ids[b,j]) >= 0 and (known or ious[s][j] >= confirmation):
                        bindings[b,s] = ids[b,j]
                predicted.append(geometry[b,s])
                targets.append(boxes[b,j])
                embeddings.append(embedding[b,s])
                labels.append(ids[b,j] if accepted and quality and float(visibility[b,j])>0 else ids.new_tensor(-1))
                batches.append(b)
        supervision_state["ids"] = bindings.detach()
        # Loss-only current-frame assignment, never added to streaming state.
        supervision_state["matched_indices"] = matched_indices.detach()
        if predicted:
            return (torch.stack(predicted), torch.stack(targets), torch.stack(embeddings),
                    torch.stack(labels), ids.new_tensor(batches), life, vis)
        return (geometry.new_zeros((0,4)), geometry.new_zeros((0,4)),
                embedding.new_zeros((0,embedding.shape[-1])), ids.new_zeros(0), ids.new_zeros(0), life, vis)

    @staticmethod
    def _matched_coarse_mask_loss(frame, boxes, visibility, valid, indices):
        """Existing BCE+Dice for each assigned visible Active target mask.

        Do not ask K tracks to explain all unmatched GT; do not let mask loss
        train visibility probabilities. Lifecycle BCE owns visibility labels.
        """
        masks = frame['tracks']['coarse_masks']
        if boxes.shape[1] == 0:
            return masks.sum() * 0
        safe = indices.clamp_min(0)
        eligible = (indices.ge(0) & frame['tracks']['state'].active
                    & valid.gather(1, safe) & visibility.gather(1, safe).gt(0))
        if not eligible.any():
            return masks.sum() * 0
        b,s = eligible.nonzero(as_tuple=True)
        target_boxes = boxes[b,indices[b,s]].detach()
        target = render_soft_boxes(target_boxes, *masks.shape[-2:])[:,None]
        predicted = masks[b,s][:,None]
        return probability_binary_cross_entropy(predicted,target) + dice_loss(predicted,target)

    @staticmethod
    def _identity_reactivation_targets(tracks: dict, previous_bindings: torch.Tensor,
                                      boxes: torch.Tensor, ids: torch.Tensor,
                                      visibility: torch.Tensor, valid: torch.Tensor,
                                      min_iou: float):
        """Label the actually considered current proposal against the pre-match ID.

        Unknown identities and unattempted matches are ignored, not positives.
        A nearby different object is a negative, including when the old ID is
        absent/occluded. No GT is supplied to the model or retained at inference.
        """
        eligible = tracks['reactivation_eligible']
        mask = eligible & tracks['reactivation_candidate_valid'] & previous_bindings.ge(0)
        target = torch.zeros_like(tracks['reactivation_logits'])
        if boxes.shape[1] == 0:
            return target, mask
        for b in range(boxes.shape[0]):
            visible = valid[b] & visibility[b].gt(.5) & ids[b].ge(0)
            if not visible.any():
                continue
            iou = TrajLiteFuseObjective._pairwise_box_iou(
                tracks['reactivation_candidate_boxes'][b].detach(), boxes[b].detach())
            iou = iou.masked_fill(~visible[None], -1)
            quality, index = iou.max(-1)
            target[b] = (quality.ge(min_iou) & ids[b,index].eq(previous_bindings[b]) & mask[b]).to(target.dtype)
        return target.detach(), mask

    @staticmethod
    def _target_union(
        boxes: torch.Tensor,
        valid: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        masks = render_soft_boxes(boxes, height, width)
        return (masks * valid[..., None, None].to(masks.dtype)).sum(1, keepdim=True).clamp(0, 1)

    @staticmethod
    def _center_ignore_mask(boxes, valid, height, width):
        """One-cell tolerance only where a GT-sized box can reach IoU>=0.5.

        Training-label assignment, not an inference change. Do not ignore entire
        objects or use predicted sizes to create a self-reinforcing ignore mask.
        """
        mask = torch.zeros((boxes.shape[0], 1, height, width), device=boxes.device, dtype=torch.bool)
        b, n = valid.nonzero(as_tuple=True)
        gt = boxes[b, n].float()
        x = (gt[:, 0] * width).long().clamp(0, width-1)
        y = (gt[:, 1] * height).long().clamp(0, height-1)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                xx, yy = x + dx, y + dy
                inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
                center = torch.stack(((xx+.5)/width, (yy+.5)/height), -1)
                overlap = (gt[:, 2:] - (center-gt[:, :2]).abs()).clamp_min(0).prod(-1)
                union = 2*gt[:, 2:].prod(-1)-overlap
                eligible = inside & (overlap / union.clamp_min(1e-8) >= .5)
                mask[b[eligible], 0, yy[eligible], xx[eligible]] = True
        positive = TrajLiteFuseObjective._center_heatmap(boxes, valid, height, width).bool()
        return mask & ~positive

    @staticmethod
    def _center_heatmap(
        boxes: torch.Tensor, valid: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        heatmap = boxes.new_zeros(boxes.shape[0], 1, height, width)
        x = (boxes[..., 0] * width).long().clamp(0, width - 1)
        y = (boxes[..., 1] * height).long().clamp(0, height - 1)
        for batch_index in range(boxes.shape[0]):
            selected = valid[batch_index].nonzero(as_tuple=False).flatten()
            heatmap[batch_index, 0, y[batch_index, selected], x[batch_index, selected]] = 1.0
        return heatmap

    def _discovery_heatmap(self, boxes, valid, height, width, corrected):
        """Optional loss-only soft shoulders; exact centers/decoder unchanged.

        The binary center map remains the evaluation convention. This changes
        supervision targets, not Focal's formula or any inference/state tensor.
        """
        hard = self._center_heatmap(boxes, valid, height, width)
        soft = self.tracking_supervision.get('objectness_soft_center', {})
        if not corrected or not soft.get('enabled', False):
            return hard
        with torch.no_grad(), torch.autocast(device_type=boxes.device.type, enabled=False):
            result = hard.float()
            yy, xx = torch.meshgrid(torch.arange(height,device=boxes.device),
                                    torch.arange(width,device=boxes.device),indexing='ij')
            for b,n in valid.nonzero(as_tuple=False).tolist():
                box = boxes[b,n].detach().float()
                cx = (box[0]*width).long().clamp(0,width-1)
                cy = (box[1]*height).long().clamp(0,height-1)
                sigma = (box[2:]*box.new_tensor([width,height])*float(soft.get('box_fraction',1/6))).clamp(
                    float(soft.get('sigma_min',.5)),float(soft.get('sigma_max',.75)))
                distance = ((xx-cx)/sigma[0]).square()+((yy-cy)/sigma[1]).square()
                shoulder = torch.exp(-.5*distance).masked_fill(distance>9,0)
                result[b,0] = torch.maximum(result[b,0],shoulder)
            result = torch.maximum(result,hard.float())
        return result.to(hard.dtype)

    @staticmethod
    def _matched_tracks(
        geometry: torch.Tensor,
        embeddings: torch.Tensor,
        boxes: torch.Tensor,
        ids: torch.Tensor,
        visibility: torch.Tensor,
        valid: torch.Tensor,
        track_ids: torch.Tensor,
        status: torch.Tensor,
    ):
        matched_boxes, matched_geometry, matched_embeddings, matched_ids = [], [], [], []
        matched_batches = []
        life_target = geometry.new_zeros(geometry.shape[:2])
        vis_target = geometry.new_zeros(geometry.shape[:2])
        for batch_index in range(geometry.shape[0]):
            object_indices = (
                valid[batch_index].nonzero(as_tuple=False).flatten().tolist()
            )
            eligible = (
                status[batch_index].eq(int(LifecycleStatus.ACTIVE))
                | status[batch_index].eq(int(LifecycleStatus.DORMANT))
            )
            slot_indices = eligible.nonzero(as_tuple=False).flatten().tolist()
            if not object_indices or not slot_indices:
                continue
            distance = torch.cdist(
                boxes[batch_index, object_indices, :2],
                geometry[batch_index, :, :2],
            )
            used_objects: set[int] = set()
            used_slots: set[int] = set()
            assignments: list[tuple[int, int]] = []

            # Oracle/known identities are authoritative when available.
            for object_position, object_index in enumerate(object_indices):
                identity = int(ids[batch_index, object_index])
                if identity < 0:
                    continue
                candidates = [
                    slot
                    for slot in slot_indices
                    if slot not in used_slots
                    and int(track_ids[batch_index, slot]) == identity
                ]
                if not candidates:
                    continue
                slot = min(
                    candidates,
                    key=lambda candidate: (
                        float(distance[object_position, candidate].detach()),
                        candidate,
                    ),
                )
                assignments.append((object_position, slot))
                used_objects.add(object_position)
                used_slots.add(slot)

            # Deterministic greedy one-to-one geometry matching for the rest.
            while True:
                candidates = [
                    (
                        float(distance[object_position, slot].detach()),
                        object_position,
                        slot,
                    )
                    for object_position in range(len(object_indices))
                    if object_position not in used_objects
                    for slot in slot_indices
                    if slot not in used_slots
                ]
                if not candidates:
                    break
                _, object_position, slot = min(candidates)
                assignments.append((object_position, slot))
                used_objects.add(object_position)
                used_slots.add(slot)

            selected_objects = [
                object_indices[object_position]
                for object_position, _ in assignments
            ]
            selected_slots = [slot for _, slot in assignments]
            matched_boxes.append(boxes[batch_index, selected_objects])
            matched_geometry.append(geometry[batch_index, selected_slots])
            matched_embeddings.append(embeddings[batch_index, selected_slots])
            matched_ids.append(ids[batch_index, selected_objects])
            matched_batches.append(
                ids.new_full((len(assignments),), batch_index)
            )
            life_target[batch_index, selected_slots] = 1.0
            vis_target[batch_index, selected_slots] = visibility[
                batch_index, selected_objects
            ]
        if matched_boxes:
            return (
                torch.cat(matched_geometry),
                torch.cat(matched_boxes),
                torch.cat(matched_embeddings),
                torch.cat(matched_ids),
                torch.cat(matched_batches),
                life_target,
                vis_target,
            )
        empty_box = geometry.new_zeros((0, 4))
        empty_embedding = embeddings.new_zeros((0, embeddings.shape[-1]))
        empty_id = ids.new_zeros((0,))
        return (
            empty_box,
            empty_box,
            empty_embedding,
            empty_id,
            empty_id,
            life_target,
            vis_target,
        )

    @classmethod
    def _selected_matched_target_union(
        cls,
        frame: dict,
        boxes: torch.Tensor,
        ids: torch.Tensor,
        visibility: torch.Tensor,
        valid: torch.Tensor,
        height: int,
        width: int,
        support_aligned: bool = False,
    ) -> torch.Tensor:
        """Render only GT objects matched to writable selected Top-B tracks."""
        state = frame["tracks"]["state"]
        selected_indices = frame["tracks"]["selected_indices"]
        selected_valid = frame["tracks"]["selected_valid"]

        geometry = state.geometry.value[..., :4].gather(
            1,
            selected_indices[..., None].expand(
                -1, -1, state.geometry.value.shape[-1]
            )[..., :4],
        )
        embeddings = state.identity.embedding.gather(
            1,
            selected_indices[..., None].expand(
                -1, -1, state.identity.embedding.shape[-1]
            ),
        )
        track_ids = state.identity.track_id.gather(1, selected_indices)
        selected_status = state.lifecycle.status.gather(1, selected_indices)
        writable = selected_valid & selected_status.eq(int(LifecycleStatus.ACTIVE))
        if support_aligned:
            # Label construction must not provide a gradient that moves/shrinks
            # the target to evade loss. No inference behavior is changed.
            with torch.no_grad():
                target = boxes.new_zeros((boxes.shape[0], 1, height, width))
                ys = (torch.arange(height, device=boxes.device) + .5) / height
                xs = (torch.arange(width, device=boxes.device) + .5) / width
                yy, xx = torch.meshgrid(ys, xs, indexing='ij')
                for b in range(boxes.shape[0]):
                    slots = writable[b].nonzero().flatten().tolist()
                    objects = (valid[b] & visibility[b].gt(0)).nonzero().flatten().tolist()
                    candidates = []
                    for s in slots:
                        pred = geometry[b, s].detach()
                        for o in objects:
                            gt = boxes[b, o]
                            left = torch.maximum(pred[:2]-pred[2:]/2, gt[:2]-gt[2:]/2)
                            right = torch.minimum(pred[:2]+pred[2:]/2, gt[:2]+gt[2:]/2)
                            inter = (right-left).clamp_min(0).prod()
                            if float(inter) <= 0:
                                continue
                            known = int(track_ids[b, s]) >= 0
                            if known and int(track_ids[b, s]) != int(ids[b, o]):
                                continue
                            iou = inter / (pred[2:].prod()+gt[2:].prod()-inter).clamp_min(1e-8)
                            candidates.append((not known, -float(iou), s, o))
                    used_slots, used_objects = set(), set()
                    for _, _, s, o in sorted(candidates):
                        if s in used_slots or o in used_objects:
                            continue
                        used_slots.add(s); used_objects.add(o)
                        pred = geometry[b, s].detach()
                        support = ((xx >= pred[0]-pred[2]/2) & (xx <= pred[0]+pred[2]/2)
                                   & (yy >= pred[1]-pred[3]/2) & (yy <= pred[1]+pred[3]/2))
                        mask = cls._target_union(boxes[b:b+1, o:o+1],
                            torch.ones((1, 1), device=boxes.device, dtype=torch.bool), height, width)
                        target[b:b+1] = torch.maximum(target[b:b+1], mask * support)
                return target
        matching_status = torch.where(
            writable,
            torch.full_like(selected_status, int(LifecycleStatus.ACTIVE)),
            torch.full_like(selected_status, int(LifecycleStatus.TERMINATED)),
        )

        (
            _,
            matched_boxes,
            _,
            _,
            matched_batches,
            _,
            _,
        ) = cls._matched_tracks(
            geometry,
            embeddings,
            boxes,
            ids,
            visibility,
            valid & visibility.gt(0),
            track_ids,
            matching_status,
        )
        target = boxes.new_zeros((boxes.shape[0], 1, height, width))
        for batch_index in range(boxes.shape[0]):
            in_batch = matched_batches.eq(batch_index)
            if not in_batch.any():
                continue
            batch_boxes = matched_boxes[in_batch].unsqueeze(0)
            batch_valid = torch.ones(
                (1, batch_boxes.shape[1]),
                dtype=torch.bool,
                device=boxes.device,
            )
            target[batch_index : batch_index + 1] = cls._target_union(
                batch_boxes, batch_valid, height, width
            )
        return target

    @staticmethod
    def _object_intensity_loss(
        fused: torch.Tensor,
        infrared: torch.Tensor,
        reference_intensity: torch.Tensor,
        target_union: torch.Tensor,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        envelope = (
            target_union * (fused - reference_intensity).abs()
        ).sum() / denominator
        infrared_saliency = positive_local_contrast(infrared)
        fused_saliency = positive_local_contrast(fused)
        saliency_preservation = (
            target_union * F.relu(infrared_saliency - fused_saliency)
        ).sum() / denominator
        return envelope + saliency_preservation

    @staticmethod
    def _hard_box_union(
        boxes: torch.Tensor, valid: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        """Render detached normalized GT boxes as a binary union mask."""
        if boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError("GT boxes must have shape [B,N,4]")
        if valid.shape != boxes.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("GT box validity must be boolean [B,N]")
        yy = (torch.arange(height, device=boxes.device, dtype=boxes.dtype) + 0.5) / height
        xx = (torch.arange(width, device=boxes.device, dtype=boxes.dtype) + 0.5) / width
        cx, cy, bw, bh = boxes.detach().float().unbind(-1)
        inside_x = (xx[None, None, None, :] >= cx[..., None, None] - bw[..., None, None] * 0.5) & (
            xx[None, None, None, :] <= cx[..., None, None] + bw[..., None, None] * 0.5
        )
        inside_y = (yy[None, None, :, None] >= cy[..., None, None] - bh[..., None, None] * 0.5) & (
            yy[None, None, :, None] <= cy[..., None, None] + bh[..., None, None] * 0.5
        )
        return (inside_x & inside_y & valid.detach()[..., None, None]).any(1, keepdim=True).float()

    def _temporal_gt_support(
        self, batch: dict, index: int, flow: torch.Tensor, height: int, width: int
    ) -> torch.Tensor | None:
        """Return a detached exclusion mask for current and aligned previous GT boxes."""
        if not self.temporal_gt_exclusion.get("enabled", False):
            return None
        if any(key not in batch for key in ("boxes", "valid")):
            return None
        boxes, valid = batch["boxes"], batch["valid"]
        if boxes.ndim != 4 or valid.ndim != 3 or index >= boxes.shape[1]:
            raise ValueError("Temporal GT exclusion requires [B,T,N,4] boxes and [B,T,N] valid")
        with torch.no_grad():
            current = self._hard_box_union(boxes[:, index], valid[:, index], height, width)
            if index == 0:
                return current.detach()
            previous = self._hard_box_union(boxes[:, index - 1], valid[:, index - 1], height, width)
            aligned_previous = warp_with_flow(previous, flow.detach()).clamp(0, 1)
            return torch.maximum(current, aligned_previous).detach()

    def forward(
        self,
        outputs: dict,
        batch: dict,
        stage: int,
        fusion_only: bool = False,
        supervision_state: dict | None = None,
        return_proposal_box: bool = False,
    ) -> dict[str, torch.Tensor]:
        infrared = batch["ir"]
        visible = visible_luminance(batch["vi"])
        fused = outputs["fused"]
        base = outputs["base"]
        reference_intensity = torch.maximum(infrared, visible)
        reference_gradient = torch.maximum(image_gradient(infrared), image_gradient(visible))
        selected_output = base if stage in (1, 2) else fused
        losses: dict[str, torch.Tensor] = {}
        losses["intensity"] = F.l1_loss(selected_output, reference_intensity)
        losses["gradient"] = F.l1_loss(
            image_gradient(selected_output), reference_gradient
        )
        flat_output = selected_output.flatten(0, 1)
        flat_ir = infrared.flatten(0, 1)
        flat_vi = visible.flatten(0, 1)
        losses["structure"] = 0.5 * (
            ssim_loss(flat_output, flat_ir) + ssim_loss(flat_output, flat_vi)
        )
        temporal_terms = []
        if len(outputs.get("frames", [])) > 1:
            for index in range(1, len(outputs["frames"])):
                previous = outputs["frames"][index - 1]["base"]
                current = outputs["frames"][index]["base"]
                flow = outputs["frames"][index]["scene"]["flow"]
                aligned = warp_with_flow(previous, flow)
                mask = outputs["frames"][index]["scene"]["scene_mask"]
                mask = F.interpolate(mask, size=current.shape[-2:], mode="bilinear", align_corners=False)
                gt_exclusion = self._temporal_gt_support(
                    batch, index, flow, current.shape[-2], current.shape[-1]
                )
                if gt_exclusion is not None:
                    mask = mask * (1.0 - gt_exclusion)
                temporal_terms.append(
                    masked_mean_absolute_error(current, aligned, mask)
                )
        losses["scene_temporal"] = (
            torch.stack(temporal_terms).mean()
            if temporal_terms
            else base.sum() * 0
        )
        fusion_total = sum(
            self.weights[key] * losses[key]
            for key in (
                "intensity",
                "gradient",
                "structure",
            )
        )
        if fusion_only:
            zero = base.sum() * 0
            for key in (
                "objectness",
                "box",
                "coarse_mask",
                "fine_mask",
                "identity",
                "lifecycle",
                "reactivation",
                "object_fusion",
                "background_invariance",
                "residual",
                "mask_tv",
            ):
                losses[key] = zero
            losses["fusion_total"] = fusion_total
            losses["tracking_total"] = zero
            losses["refinement_total"] = fusion_total
            losses["total"] = (
                fusion_total
                + self.weights["scene_temporal"] * losses["scene_temporal"]
            )
            return losses

        corrected_supervision = bool(self.tracking_supervision.get("enabled", False)) and stage in self.tracking_supervision.get("stages", [2, 4])
        if supervision_state is None:
            supervision_state = {}
        tracking_losses = {
            "objectness": base.sum() * 0,
            "box": base.sum() * 0,
            "coarse_mask": base.sum() * 0,
            "fine_mask": base.sum() * 0,
            "identity": base.sum() * 0,
            "lifecycle": base.sum() * 0,
            "reactivation": base.sum() * 0,
        }
        # Optional readout of an EXISTING term, not an additional objective.
        proposal_box_component = base.sum() * 0
        identity_embeddings, identity_labels = [], []
        selected_target_unions = []
        if all(key in batch for key in ("boxes", "ids", "visibility", "valid")):
            for time, frame in enumerate(outputs.get("frames", [])):
                boxes = batch["boxes"][:, time]
                ids = batch["ids"][:, time]
                visibility = batch["visibility"][:, time]
                valid = batch["valid"][:, time]
                logits = frame["proposals"]["objectness_logits"]
                discovery_valid = valid & visibility.gt(0) if corrected_supervision else valid
                heatmap = self._discovery_heatmap(
                    boxes, discovery_valid, logits.shape[-2], logits.shape[-1], corrected_supervision
                )
                ignore_mask = None
                if corrected_supervision and self.tracking_supervision.get('objectness_center_tolerance', False):
                    ignore_mask = self._center_ignore_mask(boxes, discovery_valid, *logits.shape[-2:])
                tracking_losses["objectness"] = tracking_losses[
                    "objectness"
                ] + sigmoid_focal_loss(logits, heatmap,
                    balanced=corrected_supervision and bool(self.tracking_supervision.get("balanced_objectness", True)),
                    hard_negative_ratio=int(self.tracking_supervision.get("objectness_hard_negative_ratio", 0)) if corrected_supervision else 0,
                    hard_negative_mix=float(self.tracking_supervision.get("objectness_hard_negative_mix", 1.0)) if corrected_supervision else 1.0,
                    ignore_mask=ignore_mask)
                state = frame["tracks"]["state"]
                prior_bindings = supervision_state.get('ids')
                if prior_bindings is None:
                    prior_bindings = torch.full_like(state.identity.track_id, -1)
                else:
                    prior_bindings = prior_bindings.detach().clone()
                if corrected_supervision:
                    matched = self._quality_matched_tracks(state, boxes, ids, visibility, valid, supervision_state)
                    proposal_box = float(self.tracking_supervision.get("proposal_box_weight", 1.0)) * self._proposal_box_loss(frame["proposals"], boxes, discovery_valid)
                    tracking_losses["box"] = tracking_losses["box"] + proposal_box
                    if return_proposal_box:
                        proposal_box_component = proposal_box_component + proposal_box
                else:
                    matched = self._matched_tracks(state.geometry.value[..., :4], state.identity.embedding,
                                                   boxes, ids, visibility, valid, state.identity.track_id,
                                                   state.lifecycle.status)
                (
                    pred_box,
                    true_box,
                    matched_embedding,
                    matched_id,
                    matched_batch,
                    life_target,
                    vis_target,
                ) = matched
                if pred_box.numel():
                    if corrected_supervision:
                        bank_box = F.l1_loss(pred_box, true_box) + generalized_iou_loss(pred_box, true_box)
                        tracking_losses["box"] = tracking_losses["box"] + float(self.tracking_supervision.get("bank_box_weight", 1.0)) * bank_box
                    else:
                        tracking_losses["box"] = tracking_losses["box"] + F.l1_loss(
                            pred_box, true_box
                        ) + generalized_iou_loss(pred_box, true_box)
                    identified = matched_id.ge(0)
                    if identified.any():
                        identity_embeddings.append(matched_embedding[identified])
                        identity_labels.append(
                            torch.stack(
                                (
                                    matched_batch[identified],
                                    matched_id[identified],
                                ),
                                dim=-1,
                            )
                        )
                life_prediction = state.lifecycle.p_exist.clamp(1e-5, 1 - 1e-5)
                visible_prediction = state.lifecycle.p_visible.clamp(1e-5, 1 - 1e-5)
                if corrected_supervision and self.tracking_supervision.get('pre_reactivation_lifecycle', False):
                    head_state = frame['tracks'].get('lifecycle_head_state')
                    if head_state is not None:
                        # Separate matching copy: final-state bindings still own
                        # box/identity/reactivation supervision and future frames.
                        head_matching = self._quality_matched_tracks(
                            head_state, boxes, ids, visibility, valid,
                            {'ids': prior_bindings.clone()})
                        occupied = head_state.active | head_state.lifecycle.status.eq(int(LifecycleStatus.DORMANT))
                        life_prediction = head_state.lifecycle.p_exist[occupied]
                        visible_prediction = head_state.lifecycle.p_visible[occupied]
                        life_target = head_matching[5][occupied]
                        vis_target = head_matching[6][occupied]
                        # Empty slots did not observe the newly born target.
                        # Keep a graph-connected zero without empty BCE means.
                        if not occupied.any():
                            life_prediction = head_state.lifecycle.p_exist.reshape(-1)[:1] * 0
                            visible_prediction = head_state.lifecycle.p_visible.reshape(-1)[:1] * 0
                            life_target = torch.zeros_like(life_prediction)
                            vis_target = torch.zeros_like(visible_prediction)
                tracking_losses["lifecycle"] = tracking_losses[
                    "lifecycle"
                ] + probability_binary_cross_entropy(
                    life_prediction, life_target
                ) + probability_binary_cross_entropy(
                    visible_prediction, vis_target
                )
                eligible = frame["tracks"].get(
                    "reactivation_eligible",
                    torch.zeros_like(state.lifecycle.status, dtype=torch.bool),
                )
                identity_reactivation = corrected_supervision and bool(self.tracking_supervision.get('identity_aware_reactivation', False))
                if eligible.any() and identity_reactivation:
                    reactivation_target, supervised = self._identity_reactivation_targets(
                        frame['tracks'], prior_bindings, boxes, ids, visibility, valid,
                        max(1e-6, float(self.tracking_supervision.get('min_match_iou', .1))))
                    if supervised.any():
                        tracking_losses['reactivation'] = tracking_losses['reactivation'] + F.binary_cross_entropy_with_logits(
                            frame['tracks']['reactivation_logits'][supervised], reactivation_target[supervised])
                elif eligible.any():
                    distances = torch.cdist(
                        state.geometry.value[..., :2], boxes[..., :2]
                    )
                    distances = distances.masked_fill(~valid[:, None], 1e4)
                    nearest_distance, nearest_object = distances.min(dim=-1)
                    nearest_visibility = visibility.gather(1, nearest_object)
                    reactivation_target = (
                        nearest_distance.lt(0.25)
                        & nearest_visibility.gt(0.5)
                    ).to(life_prediction.dtype)
                    tracking_losses["reactivation"] = tracking_losses[
                        "reactivation"
                    ] + F.binary_cross_entropy_with_logits(
                        frame["tracks"]["reactivation_logits"][eligible],
                        reactivation_target[eligible],
                    )
                all_target_union = self._target_union(
                    boxes,
                    valid & visibility.gt(0),
                    frame["tracks"]["object_union"].shape[-2],
                    frame["tracks"]["object_union"].shape[-1],
                )
                coarse_union = frame["tracks"]["object_union"]
                if corrected_supervision and self.tracking_supervision.get('matched_coarse_mask',False):
                    coarse_loss = self._matched_coarse_mask_loss(
                        frame, boxes, visibility, valid, supervision_state['matched_indices'])
                else:
                    coarse_loss = probability_binary_cross_entropy(coarse_union, all_target_union) + dice_loss(coarse_union, all_target_union)
                tracking_losses['coarse_mask'] = tracking_losses['coarse_mask'] + coarse_loss
                aligned_targets = stage == 3 and getattr(self, 'stage3_support_aligned', False)
                target_size = frame['fused'].shape[-2:] if aligned_targets else all_target_union.shape[-2:]
                selected_target_union = self._selected_matched_target_union(
                    frame,
                    boxes,
                    ids,
                    visibility,
                    valid,
                    target_size[0],
                    target_size[1],
                    support_aligned=aligned_targets,
                )
                selected_target_unions.append(selected_target_union)
                if frame["composition"] is not None:
                    fine_union = frame["composition"]["full_masks"].amax(1)
                    fine_target = F.interpolate(
                        selected_target_union,
                        size=fine_union.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    tracking_losses["fine_mask"] = tracking_losses[
                        "fine_mask"
                    ] + probability_binary_cross_entropy(
                        fine_union, fine_target
                    ) + dice_loss(fine_union, fine_target)
            frame_count = max(1, len(outputs.get("frames", [])))
            for key in tracking_losses:
                tracking_losses[key] = tracking_losses[key] / frame_count
            if identity_embeddings:
                tracking_losses["identity"] = supervised_contrastive_loss(
                    torch.cat(identity_embeddings), torch.cat(identity_labels)
                )
        losses.update(tracking_losses)

        if selected_target_unions:
            target_union = torch.stack(
                [
                    F.interpolate(
                        item, size=fused.shape[-2:], mode="bilinear", align_corners=False
                    )
                    for item in selected_target_unions
                ],
                dim=1,
            )
        else:
            target_union = torch.zeros_like(fused)
        predicted_unions = []
        for frame in outputs.get("frames", []):
            if frame["composition"] is None:
                predicted_unions.append(
                    fused.new_zeros(
                        fused.shape[0], 1, fused.shape[-2], fused.shape[-1]
                    )
                )
                continue
            full_masks = frame["composition"]["full_masks"]
            alpha = frame["local"]["alpha"][..., None, None, None]
            predicted_unions.append(
                (alpha * full_masks).sum(1).clamp(0, 1)
            )
        predicted_union = (
            torch.stack(predicted_unions, dim=1)
            if predicted_unions
            else torch.zeros_like(fused)
        )
        object_denominator = target_union.sum().clamp_min(1.0)
        object_intensity = self._object_intensity_loss(
            fused,
            infrared,
            reference_intensity,
            target_union,
            object_denominator,
        )
        object_gradient = (
            target_union * (image_gradient(fused) - reference_gradient).abs()
        ).sum() / object_denominator
        flat_union = target_union.flatten(0, 1)
        object_structure = 0.5 * (
            (flat_union * ssim_map(fused.flatten(0, 1), flat_ir)).sum()
            + (flat_union * ssim_map(fused.flatten(0, 1), flat_vi)).sum()
        ) / object_denominator
        losses["object_fusion"] = (
            object_intensity + object_gradient + object_structure
        )
        losses["background_invariance"] = (
            (1.0 - predicted_union) * (fused - base).abs()
        ).mean()

        residual_terms, tv_terms = [], []
        for frame in outputs.get("frames", []):
            if frame["composition"] is None:
                continue
            residuals = frame["composition"]["full_residuals"]
            masks = frame["composition"]["full_masks"]
            residual_terms.append(
                (masks * residuals.abs()).sum() / masks.sum().clamp_min(1.0)
            )
            tv_terms.append(
                (masks[..., 1:, :] - masks[..., :-1, :]).abs().mean()
                + (masks[..., :, 1:] - masks[..., :, :-1]).abs().mean()
            )
        losses["residual"] = (
            torch.stack(residual_terms).mean() if residual_terms else fused.sum() * 0
        )
        losses["mask_tv"] = (
            torch.stack(tv_terms).mean() if tv_terms else fused.sum() * 0
        )

        tracking_total = sum(
            self.weights[key] * losses[key]
            for key in (
                "objectness",
                "box",
                "coarse_mask",
                "identity",
                "lifecycle",
                "reactivation",
            )
        )
        refinement_total = (
            fusion_total
            + self.weights["object_fusion"] * losses["object_fusion"]
            + self.weights["background_invariance"] * losses["background_invariance"]
            + self.weights["residual"] * losses["residual"]
            + self.weights["mask_tv"] * losses["mask_tv"]
            + self.weights["fine_mask"] * losses["fine_mask"]
        )
        if stage == 1:
            total = fusion_total + self.weights["scene_temporal"] * losses["scene_temporal"]
        elif stage == 2:
            total = tracking_total
        elif stage == 3:
            total = refinement_total
        elif stage == 4:
            total = (
                refinement_total
                + tracking_total
                + self.weights["scene_temporal"] * losses["scene_temporal"]
            )
        else:
            raise ValueError(f"Training stage must be 1..4, got {stage}")
        losses["fusion_total"] = fusion_total
        losses["tracking_total"] = tracking_total
        losses["refinement_total"] = refinement_total
        losses["total"] = total
        if return_proposal_box:
            losses["proposal_box_component"] = proposal_box_component / max(1, len(outputs.get("frames", [])))
        return losses

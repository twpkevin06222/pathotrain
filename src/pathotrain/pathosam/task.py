"""Fine-tuning SAM 3's point and box model on simulated interactive sessions, and its
concept model on text prompts."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchvision.ops import generalized_box_iou, sigmoid_focal_loss

from pathotrain.cellseg.instances import instance_types
from pathotrain.engine.schedules import warmup_cosine
from pathotrain.engine.task import Task
from pathotrain.pathosam.eval import ClickMetrics, Tracker, nuclei, track_tile
from pathotrain.pathosam.model import PAD, ConceptSam, InteractiveSam, to_tile


def _boxes(masks: Tensor, jitter: float) -> Tensor:
    """``(N, 4)`` boxes ``(x0, y0, x1, y1)`` of ``(N, H, W)`` masks, each side moved by up
    to ``jitter`` times the box's width or height, uniformly (as ``prompts.box``)."""
    h, w = masks.shape[-2:]
    rows, cols = masks.any(2), masks.any(1)
    ar_h, ar_w = torch.arange(h, device=masks.device), torch.arange(w, device=masks.device)
    y0 = torch.where(rows, ar_h, h).amin(1)
    y1 = torch.where(rows, ar_h, -1).amax(1) + 1
    x0 = torch.where(cols, ar_w, w).amin(1)
    x1 = torch.where(cols, ar_w, -1).amax(1) + 1
    out = torch.stack([x0, y0, x1, y1], 1).float()
    size = torch.stack([x1 - x0, y1 - y0, x1 - x0, y1 - y0], 1).float()
    out = out + (torch.rand_like(out) * 2 - 1) * jitter * size
    return torch.stack(
        [
            out[:, 0].clamp(0, w),
            out[:, 1].clamp(0, h),
            out[:, 2].clamp(0, w),
            out[:, 3].clamp(0, h),
        ],
        1,
    )


def _sample(region: Tensor) -> tuple[Tensor, Tensor]:
    """A uniformly random pixel ``(x, y)`` of each of the ``(N, H, W)`` regions, and
    whether the region has one (an empty region gives ``(0, 0)``)."""
    flat = region.flatten(1).float()
    some = flat.sum(1) > 0
    idx = torch.multinomial(flat + (~some)[:, None].float(), 1)[:, 0]  # empty: any pixel
    w = region.shape[-1]
    return torch.stack([idx % w, idx // w], 1).float(), some


def _dice(logits: Tensor, true: Tensor) -> Tensor:
    """Soft Dice loss per mask over the last two dims."""
    p = logits.sigmoid().flatten(-2)
    t = true.flatten(-2)
    return 1 - (2 * (p * t).sum(-1) + 1) / (p.sum(-1) + t.sum(-1) + 1)


class InteractiveTask(Task):
    """Fine-tunes an :class:`InteractiveSam`'s prompt encoder and mask decoder, SAM-style.

    Each step takes up to ``objects`` nuclei per tile (of at least ``min_size`` px). Their
    first prompt is a box (each side jittered by up to ``box_jitter``) with probability
    ``box_share``, else one click sampled inside the nucleus. Then ``rounds - 1``
    corrective clicks follow, each sampled uniformly from the error of the previous
    prediction (positive where missed, negative where extra), with the previous mask's
    logits fed back. Every round adds to the loss: ``focal`` times focal loss plus ``dice``
    times Dice loss on the mask, and ``iou`` times the MSE between the predicted and the
    true IoU. A single first click predicts three masks: the mask loss trains only the best
    one, the IoU loss all three (inference picks the mask with the best predicted IoU).

    Validation runs :func:`pathotrain.pathosam.eval.track_tile` (a box without jitter, a
    centre click and ``val_clicks - 1`` corrective clicks) and logs ``val/iou_box_0.0``,
    ``val/iou_click<k>``, ``val/noc85``, ``val/noc90``, ``val/fail85``, ``val/fail90``.
    """

    checkpoint_trainable_only = True  # the frozen image encoder comes from SAM 3

    def __init__(
        self,
        model: InteractiveSam,
        objects: int = 16,
        rounds: int = 4,
        box_share: float = 0.5,
        box_jitter: float = 0.1,
        focal: float = 20.0,
        dice: float = 1.0,
        iou: float = 1.0,
        min_size: int = 10,
        val_clicks: int = 10,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_epochs: float = 0,
    ) -> None:
        super().__init__()
        if rounds < 1 or objects < 1:
            raise ValueError(f"rounds and objects must be >= 1, got {rounds} and {objects}")
        self.model = model
        self.objects, self.rounds, self.min_size = objects, rounds, min_size
        self.box_share, self.box_jitter = box_share, box_jitter
        self.weights = {"focal": focal, "dice": dice, "iou": iou}
        self.lr, self.weight_decay, self.warmup_epochs = lr, weight_decay, warmup_epochs
        self.val_clicks = val_clicks
        self.clicks = ClickMetrics([0.0], val_clicks)

    def _objects(self, inst: Tensor) -> tuple[Tensor, Tensor]:
        """Masks ``(N, H, W)`` of up to ``objects`` random nuclei per tile, and the tile
        index of each."""
        masks, tiles = [], []
        for b, tile in enumerate(inst):
            ids = nuclei(tile.cpu().numpy(), self.min_size)
            if not ids:
                continue
            pick = torch.tensor(ids, device=tile.device)[torch.randperm(len(ids))[: self.objects]]
            masks.append(tile[None] == pick[:, None, None])
            tiles += [b] * len(pick)
        if not masks:
            return inst.new_zeros((0, *inst.shape[1:]), dtype=torch.bool), inst.new_zeros(0)
        return torch.cat(masks), torch.tensor(tiles, device=inst.device)

    def training_step(self, batch) -> tuple[Tensor, dict[str, Tensor]]:
        images, target = batch
        true, tiles = self._objects(target["inst"])
        if not len(true):  # no nucleus in the batch: a zero loss that keeps the graph
            zero = sum(p.sum() for p in self.model.parameters() if p.requires_grad) * 0
            return zero, {"loss": zero.detach()}
        size = tuple(true.shape[-2:])
        emb = [e[tiles] for e in self.model(images=images)]
        n = len(true)
        boxes = points = labels = masks = None
        if torch.rand(()) < self.box_share:
            boxes = _boxes(true, self.box_jitter)
        else:
            points = _sample(true)[0][:, None]
            labels = torch.ones(n, 1, dtype=torch.long, device=true.device)
        target_f = true.float()
        parts = {"focal": 0.0, "dice": 0.0, "iou": 0.0}
        for r in range(self.rounds):
            multimask = r == 0 and boxes is None  # one click is ambiguous
            logits, iou_pred = self.model(
                embeddings=emb,
                size=size,
                points=points,
                labels=labels,
                boxes=boxes,
                masks=masks,
                multimask=multimask,
            )
            up = F.interpolate(logits.float(), size, mode="bilinear")  # (N, M, H, W)
            t = target_f[:, None].expand_as(up)
            focal = sigmoid_focal_loss(up, t, reduction="none").mean((-2, -1))
            dice = _dice(up, t)
            best = (self.weights["focal"] * focal + self.weights["dice"] * dice).argmin(1)
            pick = torch.arange(n, device=true.device), best
            pred_all = up > 0
            inter = (pred_all & true[:, None]).sum((-2, -1))
            true_iou = inter / (pred_all | true[:, None]).sum((-2, -1)).clamp_min(1)
            pred = pred_all[pick]
            parts["focal"] += focal[pick].mean()
            parts["dice"] += dice[pick].mean()
            # Every mask's predicted IoU trains: inference picks the mask it scores best,
            # and untrained scores drift (a quarter to half of first clicks picked wrong).
            parts["iou"] += F.mse_loss(iou_pred.float(), true_iou.float())
            if r == self.rounds - 1:
                break
            masks = logits[pick][:, None].detach()
            missed, extra = true & ~pred, pred & ~true
            xy, some = _sample(missed | extra)
            x, y = xy[:, 0].long(), xy[:, 1].long()
            label = torch.where(some, true[torch.arange(n), y, x].long(), PAD)
            new_points = xy[:, None]
            points = new_points if points is None else torch.cat([points, new_points], 1)
            labels = label[:, None] if labels is None else torch.cat([labels, label[:, None]], 1)
        parts = {k: v / self.rounds for k, v in parts.items()}
        loss = sum(self.weights[k] * v for k, v in parts.items())
        return loss, {"loss": loss.detach(), **{k: v.detach() for k, v in parts.items()}}

    def validation_step(self, batch) -> None:
        images, target = batch
        tracker = Tracker(self.model)
        for image, inst in zip(images, target["inst"].cpu().numpy(), strict=True):
            ids = nuclei(inst, self.min_size)
            if ids:
                true = np.stack([inst == k for k in ids])
                rng = np.random.default_rng(0)  # unused: no jitter
                self.clicks.update(*track_tile(tracker, image, true, self.val_clicks, [0.0], rng))

    def compute_metrics(self) -> dict[str, float]:
        metrics = {f"val/{k}": v for k, v in self.clicks.compute().items() if k != "objects"}
        self.clicks.reset()
        return metrics

    def configure_optimizers(
        self, total_steps: int, steps_per_epoch: int
    ) -> tuple[Optimizer, LRScheduler]:
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        return optimizer, warmup_cosine(optimizer, total_steps, steps_per_epoch, self.warmup_epochs)


class ConceptTask(Task):
    """Fine-tunes a :class:`ConceptSam` on text prompts, DETR-style.

    ``phrases`` maps a nucleus type to its phrases (``{5: ["neoplastic cell"]}``); type 0
    means every nucleus, whatever its type (``{0: ["cell"]}``). Each step prompts every
    tile with one phrase: with probability ``absent_share`` of a type the tile lacks
    (no targets), else of a type it has (every nucleus of that type, of at least
    ``min_size`` px, is a target). The type is drawn from those in proportion to
    ``type_weights`` (default 1 each), so a common phrase or a rare type is prompted more.

    The queries are matched to the targets (Hungarian, on ``cls`` times the negative
    score, ``l1`` times the boxes' L1 distance and ``giou`` times their negative GIoU),
    and the loss is: ``cls`` times BCE on every query's score (matched 1, else 0; present
    prompts only, since the presence head answers absence; focal with ``cls_gamma`` > 0,
    weighted by ``cls_alpha`` unless -1), ``l1`` and ``giou`` on the matched boxes, ``focal`` and ``dice`` on the matched masks at tile size, and
    ``presence`` times BCE on the presence logit. Box losses and the score loss are summed
    over the targets and divided by their number, as DETR; the mask losses are averaged.
    Only the last decoder layer is supervised (``Sam3Model`` returns no other).

    Validation prompts every tile with each type's first phrase, keeps detections scoring
    (score times presence) at least ``threshold``, matches them to that type's nuclei at
    mask IoU 0.5 and logs ``val/text_f1``, ``val/text_precision``, ``val/text_recall``,
    and ``val/text_f1_<type>``.
    """

    checkpoint_trainable_only = True  # the frozen ViT and text encoder come from SAM 3

    def __init__(
        self,
        model: ConceptSam,
        phrases: dict[int, list[str]],
        absent_share: float = 0.2,
        type_weights: dict[int, float] | None = None,
        cls: float = 2.0,
        cls_alpha: float = -1,  # DETR's 0.25 lowered scores: best threshold 0.4, not 0.5
        cls_gamma: float = 0.0,  # BCE; focal (2) without alpha scored below BCE on PQ
        l1: float = 5.0,
        giou: float = 2.0,
        focal: float = 20.0,
        dice: float = 1.0,
        presence: float = 1.0,
        min_size: int = 10,
        threshold: float = 0.5,
        lr: float = 1e-5,  # 1e-4 wrecks SAM 3's pretrained DETR within an epoch
        weight_decay: float = 0.01,
        warmup_epochs: float = 0,
    ) -> None:
        super().__init__()
        self.phrases = {int(k): list(v) for k, v in phrases.items()}
        if not self.phrases or not all(self.phrases.values()):
            raise ValueError(f"phrases needs at least one phrase per type, got {phrases}")
        self.type_weights = {k: float((type_weights or {}).get(k, 1.0)) for k in self.phrases}
        if unknown := set(type_weights or {}) - set(self.phrases):
            raise ValueError(f"type_weights names types without phrases: {sorted(unknown)}")
        if any(w <= 0 for w in self.type_weights.values()):
            raise ValueError(f"type_weights must be positive, got {type_weights}")
        self.model = model
        self.absent_share, self.min_size, self.threshold = absent_share, min_size, threshold
        self.cls_alpha, self.cls_gamma = cls_alpha, cls_gamma
        self.weights = {
            "cls": cls,
            "l1": l1,
            "giou": giou,
            "focal": focal,
            "dice": dice,
            "presence": presence,
        }
        self.lr, self.weight_decay, self.warmup_epochs = lr, weight_decay, warmup_epochs
        self.num_classes = max(self.phrases) + 1
        # shortcut: counts are per rank, not reduced; use a torchmetrics Metric for DDP.
        self.counts = {k: np.zeros(3) for k in self.phrases}  # tp, fp, fn per type

    def _targets(self, inst: np.ndarray, types: np.ndarray) -> dict[int, list[int]]:
        """Per phrase type, the ids of its nuclei in one tile (type 0: all of them)."""
        ids = nuclei(inst, self.min_size)
        kinds = instance_types(inst, types, self.num_classes)
        return {k: [i for i in ids if k == 0 or kinds[i] == k] for k in self.phrases}

    def _prompt(self, targets: dict[int, list[int]]) -> tuple[str, list[int]]:
        present = [k for k, ids in targets.items() if ids]
        absent = [k for k, ids in targets.items() if not ids]
        pool = (
            absent if absent and (not present or np.random.rand() < self.absent_share) else present
        )
        p = np.array([self.type_weights[k] for k in pool])
        k = pool[np.random.choice(len(pool), p=p / p.sum())]
        return self.phrases[k][np.random.randint(len(self.phrases[k]))], targets[k]

    def training_step(self, batch) -> tuple[Tensor, dict[str, Tensor]]:
        images, target = batch
        insts, types = target["inst"].cpu().numpy(), target["type"].cpu().numpy()
        prompts = [self._prompt(self._targets(i, t)) for i, t in zip(insts, types, strict=True)]
        out = self.model(images=images, texts=[p for p, _ in prompts])
        size = tuple(insts.shape[-2:])
        h, w = size
        scale = torch.tensor([w, h, w, h], device=images.device, dtype=torch.float32)
        logits, boxes = out.pred_logits.float(), out.pred_boxes.float()
        present = torch.tensor([bool(ids) for _, ids in prompts], device=images.device)
        parts = dict.fromkeys(self.weights, logits.new_zeros(()))
        cls_target = torch.zeros_like(logits)
        n_targets = max(1, sum(len(ids) for _, ids in prompts))
        masks_pred, masks_true = [], []
        for b, (_, ids) in enumerate(prompts):
            if not ids:
                continue
            true = target["inst"][b][None] == torch.tensor(ids, device=images.device)[:, None, None]
            gt = _boxes(true, 0.0) / scale
            cost_giou = -generalized_box_iou(boxes[b], gt)
            cost = (
                -self.weights["cls"] * logits[b].sigmoid()[:, None]
                + self.weights["l1"] * torch.cdist(boxes[b], gt, p=1)
                + self.weights["giou"] * cost_giou
            )
            q, g = (
                torch.as_tensor(a, device=images.device)
                for a in linear_sum_assignment(cost.detach().cpu().numpy())
            )
            cls_target[b, q] = 1
            parts["l1"] = parts["l1"] + (boxes[b, q] - gt[g]).abs().sum() / n_targets
            parts["giou"] = parts["giou"] + (1 + cost_giou[q, g]).sum() / n_targets
            masks_pred.append(out.pred_masks[b, q])
            masks_true.append(true[g])
        if present.any():
            parts["cls"] = sigmoid_focal_loss(
                logits[present], cls_target[present], self.cls_alpha, self.cls_gamma, "sum"
            )
            parts["cls"] = parts["cls"] / n_targets
            up = F.interpolate(torch.cat(masks_pred)[:, None].float(), size, mode="bilinear")[:, 0]
            t = torch.cat(masks_true).float()
            parts["focal"] = sigmoid_focal_loss(up, t, reduction="none").mean((-2, -1)).mean()
            parts["dice"] = _dice(up, t).mean()
        parts["presence"] = F.binary_cross_entropy_with_logits(
            out.presence_logits[:, 0].float(), present.float()
        )
        loss = sum(self.weights[k] * v for k, v in parts.items())
        return loss, {"loss": loss.detach(), **{k: v.detach() for k, v in parts.items()}}

    def validation_step(self, batch) -> None:
        images, target = batch
        insts, types = target["inst"].cpu().numpy(), target["type"].cpu().numpy()
        size = tuple(insts.shape[-2:])
        vision = self.model(images=images)
        targets = [self._targets(i, t) for i, t in zip(insts, types, strict=True)]
        for k, phrases in self.phrases.items():
            out = self.model(vision=vision, texts=[phrases[0]] * len(images))
            scores = out.pred_logits.sigmoid() * out.presence_logits.sigmoid()
            for b, inst in enumerate(insts):
                keep = scores[b] >= self.threshold
                pred = np.zeros((0, *size), bool)
                if keep.any():
                    pred = (to_tile(out.pred_masks[b, keep][None], size)[0] > 0).cpu().numpy()
                true = np.stack([inst == i for i in targets[b][k]]) if targets[b][k] else None
                self.counts[k] += _match(true, pred)

    def compute_metrics(self) -> dict[str, float]:
        f1 = lambda tp, fp, fn: float(2 * tp / max(1, 2 * tp + fp + fn))
        tp, fp, fn = (float(c) for c in sum(self.counts.values()))
        metrics = {
            "val/text_f1": f1(tp, fp, fn),
            "val/text_precision": tp / max(1, tp + fp),
            "val/text_recall": tp / max(1, tp + fn),
        }
        metrics |= {f"val/text_f1_{k}": f1(*c) for k, c in self.counts.items()}
        self.counts = {k: np.zeros(3) for k in self.phrases}
        return metrics

    def configure_optimizers(
        self, total_steps: int, steps_per_epoch: int
    ) -> tuple[Optimizer, LRScheduler]:
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        return optimizer, warmup_cosine(optimizer, total_steps, steps_per_epoch, self.warmup_epochs)


def _match(true: np.ndarray | None, pred: np.ndarray, iou: float = 0.5) -> np.ndarray:
    """``(tp, fp, fn)`` of ``pred`` ``(P, H, W)`` against ``true`` ``(T, H, W)`` (or None),
    one-to-one at mask IoU of at least ``iou``."""
    if true is None or not len(pred):
        return np.array([0, len(pred), 0 if true is None else len(true)])
    t, p = true.reshape(len(true), -1).astype(np.float32), pred.reshape(len(pred), -1)
    inter = t @ p.T.astype(np.float32)
    union = t.sum(1)[:, None] + p.sum(1)[None] - inter
    ious = inter / np.maximum(union, 1)
    rows, cols = linear_sum_assignment(-ious)
    tp = int((ious[rows, cols] >= iou).sum())
    return np.array([tp, len(pred) - tp, len(true) - tp])

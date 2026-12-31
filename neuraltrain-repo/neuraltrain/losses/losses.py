# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Loss functions.

Ensure each new loss function has its own Pydantic configuration object under `losses/config.py` so
that a loss function can be defined in an experiment configuration.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


class ClipLoss(nn.Module):
    """CLIP contrastive loss.

    Contrastive Language-Image Pretraining (CLIP) loss from [1]_. Default values reflect the
    configuration of the CLIP loss used in [2]_.

    Parameters
    ----------
    norm_kind : {"x", "y", "xy"} or None
        How to normalize the estimates and/or candidates before computing their dot products.
            ``'x'``: normalize estimates only.
            ``'y'``: normalize candidates only (approach originally used in brainmagick).
            ``'xy'``: normalize both estimates and candidates.
            ``None``: do not normalize.
    temperature : bool
        If True, use a learnable temperature parameter.
    symmetric : bool
        If True, compute loss in both retrieval directions, i.e. retrieve candidates given
        estimates and retrieve estimates given candidates (requires estimates and candidates to be
        of the same shape). If False, only do the former.
    reduction : str
        Reduction applied to the per-example cross-entropy loss (forwarded to
        ``F.cross_entropy``).

    References
    ----------
    .. [1] Radford, Alec, et al. "Learning transferable visual models from natural language
        supervision." International conference on machine learning. PMLR, 2021.
    .. [2] Défossez, Alexandre, et al. "Decoding speech perception from non-invasive brain
        recordings." Nature Machine Intelligence (2023): 1-11.
    """

    def __init__(
        self,
        norm_kind: str | None = "y",
        temperature: bool = True,
        symmetric: bool = True,
        reduction: str = "mean",
    ):
        super().__init__()
        self.norm_kind = norm_kind
        self.temperature = (
            nn.Parameter(torch.tensor(1 / 0.07).log())
            if temperature
            else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )
        self.symmetric = symmetric
        self.reduction = reduction

    @staticmethod
    def _compute_similarity(
        x: torch.Tensor, y: torch.Tensor, norm: str | None = None, eps=1e-15
    ) -> torch.Tensor:
        dtype = torch.promote_types(torch.promote_types(x.dtype, y.dtype), torch.float32)
        x, y = x.to(dtype), y.to(dtype)
        if norm is None:
            eq, inv_norms = "b", torch.ones(x.shape[0], device=x.device)
        elif norm == "x":
            eq, inv_norms = "b", 1 / (eps + x.norm(dim=(1), p=2))
        elif norm == "y":
            eq, inv_norms = "o", 1 / (eps + y.norm(dim=(1), p=2))
        elif norm == "xy":
            eq = "bo"
            inv_norms = 1 / (
                eps + torch.outer(x.norm(dim=(1), p=2), y.norm(dim=(1), p=2))
            )
        else:
            raise ValueError(f"norm must be None, x, y or xy, got {norm}.")

        # Normalize inside einsum to avoid creating a copy of candidates which can be pretty big
        with torch.autocast(x.device.type, enabled=False):  # bf16 logits keep ~3 digits
            return torch.einsum(f"bc,oc,{eq}->bo", x, y, inv_norms)

    def get_scores(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """Given estimates of shape [B, F] and candidates of shape [B', F], return a [B, B'] matrix
        of similarity scores.
        """
        scores = self._compute_similarity(estimate, candidate, norm=self.norm_kind)
        scores = self.temperature.exp() * scores
        return scores

    def get_probabilities(
        self, estimate: torch.Tensor, candidate: torch.Tensor
    ) -> torch.Tensor:
        """Given estimates of shape [B, F] and candidates of shape [B', F], return a [B, B'] matrix
        of matching probability.
        """
        scores = self.get_scores(estimate, candidate)
        return F.softmax(scores, dim=1)

    def forward(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """Warning: estimate and candidate are not necessarily symmetrical.

        If estimate of shape [B, C] and candidate of shape [B', C] with B'>=B, the first B samples
        of candidate are targets, while the remaining B'-B samples of candidate are only used as
        negatives.
        """
        n_est = estimate.size(0)
        n_cand = candidate.size(0)
        if n_est > n_cand:
            raise ValueError(f"need candidates >= estimates, got {n_cand} vs {n_est}")
        scores = self.get_scores(estimate, candidate)
        target = torch.arange(len(scores), device=estimate.device)

        loss_e = F.cross_entropy(scores, target, reduction=self.reduction)
        if self.symmetric:
            if scores.shape[0] != scores.shape[1]:
                raise ValueError(f"need square scores, got {scores.shape}")
            loss_c = F.cross_entropy(
                scores.transpose(1, 0), target, reduction=self.reduction
            )
            loss = (loss_e + loss_c) / 2
        else:
            loss = loss_e
        return loss


class _GatherWithGrad(torch.autograd.Function):
    """All-gather tensors of per-rank length ``sizes`` along dim 0, with autograd."""

    @staticmethod
    def forward(ctx, tensor, sizes):  # type: ignore[override]
        ctx.sizes = sizes
        # all_gather needs one shape on every rank
        padded = tensor.new_zeros((max(sizes), *tensor.shape[1:]))
        padded[: tensor.shape[0]] = tensor
        gathered = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(gathered, padded)
        return tuple(chunk[:size] for chunk, size in zip(gathered, sizes))

    @staticmethod
    def backward(ctx, *gradients):  # type: ignore[override]
        sizes = ctx.sizes
        # Every rank evaluates the same global objective. Summing the gradient
        # for each source slice here offsets DDP's later parameter-gradient
        # averaging and reproduces a single-process global-batch update.
        stacked = gradients[0].new_zeros(
            (len(sizes), max(sizes), *gradients[0].shape[1:])
        )
        for row, (gradient, size) in enumerate(zip(gradients, sizes)):
            stacked[row, :size] = gradient
        dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        rank = dist.get_rank()
        return stacked[rank, : sizes[rank]], None


class DistributedClipLoss(ClipLoss):
    """CLIP loss over the simultaneous global batch during distributed training.

    Estimates and their aligned candidates are gathered from every rank with
    autograd support before :class:`ClipLoss` computes the objective. Evaluation
    and non-distributed execution use :class:`ClipLoss` directly.

    Ranks may hold different batch sizes, but each must hold as many
    candidates as estimates.
    """

    @staticmethod
    def _world_size() -> int:
        if not dist.is_available() or not dist.is_initialized():
            return 1
        return dist.get_world_size()

    def _rank_sizes(self, estimate: torch.Tensor, candidate: torch.Tensor) -> list[int]:
        """Return every rank's batch size, raising on all ranks if one is misaligned."""
        sizes = torch.tensor(
            [estimate.shape[0], candidate.shape[0]],
            dtype=torch.int64,
            device=estimate.device,
        )
        gathered_sizes = [torch.empty_like(sizes) for _ in range(self._world_size())]
        dist.all_gather(gathered_sizes, sizes)
        rank_sizes = [tuple(values.tolist()) for values in gathered_sizes]
        if any(n_estimate != n_candidate for n_estimate, n_candidate in rank_sizes):
            got = ", ".join(
                f"rank {rank}: {n_estimate} estimates / {n_candidate} candidates"
                for rank, (n_estimate, n_candidate) in enumerate(rank_sizes)
            )
            raise ValueError(
                "DistributedClipLoss needs as many candidates as estimates on every "
                f"rank, got {got}"
            )
        return [n_estimate for n_estimate, _ in rank_sizes]

    def forward(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        if self.training and self._world_size() > 1:
            sizes = self._rank_sizes(estimate, candidate)
            estimate = torch.cat(_GatherWithGrad.apply(estimate.contiguous(), sizes))
            candidate = torch.cat(_GatherWithGrad.apply(candidate.contiguous(), sizes))
        return super().forward(estimate, candidate)


class SigLipLoss(ClipLoss):
    """SigLIP contrastive loss.

    Sigmoid loss for Language-Image Pretraining (SigLIP) from [1]_.

    Parameters
    ----------
    norm_kind : {"x", "y", "xy"} or None
        How to normalize the estimates and/or candidates before computing their dot products.
            ``'x'``: normalize estimates only.
            ``'y'``: normalize candidates only (approach originally used in brainmagick).
            ``'xy'``: normalize both estimates and candidates.
            ``None``: do not normalize.
    temperature : bool
        If True, use a learnable temperature parameter initialized to ``ln(10)``.
    bias : bool
        If True, use a learnable bias parameter initialized to ``-10`` (since
        most pairs are negative).
    identical_candidates_threshold : float or None
        If given, estimates are matched not only to their candidate, but all candidates
        that have a large cosine similarity to their candidate (larger or equal this threshold).
        Assumes such other candidates with high cosine similarity are duplicates.
        Intended to use only if candidate generator is frozen.
    reduction : str
        Reduction applied to the binary cross-entropy loss (forwarded to
        ``F.binary_cross_entropy_with_logits``).
    reweigh_positives : bool
        If True and *identical_candidates_threshold* is set, down-weight
        duplicate positive pairs so only one copy contributes to the loss.

    References
    ----------
    .. [1] Zhai, Xiaohua, et al. "Sigmoid loss for language image pre-training." arXiv preprint
        arXiv:2303.15343 (2023).

    Note
    ----
    Official jax implementation: https://github.com/google-research/big_vision/blob/474dd2ebde37268db4ea44decef14c7c1f6a0258/big_vision/trainers/proj/image_text/siglip.py
    """

    def __init__(
        self,
        norm_kind: str | None = "y",
        temperature: bool = True,
        bias: bool = True,
        identical_candidates_threshold: float | None = 0.999,
        reduction: str = "sum",
        reweigh_positives: bool = False,
    ):
        super().__init__(
            norm_kind=norm_kind, temperature=False, symmetric=True, reduction=reduction
        )
        self.temperature = (
            nn.Parameter(torch.tensor(10).log())
            if temperature
            else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )
        self.bias = (
            nn.Parameter(torch.tensor(-10.0))
            if bias
            else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )
        self.identical_candidates_threshold = identical_candidates_threshold
        self.reweigh_positives = reweigh_positives

    def get_scores(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """Given estimates of shape [B, F] and candidates of shape [B', F], return a [B, B'] matrix
        of similarity scores.
        """
        return super().get_scores(estimate, candidate) + self.bias

    def forward(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        n_est = estimate.size(0)
        n_cand = candidate.size(0)
        if n_est > n_cand:
            raise ValueError(f"need candidates >= estimates, got {n_cand} vs {n_est}")
        scores = self.get_scores(estimate, candidate)
        if self.identical_candidates_threshold is not None:
            candidate_sim = self._compute_similarity(
                candidate, candidate, "xy", eps=1e-15
            )
            targets = 1.0 * (candidate_sim >= self.identical_candidates_threshold)
            targets = targets[: len(estimate)]
            if self.reweigh_positives:
                weights = 1.0 * (candidate_sim >= self.identical_candidates_threshold)
                weights = 1 - weights  # remove all duplicates
                weights += torch.eye(
                    *weights.shape, device=weights.device
                )  # keep only one
            else:
                weights = None
        else:
            weights = None
            targets = torch.eye(*scores.shape, device=scores.device)
        loss = F.binary_cross_entropy_with_logits(
            scores, targets, weights, reduction=self.reduction
        )
        return loss


class MultiLoss(nn.Module):
    """Weighted combination of multiple loss terms.

    Configured by :class:`neuraltrain.losses.base.MultiLoss`.

    Parameters
    ----------
    losses :
        Different loss terms.
    weights :
        Weights associated with each loss term. If None, use weight of 1 for each term.
    """

    def __init__(
        self,
        losses: dict[str, nn.Module],
        weights: dict[str, float] | None = None,
    ):
        super().__init__()

        self.losses = nn.ModuleDict(losses)
        if weights is None:
            weights = dict.fromkeys(losses, 1.0)
        self.weights = weights
        assert len(losses) == len(weights)

    def forward(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        y: torch.Tensor | dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Evaluate the different loss terms.

        Parameters
        ----------
        input, target :
            If provided as a dictionary, the keys must match the loss names provided when
            the class was instantiated.
        """
        device = x[next(iter(x))].device if isinstance(x, dict) else x.device
        loss_values = {"total": torch.tensor(0.0, device=device)}
        for name in self.losses:
            _x = x[name] if isinstance(x, dict) else x
            _y = y[name] if isinstance(y, dict) else y
            loss_values[name] = self.losses[name](_x, _y)
            loss_values["total"] += self.weights[name] * loss_values[name]

        return loss_values


class GeneralizedDiceLoss(nn.Module):
    """Generalized Dice loss for imbalanced event/segmentation masks (Sudre et al., 2017).

    Supports both logits (``input_is_logits=True``) and ReLU-nonnegative scores /
    probabilities (``input_is_logits=False``, matching ``SUMO`` ``(B, 2, T)`` outputs).

    Parameters
    ----------
    smooth : float
        Laplace smoothing constant added to numerator and denominator.
    input_is_logits : bool
        If True, apply softmax (multi-class) or sigmoid (single-channel) to predictions.
        If False, clamp predictions >= 0 and normalize across channels when multi-class.
    """

    def __init__(self, smooth: float = 1e-5, input_is_logits: bool = False) -> None:
        super().__init__()
        self.smooth = smooth
        self.input_is_logits = input_is_logits

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if preds.ndim < 2:
            preds = preds.unsqueeze(0)
        if target.ndim < 2:
            target = target.unsqueeze(0)

        if preds.ndim == 2 or (preds.ndim >= 3 and preds.shape[1] == 1):
            p = preds.float()
            probs = torch.sigmoid(p) if self.input_is_logits else p.clamp(0.0, 1.0)
            probs = probs.reshape(probs.shape[0], 1, -1)
            t = target.float().reshape(probs.shape[0], 1, -1)
            valid = (t >= 0) & ~torch.isnan(t)
            probs = torch.where(valid, probs, torch.zeros_like(probs))
            t = torch.where(valid, t, torch.zeros_like(t))
            inter = (probs * t).sum()
            union = (probs + t).sum()
            return 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)

        n_classes = preds.shape[1]
        p = preds.float()
        if self.input_is_logits:
            probs = F.softmax(p, dim=1)
        else:
            p = p.clamp(min=0.0)
            denom = p.sum(dim=1, keepdim=True)
            probs = torch.where(
                denom > 0,
                p / denom.clamp(min=1e-12),
                torch.zeros_like(p),
            )

        probs = probs.flatten(2)  # (B, C, N)
        if target.shape == preds.shape:
            t_oh = target.float().flatten(2)
            valid = ~torch.isnan(t_oh) & (t_oh >= 0)
            probs = torch.where(valid, probs, torch.zeros_like(probs))
            t_oh = torch.where(valid, t_oh, torch.zeros_like(t_oh))
        else:
            t_idx = target
            if t_idx.ndim == 3 and t_idx.shape[1] == 1:
                t_idx = t_idx.squeeze(1)
            t_flat = t_idx.reshape(probs.shape[0], -1).long()
            valid_1d = t_flat >= 0
            t_oh = (
                F.one_hot(t_flat.clamp(min=0), num_classes=n_classes)
                .movedim(-1, 1)
                .float()
            )
            valid_mask = valid_1d.unsqueeze(1).expand_as(t_oh)
            probs = torch.where(valid_mask, probs, torch.zeros_like(probs))
            t_oh = torch.where(valid_mask, t_oh, torch.zeros_like(t_oh))

        target_sum = t_oh.sum(dim=(0, 2))
        weights = 1.0 / (target_sum.pow(2) + self.smooth)
        inter = (weights * (probs * t_oh).sum(dim=(0, 2))).sum()
        union = (weights * (probs + t_oh).sum(dim=(0, 2))).sum()
        return 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)


class MaskedBCEWithLogitsLoss(nn.Module):
    """Binary cross-entropy with logits ignoring masked/unscored positions.

    Parameters
    ----------
    ignore_index : float
        Target sentinel value (e.g. ``-1.0``) excluded from loss computation.
    pos_weight : float or None
        Optional positive class weight forwarded to ``binary_cross_entropy_with_logits``.
    """

    def __init__(
        self, ignore_index: float = -1.0, pos_weight: float | None = None
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.pos_weight = pos_weight

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if (
            target.ndim == 3
            and target.shape[1] == 1
            and (preds.ndim == 2 or preds.shape[-1] == 1 or preds.shape[1] == 1)
        ):
            target = target.squeeze(1)
        if preds.ndim == 3 and target.ndim == 2:
            if preds.shape[1] == 1:
                preds = preds.squeeze(1)
            elif preds.shape[-1] == 1:
                preds = preds.squeeze(-1)
        valid = ~torch.isnan(target) & (target != self.ignore_index)
        if not valid.any():
            return preds.sum() * 0.0
        pw = (
            torch.tensor(self.pos_weight, dtype=torch.float32, device=preds.device)
            if self.pos_weight is not None
            else None
        )
        return F.binary_cross_entropy_with_logits(
            preds[valid].float(),
            target[valid].float(),
            pos_weight=pw,
            reduction="mean",
        )


class SupervisedContrastiveLoss(nn.Module):
    """Supervised contrastive (SupCon) InfoNCE loss over normalized embeddings.

    Parameters
    ----------
    temperature : float
        Softmax temperature dividing cosine similarities.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim == 3:
            b, v, d = embeddings.shape
            embeddings = embeddings.reshape(b * v, d)
            if labels.ndim == 1 and labels.shape[0] == b:
                labels = labels.repeat_interleave(v)
        labels = labels.reshape(-1)
        z = F.normalize(embeddings.float(), dim=-1)
        n = z.shape[0]
        if n < 2:
            return embeddings.sum() * 0.0

        sim = (z @ z.T) / self.temperature
        self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
        pos_mask = (labels[:, None] == labels[None, :]) & ~self_mask
        pos_count = pos_mask.sum(dim=1)
        has_pos = pos_count > 0
        if not has_pos.any():
            return embeddings.sum() * 0.0

        sim_masked = sim.masked_fill(self_mask, float("-inf"))
        log_prob = sim - torch.logsumexp(sim_masked, dim=1, keepdim=True)
        mean_log_prob_pos = (pos_mask[has_pos] * log_prob[has_pos]).sum(
            dim=1
        ) / pos_count[has_pos]
        return -mean_log_prob_pos.mean()


class SubjectLevelCrossEntropyLoss(nn.Module):
    """Combined sample-level and subject-aggregated cross-entropy loss (``LEAD``).

    Parameters
    ----------
    alpha : float
        Weight on sample-level cross-entropy.
    beta : float
        Weight on subject-level cross-entropy (applied when ``subject_ids`` is given).
    label_smoothing : float
        Label smoothing forwarded to ``F.cross_entropy``.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        subject_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        targets_long = targets.long()
        sample_ce = F.cross_entropy(
            logits, targets_long, label_smoothing=self.label_smoothing
        )
        if subject_ids is None:
            return sample_ce

        sids = subject_ids.reshape(-1)
        unique_sids = torch.unique(sids)
        subj_logits: list[torch.Tensor] = []
        subj_targets: list[torch.Tensor] = []
        for sid in unique_sids:
            mask = sids == sid
            subj_logits.append(logits[mask].mean(dim=0))
            subj_targets.append(torch.mode(targets_long[mask]).values)
        subj_ce = F.cross_entropy(
            torch.stack(subj_logits, dim=0),
            torch.stack(subj_targets, dim=0),
            label_smoothing=self.label_smoothing,
        )
        return self.alpha * sample_ce + self.beta * subj_ce

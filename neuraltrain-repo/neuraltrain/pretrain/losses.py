# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconstruction losses for continuous patch targets."""

import math
import typing as tp

import pydantic
import torch
from torch import nn

from neuraltrain.losses import BaseLoss


def weighted_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    """Mean of ``(N,)`` values, weighted by ``(N,)`` non-negative weights if given."""
    if weights is None:
        return values.mean()
    weights = weights.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp(min=1e-6)


class _SpectralLoss(nn.Module):
    def __init__(self, exponent: float, log_mag_weight: float, eps: float) -> None:
        super().__init__()
        self.exponent = exponent
        self.log_mag_weight = log_mag_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n = pred.shape[-1]
        # cuFFT in half precision only supports power-of-two lengths.
        p = torch.fft.rfft(pred.float(), dim=-1, norm="ortho")
        t = torch.fft.rfft(target.float(), dim=-1, norm="ortho")
        n_bins = p.shape[-1]
        # Each non-DC, non-Nyquist rFFT bin stands for two conjugate coefficients.
        mult = torch.full((n_bins,), 2.0, device=p.device)
        mult[0] = 1.0
        if n % 2 == 0:
            mult[-1] = 1.0
        bins = torch.arange(n_bins, device=p.device).clamp(min=1).float()
        weight = bins**self.exponent
        weight = weight * n / (mult * weight).sum()
        loss = (mult * weight * (p - t).abs().pow(2)).sum(-1).mean() / n
        if self.log_mag_weight:
            log_p = torch.log(p.abs() + self.eps)
            log_t = torch.log(t.abs() + self.eps)
            loss = loss + self.log_mag_weight * (log_p - log_t).abs().mean()
        return loss


class SpectralLoss(BaseLoss):
    """Frequency-weighted MSE on the last-axis rFFT, plus a log-magnitude term.

    The squared error of each frequency bin is weighted by ``bin ** exponent``
    (DC shares the first bin's weight), normalized so that white-noise errors
    keep the MSE scale: ``exponent=1`` roughly whitens a 1/f spectrum. The
    optional phase-invariant ``log_mag_weight`` term penalizes the per-bin
    log-amplitude mismatch, which counters MSE's over-smoothed predictions.
    ``exponent=0`` and ``log_mag_weight=0`` reduce exactly to ``MSELoss``.
    """

    exponent: float = 1.0
    log_mag_weight: float = 0.0
    eps: float = 1e-3

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _SpectralLoss(self.exponent, self.log_mag_weight, self.eps)


class _BrainOmniLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # cuFFT in half precision only supports power-of-two lengths.
        pred, target = pred.float(), target.float()
        time_loss = (pred - target).abs().mean()

        n = pred.shape[-1]
        p = pred - pred.mean(dim=-1, keepdim=True)
        t = target - target.mean(dim=-1, keepdim=True)
        cov = (p * t).sum(-1) / (n - 1)
        sigma = pred.std(dim=-1) * target.std(dim=-1) + 1e-6
        pcc = (cov / sigma).mean()

        window = torch.hamming_window(n, device=pred.device)
        p_fft = torch.fft.rfft(window * pred, dim=-1, norm="ortho")
        t_fft = torch.fft.rfft(window * target, dim=-1, norm="ortho")
        amp_loss = (p_fft.abs() - t_fft.abs()).abs().mean()
        phase_loss = (p_fft.angle() - t_fft.angle()).abs().mean()
        return time_loss + torch.exp(-pcc) + amp_loss + 0.5 * phase_loss


class BrainOmniLoss(BaseLoss):
    """BrainTokenizer reconstruction loss from BrainOmni (Xiao et al., 2025).

    ``L1 + exp(-pearson) + L1(|FFT|) + 0.5 * L1(angle(FFT))`` over the last axis,
    with the FFT taken after a Hamming window. The pearson correlation is averaged
    over rows. BrainOmni's VQ commitment term does not apply here.
    """

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _BrainOmniLoss()


class _CodeCrossEntropyLoss(nn.Module):
    def __init__(self, normalize: bool, weight: float, label_smoothing: float) -> None:
        super().__init__()
        self.normalize = normalize
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        codes: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_levels = codes.shape[-1]
        logits = logits.float().unflatten(-1, (n_levels, -1))
        loss = nn.functional.cross_entropy(
            logits.flatten(0, -2),
            codes.flatten(),
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        loss = weighted_mean(loss.reshape(codes.shape).mean(dim=-1), weights)
        if self.normalize:
            loss = loss / math.log(logits.shape[-1])
        return self.weight * loss


class CodeCrossEntropyLoss(BaseLoss):
    """Cross-entropy on residual-VQ codes, averaged over quantizer levels.

    Takes ``(N, levels * codebook_size)`` logits and ``(N, levels)`` codes, as produced by
    a tokenizer with a :class:`~neuraltrain.pretrain.quantization.ResidualQuantizer`.
    ``normalize`` divides by the chance-level loss ``log(codebook_size)``, so that the
    loss starts near 1 whatever the codebook size, like MSE on normalized targets.
    ``weight`` then scales it against the other modalities' losses. Optional ``(N,)``
    per-row weights make the loss a weighted mean over rows.
    """

    normalize: bool = False
    weight: float = pydantic.Field(default=1.0, gt=0.0)
    label_smoothing: float = pydantic.Field(default=0.0, ge=0.0, lt=1.0)

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _CodeCrossEntropyLoss(self.normalize, self.weight, self.label_smoothing)


class _SIGRegLoss(nn.Module):
    """Isotropic Gaussian Epps-Pulley / SIGReg regularizer + optional JEPA MSE."""

    def __init__(
        self,
        n_slices: int = 16,
        t_max: float = 3.0,
        n_knots: int = 17,
        invariance_weight: float = 1.0,
        sigreg_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_slices = n_slices
        self.t_max = t_max
        self.n_knots = n_knots
        self.invariance_weight = invariance_weight
        self.sigreg_weight = sigreg_weight

    def _epps_pulley(self, z: torch.Tensor) -> torch.Tensor:
        n, d = z.shape
        if n < 2:
            return z.sum() * 0.0
        dirs = torch.randn(d, self.n_slices, device=z.device, dtype=z.dtype)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-12)
        proj = z @ dirs  # (N, S)
        t = torch.linspace(0.0, self.t_max, self.n_knots, device=z.device, dtype=z.dtype)
        arg = proj.unsqueeze(-1) * t  # (N, S, K)
        ecf_real = arg.cos().mean(dim=0)
        ecf_imag = arg.sin().mean(dim=0)
        phi_0 = torch.exp(-0.5 * t.pow(2))
        err = (ecf_real - phi_0).pow(2) + ecf_imag.pow(2)
        return (err * phi_0).mean()

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor | None = None
    ) -> torch.Tensor:
        z = pred.float().reshape(-1, pred.shape[-1])
        sigreg = self._epps_pulley(z)
        if target is None:
            return self.sigreg_weight * sigreg
        inv = nn.functional.mse_loss(pred.float(), target.float())
        return self.invariance_weight * inv + self.sigreg_weight * sigreg


class SIGRegLoss(BaseLoss):
    """Sketched Isotropic Gaussian Regularization (LeJEPA / LuMamba)."""

    n_slices: int = pydantic.Field(default=16, ge=1)
    t_max: float = pydantic.Field(default=3.0, gt=0.0)
    n_knots: int = pydantic.Field(default=17, ge=2)
    invariance_weight: float = pydantic.Field(default=1.0, ge=0.0)
    sigreg_weight: float = pydantic.Field(default=0.05, ge=0.0)

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _SIGRegLoss(
            n_slices=self.n_slices,
            t_max=self.t_max,
            n_knots=self.n_knots,
            invariance_weight=self.invariance_weight,
            sigreg_weight=self.sigreg_weight,
        )


class _VICRegLoss(nn.Module):
    """VICReg invariance + variance + covariance collapse-prevention loss."""

    def __init__(
        self,
        sim_weight: float = 25.0,
        var_weight: float = 25.0,
        cov_weight: float = 1.0,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.sim_weight = sim_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.gamma = gamma
        self.eps = eps

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        x1 = z1.float().reshape(-1, z1.shape[-1])
        x2 = z2.float().reshape(-1, z2.shape[-1])
        n, d = x1.shape
        sim_loss = nn.functional.mse_loss(x1, x2)
        if n < 2:
            return self.sim_weight * sim_loss

        std1 = torch.sqrt(x1.var(dim=0, unbiased=False) + self.eps)
        std2 = torch.sqrt(x2.var(dim=0, unbiased=False) + self.eps)
        var_loss = 0.5 * (
            nn.functional.relu(self.gamma - std1).mean()
            + nn.functional.relu(self.gamma - std2).mean()
        )

        x1_c = x1 - x1.mean(dim=0, keepdim=True)
        x2_c = x2 - x2.mean(dim=0, keepdim=True)
        cov1 = (x1_c.T @ x1_c) / max(n - 1, 1)
        cov2 = (x2_c.T @ x2_c) / max(n - 1, 1)
        off_diag = ~torch.eye(d, dtype=torch.bool, device=x1.device)
        cov_loss = (cov1[off_diag].pow(2).sum() + cov2[off_diag].pow(2).sum()) / max(d, 1)
        return (
            self.sim_weight * sim_loss
            + self.var_weight * var_loss
            + self.cov_weight * cov_loss
        )


class VICRegLoss(BaseLoss):
    """VICReg loss (Bardes et al., 2022; ``EEG2Rep``)."""

    sim_weight: float = pydantic.Field(default=25.0, ge=0.0)
    var_weight: float = pydantic.Field(default=25.0, ge=0.0)
    cov_weight: float = pydantic.Field(default=1.0, ge=0.0)
    gamma: float = pydantic.Field(default=1.0, gt=0.0)
    eps: float = pydantic.Field(default=1e-4, gt=0.0)

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _VICRegLoss(
            sim_weight=self.sim_weight,
            var_weight=self.var_weight,
            cov_weight=self.cov_weight,
            gamma=self.gamma,
            eps=self.eps,
        )


class _MoCoQueueLoss(nn.Module):
    """Momentum-queue InfoNCE contrastive loss (MoCo)."""

    queue: torch.Tensor
    queue_ptr: torch.Tensor

    def __init__(
        self,
        queue_size: int = 65536,
        temperature: float = 0.07,
        dim: int | None = None,
    ) -> None:
        super().__init__()
        self.queue_size = queue_size
        self.temperature = temperature
        self._dim = dim
        if dim is not None:
            q_init = nn.functional.normalize(torch.randn(queue_size, dim), dim=-1)
            self.register_buffer("queue", q_init)
        else:
            self.register_buffer("queue", torch.empty(0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    def _ensure_queue(self, dim: int, device: torch.device, dtype: torch.dtype) -> None:
        if self.queue.numel() > 0:
            return
        q_init = nn.functional.normalize(
            torch.randn(self.queue_size, dim, device=device, dtype=dtype), dim=-1
        )
        self.queue = q_init
        self._dim = dim

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor) -> None:
        b = keys.shape[0]
        if b == 0:
            return
        if b >= self.queue_size:
            self.queue.copy_(keys[-self.queue_size :].to(self.queue.dtype))
            self.queue_ptr[0] = 0
            return
        ptr = int(self.queue_ptr[0].item())
        end = ptr + b
        if end <= self.queue_size:
            self.queue[ptr:end] = keys.to(self.queue.dtype)
        else:
            first = self.queue_size - ptr
            self.queue[ptr:] = keys[:first].to(self.queue.dtype)
            self.queue[: end - self.queue_size] = keys[first:].to(self.queue.dtype)
        self.queue_ptr[0] = end % self.queue_size

    def forward(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        q = nn.functional.normalize(query.float().reshape(-1, query.shape[-1]), dim=-1)
        k = nn.functional.normalize(
            key.detach().float().reshape(-1, key.shape[-1]), dim=-1
        )
        self._ensure_queue(q.shape[-1], q.device, q.dtype)

        l_pos = torch.einsum("nc,nc->n", q, k).unsqueeze(-1)
        l_neg = q @ self.queue.detach().clone().to(q.dtype).T
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature
        labels = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)
        loss = nn.functional.cross_entropy(logits, labels)
        if self.training:
            self._dequeue_and_enqueue(k)
        return loss


class MoCoQueueLoss(BaseLoss):
    """Momentum-queue InfoNCE loss (``CoCoTEEG`` / MoCo)."""

    queue_size: int = pydantic.Field(default=65536, ge=1)
    temperature: float = pydantic.Field(default=0.07, gt=0.0)
    dim: int | None = pydantic.Field(default=None, ge=1)

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _MoCoQueueLoss(
            queue_size=self.queue_size,
            temperature=self.temperature,
            dim=self.dim,
        )


class _DualViewNTXentLoss(nn.Module):
    """Symmetric two-view NT-Xent contrastive loss (SimCLR / ``UniDMFM``)."""

    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        x1 = nn.functional.normalize(z1.float().reshape(-1, z1.shape[-1]), dim=-1)
        x2 = nn.functional.normalize(z2.float().reshape(-1, z2.shape[-1]), dim=-1)
        b = x1.shape[0]
        if b < 1:
            return z1.sum() * 0.0
        z = torch.cat([x1, x2], dim=0)  # (2B, D)
        sim = (z @ z.T) / self.temperature
        diag = torch.eye(2 * b, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(diag, float("-inf"))
        pos_idx = torch.cat(
            [
                torch.arange(b, 2 * b, device=z.device),
                torch.arange(0, b, device=z.device),
            ]
        )
        return nn.functional.cross_entropy(sim, pos_idx)


class DualViewNTXentLoss(BaseLoss):
    """Symmetric two-view NT-Xent loss (``CoCoTEEG``, ``UniDMFM``)."""

    temperature: float = pydantic.Field(default=0.1, gt=0.0)

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _DualViewNTXentLoss(temperature=self.temperature)


class _CausalNextCodeLoss(nn.Module):
    """Causal or masked next-token discrete code prediction loss."""

    def __init__(
        self,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        shift: bool = True,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.shift = shift

    def forward(
        self,
        logits: torch.Tensor,
        codes: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.shift and logits.ndim >= 3 and logits.shape[1] > 1:
            logits = logits[:, :-1]
            codes = codes[:, 1:]
            if mask is not None:
                mask = mask[:, 1:]
        if mask is not None:
            codes = torch.where(
                mask.bool(),
                codes.long(),
                torch.full_like(codes, self.ignore_index, dtype=torch.long),
            )
        else:
            codes = codes.long()

        flat_logits = logits.float().reshape(-1, logits.shape[-1])
        flat_codes = codes.reshape(-1)
        if not (flat_codes != self.ignore_index).any():
            return logits.sum() * 0.0
        return nn.functional.cross_entropy(
            flat_logits,
            flat_codes,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


class CausalNextCodeLoss(BaseLoss):
    """Discrete VQ-code next-token / masked-token cross-entropy (``NeurDuoEEG``, ``NeuroLM``, ``HEAR``)."""

    ignore_index: int = -100
    label_smoothing: float = pydantic.Field(default=0.0, ge=0.0, lt=1.0)
    shift: bool = True

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _CausalNextCodeLoss(
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            shift=self.shift,
        )

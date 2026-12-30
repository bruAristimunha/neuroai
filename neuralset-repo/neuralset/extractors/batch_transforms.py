# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Transforms applied per extractor at collation time.

Each transform receives the extractor's outputs by key (:data:`Outputs`, ``""``
for the main output) and returns them with those it transforms replaced.
Outputs are lists of unbatched samples or assembled batch tensors. Lists are
stacked along a new batch axis; tensors keep theirs. Pad ragged samples
before stacking. Steps run uncached.

``dim`` parameters index the extractor output, i.e. the batch dimension is not
counted. Stochastic transforms (e.g. augmentations) always act: configure
them only on the extractors of the training dataset.
"""

import typing as tp
import warnings

import numpy as np
import pydantic
import torch
import torch.nn.functional as F
from exca import helpers

from neuralset.base import NamedModel, Step

Outputs = dict[str, list[torch.Tensor] | torch.Tensor]


def stack(tensors: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Stack unbatched samples along a new batch dimension; pass a batch through."""
    if isinstance(tensors, torch.Tensor):
        return tensors
    try:
        # not torch.stack: in a DataLoader worker, collates into shared memory (no copy)
        return torch.utils.data.default_collate(tensors)
    except RuntimeError as e:
        shapes = [tuple(t.shape) for t in tensors]
        raise ValueError(
            f"Cannot stack tensors with shapes {shapes}. If segment durations "
            "or feature sizes vary, add a Padding() batch transform first."
        ) from e


def _batched_dim(dim: int) -> int:
    """Map an extractor-output dim to the dim of the batched tensor."""
    return dim + 1 if dim >= 0 else dim


def _pad_dim(
    tensor: torch.Tensor, dim: int, target: int, value: float = 0.0
) -> torch.Tensor:
    """Pad (with *value*) or crop *tensor* along *dim* to *target* length."""
    current = tensor.shape[dim]
    if current == target:
        return tensor
    if current > target:
        warnings.warn(
            f"Pad target {target} is shorter than tensor {current}, cropping.",
            UserWarning,
            stacklevel=3,
        )
        return tensor.narrow(dim, 0, target)
    ndim = tensor.ndim
    d = dim % ndim
    pad = [0] * (2 * ndim)
    pad[2 * (ndim - 1 - d) + 1] = target - current
    return torch.nn.functional.pad(tensor, pad, value=value)


class Padding(Step):
    """Pad the main output to a target length along ``dim``, and every other output
    whose samples match the main ones in ndim and in size along ``dim``.

    When ``emit_mask=True`` and neither ``"mask"`` nor ``"lengths"`` is already
    present in ``outputs``, emits a boolean ``"mask"`` tensor of shape
    ``(batch, target)`` (``True`` for valid entries, ``False`` for padding) and
    an int64 ``"lengths"`` tensor of shape ``(batch,)``.

    Parameters
    ----------
    dim
        Dimension of the extractor output to pad, e.g. ``-1`` for time, ``0`` for
        voxels of a 1D+T fMRI extractor.
    length
        Target size (in samples) along the padded dimension, or ``"max"``
        to use the longest tensor in the batch. ``"max"`` is computed per batch,
        so the padded size can vary across batches. Longer samples are cropped,
        with a warning.
    value
        Value of the padded entries.
    emit_mask
        If True, emit ``"mask"`` and ``"lengths"`` tensors when not already in
        ``outputs``.
    """

    dim: int = -1
    length: int | tp.Literal["max"] = "max"
    value: float = 0.0
    emit_mask: bool = True

    def _run(self, outputs: Outputs) -> Outputs:
        main = outputs[""]
        if not len(main):
            return outputs
        target = (
            max(t.shape[self.dim] for t in main) if self.length == "max" else self.length
        )
        res = outputs | {
            key: [_pad_dim(t, self.dim, target, self.value) for t in rows]
            for key, rows in outputs.items()
            if all(
                t.ndim == m.ndim and t.shape[self.dim] == m.shape[self.dim]
                for t, m in zip(rows, main, strict=True)
            )
        }
        if self.emit_mask and "mask" not in outputs and "lengths" not in outputs:
            masks: list[torch.Tensor] = []
            lengths: list[torch.Tensor] = []
            for t in main:
                orig_len = min(t.shape[self.dim], target)
                m = torch.zeros(target, dtype=torch.bool, device=t.device)
                m[:orig_len] = True
                masks.append(m)
                lengths.append(torch.tensor(orig_len, dtype=torch.long, device=t.device))
            res["mask"] = masks
            res["lengths"] = lengths
        return res


class BatchTransform(Step):
    """Base class for per-extractor batch transforms with optional deterministic RNG."""

    seed: int | None = None
    _generator: torch.Generator | None = pydantic.PrivateAttr(None)

    def _get_generator(self) -> torch.Generator | None:
        if self.seed is None:
            return None
        if self._generator is None:
            self._generator = torch.Generator().manual_seed(self.seed)
        return self._generator


class TemporalJitter(BatchTransform):
    """Randomly shift each sample along the time axis (last dimension).

    Parameters
    ----------
    max_shift_samples
        Maximum shift magnitude in samples (drawn uniformly in
        ``[-max_shift_samples, max_shift_samples]``).
    p
        Probability of applying a shift to each sample.
    mode
        ``"roll"`` for circular shift, ``"zero"`` for zero-padded shift.
    seed
        Optional random seed for deterministic transforms.
    """

    max_shift_samples: int = pydantic.Field(10, ge=0)
    p: float = pydantic.Field(1.0, ge=0.0, le=1.0)
    mode: tp.Literal["roll", "zero"] = "roll"

    def _run(self, outputs: Outputs) -> Outputs:
        x = stack(outputs[""])
        if self.max_shift_samples == 0 or self.p == 0.0 or x.shape[-1] == 0:
            return outputs | {"": x}
        gen = self._get_generator()
        batch_size = x.shape[0]
        probs = torch.rand(batch_size, generator=gen)
        shifts = torch.randint(
            -self.max_shift_samples,
            self.max_shift_samples + 1,
            (batch_size,),
            generator=gen,
        )
        out = x.clone()
        n_times = x.shape[-1]
        for i in range(batch_size):
            if float(probs[i]) >= self.p:
                continue
            s = int(shifts[i])
            if s == 0:
                continue
            if self.mode == "roll":
                out[i] = torch.roll(x[i], shifts=s, dims=-1)
            else:
                out[i].zero_()
                if s > 0 and s < n_times:
                    out[i][..., s:] = x[i][..., : n_times - s]
                elif s < 0 and -s < n_times:
                    out[i][..., : n_times + s] = x[i][..., -s:]
        return outputs | {"": out}


class ChannelKill(BatchTransform):
    """Zero out random channels without rescaling surviving channels.

    Distinct from ``braindecode.augmentation.ChannelsDropout``, which rescales
    kept channels by ``1 / (1 - p)``.

    Parameters
    ----------
    p
        Probability of dropping each channel.
    per_sample
        If True, sample an independent channel mask per batch element;
        otherwise share one mask across the batch.
    channel_dim
        Channel dimension in the batched tensor (default ``1`` for ``(B, C, ...)``).
    seed
        Optional random seed for deterministic transforms.
    """

    p: float = pydantic.Field(0.5, ge=0.0, le=1.0)
    per_sample: bool = True
    channel_dim: int = 1

    def _run(self, outputs: Outputs) -> Outputs:
        x = stack(outputs[""])
        if self.p == 0.0:
            return outputs | {"": x}
        if self.p == 1.0:
            return outputs | {"": torch.zeros_like(x)}
        gen = self._get_generator()
        cdim = self.channel_dim % x.ndim
        n_ch = x.shape[cdim]
        if self.per_sample:
            mask_shape = [1] * x.ndim
            mask_shape[0] = x.shape[0]
            mask_shape[cdim] = n_ch
        else:
            mask_shape = [1] * x.ndim
            mask_shape[cdim] = n_ch
        keep = (torch.rand(mask_shape, generator=gen) >= self.p).to(
            device=x.device, dtype=x.dtype
        )
        return outputs | {"": x * keep}


class RandomBandStop(BatchTransform):
    """Apply a random frequency band-stop notch per sample using FFT masking.

    Parameters
    ----------
    sfreq
        Sampling frequency in Hz.
    min_freq
        Minimum center frequency in Hz.
    max_freq
        Maximum center frequency in Hz.
    bandwidth
        Notch stop-band width in Hz.
    p
        Probability of applying the band-stop per sample.
    seed
        Optional random seed for deterministic transforms.
    """

    sfreq: float = pydantic.Field(..., gt=0.0)
    min_freq: float = pydantic.Field(1.0, ge=0.0)
    max_freq: float = pydantic.Field(40.0, gt=0.0)
    bandwidth: float = pydantic.Field(4.0, gt=0.0)
    p: float = pydantic.Field(0.5, ge=0.0, le=1.0)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.max_freq <= self.min_freq:
            raise ValueError(
                f"max_freq={self.max_freq} must exceed min_freq={self.min_freq}"
            )

    def _run(self, outputs: Outputs) -> Outputs:
        x = stack(outputs[""])
        n_times = x.shape[-1]
        if self.p == 0.0 or n_times < 2:
            return outputs | {"": x}
        gen = self._get_generator()
        nyq = self.sfreq / 2.0
        hi = min(self.max_freq, nyq)
        lo = min(self.min_freq, hi)
        batch_size = x.shape[0]
        probs = torch.rand(batch_size, generator=gen)
        centers = lo + (hi - lo) * torch.rand(batch_size, generator=gen)

        freqs = torch.fft.rfftfreq(n_times, d=1.0 / self.sfreq, device=x.device)
        spec = torch.fft.rfft(x.float(), dim=-1)
        half_bw = self.bandwidth / 2.0
        for i in range(batch_size):
            if float(probs[i]) >= self.p:
                continue
            f0 = float(centers[i])
            kill = (freqs >= f0 - half_bw) & (freqs <= f0 + half_bw)
            spec[i, ..., kill] = 0.0
        out = torch.fft.irfft(spec, n=n_times, dim=-1).to(x.dtype)
        return outputs | {"": out}


class PhaseJitter(BatchTransform):
    """Perturb Fourier phases of positive non-DC/non-Nyquist bins by uniform jitter.

    Parameters
    ----------
    max_rad
        Maximum absolute phase perturbation in radians (uniform in
        ``[-max_rad, max_rad]``).
    p
        Probability of perturbing each sample.
    per_channel
        If True, sample independent phase offsets per channel; otherwise share
        across channels of each sample.
    seed
        Optional random seed for deterministic transforms.
    """

    max_rad: float = pydantic.Field(0.5, ge=0.0)
    p: float = pydantic.Field(1.0, ge=0.0, le=1.0)
    per_channel: bool = False

    def _run(self, outputs: Outputs) -> Outputs:
        x = stack(outputs[""])
        n_times = x.shape[-1]
        if self.max_rad == 0.0 or self.p == 0.0 or n_times < 3:
            return outputs | {"": x}
        gen = self._get_generator()
        spec = torch.fft.rfft(x.float(), dim=-1)
        n_freqs = spec.shape[-1]
        batch_size = x.shape[0]
        probs = torch.rand(batch_size, generator=gen)
        # Keep DC (0) and Nyquist (if even length) real
        stop_bin = n_freqs - 1 if n_times % 2 == 0 else n_freqs
        if stop_bin <= 1:
            return outputs | {"": x}
        n_interior = stop_bin - 1
        delta_shape = list(spec.shape[:-1]) + [n_interior]
        if not self.per_channel:
            for d in range(1, len(delta_shape) - 1):
                delta_shape[d] = 1
        delta = (2.0 * torch.rand(delta_shape, generator=gen) - 1.0) * self.max_rad
        apply_mask = (probs < self.p).view(batch_size, *([1] * (spec.ndim - 1)))
        delta = delta.to(device=x.device) * apply_mask.to(
            device=x.device, dtype=delta.dtype
        )
        phase_shift = torch.exp(1j * delta)
        spec_out = spec.clone()
        spec_out[..., 1:stop_bin] = spec[..., 1:stop_bin] * phase_shift
        out = torch.fft.irfft(spec_out, n=n_times, dim=-1).to(x.dtype)
        return outputs | {"": out}


def _to_soft_target(target: torch.Tensor, num_classes: int | None) -> torch.Tensor:
    """Convert integer class indices ``(B,)`` / ``(B, 1)`` or one-hot tensors to float."""
    if target.is_floating_point():
        return target
    if target.ndim == 2 and target.shape[1] > 1:
        return target.float()
    idx = target.squeeze(-1) if target.ndim == 2 and target.shape[1] == 1 else target
    n_cls = num_classes if num_classes is not None else max(2, int(idx.max().item()) + 1)
    return F.one_hot(idx.long(), num_classes=n_cls).float()


class JointBatchTransform(NamedModel):
    """Base class for batch transforms operating jointly across keys of ``Batch.data``."""

    seed: int | None = None
    _generator: torch.Generator | None = pydantic.PrivateAttr(None)

    def _get_generator(self) -> torch.Generator | None:
        if self.seed is None:
            return None
        if self._generator is None:
            self._generator = torch.Generator().manual_seed(self.seed)
        return self._generator

    def __call__(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.apply(batch)

    def apply(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        raise NotImplementedError


class CutCat(JointBatchTransform):
    """Temporal CutMix/CutCat across batch samples with proportional target mixing.

    Parameters
    ----------
    p
        Probability of applying CutCat to a batch.
    n_cuts
        Number of cut points along the time axis (at least 1).
    neuro_key
        Key of the signal tensor in ``batch``.
    target_key
        Key of the target tensor in ``batch``.
    num_classes
        Number of classes when ``target`` contains integer class indices.
    seed
        Optional random seed for deterministic transforms.
    """

    p: float = pydantic.Field(0.5, ge=0.0, le=1.0)
    n_cuts: int = pydantic.Field(2, ge=1)
    neuro_key: str = "neuro"
    target_key: str = "target"
    num_classes: int | None = None

    def apply(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.neuro_key not in batch or self.target_key not in batch:
            missing = [k for k in (self.neuro_key, self.target_key) if k not in batch]
            raise KeyError(f"CutCat missing keys {missing} in batch {sorted(batch)}")
        x = batch[self.neuro_key]
        y = batch[self.target_key]
        batch_size = x.shape[0]
        n_times = x.shape[-1]
        if batch_size < 2 or n_times < 2 or self.p == 0.0:
            return batch
        gen = self._get_generator()
        if float(torch.rand(1, generator=gen)) >= self.p:
            return batch

        perm = torch.randperm(batch_size, generator=gen).to(x.device)
        n_cuts = min(self.n_cuts, n_times - 1)
        cut_pts = torch.sort(
            torch.randperm(n_times - 1, generator=gen)[:n_cuts] + 1
        ).values
        bounds = [0, *cut_pts.tolist(), n_times]
        keep_mask = torch.ones(n_times, dtype=torch.bool, device=x.device)
        for seg_idx in range(1, len(bounds) - 1, 2):
            keep_mask[bounds[seg_idx] : bounds[seg_idx + 1]] = False

        lam = float(keep_mask.float().mean().item())
        x_out = torch.where(keep_mask, x, x[perm])
        y_f = _to_soft_target(y, self.num_classes)
        y_out = lam * y_f + (1.0 - lam) * y_f[perm]
        return batch | {self.neuro_key: x_out, self.target_key: y_out}


class Mixup(JointBatchTransform):
    """Beta-distributed Mixup across ``(neuro, target)`` batch pairs.

    Parameters
    ----------
    alpha
        Symmetric Beta distribution parameter (> 0).
    p
        Probability of applying Mixup to a batch.
    neuro_key
        Key of the signal tensor in ``batch``.
    target_key
        Key of the target tensor in ``batch``.
    num_classes
        Number of classes when ``target`` contains integer class indices.
    seed
        Optional random seed for deterministic transforms.
    """

    alpha: float = pydantic.Field(0.4, gt=0.0)
    p: float = pydantic.Field(0.5, ge=0.0, le=1.0)
    neuro_key: str = "neuro"
    target_key: str = "target"
    num_classes: int | None = None
    _np_rng: np.random.Generator | None = pydantic.PrivateAttr(None)

    def _get_np_rng(self) -> np.random.Generator:
        if self._np_rng is None:
            self._np_rng = np.random.default_rng(self.seed)
        return self._np_rng

    def apply(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.neuro_key not in batch or self.target_key not in batch:
            missing = [k for k in (self.neuro_key, self.target_key) if k not in batch]
            raise KeyError(f"Mixup missing keys {missing} in batch {sorted(batch)}")
        x = batch[self.neuro_key]
        y = batch[self.target_key]
        batch_size = x.shape[0]
        if batch_size < 2 or self.p == 0.0:
            return batch
        gen = self._get_generator()
        if float(torch.rand(1, generator=gen)) >= self.p:
            return batch

        lam = float(self._get_np_rng().beta(self.alpha, self.alpha))
        perm = torch.randperm(batch_size, generator=gen).to(x.device)
        x_out = lam * x + (1.0 - lam) * x[perm]
        y_f = _to_soft_target(y, self.num_classes)
        y_out = lam * y_f + (1.0 - lam) * y_f[perm]
        return batch | {self.neuro_key: x_out, self.target_key: y_out}


class BatchNormalization(Step):
    """Z-score the main output of the batch using its own statistics.

    Values added by a preceding :class:`Padding` are included in the
    statistics.

    Parameters
    ----------
    mode
        ``"batch"``: statistics over all samples of the batch and ``dims``;
        ``"sample"``: statistics per sample over ``dims``.
    dims
        Dimensions of the extractor output to reduce over (e.g. ``(-1,)``
        normalizes each channel over time).
    eps
        Added to the standard deviation to avoid division by zero.
    """

    mode: tp.Literal["batch", "sample"] = "sample"
    dims: tuple[int, ...] = (-1,)
    eps: float = 1e-8

    def _run(self, outputs: Outputs) -> Outputs:
        x = stack(outputs[""])
        dims = tuple(_batched_dim(d) for d in self.dims)
        if self.mode == "batch":
            dims = (0,) + dims
        mean = x.mean(dim=dims, keepdim=True)
        std = x.std(dim=dims, keepdim=True, unbiased=False)
        return outputs | {"": (x - mean) / (std + self.eps)}


class BraindecodeAugmentation(Step):
    """Apply a braindecode augmentation to the main output of the batch.

    Requires ``braindecode``, an optional dependency.

    Parameters
    ----------
    augmentation
        Name of the augmentation class in :mod:`braindecode.augmentation`,
        e.g. ``"GaussianNoise"``, ``"ChannelsDropout"`` or ``"FrequencyShift"``.
    kwargs
        Keyword arguments of the augmentation constructor, e.g.
        ``{"probability": 0.5, "std": 0.1}``.
    """

    augmentation: str
    kwargs: dict[str, tp.Any] = {}
    _module: torch.nn.Module | None = pydantic.PrivateAttr(None)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        helpers.validate_kwargs(self._augmentation_class(), self.kwargs)

    def _augmentation_class(self) -> type[torch.nn.Module]:
        import braindecode.augmentation as bda  # heavy optional dep
        from braindecode.augmentation.base import Compose, Transform

        cls = getattr(bda, self.augmentation, None)
        if (
            not isinstance(cls, type)
            or not issubclass(cls, Transform)
            or cls in (Transform, Compose)
        ):
            raise ValueError(f"Unknown braindecode augmentation {self.augmentation!r}")
        return cls

    def _run(self, outputs: Outputs) -> Outputs:
        x = stack(outputs[""])
        if self._module is None:
            self._module = self._augmentation_class()(**self.kwargs)
        return outputs | {"": self._module(x).to(x.dtype)}  # braindecode casts to float32


__all__: tp.Sequence[str] = [
    "Outputs",
    "BatchTransform",
    "Padding",
    "BatchNormalization",
    "BraindecodeAugmentation",
    "TemporalJitter",
    "ChannelKill",
    "RandomBandStop",
    "PhaseJitter",
    "JointBatchTransform",
    "CutCat",
    "Mixup",
    "stack",
]

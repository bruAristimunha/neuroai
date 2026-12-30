# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pydantic configurations for optimizers."""

import inspect
import math
import re
import typing as tp

import exca
import pydantic
import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.optim.optimizer import Optimizer

from neuraltrain.utils import all_subclasses

_LAYER_INDEX_RE = re.compile(
    r"(?:^|\.)(?:blocks|layers|encoder|h|stages|resblocks)\.(\d+)(?:\.|$)"
)


def _matches_head(name: str, patterns: tuple[str, ...]) -> bool:
    segments = name.split(".")
    for pat in patterns:
        if "." in pat:
            if f".{pat}." in f".{name}." or name.startswith(f"{pat}."):
                return True
        elif pat in segments:
            return True
    return False


def _matches_no_weight_decay(name: str, patterns: tuple[str, ...]) -> bool:
    segments = name.split(".")
    lower_name = name.lower()
    for pat in patterns:
        if len(pat) <= 2 or pat == "bias":
            if pat in segments:
                return True
        elif pat in segments or pat.lower() in lower_name:
            return True
    return False


TORCH_OPTIMIZER_NAMES = {
    cls.__name__: cls for cls in all_subclasses(Optimizer) if cls.__name__ != "NewCls"
}
TORCH_LR_SCHEDULER_NAMES = {cls.__name__: cls for cls in all_subclasses(LRScheduler)}


class BaseOptimizer(exca.helpers.DiscriminatedModel, discriminator_key="name"):
    """Base class for optimizer configurations."""

    def build(self, params: tp.Iterable[torch.Tensor]) -> Optimizer:
        raise NotImplementedError


# Base class for torch optimizers configs (using kwargs pattern)
class BaseTorchOptimizer(BaseOptimizer):
    """Base class for torch optimizer configurations."""

    _OPTIMIZER_CLASS: tp.ClassVar[type[Optimizer]]
    lr: float
    kwargs: dict[str, tp.Any] = {}

    def build(self, params: tp.Iterable[torch.Tensor]) -> Optimizer:
        if "lr" in self.kwargs:
            raise ValueError(
                "lr should be defined as a base parameter instead of within kwargs."
            )
        exca.helpers.validate_kwargs(
            self._OPTIMIZER_CLASS, self.kwargs | {"params": None}
        )
        return self._OPTIMIZER_CLASS(params, lr=self.lr, **self.kwargs)  # type: ignore[call-arg]


# Generate config classes for all torch optimizers
for optimizer_name, optimizer_class in TORCH_OPTIMIZER_NAMES.items():
    optimizer_config_cls: type[BaseTorchOptimizer] = pydantic.create_model(  # type: ignore[assignment]
        optimizer_name,
        __base__=BaseTorchOptimizer,
    )
    optimizer_config_cls._OPTIMIZER_CLASS = optimizer_class  # type: ignore[attr-defined]
    globals()[optimizer_name] = optimizer_config_cls


class BaseLRScheduler(exca.helpers.DiscriminatedModel, discriminator_key="name"):
    """Base class for learning rate scheduler configurations."""

    def build(self, optimizer: Optimizer, **build_kwargs: tp.Any) -> LRScheduler:
        raise NotImplementedError


# Base class for torch LR scheduler configs (using kwargs pattern)
class BaseTorchLRScheduler(BaseLRScheduler):
    """Base class for torch LR scheduler configurations."""

    _SCHEDULER_CLASS: tp.ClassVar[type[LRScheduler]]
    kwargs: dict[str, tp.Any] = {}

    def build(self, optimizer: Optimizer, **build_kwargs: tp.Any) -> LRScheduler:
        """``build_kwargs`` (e.g. the run's ``total_steps``) override ``kwargs``; those
        the scheduler does not take are dropped."""
        accepted = inspect.signature(self._SCHEDULER_CLASS).parameters
        kwargs = self.kwargs | {k: v for k, v in build_kwargs.items() if k in accepted}
        exca.helpers.validate_kwargs(self._SCHEDULER_CLASS, kwargs | {"optimizer": None})
        return self._SCHEDULER_CLASS(optimizer, **kwargs)


# Generate config classes for all torch LR schedulers
for scheduler_name, scheduler_class in TORCH_LR_SCHEDULER_NAMES.items():
    scheduler_config_cls: type[BaseTorchLRScheduler] = pydantic.create_model(  # type: ignore[assignment]
        scheduler_name,
        __base__=BaseTorchLRScheduler,
    )
    scheduler_config_cls._SCHEDULER_CLASS = scheduler_class  # type: ignore[attr-defined]
    globals()[scheduler_name] = scheduler_config_cls


class TwoPhaseCosine(BaseLRScheduler):
    """Warmup + cosine schedule that restarts at ``unfreeze_step``.

    For linear-probe-then-fine-tune runs, where some parameters are frozen
    until ``unfreeze_step``: before it, warmup + cosine peaks at ``probe_lr``
    and only the head trains; from it, warmup + cosine restarts and peaks at
    the optimizer's lr.

    Parameters
    ----------
    probe_lr : float
        Peak learning rate while the other parameters are frozen.
    pct_start : float
        Fraction of each phase spent warming up.
    """

    probe_lr: pydantic.PositiveFloat
    pct_start: float = pydantic.Field(0.1, gt=0, lt=1)

    def _shape(self, step: int, start: int, end: int) -> float:
        n_steps = end - start
        n_warmup = max(1, round(self.pct_start * n_steps))
        t = min(step - start, n_steps)
        if t < n_warmup:
            return (t + 1) / n_warmup
        return 0.5 * (1 + math.cos(math.pi * (t - n_warmup) / max(1, n_steps - n_warmup)))

    def build(  # type: ignore[override]
        self, optimizer: Optimizer, total_steps: int, unfreeze_step: int
    ) -> torch.optim.lr_scheduler.LambdaLR:
        if not 0 < unfreeze_step < total_steps:
            raise ValueError(
                f"unfreeze_step={unfreeze_step} must fall inside the run "
                f"(total_steps={total_steps}): unfreezing past the last epoch?"
            )
        probe_scale = self.probe_lr / optimizer.defaults["lr"]

        def scale(step: int) -> float:
            if step < unfreeze_step:
                return probe_scale * self._shape(step, 0, unfreeze_step)
            return self._shape(step, unfreeze_step, total_steps)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


class WarmupStableDecay(BaseLRScheduler):
    """Warmup-stable-decay schedule (Hägele et al. 2024): a linear warmup from the
    optimizer's lr / ``div_factor`` to its lr over ``warmup_steps``, then constant;
    from step ``decay_start`` (``None``: never), a 1 - sqrt decay to ``min_ratio`` x
    lr at the run's last step.

    A run resumed with another ``decay_start`` or length follows the new schedule (the
    scheduler's state dict holds its step, not the schedule).
    """

    warmup_steps: pydantic.NonNegativeInt
    decay_start: pydantic.NonNegativeInt | None = None
    div_factor: float = pydantic.Field(25.0, ge=1)
    min_ratio: float = pydantic.Field(0.0, ge=0, le=1)

    def build(  # type: ignore[override]
        self, optimizer: Optimizer, total_steps: int
    ) -> torch.optim.lr_scheduler.LambdaLR:
        decay_start = self.decay_start
        if decay_start is not None and not self.warmup_steps <= decay_start < total_steps:
            raise ValueError(
                f"decay_start={decay_start} must fall between the warmup's end "
                f"(warmup_steps={self.warmup_steps}) and the run's end "
                f"(total_steps={total_steps}): too few epochs for the decay?"
            )
        start = 1 / self.div_factor

        def scale(step: int) -> float:
            if step < self.warmup_steps:
                return start + (1 - start) * step / self.warmup_steps
            if decay_start is None or step < decay_start:
                return 1.0
            progress = min(1.0, (step - decay_start) / (total_steps - decay_start))
            return self.min_ratio + (1 - self.min_ratio) * (1 - math.sqrt(progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


class LightningOptimizer(BaseOptimizer):
    """Pydantic configuration for Lightning optimizer.

    ``warmup_steps``: a linear warm-up from ``warmup_start`` times the optimizer's lr
    over the first steps, as a step-wise scheduler before ``scheduler``.
    """

    optimizer: BaseOptimizer
    scheduler: BaseLRScheduler | None = None
    interval: tp.Literal["step", "epoch"] = "step"
    warmup_steps: pydantic.NonNegativeInt = 0
    warmup_start: float = pydantic.Field(1 / 25, gt=0, le=1)
    layer_decay: float | None = pydantic.Field(default=None, gt=0.0, le=1.0)
    head_lr_multiplier: float = pydantic.Field(default=1.0, gt=0.0)
    head_param_patterns: tuple[str, ...] = ("final_layer", "head", "classifier", "probe")
    no_weight_decay_patterns: tuple[str, ...] = ()

    def build_param_groups(
        self,
        params: nn.Module
        | tp.Iterable[torch.Tensor]
        | tp.Iterable[tuple[str, torch.Tensor]],
    ) -> list[dict[str, tp.Any]] | list[torch.Tensor]:
        """Build optimizer parameter groups supporting layer decay, head LR, and no-WD."""
        named_params: list[tuple[str, torch.Tensor]] | None = None
        module: nn.Module | None = None

        if isinstance(params, nn.Module):
            module = params
            seen: set[int] = set()
            named_params = []
            for pname, mod_param in params.named_parameters():
                if mod_param.requires_grad and id(mod_param) not in seen:
                    seen.add(id(mod_param))
                    named_params.append((pname, mod_param))
        else:
            items = list(params)
            if not items:
                return []
            if isinstance(items[0], dict):
                return tp.cast(list[dict[str, tp.Any]], items)
            if isinstance(items[0], tuple) and len(items[0]) == 2:
                seen = set()
                named_params = []
                for pname, pair_param in tp.cast(list[tuple[str, torch.Tensor]], items):
                    if pair_param.requires_grad and id(pair_param) not in seen:
                        seen.add(id(pair_param))
                        named_params.append((pname, pair_param))
            else:
                return tp.cast(list[torch.Tensor], items)

        assert named_params is not None
        if (
            self.layer_decay is None
            and self.head_lr_multiplier == 1.0
            and not self.no_weight_decay_patterns
        ):
            return [param for _, param in named_params]

        num_layers = 1
        custom_layer_id: tp.Callable[[str], int] | None = None
        if self.layer_decay is not None:
            if (
                module is not None
                and callable(getattr(module, "get_num_layers", None))
                and callable(getattr(module, "get_layer_id", None))
            ):
                num_layers = max(1, int(module.get_num_layers()))  # type: ignore[operator]
                custom_layer_id = lambda n: int(module.get_layer_id(n))  # type: ignore[operator]
            else:
                indices = [
                    int(m.group(1))
                    for name, _ in named_params
                    if not _matches_head(name, self.head_param_patterns)
                    and (m := _LAYER_INDEX_RE.search(name)) is not None
                ]
                if indices:
                    num_layers = max(indices) + 2

                    def _infer_layer_id(name: str) -> int:
                        if (m := _LAYER_INDEX_RE.search(name)) is not None:
                            return int(m.group(1)) + 1
                        lower = name.lower()
                        if any(
                            tok in lower
                            for tok in (
                                "pos_embed",
                                "cls_token",
                                "patch_embed",
                                "embed",
                                "stem",
                                "tokenizer",
                            )
                        ):
                            return 0
                        return num_layers - 1

                    custom_layer_id = _infer_layer_id
                else:
                    num_layers = 1
                    custom_layer_id = lambda _n: 1

        base_lr: float | None = getattr(self.optimizer, "lr", None)
        opt_kwargs = getattr(self.optimizer, "kwargs", {})
        base_wd: float | None = (
            opt_kwargs.get("weight_decay", 0.0) if isinstance(opt_kwargs, dict) else None
        )

        grouped: dict[tuple[float, bool], list[torch.Tensor]] = {}
        for pname, tensor_param in named_params:
            is_head = _matches_head(pname, self.head_param_patterns)
            no_wd = _matches_no_weight_decay(pname, self.no_weight_decay_patterns)
            if is_head:
                lr_scale = self.head_lr_multiplier
            elif self.layer_decay is not None and custom_layer_id is not None:
                depth = max(0, num_layers - custom_layer_id(pname))
                lr_scale = float(self.layer_decay**depth)
            else:
                lr_scale = 1.0
            key = (round(lr_scale, 12), no_wd)
            grouped.setdefault(key, []).append(tensor_param)

        param_groups: list[dict[str, tp.Any]] = []
        for (lr_scale, no_wd), group_params in grouped.items():
            group: dict[str, tp.Any] = {"params": group_params}
            if base_lr is not None:
                group["lr"] = base_lr * lr_scale
            if no_wd:
                group["weight_decay"] = 0.0
            elif base_wd is not None:
                group["weight_decay"] = base_wd
            param_groups.append(group)
        return param_groups

    def build(  # type: ignore[override]
        self,
        params: nn.Module
        | tp.Iterable[torch.Tensor]
        | tp.Iterable[tuple[str, torch.Tensor]],
        monitor: str | None = None,
        **scheduler_build_kwargs: tp.Any,
    ) -> dict[str, tp.Any] | tuple[list[Optimizer], list[dict[str, tp.Any]]]:
        """Lightning's ``{"optimizer", "lr_scheduler"}``, or ``([optimizer],
        [warm-up, scheduler])`` with both. ``monitor``: the logged metric that a
        ``ReduceLROnPlateau`` scheduler steps on, once per epoch."""
        built_params = self.build_param_groups(params)
        optimizer = self.optimizer.build(tp.cast(tp.Iterable[torch.Tensor], built_params))
        schedulers: list[dict[str, tp.Any]] = []
        if self.warmup_steps:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=self.warmup_start, total_iters=self.warmup_steps
            )
            schedulers.append({"scheduler": warmup, "interval": "step"})
        if self.scheduler is not None:
            build_kw = dict(scheduler_build_kwargs)
            if (
                self.interval == "epoch"
                and isinstance(self.scheduler, BaseTorchLRScheduler)
                and self.scheduler._SCHEDULER_CLASS
                is torch.optim.lr_scheduler.CosineAnnealingLR
                and "T_max" not in self.scheduler.kwargs
                and "T_max" not in build_kw
                and "max_epochs" in build_kw
            ):
                build_kw["T_max"] = max(1, int(build_kw["max_epochs"]))
            scheduler = self.scheduler.build(optimizer, **build_kw)
            config: dict[str, tp.Any] = {
                "scheduler": scheduler,
                "interval": self.interval,
            }
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if monitor is None or self.interval != "epoch":
                    raise ValueError(
                        "ReduceLROnPlateau steps on a logged metric once per epoch: set "
                        f"interval='epoch' (got {self.interval!r}) and pass monitor "
                        f"(got {monitor!r})"
                    )
                config["monitor"] = monitor
            schedulers.append(config)
        if len(schedulers) > 1:
            return [optimizer], schedulers
        return {"optimizer": optimizer} | (
            {"lr_scheduler": schedulers[0]} if schedulers else {}
        )

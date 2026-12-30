# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain configs for ``spd_learn.models`` architectures."""

import inspect
import logging
import typing as tp
import warnings

import pydantic
import torch
from exca import helpers
from torch import nn

from .base import BaseBrainModelConfig
from .common import INVALID_POS_VALUE

LOGGER = logging.getLogger(__name__)

#: Avoid colliding with :class:`neuraltrain.models.green.Green`.
_ALIASES: dict[str, str] = {"Green": "SpdLearnGreen"}
_HEAD_ATTRS: tuple[str, ...] = ("classifier", "head", "linear", "final_layers")


class _SpdLearnForward(nn.Module):
    """Thin adapter for ``spd_learn`` models needing coords, features, or 4D unsqueeze."""

    def __init__(
        self,
        model: nn.Module,
        *,
        use_features: bool = False,
        pass_coords: bool = False,
        unsqueeze_freq: bool = False,
        require_metric_coords: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.use_features = use_features
        self.pass_coords = pass_coords
        self.unsqueeze_freq = unsqueeze_freq
        self.require_metric_coords = require_metric_coords
        self._warned_unit_coords = False
        self._warned_invalid_shape = False

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
    ) -> tp.Any:
        if self.unsqueeze_freq and x.ndim == 3:
            x = x.unsqueeze(1)
        fn = self.model.forward_features if self.use_features else self.model
        if not self.pass_coords:
            return fn(x)  # type: ignore[operator]
        coords: torch.Tensor | None = None
        if channel_positions is not None:
            if channel_positions.ndim < 2 or channel_positions.shape[-1] != 3:
                if not self._warned_invalid_shape:
                    self._warned_invalid_shape = True
                    msg = (
                        f"Expected 3D channel_positions with shape[-1] == 3, got "
                        f"{tuple(channel_positions.shape)}; ignoring coordinates."
                    )
                    LOGGER.warning(msg)
                    warnings.warn(msg, UserWarning, stacklevel=2)
            else:
                valid = bool(
                    (channel_positions != INVALID_POS_VALUE).all()
                    and torch.isfinite(channel_positions).all()
                    and (channel_positions.abs().sum() > 0)
                )
                if valid:
                    pos_min = float(channel_positions.min())
                    pos_max = float(channel_positions.max())
                    span = pos_max - pos_min
                    if pos_min >= 0.0 and pos_max <= 1.0 and span > 0.5:
                        msg = (
                            "channel_positions appear min-max normalized to [0, 1]; "
                            "MENDR / spd_learn expects 3D head-frame metric coordinates "
                            "(channel_positions.normalize=None)."
                        )
                        if self.require_metric_coords:
                            raise ValueError(msg)
                        if not self._warned_unit_coords:
                            self._warned_unit_coords = True
                            LOGGER.warning(msg)
                            warnings.warn(msg, UserWarning, stacklevel=2)
                    coords = channel_positions
        return fn(x, coords=coords)  # type: ignore[operator]


class BaseSpdLearnModel(BaseBrainModelConfig):
    """Base config for dynamically registered ``spd_learn.models`` architectures."""

    _MODEL_CLASS: tp.ClassVar[type[nn.Module]]
    _IS_FILTER_BANK: tp.ClassVar[bool] = False
    kwargs: dict[str, tp.Any] = {}
    pretrained_checkpoint: str | None = None
    from_pretrained_name: str | None = None
    from_pretrained_revision: str | None = None
    pretrained_filename: str | None = None
    require_metric_coords: bool = False

    def model_post_init(self, __context__: tp.Any) -> None:
        super().model_post_init(__context__)
        params = inspect.signature(self._MODEL_CLASS.__init__).parameters
        placeholders: dict[str, tp.Any] = {
            "n_chans": 1,
            "n_times": 1,
            "n_outputs": 1,
            "sfreq": 1.0,
            "n_freqs": 1,
        }
        injected = {
            k: v
            for k, v in placeholders.items()
            if k in params and params[k].default is inspect.Parameter.empty
        }
        helpers.validate_kwargs(self._MODEL_CLASS, injected | self.kwargs)

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if self.from_pretrained_name is None:
            if self.from_pretrained_revision is not None:
                raise ValueError(
                    "from_pretrained_revision requires from_pretrained_name."
                )
            if self.pretrained_filename is not None:
                raise ValueError("pretrained_filename requires from_pretrained_name.")
        elif self.pretrained_checkpoint is not None:
            raise ValueError(
                "Specify at most one of pretrained_checkpoint and from_pretrained_name."
            )

        params = inspect.signature(self._MODEL_CLASS.__init__).parameters
        candidates: dict[str, tp.Any] = {
            "n_chans": n_spatial_locations,
            "n_times": n_temporal_samples,
            "n_outputs": n_outputs if n_outputs is not None else 1,
        }
        if frequency is not None:
            candidates["sfreq"] = frequency
        if self._IS_FILTER_BANK:
            candidates["n_freqs"] = 1
        build_kwargs = {
            k: v for k, v in candidates.items() if k in params and k not in self.kwargs
        }
        model = self._MODEL_CLASS(**(self.kwargs | build_kwargs))

        checkpoint_path = self.pretrained_checkpoint
        if self.from_pretrained_name is not None:
            from huggingface_hub import hf_hub_download

            checkpoint_path = hf_hub_download(
                repo_id=self.from_pretrained_name,
                filename=self.pretrained_filename or "pretrained.pth",
                revision=self.from_pretrained_revision,
            )

        if checkpoint_path is not None:
            loader = getattr(model, "load_pretrained_encoder", None)
            if not callable(loader):
                raise ValueError(
                    f"{type(model).__name__} does not define load_pretrained_encoder()."
                )
            loader(checkpoint_path)

        pass_coords = "coords" in inspect.signature(model.forward).parameters
        use_features = False
        if n_outputs is None:
            if callable(getattr(model, "forward_features", None)):
                use_features = True
            else:
                for attr in _HEAD_ATTRS:
                    if isinstance(getattr(model, attr, None), nn.Module):
                        setattr(model, attr, nn.Identity())
                        break

        unsqueeze_freq = self._IS_FILTER_BANK and self.kwargs.get("n_freqs", 1) == 1
        if use_features or pass_coords or unsqueeze_freq:
            return _SpdLearnForward(
                model,
                use_features=use_features,
                pass_coords=pass_coords,
                unsqueeze_freq=unsqueeze_freq,
                require_metric_coords=self.require_metric_coords,
            )
        return model


def _register_spd_learn_models(
    module: tp.Any = None, namespace: dict[str, tp.Any] | None = None
) -> None:
    """Register per-model config classes for all models in ``spd_learn.models``."""
    if module is None:
        import spd_learn.models as spd_models  # type: ignore[import-not-found]

        resolved_module: tp.Any = spd_models
    else:
        resolved_module = module
    target = globals() if namespace is None else namespace

    filter_bank = set(getattr(resolved_module, "__filter_bank_models__", ()))
    exported = list(getattr(resolved_module, "__all__", ())) + list(
        getattr(resolved_module, "__sequence_models__", ())
    )
    for attr_name in dict.fromkeys(exported):
        obj = getattr(resolved_module, attr_name, None)
        if not (isinstance(obj, type) and issubclass(obj, nn.Module)):
            continue
        config_name = _ALIASES.get(attr_name, attr_name)
        cls: type[BaseSpdLearnModel] = pydantic.create_model(  # type: ignore[assignment]
            config_name,
            __base__=BaseSpdLearnModel,
        )
        cls._MODEL_CLASS = obj  # type: ignore[attr-defined]
        cls._IS_FILTER_BANK = attr_name in filter_bank  # type: ignore[attr-defined]
        target[config_name] = cls


try:
    _register_spd_learn_models()
except ImportError:
    pass

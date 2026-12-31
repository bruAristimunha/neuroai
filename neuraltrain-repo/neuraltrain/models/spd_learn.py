# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain configs for ``spd_learn.models`` architectures."""

import inspect
import logging
import math
import typing as tp
import warnings
from pathlib import Path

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
        fallback_metric_coords: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.use_features = use_features
        self.pass_coords = pass_coords
        self.unsqueeze_freq = unsqueeze_freq
        self.require_metric_coords = require_metric_coords
        self._fallback_metric_coords: torch.Tensor | None
        self.register_buffer(
            "_fallback_metric_coords", fallback_metric_coords, persistent=False
        )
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
                        if (
                            self._fallback_metric_coords is not None
                            and self._fallback_metric_coords.shape[0] == x.shape[1]
                        ):
                            coords = (
                                self._fallback_metric_coords.unsqueeze(0)
                                .expand(x.shape[0], -1, -1)
                                .to(device=x.device, dtype=channel_positions.dtype)
                            )
                        else:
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
                    else:
                        coords = channel_positions
        if (
            coords is None
            and channel_positions is None
            and self._fallback_metric_coords is not None
            and self._fallback_metric_coords.shape[0] == x.shape[1]
        ):
            coords = (
                self._fallback_metric_coords.unsqueeze(0)
                .expand(x.shape[0], -1, -1)
                .to(device=x.device, dtype=x.dtype)
            )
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
    from_pretrained_converter: str | None = None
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
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if self.from_pretrained_name is None and self.from_pretrained_converter is None:
            if self.from_pretrained_revision is not None:
                raise ValueError(
                    "from_pretrained_revision requires from_pretrained_name."
                )
            if self.pretrained_filename is not None:
                raise ValueError("pretrained_filename requires from_pretrained_name.")
        if (
            self.from_pretrained_name is not None
            and self.pretrained_checkpoint is not None
        ):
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

        source = self.pretrained_checkpoint or self.from_pretrained_name
        loader = getattr(model, "load_pretrained_encoder", None)
        if self.from_pretrained_converter is not None and (
            not callable(loader) or self.from_pretrained_converter != "mendr"
        ):
            from .pretrained_converters import load_pretrained_with_converter

            load_pretrained_with_converter(
                model,
                self.from_pretrained_converter,
                repo_or_path=source,
                filename=self.pretrained_filename,
                revision=self.from_pretrained_revision,
            )
        else:
            checkpoint_path = self.pretrained_checkpoint
            target_name = self.from_pretrained_name
            if (
                checkpoint_path is None
                and target_name is None
                and self.from_pretrained_converter == "mendr"
            ):
                from .pretrained_converters import CHECKPOINT_REGISTRY

                target_name = CHECKPOINT_REGISTRY["mendr"].repo_or_url
            if checkpoint_path is None and target_name is not None:
                local_p = Path(target_name)
                default_fn = self.pretrained_filename or "pretrained.pth"
                if local_p.is_file():
                    checkpoint_path = str(local_p)
                elif local_p.is_dir() and (local_p / default_fn).is_file():
                    checkpoint_path = str(local_p / default_fn)
                else:
                    from huggingface_hub import hf_hub_download

                    checkpoint_path = hf_hub_download(
                        repo_id=target_name,
                        filename=default_fn,
                        revision=self.from_pretrained_revision,
                    )

            if checkpoint_path is not None:
                if callable(loader):
                    res = loader(checkpoint_path)
                    if isinstance(res, tuple) and len(res) >= 2:
                        loaded_keys, skipped_keys = res[0], res[1]
                        total_keys = len(model.state_dict())
                        if len(loaded_keys) == 0:
                            raise RuntimeError(
                                f"load_pretrained_encoder({checkpoint_path!r}) loaded "
                                f"0/{total_keys} keys on {type(model).__name__}."
                            )
                        missing_cnt = max(0, total_keys - len(loaded_keys))
                        LOGGER.info(
                            "Loaded %d/%d keys (missing=%d, unexpected=%d) for %s from %s",
                            len(loaded_keys),
                            total_keys,
                            missing_cnt,
                            len(skipped_keys),
                            type(model).__name__,
                            checkpoint_path,
                        )
                elif self.from_pretrained_converter is not None:
                    from .pretrained_converters import load_pretrained_with_converter

                    load_pretrained_with_converter(
                        model,
                        self.from_pretrained_converter,
                        repo_or_path=checkpoint_path,
                    )
                else:
                    raise ValueError(
                        f"{type(model).__name__} does not define load_pretrained_encoder()."
                    )

        fallback_coords: torch.Tensor | None = None
        if chs_info is not None and len(chs_info) == n_spatial_locations:
            rows: list[list[float]] = []
            for entry in chs_info:
                loc = entry.get("loc")
                if (
                    isinstance(loc, (list, tuple))
                    and len(loc) >= 3
                    and all(math.isfinite(float(v)) for v in loc[:3])
                    and any(float(v) != 0.0 for v in loc[:3])
                ):
                    rows.append([float(loc[0]), float(loc[1]), float(loc[2])])
                else:
                    rows = []
                    break
            if len(rows) == n_spatial_locations:
                fallback_coords = torch.tensor(rows, dtype=torch.float32)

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
                fallback_metric_coords=fallback_coords,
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

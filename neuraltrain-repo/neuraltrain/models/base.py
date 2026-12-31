# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pydantic configurations for models."""

import dataclasses
import functools
import importlib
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

from .utils import inject_from_context

LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class BrainModelBuildContext:
    """Data-derived inputs a model config needs to build a model.

    A single frozen context is passed to every config's
    :meth:`BaseBrainModelConfig.build_from_context`, so each model reads only
    the fields it needs without the factory special-casing model families.  It
    is immutable: to vary one field, copy it with
    ``dataclasses.replace(ctx, n_outputs=2)``.  This powers the factory-facing
    build path only; see :class:`BaseBrainModelConfig` for the two ways to
    build a model.  Field names are modality-neutral so one context fits every
    device.

    Attributes
    ----------
    n_spatial_locations : int
        Size of the spatial axis (EEG/MEG/iEEG/fNIRS channels, fMRI
        voxels/vertices/parcels).  The size the model actually receives: with a
        downstream channel adapter the factory sets it to the adapter's output
        width (and clears ``ch_names``).
    n_temporal_samples : int
        Size of the temporal axis (M/EEG samples, fMRI TRs).
    n_outputs : int or None
        Output head width.  ``None`` when a downstream wrapper handles the
        output projection (encoder-only build).
    frequency : float or None
        Sampling rate in Hz (``1 / TR`` for fMRI).  ``None`` when unresolved;
        models that need it fall back to their config value.
    ch_names : list of str or None
        Ordered dataset channel names (sensor modalities only; ``None`` for
        fMRI).
    mesh : str or None
        Surface-mesh id for surface-sampled data (e.g. ``"FS6"``), consumed by
        surface models such as :class:`SiTConfig`.  ``None`` otherwise.
    target_bins : int or None
        Time bins of a target binned flat (a ``TimeAggregatedExtractor``'s
        ``n_groups_concat``): ``n_outputs`` is then bins x outputs per bin,
        bin-major.  ``None`` when the target is not one (e.g. one label per
        window), or when the task needs no output per time step.  Only the models
        declaring it read it.
    ctc_blank_idx : int or None
        Blank-token index of a CTC loss, whose target is a label sequence: a model
        emits class log-probabilities over time, ``(B, steps, n_outputs)``.  ``None``
        for other losses.

    Notes
    -----
    Model-family-specific build inputs (e.g. the fit-once baselines' lazy
    fit-data materializers) live on subclasses of this context, not here.
    """

    n_spatial_locations: int
    n_temporal_samples: int
    n_outputs: int | None
    frequency: float | None = None
    ch_names: list[str] | None = None
    ch_locs: tuple[tuple[float, ...], ...] | None = None
    mesh: str | None = None
    target_bins: int | None = None
    ctc_blank_idx: int | None = None

    def __post_init__(self) -> None:
        # Channel names, when present, must line up with the spatial axis -- a
        # mismatch silently corrupts name-based channel embeddings (LaBraM,
        # REVE, ...) and ``chs_info``-consuming models.
        if self.ch_names is not None and len(self.ch_names) != self.n_spatial_locations:
            raise ValueError(
                f"ch_names has {len(self.ch_names)} entries but "
                f"n_spatial_locations={self.n_spatial_locations}; they must match."
            )
        if self.ch_locs is not None and len(self.ch_locs) != self.n_spatial_locations:
            raise ValueError(
                f"ch_locs has {len(self.ch_locs)} entries but "
                f"n_spatial_locations={self.n_spatial_locations}; they must match."
            )

    @property
    def chs_info(self) -> list[dict[str, tp.Any]] | None:
        """Channel metadata in braindecode/MNE ``chs_info`` form, or ``None``.

        Returns a list of per-channel dicts (``{"ch_name": ...}``, plus a
        12-element MNE ``"loc"`` vector when valid 3D ``ch_locs`` are provided)
        mirroring MNE's ``mne.Info["chs"]`` structure -- the format braindecode
        models accept via their ``chs_info`` constructor argument (see
        ``braindecode.models.base.EEGModuleMixin``).
        """
        if self.ch_names is None:
            return None
        if self.ch_locs is None:
            return [{"ch_name": name} for name in self.ch_names]
        info: list[dict[str, tp.Any]] = []
        for name, xyz in zip(self.ch_names, self.ch_locs):
            entry: dict[str, tp.Any] = {"ch_name": name}
            if len(xyz) >= 3 and all(math.isfinite(float(v)) for v in xyz[:3]):
                entry["loc"] = [float(xyz[0]), float(xyz[1]), float(xyz[2])] + [0.0] * 9
            info.append(entry)
        return info

    @property
    def is_downstream(self) -> bool:
        """Whether a downstream wrapper handles the output head."""
        return self.n_outputs is None


class BaseModelConfig(helpers.DiscriminatedModel, discriminator_key="name"):
    """Base class for model configurations.

    Two families share this base:

    * **Brain-model configs** -- the top-level models built from a build
      context.  They subclass :class:`BaseBrainModelConfig` and implement
      ``build(...)`` with context-named parameters; the factory-facing
      ``build_from_context(ctx)`` is provided for free.
    * **Sub-component configs** (e.g. transformers, mergers, MLP heads) which
      are composed manually inside larger models and whose ``build`` takes
      bespoke arguments.

    Both families therefore implement ``build``; it is kept permissive on this
    base so subclasses can override it with their own signatures.
    """

    def build(self, *args: tp.Any, **kwargs: tp.Any) -> nn.Module:
        raise NotImplementedError


#: Deprecated ``build`` keyword aliases -> their current names.  Lets pre-rename
#: scripts keep calling ``config.build(n_in_channels=..., n_times=..., sfreq=...)``
#: (with a :class:`DeprecationWarning`).  Remove once downstream callers migrate.
_DEPRECATED_BUILD_KWARGS: dict[str, str] = {
    "n_in_channels": "n_spatial_locations",
    "n_times": "n_temporal_samples",
    "sfreq": "frequency",
}

_BuildFn = tp.Callable[..., nn.Module]


def _support_deprecated_build_kwargs(build: _BuildFn) -> _BuildFn:
    """Wrap a ``build`` method so it also accepts the deprecated kwarg aliases.

    An alias is only remapped when the current name is an actual parameter of
    ``build`` (so e.g. passing a temporal size to a model that has none still
    raises, exactly as before the rename).  Signature/annotations are preserved
    via :func:`functools.wraps`, so the ``build_from_context`` injector and the
    ``test_base`` merge gate keep seeing the real parameters (use
    :func:`inspect.unwrap` to reach the undecorated function).
    """
    params = inspect.signature(build).parameters

    @functools.wraps(build)
    def wrapper(self: tp.Any, *args: tp.Any, **kwargs: tp.Any) -> nn.Module:
        for old, new in _DEPRECATED_BUILD_KWARGS.items():
            if old not in kwargs or new not in params:
                continue
            if new in kwargs:
                raise TypeError(
                    f"build() got both '{new}' and its deprecated alias '{old}'"
                )
            warnings.warn(
                f"build(): '{old}' is deprecated, use '{new}' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs[new] = kwargs.pop(old)
        return build(self, *args, **kwargs)

    return wrapper


class BaseBrainModelConfig(BaseModelConfig):
    """Base class for top-level brain models, built in one of two ways.

    * :meth:`build` -- the only method a subclass implements, and both the
      user-facing entry point (prototyping, tests, manual construction) and the
      innermost constructor.  Its parameters are named/typed like
      :class:`BrainModelBuildContext` fields so the factory can inject them;
      any renaming to the module's own argument names happens inside ``build``.
      Called directly it has no coupling to the context, so a model under
      development may declare any argument.
    * :meth:`build_from_context` -- the factory-facing contract, provided for
      free: it injects ``build``'s parameters from the context by name.
      Subclasses override it only to narrow the context type (e.g. a fit-once
      baseline reading a context subclass with extra fields).

    The ``build`` name/type contract is enforced softly (the merge-gate test in
    ``test_base.py`` plus code review, not at import time), so prototyping with
    a novel argument never raises while merging an unbacked one fails.
    """

    def __init_subclass__(cls, **kwargs: tp.Any) -> None:
        # Transparently let every brain-model ``build`` accept the deprecated
        # kwarg aliases (see :data:`_DEPRECATED_BUILD_KWARGS`).  Applied once,
        # centrally, so no per-model ``**kwargs`` shims are needed.
        super().__init_subclass__(**kwargs)
        build = cls.__dict__.get("build")
        if build is not None and getattr(build, "__wrapped__", None) is None:
            cls.build = _support_deprecated_build_kwargs(build)  # type: ignore[method-assign]

    def build_from_context(self, ctx: "BrainModelBuildContext") -> nn.Module:
        """Build a model from a fully-populated context (factory contract).

        Default: inject :meth:`build`'s declared parameters from the context by
        name.  Subclasses override this only to narrow the context type
        (e.g. a fit-once baseline reading from a context subclass).
        """
        return self.build(**inject_from_context(self.build, ctx))


#: Data-derived build inputs a braindecode model can require forwarded from the
#: context (see :attr:`BaseBrainDecodeModel.required_fields`).
RequiredBuildField = tp.Literal["ch_names", "n_times", "sfreq"]

ForwardMethod = tp.Literal["forward", "decode_frames", "forward_modalities"]

_UNSUPPORTED_CODEC_CLASSES: frozenset[str] = frozenset({"BioCodec"})
_UNSUPPORTED_CODEC_FINAL_LAYERS: frozenset[str] = frozenset({"SEANetDecoder"})


def _is_waveform_codec_cls(cls: tp.Any) -> bool:
    return isinstance(cls, type) and cls.__name__ in _UNSUPPORTED_CODEC_CLASSES


def _is_waveform_codec(model: nn.Module) -> bool:
    if type(model).__name__ in _UNSUPPORTED_CODEC_CLASSES:
        return True
    final_layer = getattr(model, "final_layer", None)
    return (
        final_layer is not None
        and type(final_layer).__name__ in _UNSUPPORTED_CODEC_FINAL_LAYERS
    )


def _extract_feature_tensor(
    out: tp.Any,
    feature_key: tp.Literal["features", "embedding", "tokens"],
) -> torch.Tensor:
    if isinstance(out, dict):
        if feature_key in out and out[feature_key] is not None:
            return tp.cast(torch.Tensor, out[feature_key])
        if "features" in out and out["features"] is not None:
            return tp.cast(torch.Tensor, out["features"])
    return tp.cast(torch.Tensor, out)


class _BraindecodeFeaturesWrapper(nn.Module):
    """Wraps a braindecode model for native feature extraction or alternate forward entrypoints."""

    def __init__(
        self,
        model: nn.Module,
        feature_key: tp.Literal["features", "embedding", "tokens"] = "features",
        forward_method: ForwardMethod = "forward",
        extract_features: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.feature_key = feature_key
        self.forward_method = forward_method
        self.extract_features = extract_features
        target_fn = getattr(model, forward_method)
        params = inspect.signature(target_fn).parameters
        self._accepts_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        self._accepted_kwargs = frozenset(params.keys())
        if self.extract_features and self.forward_method == "forward":
            final_layer = getattr(self.model, "final_layer", None)
            if isinstance(final_layer, nn.Module):
                for param in final_layer.parameters():
                    param.requires_grad_(False)

    def __getattr__(self, name: str) -> tp.Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules", {})
            if name != "model" and "model" in modules:
                return getattr(modules["model"], name)
            raise

    @property
    def mapping(self) -> dict[str, str]:
        inner = getattr(self.model, "mapping", None) or {}
        return {k: f"model.{v}" for k, v in inner.items()}

    def forward(self, x: torch.Tensor, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        if not self._accepts_var_kwargs and kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k in self._accepted_kwargs}
        if self.forward_method != "forward":
            out = getattr(self.model, self.forward_method)(x, *args, **kwargs)
        elif self.extract_features:
            # Never guard with inspect.signature(model.forward): Braindecode's
            # EEGModuleMixin.__call__ intercepts return_features=True via a
            # pre-hook on self.final_layer even when forward() omits the arg.
            out = self.model(x, *args, return_features=True, **kwargs)
        else:
            out = self.model(x, *args, **kwargs)
        return (
            _extract_feature_tensor(out, self.feature_key)
            if self.extract_features
            else out
        )


# Base class for braindecode model configs (using kwargs pattern)
class BaseBrainDecodeModel(BaseBrainModelConfig):
    """Base class for braindecode model configurations.

    Delegates directly to braindecode 2.1+'s ``EEGModuleMixin`` APIs for every
    model in ``braindecode.models``:

    * **Context forwarding** -- forwards ``ctx.chs_info`` (after optional
      ``channel_mapping`` via :func:`neuraltrain.models.common.remap_chs_info`)
      and ``ctx.frequency`` (as ``sfreq``) whenever accepted by ``__init__``
      and not pinned in ``kwargs``.
    * **Native ``adapt_input``** -- when ``channel_strategy`` or ``adapt_sfreq``
      is configured, delegates montage projection and in-model resampling to
      ``EEGModuleMixin.adapt_input(...)``.
    * **Multi-checkpoint Hub loading** -- ``pretrained_filename`` forwards
      ``filename=...`` to ``from_pretrained()``, and ``from_pretrained_converter``
      applies converters from :mod:`neuraltrain.models.pretrained_converters`.
    * **Native headless encoder mode** -- when ``n_outputs=None`` (downstream
      probing / LoRA presets) without legacy feature-return kwargs, constructs
      the model natively headless (``n_outputs=None``) and reads
      ``model(x, return_features=True)[feature_key]``.
    """

    _MODEL_CLASS: tp.ClassVar[tp.Any] = None
    _MODEL_CLASS_PATH: tp.ClassVar[str | None] = None
    required_fields: tp.ClassVar[list[RequiredBuildField]] = []
    kwargs: dict[str, tp.Any] = {}
    from_pretrained_name: str | None = None
    from_pretrained_revision: str | None = None
    pretrained_filename: str | None = None
    from_pretrained_converter: str | None = None
    channel_mapping: dict[str, str] | None = None
    channel_strategy: str | None = None
    channel_strategy_kwargs: dict[str, tp.Any] | None = None
    adapt_sfreq: bool = False
    feature_key: tp.Literal["features", "embedding", "tokens"] = "features"
    forward_method: ForwardMethod = "forward"
    spectral_norm_modules: list[str] = pydantic.Field(default_factory=list)

    @classmethod
    def _ensure_model_class(cls) -> None:
        """Resolve ``_MODEL_CLASS`` on first use.

        Called from both ``model_post_init`` and ``build`` because
        submitit deserialization on SLURM workers does not invoke
        ``model_post_init``.
        """
        if cls._MODEL_CLASS is not None:
            return
        if cls._MODEL_CLASS_PATH is None:
            raise RuntimeError(
                f"{cls.__name__} has neither `_MODEL_CLASS` nor `_MODEL_CLASS_PATH` set."
            )
        module_name, attr = cls._MODEL_CLASS_PATH.rsplit(".", 1)
        cls._MODEL_CLASS = getattr(importlib.import_module(module_name), attr)

    @classmethod
    def _init_param_names(cls) -> frozenset[str]:
        cls._ensure_model_class()
        return frozenset(inspect.signature(cls._MODEL_CLASS.__init__).parameters)

    def _map_chs_info(
        self, chs_info: list[dict[str, tp.Any]] | None
    ) -> list[dict[str, tp.Any]] | None:
        if chs_info is None or not self.channel_mapping:
            return chs_info
        from .common import remap_chs_info

        return remap_chs_info(chs_info, self.channel_mapping)

    def model_post_init(self, __context__: tp.Any) -> None:
        type(self)._ensure_model_class()
        super().model_post_init(__context__)
        params = inspect.signature(self._MODEL_CLASS.__init__).parameters
        placeholders: dict[str, tp.Any] = {
            "n_chans": 1,
            "n_times": 1,
            "n_outputs": 1,
            "sfreq": 1.0,
        }
        injected = {
            k: v
            for k, v in placeholders.items()
            if k in params and params[k].default is inspect.Parameter.empty
        }
        helpers.validate_kwargs(self._MODEL_CLASS, injected | self.kwargs)

    def _construct(self, **kwargs: tp.Any) -> nn.Module:
        """Instantiate the underlying braindecode model from raw kwargs."""
        type(self)._ensure_model_class()
        if overlap := set(self.kwargs) & set(kwargs):
            raise ValueError(
                f"Build kwargs overlap with config kwargs for keys: {overlap}."
            )
        kwargs = self.kwargs | kwargs
        if self.from_pretrained_converter is not None:
            from .pretrained_converters import load_pretrained_with_converter

            model = self._MODEL_CLASS(**kwargs)
            load_pretrained_with_converter(
                model,
                self.from_pretrained_converter,
                repo_or_path=self.from_pretrained_name,
                filename=self.pretrained_filename,
                revision=self.from_pretrained_revision,
            )
            return tp.cast(nn.Module, model)
        if self.from_pretrained_name is not None:
            repo_or_dir = self.from_pretrained_name
            p = Path(repo_or_dir)
            if p.is_file() and (p.parent / "config.json").is_file():
                repo_or_dir = str(p.parent)
                kwargs.setdefault("filename", p.name)
            if self.from_pretrained_revision is not None:
                kwargs["revision"] = self.from_pretrained_revision
            if self.pretrained_filename is not None and "filename" not in kwargs:
                kwargs["filename"] = self.pretrained_filename

            load_stats: list[tuple[int, int, list[str], list[str]]] = []
            orig_load_sd = nn.Module.load_state_dict

            def _tracked_load_sd(
                mod: nn.Module,
                state_dict: tp.Mapping[str, tp.Any],
                *lsd_args: tp.Any,
                **lsd_kwargs: tp.Any,
            ) -> tp.Any:
                own = mod.state_dict()
                res = orig_load_sd(mod, state_dict, *lsd_args, **lsd_kwargs)
                if isinstance(mod, self._MODEL_CLASS):
                    missing_k = list(getattr(res, "missing_keys", ()))
                    unexpected_k = list(getattr(res, "unexpected_keys", ()))
                    matched_k = sum(
                        1
                        for k, v in state_dict.items()
                        if k in own
                        and k not in missing_k
                        and k not in unexpected_k
                        and (
                            not isinstance(v, torch.Tensor)
                            or tuple(v.shape) == tuple(own[k].shape)
                        )
                    )
                    load_stats.append((matched_k, len(own), missing_k, unexpected_k))
                return res

            nn.Module.load_state_dict = _tracked_load_sd  # type: ignore[method-assign]
            try:
                model = self._MODEL_CLASS.from_pretrained(repo_or_dir, **kwargs)
            finally:
                nn.Module.load_state_dict = orig_load_sd  # type: ignore[method-assign]

            if isinstance(model, nn.Module):
                provenance = model.__dict__.get("_pretrained_provenance")
                if load_stats or provenance is not None:
                    total = len(model.state_dict())
                    if provenance is not None and "loaded" in provenance:
                        loaded_keys = set(provenance.get("loaded") or ())
                        matched = len(loaded_keys)
                    elif load_stats:
                        matched = sum(s[0] for s in load_stats)
                    else:
                        matched = 0
                    missing = (
                        load_stats[-1][2]
                        if load_stats
                        else [
                            k
                            for k in model.state_dict()
                            if k not in set((provenance or {}).get("loaded") or ())
                        ]
                    )
                    unexpected = load_stats[-1][3] if load_stats else []
                    LOGGER.info(
                        "Loaded %d/%d keys (missing=%d, unexpected=%d) for %s from %s",
                        matched,
                        total,
                        len(missing),
                        len(unexpected),
                        type(model).__name__,
                        self.from_pretrained_name,
                    )
                    if matched == 0:
                        raise RuntimeError(
                            f"from_pretrained({self.from_pretrained_name!r}) loaded "
                            f"0/{total} keys on {type(model).__name__}."
                        )
            return model
        if self.from_pretrained_revision is not None:
            raise ValueError("from_pretrained_revision requires from_pretrained_name.")
        if self.pretrained_filename is not None:
            raise ValueError("pretrained_filename requires from_pretrained_name.")
        return self._MODEL_CLASS(**kwargs)  # type: ignore

    def _bd_shape_kwargs(
        self,
        *,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None,
        chs_info: list[dict[str, tp.Any]] | None,
        frequency: float | None,
    ) -> dict[str, tp.Any]:
        """Map context values onto braindecode constructor kwarg names."""
        params = type(self)._init_param_names()
        mapped_chs = self._map_chs_info(chs_info)
        use_bd_from_pretrained = (
            self.from_pretrained_name is not None
            and self.from_pretrained_converter is None
        )

        bd_kwargs: dict[str, tp.Any] = {"n_chans": n_spatial_locations}
        if use_bd_from_pretrained:
            if "n_times" in self.required_fields:
                bd_kwargs["n_times"] = n_temporal_samples
        else:
            bd_kwargs["n_times"] = n_temporal_samples
        if n_outputs is not None:
            bd_kwargs["n_outputs"] = n_outputs

        defer_chs = use_bd_from_pretrained and self.channel_strategy is not None
        if "ch_names" in self.required_fields:
            assert mapped_chs is not None, (
                f"{type(self).__name__} requires channel names (ctx.ch_names), "
                "but none were provided."
            )
            if "chs_info" not in self.kwargs and not defer_chs:
                bd_kwargs["chs_info"] = mapped_chs
        elif (
            mapped_chs is not None
            and not defer_chs
            and "chs_info" in params
            and "chs_info" not in self.kwargs
        ):
            bd_kwargs["chs_info"] = mapped_chs

        defer_sfreq = use_bd_from_pretrained and self.adapt_sfreq
        if "sfreq" in self.required_fields:
            assert frequency is not None, (
                f"{type(self).__name__} requires the sampling rate "
                "(ctx.frequency), but none was provided."
            )
            if "sfreq" not in self.kwargs and not defer_sfreq:
                bd_kwargs["sfreq"] = frequency
        elif (
            frequency is not None
            and not defer_sfreq
            and "sfreq" in params
            and "sfreq" not in self.kwargs
        ):
            bd_kwargs["sfreq"] = frequency

        return bd_kwargs

    def _uses_legacy_feature_flag(self) -> bool:
        return any(
            bool(self.kwargs.get(flag))
            for flag in ("return_features", "return_encoder_output", "return_feature")
        )

    def _apply_adapt_input(
        self,
        model: nn.Module,
        chs_info: list[dict[str, tp.Any]] | None,
        frequency: float | None,
    ) -> None:
        if self.channel_strategy is None and not self.adapt_sfreq:
            return
        adapt = getattr(model, "adapt_input", None)
        if not callable(adapt):
            raise ValueError(
                f"{type(model).__name__} does not support braindecode's adapt_input()."
            )
        adapt_kwargs: dict[str, tp.Any] = {}
        if self.channel_strategy is not None:
            adapt_kwargs["channel_strategy"] = self.channel_strategy
            if self.channel_strategy_kwargs is not None:
                adapt_kwargs["channel_strategy_kwargs"] = self.channel_strategy_kwargs
            if chs_info is not None:
                adapt_kwargs["chs_info"] = chs_info
        if self.adapt_sfreq and frequency is not None:
            adapt_kwargs["sfreq"] = frequency
        if adapt_kwargs:
            adapt(**adapt_kwargs)

    def _apply_spectral_norm(self, model: nn.Module) -> None:
        if not self.spectral_norm_modules:
            return
        from torch.nn.utils import parametrize
        from torch.nn.utils.parametrizations import spectral_norm

        for pattern in self.spectral_norm_modules:
            allow_spatial = "spatial" in pattern.split(".")
            matched = 0
            for mod_name, mod in model.named_modules():
                if not mod_name:
                    continue
                if mod_name != pattern and not mod_name.endswith(f".{pattern}"):
                    continue
                if not allow_spatial and "spatial" in mod_name.split("."):
                    continue
                weight = getattr(mod, "weight", None)
                if not isinstance(weight, torch.Tensor):
                    continue
                if not parametrize.is_parametrized(mod, "weight"):
                    spectral_norm(mod)
                matched += 1
            if matched == 0:
                raise ValueError(
                    f"spectral_norm_modules entry {pattern!r} matched no weighted "
                    f"submodule in {type(model).__name__}."
                )

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        """Build the braindecode model from context-named shape parameters."""
        from braindecode.models.base import EEGModuleMixin

        mapped_chs = self._map_chs_info(chs_info)
        bd_kwargs = self._bd_shape_kwargs(
            n_spatial_locations=n_spatial_locations,
            n_temporal_samples=n_temporal_samples,
            n_outputs=n_outputs,
            chs_info=mapped_chs,
            frequency=frequency,
        )

        want_features = (
            n_outputs is None
            and not self._uses_legacy_feature_flag()
            and "n_outputs" not in self.kwargs
        )
        type(self)._ensure_model_class()
        is_eeg_mixin = isinstance(self._MODEL_CLASS, type) and issubclass(
            self._MODEL_CLASS, EEGModuleMixin
        )

        if want_features and _is_waveform_codec_cls(self._MODEL_CLASS):
            raise ValueError(
                f"{self._MODEL_CLASS.__name__} is a waveform codec; "
                "use BioCodecDownstream for downstream tasks."
            )

        use_bd_from_pretrained = (
            self.from_pretrained_name is not None
            and self.from_pretrained_converter is None
        )

        stripped_fallback = False
        if want_features and not use_bd_from_pretrained:
            if is_eeg_mixin:
                try:
                    model = self._construct(**(bd_kwargs | {"n_outputs": None}))
                except (TypeError, ValueError):
                    model = self._construct(**(bd_kwargs | {"n_outputs": 1}))
                    if not hasattr(model, "final_layer"):
                        stripped_fallback = True
            else:
                params = type(self)._init_param_names()
                extra = {"n_outputs": 1} if "n_outputs" in params else {}
                model = self._construct(**(bd_kwargs | extra))
                if isinstance(getattr(model, "final_layer", None), nn.Module):
                    model.final_layer = nn.Identity()  # type: ignore[assignment]
                    stripped_fallback = True
        else:
            model = self._construct(**bd_kwargs)

        if want_features and _is_waveform_codec(model):
            raise ValueError(
                f"{type(model).__name__} is a waveform codec; "
                "use BioCodecDownstream for downstream tasks."
            )

        self._apply_adapt_input(model, mapped_chs, frequency)
        self._apply_spectral_norm(model)

        if self.forward_method != "forward" and not callable(
            getattr(model, self.forward_method, None)
        ):
            raise ValueError(
                f"{type(model).__name__} does not define {self.forward_method}()."
            )

        if want_features and not stripped_fallback and isinstance(model, EEGModuleMixin):
            return _BraindecodeFeaturesWrapper(
                model,
                feature_key=self.feature_key,
                forward_method=self.forward_method,
                extract_features=True,
            )
        if self.forward_method != "forward":
            return _BraindecodeFeaturesWrapper(
                model,
                feature_key=self.feature_key,
                forward_method=self.forward_method,
                extract_features=False,
            )
        return model


def _register_braindecode_models() -> None:
    """Register per-model config classes for all ``nn.Module`` models in braindecode."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "Montage name 'standard_1020' is deprecated", FutureWarning
        )
        import braindecode.models
        from braindecode.models import __all__ as bd_models

    for name in bd_models:
        try:
            obj = getattr(braindecode.models, name, None)
        except Exception as exc:
            warnings.warn(f"Skipping braindecode model {name!r}: {exc}", stacklevel=2)
            continue
        if not (isinstance(obj, type) and issubclass(obj, nn.Module)):
            continue
        cls: type[BaseBrainDecodeModel] = pydantic.create_model(  # type: ignore[assignment]
            name,
            __base__=BaseBrainDecodeModel,
        )
        cls._MODEL_CLASS = obj  # type: ignore[attr-defined]
        globals()[name] = cls


try:
    _register_braindecode_models()
except ImportError:
    pass

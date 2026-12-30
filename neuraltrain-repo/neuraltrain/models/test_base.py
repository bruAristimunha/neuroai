# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import inspect
import typing as tp

import braindecode.models
import pydantic
import pytest
import torch

import neuraltrain.models  # noqa: F401  # registers every model subclass

from . import base
from .base import BaseBrainModelConfig, BrainModelBuildContext


@pytest.fixture
def fake_eeg():
    batch_size = 2
    n_channels = 4
    n_times = 1200
    meg = torch.randn(batch_size, n_channels, n_times)
    return meg


@pytest.mark.parametrize("use_default_config", [False, True])
def test_biot(fake_eeg, use_default_config):
    batch_size, n_channels, n_times = fake_eeg.shape
    n_outputs = 3
    sfreq = 200.0

    if use_default_config:
        config_kwargs = {
            "sfreq": sfreq,
        }
    else:
        config_kwargs = {
            "embed_dim": 256,
            "num_heads": 8,
            "num_layers": 4,
            "hop_length": 100,
            "return_feature": False,
            "chs_info": None,
            "input_window_seconds": int(n_times / sfreq),
        }

    BIOT = getattr(base, "BIOT")
    model = BIOT(kwargs=config_kwargs).build(
        n_spatial_locations=n_channels, n_temporal_samples=n_times, n_outputs=n_outputs
    )
    assert isinstance(model, braindecode.models.BIOT)

    out = model(fake_eeg)
    assert out.shape == (batch_size, n_outputs)


@pytest.mark.parametrize("use_default_config", [True, False])
def test_shallowconvnet(fake_eeg, use_default_config):
    batch_size, n_channels, n_times = fake_eeg.shape
    n_outputs = 3

    if use_default_config:
        config_kwargs = dict()
    else:
        config_kwargs = dict(
            n_filters_time=16,
            pool_mode="max",
            drop_prob=0.25,
        )

    with pytest.raises(pydantic.ValidationError):
        base.BaseModelConfig(name="BadName", kwargs=config_kwargs)
    with pytest.raises(ValueError):
        bad_kwargs = config_kwargs.copy()
        bad_kwargs["bad_key"] = "bad_value"
        getattr(base, "BIOT")(kwargs=bad_kwargs).build(
            n_spatial_locations=n_channels,
            n_temporal_samples=n_times,
            n_outputs=n_outputs,
        )

    ShallowFBCSPNet = getattr(base, "ShallowFBCSPNet")
    model = ShallowFBCSPNet(kwargs=config_kwargs).build(
        n_spatial_locations=n_channels, n_temporal_samples=n_times, n_outputs=n_outputs
    )
    assert isinstance(model, braindecode.models.ShallowFBCSPNet)

    out = model(fake_eeg)
    assert out.shape == (batch_size, n_outputs)


def test_from_pretrained_build(mocker):
    cfg = getattr(base, "EEGNet")(
        from_pretrained_name="org/repo", kwargs={"drop_prob": 0.5}
    )
    sentinel = mocker.MagicMock(name="pretrained_model")
    from_pretrained = mocker.patch.object(
        cfg._MODEL_CLASS, "from_pretrained", return_value=sentinel
    )
    result = cfg.build(n_spatial_locations=4, n_temporal_samples=1200, n_outputs=2)
    assert result is sentinel
    from_pretrained.assert_called_once()
    kwargs = from_pretrained.call_args[1]
    assert kwargs["drop_prob"] == 0.5 and kwargs["n_outputs"] == 2
    assert "revision" not in kwargs


def test_from_pretrained_revision(mocker):
    cfg = getattr(base, "EEGNet")(
        from_pretrained_name="org/repo", from_pretrained_revision="abc123"
    )
    from_pretrained = mocker.patch.object(cfg._MODEL_CLASS, "from_pretrained")
    cfg.build(n_spatial_locations=4, n_temporal_samples=1200, n_outputs=2)
    assert from_pretrained.call_args[1]["revision"] == "abc123"
    with pytest.raises(ValueError, match="requires from_pretrained_name"):
        getattr(base, "EEGNet")(from_pretrained_revision="abc123").build(
            n_spatial_locations=4, n_temporal_samples=1200, n_outputs=2
        )


def test_deprecated_build_kwargs_aliases(fake_eeg):
    _, n_channels, n_times = fake_eeg.shape
    cfg = getattr(base, "EEGNet")()

    with pytest.warns(DeprecationWarning, match="n_in_channels"):
        model = cfg.build(n_in_channels=n_channels, n_times=n_times, n_outputs=2)
    assert isinstance(model, torch.nn.Module)

    with pytest.raises(TypeError, match="deprecated alias"):
        cfg.build(
            n_spatial_locations=n_channels,
            n_in_channels=n_channels,
            n_temporal_samples=n_times,
            n_outputs=2,
        )


def _iter_all_subclasses(
    cls: type[BaseBrainModelConfig],
) -> tp.Iterator[type[BaseBrainModelConfig]]:
    for sub in cls.__subclasses__():
        yield sub
        yield from _iter_all_subclasses(sub)


def _context_type_map() -> dict[str, tp.Any]:
    """Name -> type of every BrainModelBuildContext field and read-only property."""
    hints = dict(tp.get_type_hints(BrainModelBuildContext))
    for name, attr in vars(BrainModelBuildContext).items():
        if isinstance(attr, property) and attr.fget is not None:
            ret = tp.get_type_hints(attr.fget).get("return")
            if ret is not None:
                hints[name] = ret
    return hints


def check_build_params_are_context_backed(package: str) -> list[str]:
    """Check the build parameters of *package*'s brain model configs; return their names."""
    allowed = _context_type_map()
    checked: list[str] = []
    for cls in set(_iter_all_subclasses(BaseBrainModelConfig)):
        # the package's own: other packages' configs (e.g. neuralbench plugins) may load too
        if not cls.__module__.startswith(f"{package}."):
            continue
        # overriding build_from_context opts out
        if cls.build_from_context is not BaseBrainModelConfig.build_from_context:
            continue
        build = cls.__dict__.get("build")
        if build is None:
            continue
        # unwrapped from the deprecated-alias decorator, so annotations resolve
        build = inspect.unwrap(build)
        checked.append(cls.__name__)
        hints = tp.get_type_hints(build)
        for name, param in inspect.signature(build).parameters.items():
            if name == "self" or param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            assert name in allowed, (
                f"{cls.__name__}.build declares '{name}', which is not a "
                f"BrainModelBuildContext field/property. Promote it to a typed "
                f"context field (and populate it in the factory) before merging, "
                f"or override build_from_context to map it yourself."
            )
            param_type = hints.get(name)
            allowed_type = allowed[name]
            assert param_type in (allowed_type, allowed_type | None), (
                f"{cls.__name__}.build param '{name}' is typed "
                f"{param_type!r}, but BrainModelBuildContext.{name} is "
                f"{allowed_type!r}. Match it exactly (optionally widened with "
                f"| None), or override build_from_context to narrow the type."
            )
    return checked


def test_build_params_are_context_backed() -> None:
    checked = check_build_params_are_context_backed("neuraltrain")
    assert "Linear" in checked, (
        f"expected Linear to be exercised by this gate; only checked {checked}"
    )


def test_braindecode_auto_forwards_chs_info_locs_sfreq_and_channel_mapping() -> None:
    captured: dict[str, tp.Any] = {}

    class _DummyBD(torch.nn.Module):
        def __init__(
            self,
            n_chans: int | None = None,
            n_times: int | None = None,
            n_outputs: int | None = 2,
            chs_info: list[dict[str, tp.Any]] | None = None,
            sfreq: float | None = None,
        ) -> None:
            super().__init__()
            captured.update(
                n_chans=n_chans,
                n_times=n_times,
                n_outputs=n_outputs,
                chs_info=chs_info,
                sfreq=sfreq,
            )
            self.final_layer = torch.nn.Linear(n_chans or 1, n_outputs or 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.final_layer(x.mean(-1))

    class _DummyBDCfg(base.BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _DummyBD

    ctx = BrainModelBuildContext(
        n_spatial_locations=2,
        n_temporal_samples=64,
        n_outputs=3,
        frequency=200.0,
        ch_names=["E1", "E2"],
        ch_locs=((0.01, 0.02, 0.03), (float("nan"), float("nan"), float("nan"))),
    )
    cfg = _DummyBDCfg(channel_mapping={"E1": "Fp1"})
    model = cfg.build_from_context(ctx)
    assert isinstance(model, _DummyBD)
    assert captured["sfreq"] == 200.0
    assert captured["chs_info"][0]["ch_name"] == "Fp1"
    assert captured["chs_info"][0]["loc"][:3] == [0.01, 0.02, 0.03]
    assert len(captured["chs_info"][0]["loc"]) == 12
    assert captured["chs_info"][1] == {"ch_name": "E2"}

    # Explicit kwargs["sfreq"] wins with no overlap error
    captured.clear()
    _DummyBDCfg(kwargs={"sfreq": 128.0}).build_from_context(ctx)
    assert captured["sfreq"] == 128.0


def test_braindecode_native_headless_features_and_adapt_input(mocker) -> None:
    # Real braindecode EEGNet built natively headless (n_outputs=None)
    ctx = BrainModelBuildContext(
        n_spatial_locations=4,
        n_temporal_samples=128,
        n_outputs=None,
        frequency=128.0,
        ch_names=["Fp1", "Fp2", "C3", "C4"],
    )
    enc_feat = getattr(base, "EEGNet")().build_from_context(ctx)
    assert isinstance(enc_feat, base._BraindecodeFeaturesWrapper)
    x = torch.randn(2, 4, 128)
    assert enc_feat(x).shape[:2] == (2, 16)

    enc_emb = getattr(base, "EEGNet")(feature_key="embedding").build_from_context(ctx)
    assert enc_emb(x).shape == (2, 16)

    # pretrained_filename forwards as filename= to from_pretrained
    cfg_fn = getattr(base, "EEGNet")(
        from_pretrained_name="org/repo", pretrained_filename="model_large.safetensors"
    )
    fp = mocker.patch.object(cfg_fn._MODEL_CLASS, "from_pretrained")
    cfg_fn.build(n_spatial_locations=4, n_temporal_samples=128, n_outputs=2)
    assert fp.call_args[1]["filename"] == "model_large.safetensors"

    # adapt_input delegates channel_strategy / adapt_sfreq cleanly to braindecode
    adapt_cfg = getattr(base, "EEGNet")(channel_strategy="nearest", adapt_sfreq=True)
    adapt_spy = mocker.patch.object(braindecode.models.EEGNet, "adapt_input")
    adapt_cfg.build_from_context(
        BrainModelBuildContext(
            n_spatial_locations=4,
            n_temporal_samples=128,
            n_outputs=2,
            frequency=256.0,
            ch_names=["Fp1", "Fp2", "C3", "C4"],
        )
    )
    adapt_spy.assert_called_once()
    call_kw = adapt_spy.call_args.kwargs
    assert call_kw["channel_strategy"] == "nearest"
    assert call_kw["sfreq"] == 256.0
    assert len(call_kw["chs_info"]) == 4


def test_register_braindecode_models_skips_non_modules() -> None:
    assert hasattr(base, "EEGNet")
    assert not hasattr(base, "build_model_config")
    assert not hasattr(base, "models_mandatory_parameters")

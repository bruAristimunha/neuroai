# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``neuraltrain.models.spd_learn`` wrappers."""

import types
import typing as tp

import torch
from torch import nn

from neuraltrain.models import green, spd_learn
from neuraltrain.models.base import BrainModelBuildContext
from neuraltrain.models.common import INVALID_POS_VALUE


def test_dynamic_registration_aliases_green_and_marks_filter_bank() -> None:
    class Green(nn.Module):
        def __init__(self, n_chans: int, n_outputs: int) -> None:
            super().__init__()
            self.fc = nn.Linear(n_chans, n_outputs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x.mean(-1))

    class TensorCSPNet(nn.Module):
        def __init__(self, n_chans: int, n_outputs: int, n_freqs: int = 1) -> None:
            super().__init__()
            self.classifier = nn.Linear(n_chans, n_outputs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.ndim == 4 and x.shape[1] == 1
            return self.classifier(x[:, 0].mean(-1))

    fake = types.SimpleNamespace(
        __all__=["Green", "TensorCSPNet", "not_a_module"],
        __filter_bank_models__=["TensorCSPNet"],
        __sequence_models__=[],
        Green=Green,
        TensorCSPNet=TensorCSPNet,
        not_a_module=lambda x: x,
    )
    ns: dict[str, tp.Any] = {}
    spd_learn._register_spd_learn_models(fake, namespace=ns)
    assert issubclass(ns["SpdLearnGreen"], spd_learn.BaseSpdLearnModel)
    assert green.Green is not ns["SpdLearnGreen"]
    assert "not_a_module" not in ns
    assert ns["TensorCSPNet"]._IS_FILTER_BANK is True

    # Plain model returns raw nn.Module without wrapper
    ctx = BrainModelBuildContext(
        n_spatial_locations=4, n_temporal_samples=16, n_outputs=2
    )
    raw = ns["SpdLearnGreen"]().build_from_context(ctx)
    assert isinstance(raw, Green)

    # Filter-bank model unsqueezes 3D -> 4D and strips classifier when n_outputs=None
    fb = ns["TensorCSPNet"]().build_from_context(ctx)
    assert isinstance(fb, spd_learn._SpdLearnForward)
    assert fb(torch.randn(2, 4, 16)).shape == (2, 2)

    enc = ns["TensorCSPNet"]().build_from_context(
        BrainModelBuildContext(
            n_spatial_locations=4, n_temporal_samples=16, n_outputs=None
        )
    )
    assert isinstance(enc.model.classifier, nn.Identity)
    assert enc(torch.randn(2, 4, 16)).shape == (2, 4)


def test_spd_learn_coords_and_forward_features_and_checkpoint() -> None:
    seen: dict[str, tp.Any] = {}

    class _DummyMendr(nn.Module):
        def __init__(self, n_outputs: int = 2, sfreq: float = 200.0) -> None:
            super().__init__()
            seen["n_outputs"] = n_outputs
            seen["sfreq"] = sfreq
            self.classifier = nn.Linear(4, n_outputs)

        def load_pretrained_encoder(self, path: str) -> None:
            seen["checkpoint"] = path

        def forward_features(
            self, x: torch.Tensor, coords: torch.Tensor | None = None
        ) -> torch.Tensor:
            seen["feat_coords"] = coords
            return x.mean(-1)

        def forward(
            self, x: torch.Tensor, coords: torch.Tensor | None = None
        ) -> torch.Tensor:
            seen["coords"] = coords
            return self.classifier(self.forward_features(x, coords=coords))

    class _DummyMendrCfg(spd_learn.BaseSpdLearnModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _DummyMendr

    ctx = BrainModelBuildContext(
        n_spatial_locations=4,
        n_temporal_samples=32,
        n_outputs=3,
        frequency=200.0,
    )
    wrapped = _DummyMendrCfg(pretrained_checkpoint="mendr.pth").build_from_context(ctx)
    assert seen["checkpoint"] == "mendr.pth"
    assert seen["sfreq"] == 200.0

    pos = torch.randn(2, 4, 3)
    assert wrapped(torch.randn(2, 4, 32), channel_positions=pos).shape == (2, 3)
    assert seen["coords"] is pos

    bad_pos = torch.full((2, 4, 3), INVALID_POS_VALUE)
    wrapped(torch.randn(2, 4, 32), channel_positions=bad_pos)
    assert seen["coords"] is None

    enc = _DummyMendrCfg().build_from_context(
        BrainModelBuildContext(
            n_spatial_locations=4,
            n_temporal_samples=32,
            n_outputs=None,
            frequency=200.0,
        )
    )
    assert enc(torch.randn(2, 4, 32), channel_positions=pos).shape == (2, 4)
    assert seen["feat_coords"] is pos

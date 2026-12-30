# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for NT-7 pluggable SSL pretraining extensions."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from neuraltrain.losses.base import BaseLoss
from neuraltrain.models.linear import Linear
from neuraltrain.pretrain.losses import (
    CausalNextCodeLoss,
    DualViewNTXentLoss,
    MoCoQueueLoss,
    SIGRegLoss,
    VICRegLoss,
)
from neuraltrain.pretrain.model import ExternalEncoderPretrainAdapter
from neuraltrain.pretrain.pl_module import LightningModule, update_ema
from neuraltrain.pretrain.utils import FeatureSpec


def test_external_encoder_pretrain_adapter() -> None:
    class _Dummy4DEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 12)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # (B, C, T) -> (B, C, 2, 12)
            return self.proj(x.unflatten(-1, (2, 8)))

    spec = FeatureSpec(kind="continuous", in_dim=1, shape=(3, 16), frequency=100.0)
    adapter = ExternalEncoderPretrainAdapter(
        _Dummy4DEncoder(),
        feature_specs={"neuro": spec},
        modality="neuro",
        encoder_dim=16,
    )
    x = torch.randn(2, 3, 16)
    tokens = adapter(x)
    assert tokens.shape == (2, 6, 16)

    encoded = adapter.encode({"neuro": x})
    assert encoded["neuro"].dims == ("batch", "token", "hidden")
    assert encoded["neuro"].tensor.shape == (2, 6, 16)

    # Also wraps BaseBrainModelConfig (with a dummy subclass returning 2D features)
    class _HeadlessLinear(Linear):
        def build(self, n_spatial_locations: int, n_outputs: int | None) -> nn.Module:
            return nn.Sequential(
                nn.Conv1d(n_spatial_locations, 6, kernel_size=4, stride=4),
            )

    cfg_adapter = ExternalEncoderPretrainAdapter(
        _HeadlessLinear(),
        feature_specs={"neuro": spec},
        modality="neuro",
        encoder_dim=8,
    )
    out = cfg_adapter(x)
    assert out.shape == (2, 6, 8)


def test_sigreg_and_vicreg_losses() -> None:
    torch.manual_seed(0)
    sigreg = BaseLoss.model_validate({"name": "SIGRegLoss", "sigreg_weight": 1.0}).build()
    assert isinstance(SIGRegLoss(), SIGRegLoss)

    iso = torch.randn(64, 8, requires_grad=True)
    collapsed = torch.zeros(64, 8) + 2.0
    assert sigreg(iso).item() < sigreg(collapsed).item()
    sigreg(iso, iso.detach() + 0.1).backward()
    assert iso.grad is not None

    vicreg = BaseLoss.model_validate({"name": "VICRegLoss"}).build()
    assert isinstance(VICRegLoss(), VICRegLoss)
    z1 = torch.randn(32, 8, requires_grad=True)
    z2 = z1.detach() + 0.05 * torch.randn(32, 8)
    l_vic = vicreg(z1, z2)
    l_collapsed = vicreg(torch.ones(32, 8), torch.ones(32, 8))
    assert l_vic < l_collapsed
    l_vic.backward()
    assert z1.grad is not None


def test_moco_queue_and_dual_view_ntxent_and_causal_next_code() -> None:
    moco = BaseLoss.model_validate(
        {"name": "MoCoQueueLoss", "queue_size": 16, "temperature": 0.07}
    ).build()
    assert isinstance(MoCoQueueLoss(), MoCoQueueLoss)
    moco.train()
    q = torch.randn(4, 12, requires_grad=True)
    k = torch.randn(4, 12, requires_grad=True)
    loss_moco = moco(q, k)
    assert moco.queue.shape == (16, 12)
    assert int(moco.queue_ptr.item()) == 4
    loss_moco.backward()
    assert q.grad is not None
    assert k.grad is None  # keys are detached

    # Eval does not advance queue
    moco.eval()
    _ = moco(q.detach(), k.detach())
    assert int(moco.queue_ptr.item()) == 4

    ntxent = BaseLoss.model_validate(
        {"name": "DualViewNTXentLoss", "temperature": 0.1}
    ).build()
    assert isinstance(DualViewNTXentLoss(), DualViewNTXentLoss)
    v1 = torch.randn(6, 10, requires_grad=True)
    v2 = v1.detach() + 0.01 * torch.randn(6, 10)
    l_nt = ntxent(v1, v2)
    l_nt.backward()
    assert v1.grad is not None

    causal = BaseLoss.model_validate(
        {"name": "CausalNextCodeLoss", "shift": True}
    ).build()
    assert isinstance(CausalNextCodeLoss(), CausalNextCodeLoss)
    logits = torch.randn(2, 5, 16, requires_grad=True)
    codes = torch.randint(0, 16, (2, 5))
    mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    l_causal = causal(logits, codes, mask=mask)
    l_causal.backward()
    assert logits.grad is not None


def test_ema_target_encoder_hook_updates_weights() -> None:
    class _StubPretrained(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(8, 8)
            self.tokenizers = nn.ModuleDict()
            self.feature_specs: dict[str, FeatureSpec] = {}
            self.config = SimpleNamespace(validation_masking={}, tokenizers={})

    model = _StubPretrained()
    pl_mod = LightningModule(
        model=model,  # type: ignore[arg-type]
        optim_config={
            "name": "LightningOptimizer",
            "optimizer": {"name": "AdamW", "lr": 1e-3},
        },  # type: ignore[arg-type]
        ema_decay=0.9,
    )
    assert pl_mod.target_encoder is not None
    assert all(not p.requires_grad for p in pl_mod.target_encoder.parameters())

    p_online = next(model.encoder.parameters())
    p_target = next(pl_mod.target_encoder.parameters())
    with torch.no_grad():
        p_online.fill_(2.0)
        p_target.fill_(0.0)

    pl_mod.on_train_batch_end(None, {}, 0)
    torch.testing.assert_close(p_target, torch.full_like(p_target, 0.2))

    # Standalone update_ema helper
    update_ema(model.encoder, pl_mod.target_encoder, decay=0.5)
    torch.testing.assert_close(p_target, torch.full_like(p_target, 1.1))

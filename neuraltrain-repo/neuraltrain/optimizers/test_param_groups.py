# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for NT-3 optimizer parameter grouping (layer decay, head LR, no-WD)."""

from __future__ import annotations

import pytest
import torch
from torch import nn, optim

from .base import AdamW, CosineAnnealingLR, LightningOptimizer


class _BackboneWithHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(8, 8)
        self.pos_embed = nn.Parameter(torch.zeros(1, 4, 8))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(8),
                        "proj": nn.Linear(8, 8),
                    }
                )
                for _ in range(3)
            ]
        )
        self.A_log = nn.Parameter(torch.zeros(8))
        self.D = nn.Parameter(torch.ones(8))
        self.decoder_bias = nn.Parameter(torch.zeros(8))
        self.multihead_attn = nn.Linear(8, 8)
        self.final_layer = nn.Linear(8, 2)
        self.frozen = nn.Parameter(torch.zeros(4), requires_grad=False)


def test_build_param_groups_layer_decay_head_multiplier_and_no_wd() -> None:
    model = _BackboneWithHead()
    cfg = LightningOptimizer(
        optimizer=AdamW(lr=1e-3, kwargs={"weight_decay": 0.05}),
        layer_decay=0.5,
        head_lr_multiplier=5.0,
        no_weight_decay_patterns=("bias", "norm", "A_log", "D", "pos_embed", "cls_token"),
    )

    built = cfg.build(model)
    assert isinstance(built, dict)
    optimizer = built["optimizer"]
    assert isinstance(optimizer, optim.AdamW)

    # Every trainable parameter is included exactly once, frozen excluded
    grouped_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    expected_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(grouped_ids) == len(expected_ids)
    assert set(grouped_ids) == set(expected_ids)
    assert id(model.frozen) not in set(grouped_ids)

    param_to_group = {id(p): g for g in optimizer.param_groups for p in g["params"]}

    # Head multiplier applied to final_layer, NOT multihead_attn
    assert param_to_group[id(model.final_layer.weight)]["lr"] == pytest.approx(5e-3)
    assert param_to_group[id(model.final_layer.bias)]["lr"] == pytest.approx(5e-3)
    assert param_to_group[id(model.final_layer.bias)]["weight_decay"] == 0.0
    assert param_to_group[id(model.final_layer.weight)]["weight_decay"] == 0.05
    assert param_to_group[id(model.multihead_attn.weight)]["lr"] < 5e-3

    # Layer decay monotonic from patch_embed (layer 0) -> blocks.0 -> blocks.1 -> blocks.2
    lr_embed = param_to_group[id(model.patch_embed.weight)]["lr"]
    lr_b0 = param_to_group[id(model.blocks[0]["proj"].weight)]["lr"]
    lr_b1 = param_to_group[id(model.blocks[1]["proj"].weight)]["lr"]
    lr_b2 = param_to_group[id(model.blocks[2]["proj"].weight)]["lr"]
    assert lr_embed < lr_b0 < lr_b1 < lr_b2
    assert lr_b1 == pytest.approx(lr_b0 * 2.0)
    assert lr_b2 == pytest.approx(lr_b1 * 2.0)

    # No-WD patterns match bias/norm/A_log/D/pos_embed/cls_token, NOT decoder_bias
    for no_wd_param in (
        model.pos_embed,
        model.cls_token,
        model.A_log,
        model.D,
        model.blocks[0]["norm"].weight,
        model.blocks[0]["proj"].bias,
    ):
        assert param_to_group[id(no_wd_param)]["weight_decay"] == 0.0
    assert param_to_group[id(model.decoder_bias)]["weight_decay"] == 0.05


def test_custom_get_num_layers_and_get_layer_id() -> None:
    class _CustomModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.ones(2, 2))
            self.w1 = nn.Parameter(torch.ones(2, 2))
            self.head = nn.Linear(2, 2)

        def get_num_layers(self) -> int:
            return 2

        def get_layer_id(self, name: str) -> int:
            return 0 if name == "w0" else 1

    model = _CustomModel()
    cfg = LightningOptimizer(
        optimizer=AdamW(lr=1e-2),
        layer_decay=0.5,
        head_lr_multiplier=2.0,
    )
    opt = cfg.build(model)["optimizer"]  # type: ignore[index]
    p2g = {id(p): g for g in opt.param_groups for p in g["params"]}
    assert p2g[id(model.w0)]["lr"] == pytest.approx(1e-2 * 0.5**2)
    assert p2g[id(model.w1)]["lr"] == pytest.approx(1e-2 * 0.5**1)
    assert p2g[id(model.head.weight)]["lr"] == pytest.approx(2e-2)


def test_backward_compatibility_with_iterable_of_tensors_and_epoch_cosine() -> None:
    model = nn.Linear(4, 2)
    cfg = LightningOptimizer(
        optimizer=AdamW(lr=1e-3),
        scheduler=CosineAnnealingLR(),
        interval="epoch",
        layer_decay=0.75,
        head_lr_multiplier=4.0,
    )
    built = cfg.build(model.parameters(), max_epochs=15)
    assert isinstance(built, dict)
    sched = built["lr_scheduler"]["scheduler"]
    assert sched.T_max == 15
    # All parameters preserved when plain Iterable[Tensor] is passed
    total_params = sum(len(g["params"]) for g in built["optimizer"].param_groups)
    assert total_params == len(list(model.parameters()))

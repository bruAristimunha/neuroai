# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for NT-5 reusable losses and EventIoUF1 metric."""

from __future__ import annotations

import pytest
import torch

from neuraltrain.losses.base import BaseLoss
from neuraltrain.losses.losses import (
    GeneralizedDiceLoss,
    MaskedBCEWithLogitsLoss,
    SubjectLevelCrossEntropyLoss,
    SupervisedContrastiveLoss,
)
from neuraltrain.metrics.base import BaseMetric
from neuraltrain.metrics.metrics import EventIoUF1


def test_generalized_dice_loss_nonnegative_and_logits() -> None:
    # SUMO-style ReLU nonnegative (B, 2, T)
    loss_fn = BaseLoss.model_validate(
        {"name": "GeneralizedDiceLoss", "input_is_logits": False}
    ).build()
    assert isinstance(loss_fn, GeneralizedDiceLoss)

    target = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 0]])
    perfect = torch.tensor(
        [
            [
                [5.0, 5.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0],
                [0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ]
    )
    wrong = perfect.flip(dims=[1]).clone().requires_grad_(True)

    assert loss_fn(perfect, target).item() < 1e-4
    bad_loss = loss_fn(wrong, target)
    assert bad_loss.item() > 0.8
    bad_loss.backward()
    assert wrong.grad is not None

    # Logits mode + single channel
    logits_loss = GeneralizedDiceLoss(input_is_logits=True)
    logits = torch.tensor(
        [[[-5.0, -5.0, 5.0, 5.0], [5.0, 5.0, -5.0, -5.0]]], requires_grad=True
    )
    assert logits_loss(logits, torch.tensor([[1, 1, 0, 0]])).item() < 0.05

    loss_1ch = GeneralizedDiceLoss(input_is_logits=True)
    out_1ch = loss_1ch(torch.tensor([[5.0, -5.0, 5.0]]), torch.tensor([[1.0, 0.0, 1.0]]))
    assert out_1ch.item() < 0.05


def test_masked_bce_with_logits_loss() -> None:
    loss_fn = BaseLoss.model_validate(
        {"name": "MaskedBCEWithLogitsLoss", "ignore_index": -1.0, "pos_weight": 2.0}
    ).build()
    assert isinstance(loss_fn, MaskedBCEWithLogitsLoss)

    preds = torch.tensor([[[2.0, -2.0, 100.0]]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, -1.0]])
    loss = loss_fn(preds, target)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor([2.0, -2.0]),
        torch.tensor([1.0, 0.0]),
        pos_weight=torch.tensor(2.0),
    )
    torch.testing.assert_close(loss, expected)

    # Also support (B, T, 1) channel-last scalar logits with (B, T) or (B, 1, T) targets
    preds_last = torch.tensor([[[2.0], [-2.0], [100.0]]], requires_grad=True)
    torch.testing.assert_close(loss_fn(preds_last, target), expected)
    torch.testing.assert_close(loss_fn(preds_last, target.unsqueeze(1)), expected)

    # All masked positions -> differentiable zero
    all_masked = loss_fn(preds, torch.full((1, 3), -1.0))
    assert all_masked.item() == 0.0
    all_masked.backward()
    assert preds.grad is not None


def test_supervised_contrastive_loss() -> None:
    loss_fn = BaseLoss.model_validate(
        {"name": "SupervisedContrastiveLoss", "temperature": 0.1}
    ).build()
    assert isinstance(loss_fn, SupervisedContrastiveLoss)

    # Well-separated clusters have lower SupCon loss than collapsed / mixed
    emb_good = torch.tensor(
        [[1.0, 0.0], [0.99, 0.05], [0.0, 1.0], [0.05, 0.99]], requires_grad=True
    )
    emb_bad = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], requires_grad=True
    )
    labels = torch.tensor([0, 0, 1, 1])
    l_good = loss_fn(emb_good, labels)
    l_bad = loss_fn(emb_bad, labels)
    assert l_good < l_bad
    l_good.backward()
    assert emb_good.grad is not None

    # All unique labels -> 0.0 without NaN
    zero_loss = loss_fn(emb_good.detach(), torch.tensor([0, 1, 2, 3]))
    assert zero_loss.item() == 0.0


def test_subject_level_cross_entropy_loss() -> None:
    loss_fn = BaseLoss.model_validate(
        {"name": "SubjectLevelCrossEntropyLoss", "alpha": 0.4, "beta": 0.6}
    ).build()
    assert isinstance(loss_fn, SubjectLevelCrossEntropyLoss)

    logits = torch.randn(4, 3, requires_grad=True)
    targets = torch.tensor([0, 0, 2, 2])
    sids = torch.tensor([10, 10, 20, 20])

    loss_with_subj = loss_fn(logits, targets, subject_ids=sids)
    loss_no_subj = loss_fn(logits, targets)
    expected_subj = 0.4 * torch.nn.functional.cross_entropy(
        logits, targets
    ) + 0.6 * torch.nn.functional.cross_entropy(
        torch.stack([logits[:2].mean(0), logits[2:].mean(0)]),
        torch.tensor([0, 2]),
    )
    torch.testing.assert_close(loss_with_subj, expected_subj)
    torch.testing.assert_close(
        loss_no_subj, torch.nn.functional.cross_entropy(logits, targets)
    )


def test_event_iou_f1_metric() -> None:
    cfg = BaseMetric.model_validate(
        {
            "name": "EventIoUF1",
            "log_name": "spindle_f1",
            "threshold": 0.5,
            "iou_thresholds": (0.2, 0.7),
            "min_samples": 2,
        }
    )
    metric = cfg.build()
    assert isinstance(metric, EventIoUF1)

    # Sample 0: true event [2, 8) (len 6), pred event [2, 6) (len 4) -> IoU = 4/6 = 0.667
    # Matches at IoU>=0.2 (TP=1, FP=0, FN=0 -> F1=1.0), misses at IoU>=0.7 (TP=0, FP=1, FN=1 -> F1=0.0)
    # Mean across (0.2, 0.7) = 0.5
    preds = torch.zeros(1, 12)
    preds[0, 2:6] = 0.9
    preds[0, 10] = 0.9  # length 1 < min_samples=2, ignored
    target = torch.zeros(1, 12)
    target[0, 2:8] = 1.0
    target[0, 9:12] = -1.0  # ignored region

    metric.update(preds, target)
    assert metric.compute().item() == pytest.approx(0.5)
    metric.reset()

    # 3D channel-major (B, 2, T) ReLU scores + flattened (B*T,)
    preds_2ch = torch.zeros(1, 2, 10)
    preds_2ch[0, 0, :] = 1.0
    preds_2ch[0, 0, 2:6] = 0.0
    preds_2ch[0, 1, 2:6] = 2.0
    target_2ch = torch.zeros(1, 10)
    target_2ch[0, 2:6] = 1.0
    metric.update(preds_2ch, target_2ch)
    assert metric.compute().item() == pytest.approx(1.0)
    metric.reset()

    metric.update(preds[0], target[0])
    assert metric.compute().item() == pytest.approx(0.5)


def test_event_iou_f1_from_logits() -> None:
    # Raw logits in [0, 1] (e.g. 0.2 -> sigmoid(0.2) ≈ 0.5498 >= 0.5, 0.0 -> 0.5)
    # With threshold=0.52, logit 0.2 becomes positive (sigmoid(0.2) >= 0.52) while
    # prob 0.2 stays negative when from_logits=False.
    logits_in_unit_range = torch.tensor([[0.0, 0.2, 0.2, 0.2, 0.0, 0.0]])
    target = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0, 0.0]])

    m_logits = BaseMetric.model_validate(
        {
            "name": "EventIoUF1",
            "log_name": "event_f1_logits",
            "threshold": 0.52,
            "iou_thresholds": (0.5,),
            "from_logits": True,
        }
    ).build()
    m_logits.update(logits_in_unit_range, target)
    assert m_logits.compute().item() == pytest.approx(1.0)

    m_probs = EventIoUF1(threshold=0.52, iou_thresholds=(0.5,), from_logits=False)
    m_probs.update(logits_in_unit_range, target)
    assert m_probs.compute().item() == pytest.approx(0.0)

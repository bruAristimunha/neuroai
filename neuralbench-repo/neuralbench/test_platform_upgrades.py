# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Zero-network unit and synthetic integration tests for NB-1, NB-2, NB-3, NB-4,
NB-6, NB-8, and NB-10 platform upgrades."""

import typing as tp
from collections.abc import Callable
from types import SimpleNamespace

import lightning.pytorch as pl
import mne
import numpy as np
import pytest
import torch
import torchmetrics
from braindecode.models.base import EEGModuleMixin
from lightning.pytorch.callbacks import StochasticWeightAveraging
from lightning.pytorch.loggers.logger import DummyLogger
from lightning.pytorch.strategies import DDPStrategy
from torch import nn

import neuralset as ns
from neuralset.dataloader import Batch
from neuralset.test_segments import _make_segments
from neuraltrain.losses import BaseLoss
from neuraltrain.losses import losses as nt_losses
from neuraltrain.metrics import metrics as nt_metrics
from neuraltrain.models.base import _BraindecodeFeaturesWrapper
from neuraltrain.optimizers import LightningOptimizer

from .data import Data, batch_extra_neuro
from .main import Experiment
from .model_factory import build_brain_model, build_dummy_batch
from .modules import DownstreamWrapper
from .pl_module import BrainModule, _unwrap_model
from .transforms import CspProjectedModel, CspSpatialProjection
from .utils import TrainerConfig


def _cpu_trainer(**kwargs: tp.Any) -> pl.Trainer:
    return pl.Trainer(
        accelerator="cpu",
        logger=DummyLogger(),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **kwargs,
    )


def _dummy_module(
    model: nn.Module,
    loss: nn.Module,
    metrics: dict[str, torchmetrics.Metric] | None = None,
    **kwargs: tp.Any,
) -> BrainModule:
    module = BrainModule(
        model=model,
        loss=loss,
        metrics=metrics or {},
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
        **kwargs,
    )
    module._trainer = tp.cast(pl.Trainer, SimpleNamespace(world_size=1))
    module.log = lambda *args, **kw: None  # type: ignore[method-assign]
    return module


# ---------------------------------------------------------------------------
# NB-1: 3D channel-major dense / seq2seq / CTC / target alignment & masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_kind", ["channel_major_onehot", "time_major_onehot", "indices"]
)
def test_nb1_3d_channel_major_cross_entropy_and_metrics(target_kind: str) -> None:
    class _SeqModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x  # (B, C=5, L=6)

    torch.manual_seed(0)
    preds = torch.randn(3, 5, 6)
    cls_idx = torch.randint(0, 5, (3, 6))
    if target_kind == "channel_major_onehot":
        target = torch.nn.functional.one_hot(cls_idx, 5).movedim(-1, 1).float()
    elif target_kind == "time_major_onehot":
        target = torch.nn.functional.one_hot(cls_idx, 5).float()
    else:
        target = cls_idx

    acc = torchmetrics.Accuracy(task="multiclass", num_classes=5)
    module = _dummy_module(
        _SeqModel(),
        nn.CrossEntropyLoss(),
        metrics={"val/acc": acc},
        ignore_first_n_steps=2,
    )
    batch = Batch(
        segments=_make_segments()[[0] * 3],
        data={
            "neuro": preds,
            "target": target,
            "subject_id": torch.zeros(3, 1, dtype=torch.long),
        },
    )
    loss, _, _ = module._run_step(batch, step_name="val", batch_idx=0)
    expected = torch.nn.functional.cross_entropy(
        preds[:, :, 2:].movedim(1, -1).reshape(-1, 5),
        cls_idx[:, 2:].reshape(-1),
    )
    torch.testing.assert_close(loss, expected)
    assert torch.isfinite(acc.compute())


def test_nb1_ctc_channel_major_transpose() -> None:
    class _CtcModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.log_softmax(dim=1)  # (B, C_vocab=4, T=10)

    preds = torch.randn(2, 4, 10)
    targets = torch.tensor([[0, 1, 3, 3], [2, 1, 0, 3]], dtype=torch.long)  # blank=3
    module = _dummy_module(_CtcModel(), nn.CTCLoss(blank=3, zero_infinity=True))
    batch = Batch(
        segments=_make_segments()[[0] * 2],
        data={
            "neuro": preds,
            "target": targets,
            "subject_id": torch.zeros(2, 1, dtype=torch.long),
        },
    )
    loss, y_pred_out, _ = module._run_step(batch, step_name="val", batch_idx=0)
    assert y_pred_out.shape == (2, 10, 4)
    assert torch.isfinite(loss)


def test_nb1_masked_bce_event_iou_and_average_precision() -> None:
    class _SegModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x  # (B, 1, T)

    logits = torch.tensor([[[4.0, 4.0, -4.0, -4.0, 4.0, -4.0]]])
    targets = torch.tensor([[1.0, 1.0, 0.0, -1.0, 1.0, 0.0]])
    ap = torchmetrics.AveragePrecision(task="binary")
    iou = nt_metrics.EventIoUF1(threshold=0.5, iou_thresholds=(0.5,))
    module = _dummy_module(
        _SegModel(),
        nt_losses.MaskedBCEWithLogitsLoss(ignore_index=-1.0),
        metrics={"test/auprc": ap, "test/event_iou_f1": iou},
    )
    batch = Batch(
        segments=_make_segments()[[0]],
        data={
            "neuro": logits,
            "target": targets,
            "subject_id": torch.zeros(1, 1, dtype=torch.long),
        },
    )
    loss, _, _ = module._run_step(batch, step_name="test", batch_idx=0)
    assert torch.isfinite(loss)
    assert ap.compute().item() == pytest.approx(1.0)
    assert iou.compute().item() == pytest.approx(1.0)


def test_nb1_generalized_dice_and_center_crop_alignment() -> None:
    class _SumoLike(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x  # (B, 2, 4) ReLU nonnegative scores

    preds = torch.tensor([[[0.1, 0.9, 0.9, 0.1], [0.9, 0.1, 0.1, 0.9]]])
    # Full target length 8 -> center_crop selects [2:6] == [0, 1, 1, 0]
    targets = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    iou = nt_metrics.EventIoUF1(threshold=0.5, iou_thresholds=(0.5,))
    module = _dummy_module(
        _SumoLike(),
        nt_losses.GeneralizedDiceLoss(input_is_logits=False),
        metrics={"test/event_iou_f1": iou},
        target_alignment="center_crop",
    )
    batch = Batch(
        segments=_make_segments()[[0]],
        data={
            "neuro": preds,
            "target": targets,
            "subject_id": torch.zeros(1, 1, dtype=torch.long),
        },
    )
    loss, _, _ = module._run_step(batch, step_name="test", batch_idx=0)
    assert torch.isfinite(loss)
    assert iou.compute().item() == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# NB-2: Generic scheduler dispatch, monitor & param groups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scheduler_cfg", "interval"),
    [
        (
            {"name": "ReduceLROnPlateau", "kwargs": {"factor": 0.5, "patience": 1}},
            "epoch",
        ),
        ({"name": "CosineAnnealingLR"}, "epoch"),
        ({"name": "StepLR", "kwargs": {"step_size": 1}}, "epoch"),
        ({"name": "WarmupStableDecay", "warmup_steps": 1, "decay_start": 2}, "step"),
    ],
)
def test_nb2_generic_scheduler_dispatch(
    scheduler_cfg: dict[str, tp.Any], interval: tp.Literal["step", "epoch"]
) -> None:
    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
            self.final_layer = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.blocks:
                x = torch.relu(b(x))
            return self.final_layer(x)

    module = BrainModule(
        model=_Net(),
        loss=nn.CrossEntropyLoss(),
        metrics={"val/acc": torchmetrics.Accuracy(task="multiclass", num_classes=2)},
        lightning_optimizer_config=LightningOptimizer.model_validate(
            {
                "optimizer": {
                    "name": "AdamW",
                    "lr": 1e-3,
                    "kwargs": {"weight_decay": 0.1},
                },
                "scheduler": scheduler_cfg,
                "interval": interval,
                "layer_decay": 0.5,
                "head_lr_multiplier": 5.0,
                "no_weight_decay_patterns": ("bias",),
            }
        ),
        monitor="val/loss",
    )
    batch = Batch(
        segments=_make_segments()[[0] * 2],
        data={
            "neuro": torch.randn(2, 4),
            "target": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "subject_id": torch.zeros(2, 1, dtype=torch.long),
        },
    )
    loader = torch.utils.data.DataLoader(tp.cast(tp.Any, [batch] * 2), batch_size=None)
    trainer = _cpu_trainer(max_epochs=2, num_sanity_val_steps=0)
    trainer.fit(module, loader, loader)
    opt = trainer.optimizers[0]
    initial_lrs = {round(g.get("initial_lr", g["lr"]), 8) for g in opt.param_groups}
    wds = {g["weight_decay"] for g in opt.param_groups}
    assert len(initial_lrs) >= 2
    assert wds == {0.0, 0.1}


# ---------------------------------------------------------------------------
# NB-3 & R2 #1: Runtime kwargs, EEGModuleMixin pre-hook, mni_coords, joint_batch_transforms
# ---------------------------------------------------------------------------


def test_nb3_r2_mixin_prehook_and_full_kwargs_forwarding() -> None:
    class _MixinNoReturnFeaturesArg(EEGModuleMixin, nn.Module):
        def __init__(self) -> None:
            super().__init__(n_chans=3, n_outputs=2, n_times=8)
            self.conv = nn.Conv1d(3, 4, kernel_size=1)
            self.final_layer = nn.Linear(4, 2)
            self.seen: dict[str, tp.Any] = {}

        # Intentionally omits `return_features` from forward signature (R2 #1)
        def forward(
            self,
            x: torch.Tensor,
            ch_mask: torch.Tensor | None = None,
            mask: torch.Tensor | None = None,
            lengths: torch.Tensor | None = None,
            subject_index: torch.Tensor | None = None,
            task_ids: torch.Tensor | None = None,
            coords: torch.Tensor | None = None,
            mni_coords: torch.Tensor | None = None,
            process_id: int | None = None,
        ) -> torch.Tensor:
            self.seen = {
                "ch_mask": ch_mask,
                "mask": mask,
                "lengths": lengths,
                "subject_index": subject_index,
                "task_ids": task_ids,
                "coords": coords,
                "mni_coords": mni_coords,
                "process_id": process_id,
            }
            feat = self.conv(x).mean(dim=-1)
            return self.final_layer(feat)

    raw_model = _MixinNoReturnFeaturesArg()
    wrapper = _BraindecodeFeaturesWrapper(raw_model, feature_key="features")
    module = _dummy_module(
        wrapper,
        nn.MSELoss(),
        pos_scale=4.348,
        mni_coord_scale=1000.0,
        process_id=7,
    )
    pos = torch.full((2, 3, 3), 0.4348)
    batch = Batch(
        segments=_make_segments()[[0] * 2],
        data={
            "neuro": torch.randn(2, 3, 8),
            "channel_positions": pos,
            "neuro.ch_mask": torch.tensor([[True, True, False], [True, True, True]]),
            "neuro.mask": torch.ones((2, 8), dtype=torch.bool),
            "neuro.lengths": torch.tensor([6, 8]),
            "subject_id": torch.tensor([[1], [2]]),
            "task_ids": torch.tensor([0, 1]),
        },
    )
    out = module.model_forward(batch)
    assert out.shape == (2, 4), "EEGModuleMixin.__call__(return_features=True) bypassed"
    assert raw_model.seen["process_id"] == 7
    torch.testing.assert_close(raw_model.seen["ch_mask"], batch.data["neuro.ch_mask"])
    torch.testing.assert_close(raw_model.seen["lengths"], batch.data["neuro.lengths"])
    torch.testing.assert_close(raw_model.seen["coords"], pos)
    # Must divide out pos_scale=4.348 before multiplying by 1000.0 -> 100.0 mm
    torch.testing.assert_close(raw_model.seen["mni_coords"], torch.full_like(pos, 100.0))

    dummy, input_name = build_dummy_batch(
        wrapper, batch, downstream_model_wrapper=None, pos_scale=4.348
    )
    assert input_name == "x"
    torch.testing.assert_close(dummy["mni_coords"], torch.full((1, 3, 3), 100.0))


def test_nb3_joint_batch_transforms_stripped_on_val_and_test(
    build_data: Callable[..., Data],
) -> None:
    loaders = build_data(
        seed=0,
        joint_batch_transforms=[
            {"name": "CutCat", "p": 1.0, "seed": 0},
            {"name": "Mixup", "p": 1.0, "seed": 0},
        ],
    ).prepare()
    assert len(loaders["train"].dataset.joint_batch_transforms) == 2  # type: ignore[attr-defined]
    assert loaders["val"].dataset.joint_batch_transforms == ()  # type: ignore[attr-defined]
    assert loaders["test"].dataset.joint_batch_transforms == ()  # type: ignore[attr-defined]
    train_batch = next(iter(loaders["train"]))
    val_batch = next(iter(loaders["val"]))
    # CutCat/Mixup turn one-hot/class targets into mixed float tensors on train
    assert train_batch.data["target"].is_floating_point()
    assert set(val_batch.data) >= {"neuro", "target"}


# ---------------------------------------------------------------------------
# NB-4: Unwrap + set_prototypes + fit_templates + spectral calibration buffers
# ---------------------------------------------------------------------------


def test_nb4_train_only_calibration_hooks_and_unwrap(
    build_data: Callable[..., Data],
) -> None:
    class _CalibratedModel(EEGModuleMixin, nn.Module):
        def __init__(self, n_chans: int, n_times: int) -> None:
            super().__init__(n_chans=n_chans, n_outputs=2, n_times=n_times)
            self.conv = nn.Conv1d(n_chans, 4, kernel_size=1)
            self.final_layer = nn.Linear(4, 2)
            self.log_spectrogram = nn.Module()
            self.log_spectrogram.register_buffer("mean", torch.zeros(1, 2))
            self.log_spectrogram.register_buffer("std", torch.ones(1, 2))
            self.log_spectrogram.forward = lambda x: x.mean(dim=-1)[:, :2]  # type: ignore[method-assign]
            self.register_buffer("spectral_mean", torch.zeros(2))
            self.register_buffer("spectral_std", torch.ones(2))
            self.register_buffer("feature_mean", torch.zeros(2))
            self.register_buffer("feature_std", torch.ones(2))
            self.proto_y_ndim: int | None = None
            self.tpl_n: int | None = None

        def compute_spectrogram(self, x: torch.Tensor) -> torch.Tensor:
            return x.mean(dim=-1)[:, :2]

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            return x.std(dim=-1)[:, :2]

        def set_prototypes(self, x: torch.Tensor, y: torch.Tensor) -> None:
            assert y.ndim == 1
            self.proto_y_ndim = y.ndim

        def fit_templates(self, x: torch.Tensor, y: torch.Tensor) -> None:
            self.tpl_n = len(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.final_layer(self.conv(x).mean(dim=-1))

    class _CalibratedConfig(ns.BaseModel):  # minimal BaseBrainModelConfig stand-in
        pass

    from neuraltrain.models.base import BaseBrainModelConfig

    class _Cfg(BaseBrainModelConfig):
        def build(
            self,
            n_spatial_locations: int,
            n_temporal_samples: int,
            n_outputs: int | None = None,
        ) -> nn.Module:
            del n_outputs
            return _BraindecodeFeaturesWrapper(
                _CalibratedModel(n_spatial_locations, n_temporal_samples)
            )

    del _CalibratedConfig
    loaders = build_data(
        seed=0,
        neuro={
            "name": "MneRaw",
            "event_types": "Eeg",
            "batch_transform": {
                "name": "BraindecodeAugmentation",
                "augmentation": "GaussianNoise",
                "kwargs": {"probability": 1.0, "std": 50.0},
            },
        },
    ).prepare()

    model, _, _, _ = build_brain_model(
        brain_model_config=_Cfg(),
        downstream_model_wrapper=DownstreamWrapper(
            aggregation="flatten", probe_config="linear"
        ),
        pretrained_weights_fname=None,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
    )
    raw = tp.cast(_CalibratedModel, _unwrap_model(model))
    assert raw.proto_y_ndim == 1
    assert raw.tpl_n == len(loaders["train"].dataset)  # type: ignore[arg-type]
    # Calibrated on unaugmented data: std should reflect raw signal, not std=50 noise
    assert torch.all(tp.cast(torch.Tensor, raw.spectral_std) < 10.0)
    assert torch.all(tp.cast(torch.Tensor, raw.feature_std) < 10.0)


# ---------------------------------------------------------------------------
# NB-6 & R2 #2: label_smoothing guard, param_regularizers, SWA, DDP, max_norm, dict aux
# ---------------------------------------------------------------------------


def test_nb6_label_smoothing_conflict_guard_and_swa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "neuralbench.main.build_brain_model", lambda **kw: (nn.Linear(2, 2), 6, 6, None)
    )
    monkeypatch.setattr(
        "neuralbench.main.compute_class_weights_from_dataset", lambda *a, **kw: ({}, None)
    )

    def _make_xp(
        loss_dict: dict[str, tp.Any], label_smoothing: float | None, use_swa: bool = False
    ) -> Experiment:
        return Experiment.model_construct(
            data=tp.cast(Data, SimpleNamespace(channel_positions=None)),
            brain_model_config=tp.cast(tp.Any, object()),
            trainer_config=TrainerConfig(monitor="val/loss"),
            loss=BaseLoss.model_validate(loss_dict),
            lightning_optimizer_config=LightningOptimizer.model_validate(
                {"optimizer": {"name": "AdamW", "lr": 1e-3}}
            ),
            metrics=[],
            compute_class_weights=False,
            label_smoothing=label_smoothing,
            use_swa=use_swa,
        )

    # No overlap when loss.kwargs already defines label_smoothing (keeps 0.2)
    xp_explicit = _make_xp(
        {"name": "CrossEntropyLoss", "kwargs": {"label_smoothing": 0.2}},
        label_smoothing=0.05,
    )
    xp_explicit.prepare_pl_module(tp.cast(tp.Any, SimpleNamespace(dataset=None)))
    assert xp_explicit._brain_module is not None
    ce_explicit = tp.cast(nn.CrossEntropyLoss, xp_explicit._brain_module.loss)
    assert ce_explicit.label_smoothing == pytest.approx(0.2)

    # Injects 0.05 when absent
    xp_inject = _make_xp({"name": "CrossEntropyLoss"}, label_smoothing=0.05, use_swa=True)
    xp_inject.prepare_pl_module(tp.cast(tp.Any, SimpleNamespace(dataset=None)))
    assert xp_inject._brain_module is not None
    ce_inject = tp.cast(nn.CrossEntropyLoss, xp_inject._brain_module.loss)
    assert ce_inject.label_smoothing == pytest.approx(0.05)

    trainer = xp_inject.setup_trainer(is_test=False)
    assert any(
        isinstance(cb, StochasticWeightAveraging)
        for cb in getattr(trainer, "callbacks", [])
    )
    test_trainer = xp_inject.setup_trainer(is_test=True)
    assert not any(
        isinstance(cb, StochasticWeightAveraging)
        for cb in getattr(test_trainer, "callbacks", [])
    )


def test_nb6_trainer_find_unused_parameters() -> None:
    cfg = TrainerConfig(find_unused_parameters=True, accelerator="cpu", devices=2)
    trainer = cfg.build(logger=False, callbacks=[])
    assert isinstance(trainer.strategy, DDPStrategy)
    assert trainer.strategy._ddp_kwargs.get("find_unused_parameters") is True
    single = cfg.build(logger=False, callbacks=[], devices=1, single_process=True)
    assert not isinstance(single.strategy, DDPStrategy)


def test_nb6_r2_max_norm_constraint_dict_aux_loss_and_param_regularizers() -> None:
    class _HTNetLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.final_layer = nn.Linear(4, 2, bias=False)
            self.edge_weight = nn.Parameter(torch.ones(3))
            self.max_norm_calls = 0
            with torch.no_grad():
                self.final_layer.weight.fill_(10.0)

        def apply_max_norm_constraints(self) -> None:
            self.max_norm_calls += 1
            with torch.no_grad():
                self.final_layer.weight.clamp_(-0.25, 0.25)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.final_layer(x)

    inner = _HTNetLike()
    wrapped = DownstreamWrapper(aggregation=None, probe_config=None).build(
        inner, {"x": torch.randn(2, 4)}, n_outputs=2
    )
    module = BrainModule(
        model=wrapped,
        loss=nn.CrossEntropyLoss(),
        metrics={},
        lightning_optimizer_config=LightningOptimizer.model_validate(
            {"optimizer": {"name": "SGD", "lr": 1e-2}}
        ),
        param_regularizers=[
            {"pattern": "final_layer.weight", "norm": 2, "weight": 0.001},
            {"pattern": "edge_weight", "norm": 1, "weight": 0.01},
        ],
    )
    batch = Batch(
        segments=_make_segments()[[0] * 2],
        data={
            "neuro": torch.randn(2, 4),
            "target": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "subject_id": torch.zeros(2, 1, dtype=torch.long),
        },
    )
    loader = torch.utils.data.DataLoader(tp.cast(tp.Any, [batch]), batch_size=None)
    trainer = _cpu_trainer(max_epochs=1, num_sanity_val_steps=0)
    trainer.fit(module, loader, loader)
    assert inner.max_norm_calls >= 1
    assert inner.final_layer.weight.abs().max().item() <= 0.25 + 1e-6

    class _GraphS4merLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {
                "logits": self.lin(x),
                "feature_smoothing": torch.tensor(0.1),
                "degree": torch.tensor(0.2),
                "sparse": torch.tensor(0.3),
                "adj": torch.eye(4),  # non-scalar matrix must NOT be summed
            }

    g_mod = _dummy_module(_GraphS4merLike(), nn.CrossEntropyLoss())
    loss, _, _ = g_mod._run_step(batch, step_name="train", batch_idx=0)
    expected_ce = torch.nn.functional.cross_entropy(
        g_mod.model_forward(batch), batch.data["target"].argmax(dim=1)
    )
    torch.testing.assert_close(loss, expected_ce + 0.6)


# ---------------------------------------------------------------------------
# NB-8: Multi-modality Data.extra_neuro & BrainModule forward_modalities / cat
# ---------------------------------------------------------------------------


def test_nb8_extra_neuro_and_forward_modalities(
    build_data: Callable[..., Data],
) -> None:
    loaders = build_data(
        seed=0,
        extra_neuro={"aux": {"name": "MneRaw", "event_types": "Eeg", "frequency": 64.0}},
    ).prepare()
    batch = next(iter(loaders["train"]))
    assert "extra_neuro_aux" in batch.data
    assert all(isinstance(v, torch.Tensor) for v in batch.data.values())
    assert set(batch_extra_neuro(batch.data)) == {"aux"}
    assert (
        batch.to("cpu").data["extra_neuro_aux"].shape[0] == batch.data["neuro"].shape[0]
    )

    class _DualModality(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.called_fm = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

        def forward_modalities(self, x: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
            self.called_fm = True
            return x.mean(dim=-1) + aux.mean(dim=-1)

    dm = _DualModality()
    m1 = _dummy_module(dm, nn.MSELoss())
    out1 = m1.model_forward(batch)
    assert dm.called_fm
    assert out1.shape == batch.data["neuro"].shape[:2]

    class _CatModality(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_ch: int | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.in_ch = x.shape[1]
            return x

    cm = _CatModality()
    m2 = _dummy_module(cm, nn.MSELoss())
    out2 = m2.model_forward(batch)
    assert (
        cm.in_ch == batch.data["neuro"].shape[1] + batch.data["extra_neuro_aux"].shape[1]
    )
    assert out2.shape[-1] == batch.data["neuro"].shape[-1]


# ---------------------------------------------------------------------------
# NB-10: Train-fold-only CspSpatialProjection -> frozen nn.Conv1d
# ---------------------------------------------------------------------------


def test_nb10_csp_spatial_projection_train_only_no_leakage(
    build_data: Callable[..., Data],
) -> None:
    loaders = build_data(
        seed=0,
        target={
            "name": "LabelEncoder",
            "event_field": "subject",
            "event_types": "Word",
            "return_one_hot": True,
        },
    ).prepare()
    val_iter_calls = 0

    class _ForbiddenValLoader:
        def __init__(self, inner: tp.Any) -> None:
            self.dataset = inner.dataset

        def __iter__(self) -> tp.Iterator[tp.Any]:
            nonlocal val_iter_calls
            val_iter_calls += 1
            raise AssertionError("CSP must never read val_loader")

    from neuraltrain.models.base import BaseBrainModelConfig

    recorded_n_spatial: list[int] = []

    class _MhaLikeConfig(BaseBrainModelConfig):
        def build(
            self, n_spatial_locations: int, n_outputs: int | None = None
        ) -> nn.Module:
            recorded_n_spatial.append(n_spatial_locations)
            return nn.Sequential(
                nn.Conv1d(n_spatial_locations, 8, kernel_size=1),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(8, n_outputs or 2),
            )

    csp_cfg = CspSpatialProjection(n_components=4)
    model, _, _, ch_names = build_brain_model(
        brain_model_config=_MhaLikeConfig(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=loaders["train"],
        val_loader=tp.cast(tp.Any, _ForbiddenValLoader(loaders["val"])),
        csp_projection=csp_cfg,
    )
    assert val_iter_calls == 0
    assert recorded_n_spatial == [4]
    assert ch_names is None
    assert isinstance(model, CspProjectedModel)
    assert not model.spatial_projection.weight.requires_grad

    # Verify numerical parity against mne.decoding.CSP.transform on full-rank EEG
    rng = np.random.default_rng(0)
    x_full = torch.from_numpy(rng.standard_normal((16, 8, 64)).astype(np.float32))
    y_full = torch.tensor([0] * 8 + [1] * 8, dtype=torch.long)
    layer = csp_cfg.fit_layer(x_full, y_full)
    csp_ref = mne.decoding.CSP(
        n_components=4, reg="ledoit_wolf", log=None, transform_into="csp_space"
    )
    with mne.utils.use_log_level("WARNING"):
        expected = csp_ref.fit_transform(
            x_full.numpy().astype(np.float64), y_full.numpy()
        )
    with torch.no_grad():
        actual = layer(x_full).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)

    # Verify spatial_projection stays frozen across optimizer steps
    w_before = model.spatial_projection.weight.clone()
    module = BrainModule(
        model=model,
        loss=nn.CrossEntropyLoss(),
        metrics={},
        lightning_optimizer_config=LightningOptimizer.model_validate(
            {"optimizer": {"name": "SGD", "lr": 1e-1}}
        ),
    )
    _cpu_trainer(max_epochs=1, num_sanity_val_steps=0).fit(
        module, loaders["train"], loaders["val"]
    )
    assert torch.equal(model.spatial_projection.weight, w_before)


def test_nb1_ctc_channel_major_blank_zero_regression() -> None:
    """CTCLoss(blank=0) under output_layout='auto' must still transpose (B, C, T) -> (B, T, C)."""

    class _ChannelMajorCTCModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # (B, C=5, T=12) channel-major log-probs
            return torch.log_softmax(torch.randn(x.shape[0], 5, 12), dim=1)

    module = _dummy_module(
        _ChannelMajorCTCModel(),
        nn.CTCLoss(blank=0, zero_infinity=True),
        output_layout="auto",
    )
    batch = Batch(
        segments=_make_segments()[[0] * 2],
        data={
            "neuro": torch.randn(2, 3, 20),
            "target": torch.tensor([[1, 2, 0, 0], [3, 4, 0, 0]]),
            "subject_id": torch.zeros(2, 1, dtype=torch.long),
        },
    )
    _, y_pred, _ = module._run_step(batch, step_name="val", batch_idx=0)
    assert y_pred.shape == (2, 12, 5)


def test_nb3_channel_subset_subsets_neuro_ch_mask_regression(
    build_data: Callable[..., Data],
) -> None:
    """ChannelSubsetDataset must subset neuro.ch_mask alongside neuro and channel_positions."""
    loaders = build_data(
        seed=0,
        neuro={
            "name": "MneRaw",
            "event_types": "Eeg",
            "channel_order": "per_recording",
        },
        channel_positions={
            "n_spatial_dims": 3,
            "unknown_recordings": True,
            "batch_transform": {"name": "ChannelSubset", "n": 2},
        },
    ).prepare()
    batch = next(iter(loaders["train"]))
    assert batch.data["neuro"].shape[1] == 2
    assert batch.data["channel_positions"].shape[1] == 2
    assert "neuro.ch_mask" in batch.data
    assert batch.data["neuro.ch_mask"].shape[1] == batch.data["neuro"].shape[1]


# ---------------------------------------------------------------------------
# Phase 2 P0 Guards: Frozen-unloaded rejection, 1-token AttentivePool rejection,
# DCRNN private _feature_mean calibration, 3D chs_info["loc"] preservation under
# min_max, SUMO 1-logit ReLU bypass, REDv2Time center crop, MaskedBCE pos_weight,
# and sleep/SSVEP task defaults
# ---------------------------------------------------------------------------


def test_p0_guards_frozen_backbone_1token_attention_dcrnn_locs_and_arousal(
    build_data: Callable[..., Data],
) -> None:
    import logging

    from neuralbench import experiment_config
    from neuralbench.modules import AttentivePool
    from neuralbench.utils import compute_class_weights_from_dataset
    from neuraltrain.models.base import BaseBrainModelConfig

    # 1. AttentivePool & DownstreamWrapper(probe_config="attention") reject <=1 token
    pool = AttentivePool(emb_dim=16, num_heads=4)
    with pytest.raises(ValueError, match="requires >1 token"):
        pool(torch.randn(2, 16))
    with pytest.raises(ValueError, match="requires >1 token"):
        pool(torch.randn(2, 1, 16))

    class _FlattenedLeadLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x.mean(dim=-1))  # 2D (B, 32) -> 1 token!

    with pytest.raises(ValueError, match="requires >1 token"):
        DownstreamWrapper(aggregation=None, probe_config="attention").build(
            _FlattenedLeadLike(), {"x": torch.randn(2, 4, 20)}, n_outputs=3
        )

    # 2. _apply_freeze(layers_to_freeze=[]) preserves already-frozen params
    class _PartiallyFrozen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(4, 8)
            self.head_dead = nn.Linear(8, 2)
            for p in self.head_dead.parameters():
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.enc(x.mean(dim=-1))

    pf_wrapped = DownstreamWrapper(
        layers_to_freeze=[], aggregation="flatten", probe_config="linear"
    ).build(_PartiallyFrozen(), {"x": torch.randn(2, 4, 16)}, n_outputs=2)
    assert all(
        not p.requires_grad for p in pf_wrapped.wrapped_model.head_dead.parameters()
    )

    # 3. Pre-flight guard rejects >50% frozen random backbone without pretrained weights
    loaders_3d = build_data(
        seed=0,
        channel_positions={"n_spatial_dims": 3, "include_ref_eeg": False},
    ).prepare()

    class _MostlyFrozenRandom(nn.Module):
        def __init__(self, n_chans: int) -> None:
            super().__init__()
            self.frozen_enc = nn.Linear(n_chans, 64)
            for p in self.frozen_enc.parameters():
                p.requires_grad_(False)
            self.head = nn.Linear(64, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.frozen_enc(x.mean(dim=-1)))

    class _FrozenRandomCfg(BaseBrainModelConfig):
        from_pretrained_name: str | None = None

        def build(self, n_spatial_locations: int) -> nn.Module:
            return _MostlyFrozenRandom(n_spatial_locations)

    with pytest.raises(ValueError, match="Refusing to train a >50% frozen"):
        build_brain_model(
            brain_model_config=_FrozenRandomCfg(),
            downstream_model_wrapper=None,
            pretrained_weights_fname=None,
            train_loader=loaders_3d["train"],
        )
    # Setting from_pretrained_name permits intentionally frozen pretrained encoders
    build_brain_model(
        brain_model_config=_FrozenRandomCfg(from_pretrained_name="org/pretrained"),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=loaders_3d["train"],
    )

    # 4. 3D chs_info["loc"] preserved under default min_max normalization + DCRNN _feature_mean calibration
    captured_chs: list[list[dict[str, tp.Any]] | None] = []

    class _DcrnnLike(nn.Module):
        frame_size = 8
        log_eps = 1e-8

        def __init__(self, n_chans: int, n_outputs: int) -> None:
            super().__init__()
            self.register_buffer("_feature_mean", torch.zeros(n_chans, 1, 1))
            self.register_buffer("_feature_std", torch.ones(n_chans, 1, 1))
            self.fc = nn.Linear(self.frame_size // 2, n_outputs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            frames = x.unfold(-1, self.frame_size, self.frame_size).float()
            amp = torch.fft.rfft(frames, dim=-1)[..., : self.frame_size // 2].abs()
            feats = torch.where(amp == 0, self.log_eps, amp).log().to(x)
            feats = (feats - self._feature_mean) / self._feature_std
            return self.fc(feats.mean(dim=(1, 2)))

    class _DcrnnLikeCfg(BaseBrainModelConfig):
        def build(
            self,
            n_spatial_locations: int,
            n_outputs: int | None = None,
            chs_info: list[dict[str, tp.Any]] | None = None,
        ) -> nn.Module:
            captured_chs.append(chs_info)
            return _DcrnnLike(n_spatial_locations, n_outputs or 2)

    assert (
        loaders_3d["train"].dataset.extractors["channel_positions"].normalize == "min_max"
    )  # type: ignore[attr-defined]
    dcrnn_built, _, _, _ = build_brain_model(
        brain_model_config=_DcrnnLikeCfg(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=loaders_3d["train"],
    )
    assert captured_chs and captured_chs[0] is not None
    assert any("loc" in ch and len(ch["loc"]) == 12 for ch in captured_chs[0])
    # batch.data["channel_positions"] remains [0, 1] min_max normalized
    b0 = next(iter(loaders_3d["train"]))
    assert float(b0.data["channel_positions"].min()) >= -0.11
    assert float(b0.data["channel_positions"].max()) <= 1.0 + 1e-5
    # DCRNN private _feature_mean / _feature_std buffers were calibrated away from (0, 1)
    dcrnn_raw = tp.cast(_DcrnnLike, _unwrap_model(dcrnn_built))
    assert not torch.allclose(
        tp.cast(torch.Tensor, dcrnn_raw._feature_mean),
        torch.zeros_like(tp.cast(torch.Tensor, dcrnn_raw._feature_mean)),
    )
    assert not torch.allclose(
        tp.cast(torch.Tensor, dcrnn_raw._feature_std),
        torch.ones_like(tp.cast(torch.Tensor, dcrnn_raw._feature_std)),
    )

    # 5. SUMO 1-logit terminal ReLU stripped for MaskedBCEWithLogitsLoss & REDv2Time center crop
    class _Sumo1Logit(nn.Module):
        def __init__(self, n_chans: int, n_outputs: int) -> None:
            super().__init__()
            self.final_layer = nn.Sequential(
                nn.Conv1d(n_chans, n_outputs, kernel_size=1),
                nn.ReLU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.final_layer(x)

    class _Sumo1Cfg(BaseBrainModelConfig):
        def build(
            self, n_spatial_locations: int, n_outputs: int | None = None
        ) -> nn.Module:
            return _Sumo1Logit(n_spatial_locations, n_outputs or 1)

    mask_loaders = build_data(
        seed=0,
        target={
            "name": "EventMaskExtractor",
            "event_types": "Word",
            "event_field": "text",
            "positive_values": ["word0"],
            "frequency": 25.0,
        },
    ).prepare()
    sumo_built, _, _, _ = build_brain_model(
        brain_model_config=_Sumo1Cfg(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=mask_loaders["train"],
        loss=BaseLoss.model_validate({"name": "MaskedBCEWithLogitsLoss"}),
        output_per_time_step=True,
    )
    assert isinstance(tp.cast(_Sumo1Logit, sumo_built).final_layer[-1], nn.Identity)

    cw_kwargs, _ = compute_class_weights_from_dataset(
        mask_loaders["train"].dataset,  # type: ignore[arg-type]
        logger=logging.getLogger(__name__),
        task="binary_mask",
    )
    assert "pos_weight" in cw_kwargs and cw_kwargs["pos_weight"] > 0.0
    built_mbce = BaseLoss.model_validate({"name": "MaskedBCEWithLogitsLoss"}).build(
        **cw_kwargs
    )
    assert isinstance(built_mbce, nt_losses.MaskedBCEWithLogitsLoss)
    assert built_mbce.pos_weight == pytest.approx(cw_kwargs["pos_weight"])

    class _RedV2Like(nn.Module):
        conv_crop = 1
        lstm_crop = 1

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :, 2:-2]  # crops 2 frames from BOTH ends (length 8 -> 4)

    red_mod = _dummy_module(_RedV2Like(), nt_losses.MaskedBCEWithLogitsLoss())
    assert red_mod._target_alignment == "center_crop"
    aligned = red_mod._align_target_time(
        torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]]), target_len=4, time_dim=1
    )
    torch.testing.assert_close(aligned, torch.tensor([[1.0, 1.0, 1.0, 1.0]]))

    # 6. Sleep seq2seq (no double-scaling) & SSVEP (250 Hz, 6-90 Hz) task defaults
    sleep_seq_cfg = experiment_config.merge_task_config("eeg", "_sleep_stage_seq2seq")
    assert sleep_seq_cfg["data"]["neuro"]["scale_factor"] == pytest.approx(1e6)
    assert sleep_seq_cfg["data"]["neuro"]["scaler"] is None
    assert sleep_seq_cfg["data"]["neuro"]["clamp"] is None

    ssvep_cfg = experiment_config.merge_task_config("eeg", "ssvep")
    assert ssvep_cfg["data"]["neuro"]["frequency"] == pytest.approx(250.0)
    assert list(ssvep_cfg["data"]["neuro"]["filter"]) == [6.0, 90.0]

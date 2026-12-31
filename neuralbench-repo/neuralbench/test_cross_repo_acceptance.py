# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Black-box cross-repo acceptance tests spanning neuralfetch, neuralset,
neuraltrain, and neuralbench (zero network access)."""

from __future__ import annotations

import inspect
import json
import subprocess
import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import mne
import numpy as np
import pandas as pd
import pytest
import torch
import torchmetrics
from braindecode.models.base import EEGModuleMixin
from lightning.pytorch.loggers.logger import DummyLogger
from torch import nn

import neuralset as ns
from neuralfetch import bids
from neuralfetch.studies import (
    nemar_studies,
    sivakumar2024emg2qwerty,
)
from neuralset.dataloader import Batch
from neuralset.events import etypes
from neuralset.events.testing.examplemultimodal import _make_fnirs
from neuralset.extractors import (
    EegBandFeatures,
    EventMaskExtractor,
    PsgExtractor,
)
from neuralset.extractors.hf import HuggingFaceMixin
from neuralset.test_segments import _make_segments
from neuraltrain.losses.losses import MaskedBCEWithLogitsLoss
from neuraltrain.metrics.metrics import EventIoUF1
from neuraltrain.models import BioCodecDownstream
from neuraltrain.models.base import BaseBrainDecodeModel, _BraindecodeFeaturesWrapper
from neuraltrain.optimizers import LightningOptimizer

from . import registry
from .data import Data
from .model_factory import build_brain_model
from .pl_module import BrainModule
from .transforms import CspProjectedModel, CspSpatialProjection

EXCLUDED_46_MODEL_STEMS = frozenset(
    {
        "adfcnn",
        "atdgnn",
        "bidann",
        "bit",
        "brainpro",
        "convdip",
        "darnet",
        "dbconformer",
        "dbpnet",
        "deepsyncnet",
        "eeg2rep",
        "erpxttn",
        "fast",
        "handdisentanglement",
        "hear",
        "kastbar",
        "lead",
        "lggnet",
        "lmdanet",
        "lobramamba",
        "lumamba",
        "maskedieegssl",
        "mdjpt",
        "mendr",
        "mhanet",
        "mindeeg",
        "mistr",
        "msgm",
        "neural2speech2",
        "neurduoeeg",
        "neuro2semantic",
        "neurogpt",
        "neurolm",
        "r2gstnn",
        "sacm",
        "seegnificant",
        "simpleb2t",
        "sleepeegnet",
        "sleepgpt",
        "slimseiz",
        "sstemotionnet",
        "ssvepdan",
        "tsmmf",
        "unidmfm",
        "unintfm",
        "vithgr",
    }
)


def _write_brainvision(vhdr: Path, names: list[str], sfreq: float = 100.0) -> None:
    vhdr.parent.mkdir(parents=True, exist_ok=True)
    stem = vhdr.stem
    channels = "".join(f"Ch{i}={n},,0.1,µV\n" for i, n in enumerate(names, 1))
    vhdr.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        f"[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n"
        f"MarkerFile={stem}.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={len(names)}\nSamplingInterval={int(1e6 / sfreq)}\n"
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n"
        f"[Channel Infos]\n{channels}",
        encoding="utf8",
    )
    vhdr.with_suffix(".vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n"
        f"[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n"
        "[Marker Infos]\nMk1=New Segment,,1,1,0\n",
        encoding="utf8",
    )
    rng = np.random.default_rng(42)
    data = rng.standard_normal((int(sfreq * 3), len(names))).astype(np.float32) * 10.0
    data.tofile(vhdr.with_suffix(".eeg"))


def _write_bids_meta(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": root.name, "BIDSVersion": "1.8.0", "DatasetType": "raw"}),
        encoding="utf8",
    )


def _cpu_trainer(max_epochs: int = 1) -> pl.Trainer:
    return pl.Trainer(
        accelerator="cpu",
        max_epochs=max_epochs,
        num_sanity_val_steps=0,
        logger=DummyLogger(),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


def test_cross_repo_shin2017_extra_neuro_cutcat_llrd_aux_max_norm(
    tmp_path: Path,
) -> None:
    """End-to-end: Shin2017SimultaneousEegFnirsA -> Data.extra_neuro + CutCat ->
    BaseBrainDecodeModel (mixin pre-hook w/o return_features in forward) +
    LightningOptimizer LLRD -> BrainModule forward_modalities + aux loss + max-norm."""
    study_root = tmp_path / "shin_study"
    bids_root = (
        study_root
        / "Shin2017SimultaneousEegFnirsA"
        / "download"
        / nemar_studies.Shin2017SimultaneousEegFnirsA.dataset_name
    )
    _write_bids_meta(bids_root)

    rng = np.random.RandomState(0)
    for idx, sub in enumerate(["01", "02", "03", "04"]):
        eeg_dir = bids_root / f"sub-{sub}" / "eeg"
        _write_brainvision(
            eeg_dir / f"sub-{sub}_task-mi_eeg.vhdr", ["C3", "C4", "Cz"], sfreq=100.0
        )
        nirs_dir = bids_root / f"sub-{sub}" / "nirs"
        nirs_dir.mkdir(parents=True, exist_ok=True)
        _make_fnirs(nirs_dir, f"sub-{sub}_task-mi_nirs.snirf", 10, 10.0, rng)
        label = "LMI" if idx % 2 == 0 else "RMI"
        pd.DataFrame(
            [
                {"onset": 0.2, "duration": 0.5, "trial_type": label},
                {
                    "onset": 1.2,
                    "duration": 0.5,
                    "trial_type": "RMI" if idx % 2 == 0 else "LMI",
                },
            ]
        ).to_csv(eeg_dir / f"sub-{sub}_task-mi_events.tsv", sep="\t", index=False)

    data = Data.model_validate(
        {
            "study": {
                "source": {
                    "name": "Shin2017SimultaneousEegFnirsA",
                    "path": str(study_root),
                },
                "split": {
                    "name": "SklearnSplit",
                    "split_by": "subject",
                    "valid_split_ratio": 0.25,
                    "test_split_ratio": 0.25,
                    "valid_random_state": 0,
                    "test_random_state": 0,
                },
            },
            "neuro": {"name": "EegExtractor", "event_types": "Eeg", "frequency": 100.0},
            "extra_neuro": {
                "fnirs": {
                    "name": "PairedFnirsExtractor",
                    "event_types": "Fnirs",
                    "frequency": 10.0,
                    "compute_optical_density": False,
                    "compute_heamo_response": False,
                }
            },
            "target": {
                "name": "LabelEncoder",
                "event_types": "Stimulus",
                "event_field": "description",
                "return_one_hot": True,
                "aggregation": "trigger",
            },
            "trigger_event_type": "Stimulus",
            "start": 0.0,
            "duration": 0.5,
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "joint_batch_transforms": [{"name": "CutCat", "p": 1.0, "seed": 0}],
        }
    )
    loaders = data.prepare()
    train_batch = next(iter(loaders["train"]))
    val_batch = next(iter(loaders["val"]))
    assert "extra_neuro_fnirs" in train_batch.data
    assert train_batch.data["target"].is_floating_point()
    assert loaders["val"].dataset.joint_batch_transforms == ()  # type: ignore[attr-defined]
    assert loaders["test"].dataset.joint_batch_transforms == ()  # type: ignore[attr-defined]
    assert "extra_neuro_fnirs" in val_batch.data

    n_fnirs_ch = train_batch.data["extra_neuro_fnirs"].shape[1]

    class _DualModalityMixin(EEGModuleMixin, nn.Module):
        def __init__(
            self, n_chans: int = 3, n_times: int = 50, n_outputs: int | None = 2
        ) -> None:
            super().__init__(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs)
            self.blocks = nn.ModuleList([nn.Conv1d(n_chans, 4, 1), nn.Conv1d(4, 4, 1)])
            self.fnirs_proj = nn.Linear(n_fnirs_ch, 4)
            self.final_layer = nn.Linear(4, n_outputs or 2)
            self.max_norm_calls = 0
            with torch.no_grad():
                self.final_layer.weight.fill_(2.0)

        def apply_max_norm_constraints(self) -> None:
            self.max_norm_calls += 1
            with torch.no_grad():
                self.final_layer.weight.clamp_(-0.25, 0.25)

        def forward_modalities(
            self, eeg: torch.Tensor, fnirs: torch.Tensor
        ) -> dict[str, torch.Tensor]:
            h = torch.relu(self.blocks[0](eeg))
            h = torch.relu(self.blocks[1](h)).mean(dim=-1)
            f = self.fnirs_proj(fnirs.mean(dim=-1))
            logits = self.final_layer(h + f)
            return {"logits": logits, "graph_loss": torch.tensor(0.05)}

        # Intentionally omits `return_features` (R2 #1)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.blocks[0](x))
            h = torch.relu(self.blocks[1](h)).mean(dim=-1)
            return self.final_layer(h)

    assert (
        "return_features" not in inspect.signature(_DualModalityMixin.forward).parameters
    )

    class _AcceptanceDualModalityCfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _DualModalityMixin

    feat_model = _AcceptanceDualModalityCfg().build(
        n_spatial_locations=3, n_temporal_samples=50, n_outputs=None
    )
    assert isinstance(feat_model, _BraindecodeFeaturesWrapper)
    feat_out = feat_model(train_batch.data["neuro"])
    assert feat_out.shape == (train_batch.data["neuro"].shape[0], 4)

    supervised_model = _AcceptanceDualModalityCfg().build(
        n_spatial_locations=3, n_temporal_samples=50, n_outputs=2
    )
    opt_cfg = LightningOptimizer.model_validate(
        {
            "optimizer": {"name": "AdamW", "lr": 1e-3, "kwargs": {"weight_decay": 0.1}},
            "scheduler": {"name": "CosineAnnealingLR"},
            "interval": "epoch",
            "layer_decay": 0.5,
            "head_lr_multiplier": 4.0,
            "no_weight_decay_patterns": ("bias",),
        }
    )
    module = BrainModule(
        model=supervised_model,
        loss=nn.CrossEntropyLoss(),
        metrics={"val/acc": torchmetrics.Accuracy(task="multiclass", num_classes=2)},
        lightning_optimizer_config=opt_cfg,
    )
    trainer = _cpu_trainer(max_epochs=1)
    trainer.fit(module, loaders["train"], loaders["val"])

    sup_raw = tp.cast(_DualModalityMixin, supervised_model)
    assert sup_raw.max_norm_calls >= 1
    assert sup_raw.final_layer.weight.abs().max().item() <= 0.25 + 1e-6
    lrs = {
        round(g.get("initial_lr", g["lr"]), 8) for g in trainer.optimizers[0].param_groups
    }
    assert len(lrs) >= 2


def test_cross_repo_jiang2021hyser_bidsemg_chmask_csp_and_psg_dense_ctc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: Jiang2021Hyser (bids.BidsEmg, no sivakumar2024emg2qwerty collision) ->
    EmgExtractor (per_recording + ch_mask) + CspSpatialProjection (train-only) ->
    PsgExtractor + EegBandFeatures + EventMaskExtractor -> MaskedBCEWithLogitsLoss +
    EventIoUF1 + BrainModule 3D dense/CTC + BioCodecDownstream."""
    # R2 #4: BidsEmg namespace isolation
    assert etypes.Event._CLASSES["BidsEmg"] is sivakumar2024emg2qwerty.BidsEmg
    assert issubclass(nemar_studies.Jiang2021Hyser, bids.BidsEmg)
    assert "BidsEmg" not in ns.Study.catalog()

    emg_study_root = tmp_path / "hyser_study"
    emg_bids = (
        emg_study_root
        / "Jiang2021Hyser"
        / "download"
        / nemar_studies.Jiang2021Hyser.dataset_name
    )
    _write_bids_meta(emg_bids)
    for sub, chs in [
        ("01", ["EMG1", "EMG2", "EMG3"]),
        ("02", ["EMG1", "EMG2"]),
        ("03", ["EMG1", "EMG2", "EMG3"]),
        ("04", ["EMG1", "EMG2"]),
    ]:
        emg_dir = emg_bids / f"sub-{sub}" / "emg"
        _write_brainvision(
            emg_dir / f"sub-{sub}_task-gestures_emg.vhdr", chs, sfreq=100.0
        )
        pd.DataFrame(
            [
                {"onset": 0.2, "duration": 0.5, "trial_type": "fist", "code": 0},
                {"onset": 1.2, "duration": 0.5, "trial_type": "open", "code": 1},
            ]
        ).to_csv(emg_dir / f"sub-{sub}_task-gestures_events.tsv", sep="\t", index=False)

    emg_data = Data.model_validate(
        {
            "study": {
                "source": {"name": "Jiang2021Hyser", "path": str(emg_study_root)},
                "split": {
                    "name": "SklearnSplit",
                    "split_by": "subject",
                    "valid_split_ratio": 0.25,
                    "test_split_ratio": 0.25,
                    "valid_random_state": 0,
                    "test_random_state": 0,
                },
            },
            "neuro": {
                "name": "EmgExtractor",
                "event_types": "Emg",
                "frequency": 100.0,
                "channel_order": "per_recording",
            },
            "target": {
                "name": "LabelEncoder",
                "event_types": "Action",
                "event_field": "code",
                "return_one_hot": True,
                "aggregation": "trigger",
            },
            "trigger_event_type": "Action",
            "start": 0.0,
            "duration": 0.4,
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
        }
    )
    emg_loaders = emg_data.prepare()
    emg_batch = next(iter(emg_loaders["train"]))
    assert "neuro.ch_mask" in emg_batch.data
    assert emg_batch.data["neuro.ch_mask"].dtype == torch.bool

    class _ForbiddenValLoader:
        def __init__(self, inner: tp.Any) -> None:
            self.dataset = inner.dataset

        def __iter__(self) -> tp.Iterator[tp.Any]:
            raise AssertionError("CSP must never access val_loader")

    from neuraltrain.models.base import BaseBrainModelConfig

    class _AcceptanceEmgHeadCfg(BaseBrainModelConfig):
        def build(
            self, n_spatial_locations: int, n_outputs: int | None = None
        ) -> nn.Module:
            return nn.Sequential(
                nn.Conv1d(n_spatial_locations, 4, kernel_size=1),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(4, n_outputs or 2),
            )

    csp_model, _, _, _ = build_brain_model(
        brain_model_config=_AcceptanceEmgHeadCfg(),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        train_loader=emg_loaders["train"],
        val_loader=tp.cast(tp.Any, _ForbiddenValLoader(emg_loaders["val"])),
        csp_projection=CspSpatialProjection(n_components=2),
    )
    assert isinstance(csp_model, CspProjectedModel)
    assert not csp_model.spatial_projection.weight.requires_grad

    # PsgExtractor + EegBandFeatures + EventMaskExtractor + MaskedBCEWithLogitsLoss + EventIoUF1 + 3D dense/CTC
    info = mne.create_info(
        ["C3", "EOG1", "EMG1"], sfreq=100.0, ch_types=["eeg", "eog", "emg"]
    )
    raw = mne.io.RawArray(
        np.random.default_rng(1).standard_normal((3, 500)) * 1e-5, info, verbose="ERROR"
    )
    fif_path = tmp_path / "psg_raw.fif"
    raw.save(fif_path, overwrite=True, verbose="ERROR")
    psg_events = pd.DataFrame(
        [
            {
                "type": "Eeg",
                "start": 0.0,
                "duration": 5.0,
                "timeline": "tl0",
                "subject": "s0",
                "filepath": str(fif_path),
            },
            {
                "type": "Stimulus",
                "start": 0.2,
                "duration": 0.5,
                "timeline": "tl0",
                "label": "arousal",
            },
            {
                "type": "Stimulus",
                "start": 1.0,
                "duration": 0.4,
                "timeline": "tl0",
                "label": "noise",
            },
        ]
    )
    psg_ext = PsgExtractor(
        event_types="Eeg",
        frequency=100.0,
        filter={"eeg": (1.0, 40.0), "eog": (1.0, 20.0), "emg": (10.0, None)},
    )
    psg_ext.prepare(psg_events)
    psg_tensor = psg_ext(psg_events, start=0.0, duration=1.5)
    assert psg_tensor.shape[0] == 3

    band_ext = EegBandFeatures(
        event_types="Eeg", frequency=100.0, window_duration=1.0, window_stride=1.0
    )
    band_ext.prepare(psg_events)
    band_feat = band_ext(psg_events, start=0.0, duration=1.0)
    assert band_feat.shape == (1, 5)  # 1 EEG channel * 5 bands

    mask_ext = EventMaskExtractor(
        event_types="Stimulus",
        event_field="label",
        positive_values=("arousal",),
        ignore_values=("noise",),
        frequency=100.0,
        output_frequency=10.0,
        unscored_value=-1.0,
    )
    mask_ext.prepare(psg_events)
    dense_target = mask_ext(psg_events, start=0.0, duration=1.5)
    assert dense_target.shape == (1, 15)

    # BrainModule 3D dense MaskedBCEWithLogitsLoss + EventIoUF1
    class _SegNet(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x  # (B, 1, T)

    iou = EventIoUF1(threshold=0.5, iou_thresholds=(0.5,))
    seg_mod = BrainModule(
        model=_SegNet(),
        loss=MaskedBCEWithLogitsLoss(ignore_index=-1.0),
        metrics={"test/event_iou_f1": iou},
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
    )
    seg_mod._trainer = tp.cast(pl.Trainer, type("_T", (), {"world_size": 1})())
    seg_mod.log = lambda *a, **kw: None  # type: ignore[method-assign]
    seg_logits = torch.where(dense_target == 1.0, 5.0, -5.0).unsqueeze(0)
    seg_loss, _, _ = seg_mod._run_step(
        Batch(
            segments=_make_segments()[[0]],
            data={
                "neuro": seg_logits,
                "target": dense_target,
                "subject_id": torch.zeros(1, 1, dtype=torch.long),
            },
        ),
        step_name="test",
        batch_idx=0,
    )
    assert torch.isfinite(seg_loss)
    assert iou.compute().item() == pytest.approx(1.0)

    # BrainModule 3D CTC auto-transpose (B, C_vocab, T) -> (B, T, C_vocab)
    class _CtcNet(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.log_softmax(dim=1)

    ctc_mod = BrainModule(
        model=_CtcNet(),
        loss=nn.CTCLoss(blank=3, zero_infinity=True),
        metrics={},
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
    )
    ctc_mod._trainer = tp.cast(pl.Trainer, type("_T", (), {"world_size": 1})())
    ctc_mod.log = lambda *a, **kw: None  # type: ignore[method-assign]
    ctc_loss, ctc_pred, _ = ctc_mod._run_step(
        Batch(
            segments=_make_segments()[[0] * 2],
            data={
                "neuro": torch.randn(2, 4, 10),
                "target": torch.tensor([[0, 1, 3, 3], [2, 1, 0, 3]], dtype=torch.long),
                "subject_id": torch.zeros(2, 1, dtype=torch.long),
            },
        ),
        step_name="val",
        batch_idx=0,
    )
    assert ctc_pred.shape == (2, 10, 4)
    assert torch.isfinite(ctc_loss)

    # BioCodecDownstream over mocked BioCodec
    import braindecode.models as bdm

    class _FakeQ(nn.Module):
        dim = 16

        def decode(self, codes: torch.Tensor) -> torch.Tensor:
            return torch.randn(codes.shape[0], codes.shape[1], codes.shape[2], self.dim)

    class _FakeBioCodec(nn.Module):
        def __init__(
            self, n_chans: int = 2, n_times: int = 100, sfreq: float = 100.0
        ) -> None:
            super().__init__()
            self.quantizer = _FakeQ()
            self.p = nn.Parameter(torch.zeros(1))

        def tokenize(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], x.shape[1], 4, dtype=torch.long)

    monkeypatch.setattr(bdm, "BioCodec", _FakeBioCodec, raising=False)
    bc_ckpt = tmp_path / "biocodec_dummy.pt"
    torch.save({"state_dict": {"p": torch.ones(1)}}, bc_ckpt)
    with HuggingFaceMixin.no_snapshot_download():
        bc_cfg = BioCodecDownstream.model_validate(
            {
                "d_model": 16,
                "n_heads": 2,
                "pretrained_checkpoint": str(bc_ckpt),
            }
        )
        bc_model = bc_cfg.build(
            n_spatial_locations=2, n_temporal_samples=100, n_outputs=3, frequency=100.0
        )
        assert bc_model(torch.randn(2, 2, 100)).shape == (2, 3)


def test_r1_boundaries_branch_excluded_yamls_and_neuroshield_absent() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    res = subprocess.run(
        ["git", "rev-parse", "models/add-braindecode-46-configs"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "d80902848a363e6aa57d7ed46252d7a7e8d50feb"

    model_stems = {p.stem for p in registry.MODELS_DIR.glob("*.yaml")}
    assert not (model_stems & EXCLUDED_46_MODEL_STEMS)
    assert not (set(registry.ALL_MODELS) & EXCLUDED_46_MODEL_STEMS)

    forbidden = ("NeuroShield" + "FM").lower()
    assert not any(forbidden in k.lower() for k in ns.Study.catalog())
    for pkg_dir in (
        "neuralfetch-repo",
        "neuralset-repo",
        "neuraltrain-repo",
        "neuralbench-repo",
    ):
        for path in (repo_root / pkg_dir).rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".yaml", ".yml", ".json"}:
                continue
            if path.name.startswith("test_"):
                continue
            assert (
                forbidden not in path.read_text(encoding="utf8", errors="ignore").lower()
            ), f"Forbidden excluded model reference in {path}"

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for NB-5, NB-7, and NB-9 tasks, defaults, non-46 model YAMLs, and registry sync."""

from __future__ import annotations

import typing as tp
from pathlib import Path

import pandas as pd
import pydantic
import pytest
import torch
from exca import ConfDict
from torch import nn

from neuralbench import experiment_config, registry
from neuralbench.aggregator import BenchmarkAggregator
from neuralbench.data import Data
from neuralbench.main import Experiment
from neuralbench.plots import _constants
from neuralset.extractors.base import EventMaskExtractor
from neuralset.extractors.hf import HuggingFaceMixin
from neuralset.extractors.neuro import EegExtractor, PsgExtractor
from neuralset.extractors.text import HuggingFaceWord
from neuraltrain.losses import BaseLoss
from neuraltrain.losses import losses as nt_losses
from neuraltrain.metrics import BaseMetric
from neuraltrain.metrics import metrics as nt_metrics
from neuraltrain.models import biocodec_downstream
from neuraltrain.models.base import BaseBrainDecodeModel, BaseModelConfig

# Exact 46 paper-experiment YAML stems excluded from neuralbench/models/ (R1)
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

NON_46_MODEL_YAMLS = (
    "physiowave",
    "singlem",
    "nsp",
    "cambrain",
    "cocot_eeg",
    "biocodec",
    "mindeeg_pretrained",
)


@pytest.fixture(autouse=True)
def _no_hf_snapshot_download() -> tp.Iterator[None]:
    with HuggingFaceMixin.no_snapshot_download():
        yield


def test_r1_excluded_46_models_and_neuroshield_absent() -> None:
    model_stems = {p.stem for p in registry.MODELS_DIR.glob("*.yaml")}
    overlap = model_stems & EXCLUDED_46_MODEL_STEMS
    assert not overlap, f"Excluded 46 YAML stems found in models/: {sorted(overlap)}"
    assert not (set(registry.ALL_MODELS) & EXCLUDED_46_MODEL_STEMS)
    assert set(NON_46_MODEL_YAMLS) <= model_stems

    forbidden = "NeuroShield" + "FM"
    nb_root = Path(registry.__file__).parent
    for path in nb_root.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".yaml", ".yml", ".json"}:
            continue
        if path.name.startswith("test_") and path.suffix == ".py":
            continue
        text = path.read_text(encoding="utf8", errors="ignore")
        assert forbidden.lower() not in text.lower(), f"Found {forbidden} in {path}"


def test_eeg_defaults_keep_min_max_normalization() -> None:
    eeg_defaults = registry.load_default_config("eeg")
    assert "normalize" not in eeg_defaults["data"]["channel_positions"]
    data = Data.model_validate(
        {
            "study": {"name": "Test2024Eeg", "path": "/tmp"},
            "target": {
                "name": "LabelEncoder",
                "event_types": "Word",
                "event_field": "text",
            },
            "trigger_event_type": "Word",
            **{
                k: v
                for k, v in eeg_defaults["data"].items()
                if k in {"neuro", "channel_positions"}
            },
        }
    )
    assert data.channel_positions is not None
    assert data.channel_positions.normalize == "min_max"


def test_registry_and_constants_synced_for_new_losses_tasks_and_devices() -> None:
    mapping = BenchmarkAggregator.model_fields["loss_to_metric_mapping"].default
    for loss_name in (
        "MaskedBCEWithLogitsLoss",
        "GeneralizedDiceLoss",
        "SigLipLoss",
        "SubjectLevelCrossEntropyLoss",
        "SupervisedContrastiveLoss",
    ):
        assert loss_name in mapping, f"{loss_name} missing from loss_to_metric_mapping"
        metric = mapping[loss_name]
        assert metric in _constants.METRIC_HIGHER_IS_BETTER
        assert metric in _constants.METRIC_PERFECT_SCORE
        assert metric in _constants.METRIC_DISPLAY_NAMES

    assert {"psg", "spikes"} <= set(registry.ALL_DEVICES)
    assert "sleep_arousal_seg" in registry.TASKS["psg"]
    assert {"kinematics", "phoneme_ctc"} <= set(registry.TASKS["spikes"])
    assert "gesture" in registry.TASKS["emg"]
    assert {
        "_sleep_stage_seq2seq",
        "_sleep_stage_last10",
        "_sleep_stage_center5",
        "_tdbrain",
    } <= set(registry.UNVALIDATED_TASKS["eeg"])

    categories = _constants.task_to_category()
    for task_name in (
        "gesture",
        "kinematics",
        "phoneme_ctc",
        "_tdbrain",
        "sleep_arousal_seg",
        "_sleep_stage_seq2seq",
        "_sleep_stage_last10",
        "_sleep_stage_center5",
    ):
        assert task_name in categories, f"{task_name} missing from TASK_CATEGORIES"

    assert registry.feature_based_baseline("sleep_arousal_seg", "psg") == "cov_ts_lr"
    assert registry.feature_based_baseline("kinematics", "spikes") == (
        "channel_mean_ridge"
    )
    assert registry.feature_based_baseline("gesture", "emg") == "cov_ts_lr"


def test_psg_defaults_build_psg_extractor() -> None:
    cfg = registry.load_default_config("psg")
    neuro_cfg = dict(cfg["data"]["neuro"])
    assert neuro_cfg.pop("name") == "PsgExtractor"
    ext = PsgExtractor(**neuro_cfg)
    assert ext.picks == ("eeg", "eog", "emg", "ecg", "misc")
    assert ext.filter == {
        "eeg": (0.3, 40.0),
        "eog": (0.3, 23.0),
        "emg": (10.0, None),
    }
    assert cfg["data"]["channel_positions"]["unknown_recordings"] is True
    assert cfg["data"]["channel_positions"]["zero_unknown"] is True


@pytest.mark.parametrize(
    ("device", "task", "dataset"),
    [
        ("eeg", "_sleep_stage_seq2seq", None),
        ("eeg", "_sleep_stage_last10", None),
        ("eeg", "_sleep_stage_center5", None),
        ("eeg", "_tdbrain", None),
        ("emg", "gesture", None),
        ("emg", "gesture", "malesevic2021hdsemg"),
        ("spikes", "kinematics", None),
        ("spikes", "phoneme_ctc", None),
        ("meg", "word", "siglip_t5"),
        ("psg", "sleep_arousal_seg", None),
    ],
)
def test_new_task_configs_merge_and_validate(
    device: str, task: str, dataset: str | None
) -> None:
    cfg = experiment_config.merge_task_config(device, task, dataset)
    extra = (
        set(cfg) - set(Experiment.model_fields) - {"available_spaces", "default_space"}
    )
    assert not extra, f"{device}/{task} ({dataset}): unknown Experiment fields {extra}"

    loss_obj = pydantic.TypeAdapter(BaseLoss).validate_python(dict(cfg["loss"])).build()
    assert isinstance(loss_obj, nn.Module)

    for metric_cfg in cfg["metrics"]:
        metric_obj = pydantic.TypeAdapter(BaseMetric).validate_python(dict(metric_cfg))
        metric_obj.build()

    data_cfg = dict(cfg["data"])
    source_name = data_cfg["study"]["source"]["name"]
    if not experiment_config._study_defined(source_name):
        # Private/unreleased study (e.g. Armeni2022Ten on meg/word); validate target
        # and Data with a registered study while preserving all extractor configs.
        data_cfg["study"] = {
            "source": {
                "name": "Test2024Eeg",
                "path": data_cfg["study"]["source"]["path"],
            }
        }
    data = Data(**data_cfg)
    assert data.neuro is not None
    assert data.target is not None


def test_siglip_t5_and_sleep_arousal_seg_details() -> None:
    siglip_cfg = experiment_config.merge_task_config("meg", "word", "siglip_t5")
    siglip_target_cfg = dict(siglip_cfg["data"]["target"])
    siglip_target_cfg.pop("name", None)
    siglip_target = HuggingFaceWord(**siglip_target_cfg)
    assert siglip_target.model_name == "google-t5/t5-large"
    assert siglip_target.layers == pytest.approx(0.5)
    assert siglip_cfg["brain_model_output_size"] == 1024
    loss_siglip = (
        pydantic.TypeAdapter(BaseLoss).validate_python(dict(siglip_cfg["loss"])).build()
    )
    assert isinstance(loss_siglip, nt_losses.SigLipLoss)

    psg_cfg = experiment_config.merge_task_config("psg", "sleep_arousal_seg")
    data_psg = Data(**psg_cfg["data"])
    assert isinstance(data_psg.neuro, PsgExtractor)
    assert isinstance(data_psg.target, EventMaskExtractor)
    assert data_psg.target.unscored_value == -1.0
    assert data_psg.target.ignore_values == ("noise",)
    loss_psg = (
        pydantic.TypeAdapter(BaseLoss).validate_python(dict(psg_cfg["loss"])).build()
    )
    assert isinstance(loss_psg, nt_losses.MaskedBCEWithLogitsLoss)
    built_metrics = [
        pydantic.TypeAdapter(BaseMetric).validate_python(dict(m)).build()
        for m in psg_cfg["metrics"]
    ]
    assert any(isinstance(m, nt_metrics.EventIoUF1) for m in built_metrics)


def test_sleep_sequence_targets_extract_expected_shapes() -> None:
    stages = ["W", "N1", "N2", "N3", "R"] * 4  # 20 epochs = 600 s
    events = pd.DataFrame(
        [
            {
                "type": "Eeg",
                "start": 0.0,
                "duration": 600.0,
                "subject": "s1",
                "timeline": "t1",
                "filepath": "/tmp/dummy.edf",
            },
            *[
                {
                    "type": "SleepStage",
                    "start": float(i * 30),
                    "duration": 30.0,
                    "stage": s,
                    "timeline": "t1",
                }
                for i, s in enumerate(stages)
            ],
        ]
    )

    seq_cfg = experiment_config.merge_task_config("eeg", "_sleep_stage_seq2seq")
    seq_target = Data(**seq_cfg["data"]).target
    seq_target.prepare(events)
    out_seq = seq_target(events, start=0.0, duration=600.0)
    assert out_seq.shape == (5, 20)
    assert torch.equal(out_seq.sum(dim=0), torch.ones(20, dtype=out_seq.dtype))

    last_cfg = experiment_config.merge_task_config("eeg", "_sleep_stage_last10")
    last_target = Data(**last_cfg["data"]).target
    last_target.prepare(events)
    out_last = last_target(events, start=0.0, duration=300.0)
    # 10th epoch (index 9) is "R", sorted class index 3 among [N1, N2, N3, R, W]
    assert out_last.shape == (5,)
    assert int(out_last.argmax()) == 3

    center_cfg = experiment_config.merge_task_config("eeg", "_sleep_stage_center5")
    center_target = Data(**center_cfg["data"]).target
    center_target.prepare(events)
    out_center = center_target(events, start=0.0, duration=150.0)
    # 3rd epoch (index 2 of 0..4) is "N2", sorted class index 1
    assert out_center.shape == (5,)
    assert int(out_center.argmax()) == 1


@pytest.mark.parametrize("model_name", NON_46_MODEL_YAMLS)
def test_non_46_model_yamls_merge_with_eeg_task(model_name: str) -> None:
    model_cfg = registry.load_model_config(model_name)
    base = experiment_config.merge_task_config("eeg", "motor_imagery")
    merged = ConfDict(base)
    merged.update(model_cfg)
    data = Data(**merged["data"])
    assert data.neuro is not None
    assert isinstance(data.neuro, EegExtractor)
    if model_name == "cambrain":
        assert data.neuro.scaler == "CausalRQN"
        assert data.channel_positions is not None
        assert data.channel_positions.normalize is None
    elif model_name == "cocot_eeg":
        assert data.neuro.scaler == "MedianMAD"


def test_biocodec_yaml_builds_downstream_with_mocked_codec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import braindecode.models as bdm

    class _FakeQuantizer(nn.Module):
        dim = 16

        def decode(self, codes: torch.Tensor) -> torch.Tensor:
            # (B, C, N_tok, D_q)
            b, c, t = codes.shape
            return torch.randn(b, c, t, self.dim)

    class _FakeBioCodec(nn.Module):
        def __init__(self, n_chans: int = 4, n_times: int = 100, sfreq: float = 250.0):
            super().__init__()
            self.quantizer = _FakeQuantizer()
            self.dummy = nn.Parameter(torch.zeros(1))

        def tokenize(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], x.shape[1], 5, dtype=torch.long)

    monkeypatch.setattr(bdm, "BioCodec", _FakeBioCodec, raising=False)
    monkeypatch.setattr(
        biocodec_downstream,
        "load_pretrained_with_converter",
        lambda *args, **kwargs: None,
    )
    model_cfg = registry.load_model_config("biocodec")
    raw_cfg = dict(model_cfg["brain_model_config"])
    raw_cfg.pop("=replace=", None)
    parsed = pydantic.TypeAdapter(BaseModelConfig).validate_python(raw_cfg)
    assert isinstance(parsed, biocodec_downstream.BioCodecDownstream)
    assert parsed.from_pretrained_converter == "biocodec"
    built = parsed.build(
        n_spatial_locations=4, n_temporal_samples=250, n_outputs=3, frequency=250.0
    )
    out = built(torch.randn(2, 4, 250))
    assert out.shape == (2, 3)


@pytest.mark.parametrize(
    "model_name",
    ["physiowave", "singlem", "nsp", "cambrain", "cocot_eeg", "mindeeg_pretrained"],
)
def test_open_pr_model_yamls_validate_with_mocked_braindecode_classes(
    monkeypatch: pytest.MonkeyPatch, model_name: str
) -> None:
    import braindecode.models as bdm
    from braindecode.models.base import EEGModuleMixin

    from neuraltrain.models import pretrained_converters

    raw_cfg = dict(registry.load_model_config(model_name)["brain_model_config"])
    raw_cfg.pop("=replace=", None)
    cls_name = raw_cfg["name"]

    if not hasattr(bdm, cls_name):

        class _MockBraindecodeModel(EEGModuleMixin, nn.Module):
            def __init__(
                self,
                n_chans: int = 4,
                n_times: int = 200,
                n_outputs: int | None = 2,
                sfreq: float = 200.0,
                chs_info: list[dict[str, tp.Any]] | None = None,
                gate_heads: int = 1,
                scale_heads: int = 2,
            ) -> None:
                super().__init__(
                    n_chans=n_chans,
                    n_outputs=n_outputs,
                    n_times=n_times,
                    sfreq=sfreq,
                    chs_info=chs_info,
                )
                self.conv = nn.Conv1d(n_chans, 8, kernel_size=1)
                self.final_layer = (
                    nn.Linear(8, n_outputs) if n_outputs is not None else nn.Identity()
                )
                self.adapted: dict[str, tp.Any] = {}

            @classmethod
            def from_pretrained(
                cls, repo_id: str, **kwargs: tp.Any
            ) -> _MockBraindecodeModel:
                init_kw = {
                    k: kwargs[k]
                    for k in ("n_chans", "n_times", "n_outputs", "sfreq", "chs_info")
                    if k in kwargs
                }
                return cls(**init_kw)

            def adapt_input(self, **kwargs: tp.Any) -> None:
                self.adapted.update(kwargs)

            def forward(
                self, x: torch.Tensor, return_features: bool = False
            ) -> torch.Tensor | dict[str, torch.Tensor]:
                tokens = self.conv(x).transpose(1, 2)  # (B, T, 8)
                feats = tokens.mean(dim=1)
                if return_features:
                    return {"features": feats, "tokens": tokens}
                return self.final_layer(feats)

        _MockBraindecodeModel.__name__ = cls_name
        monkeypatch.setattr(bdm, cls_name, _MockBraindecodeModel, raising=False)
        mock_cfg_cls = pydantic.create_model(cls_name, __base__=BaseBrainDecodeModel)
        mock_cfg_cls._MODEL_CLASS = _MockBraindecodeModel
        monkeypatch.setitem(
            BaseModelConfig._get_discriminated_subclasses(),
            cls_name,
            mock_cfg_cls,
        )

    monkeypatch.setattr(
        pretrained_converters,
        "load_pretrained_with_converter",
        lambda *args, **kwargs: None,
    )

    parsed = pydantic.TypeAdapter(BaseModelConfig).validate_python(raw_cfg)
    assert isinstance(parsed, BaseBrainDecodeModel)
    built = parsed.build(
        n_spatial_locations=4,
        n_temporal_samples=200,
        n_outputs=None,
        frequency=200.0,
    )
    out = built(torch.randn(2, 4, 200))
    if model_name == "mindeeg_pretrained":
        assert out.shape == (2, 200, 8)
    else:
        assert out.shape == (2, 8)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for NT-1, NT-2, NT-4, and NT-6 model hardening and checkpoints."""

from __future__ import annotations

import inspect
import typing as tp
import warnings
from pathlib import Path

import braindecode.models
import pytest
import torch
from braindecode.models.base import EEGModuleMixin
from safetensors.torch import save_file
from torch import nn

import neuraltrain.models  # noqa: F401
from neuraltrain.models import (
    CONVERTERS,
    BioCodecDownstream,
    load_pretrained_with_converter,
    pretrained_converters,
    spd_learn,
)
from neuraltrain.models.base import (
    BaseBrainDecodeModel,
    BaseModelConfig,
    BrainModelBuildContext,
    _BraindecodeFeaturesWrapper,
)
from neuraltrain.models.common import INVALID_POS_VALUE
from neuraltrain.models.test_base import check_build_params_are_context_backed


def test_eeg_module_mixin_omitting_return_features_in_forward() -> None:
    """R2 #1: never guard return_features with inspect.signature(model.forward)."""

    class _NoReturnFeaturesArgModel(EEGModuleMixin, nn.Module):
        def __init__(
            self, n_chans: int = 4, n_times: int = 64, n_outputs: int | None = 2
        ):
            super().__init__(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs)
            self.encoder = nn.Conv1d(n_chans, 8, kernel_size=3, padding=1)
            self.final_layer = nn.Linear(8, n_outputs or 1)
            self._custom_state = "ready"

        def apply_max_norm_constraints(self) -> str:
            return "applied"

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.encoder(x).mean(dim=-1)
            return self.final_layer(feat)

    assert (
        "return_features"
        not in inspect.signature(_NoReturnFeaturesArgModel.forward).parameters
    )

    class _Cfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _NoReturnFeaturesArgModel

    ctx = BrainModelBuildContext(
        n_spatial_locations=4, n_temporal_samples=64, n_outputs=None
    )
    wrapped = _Cfg().build_from_context(ctx)
    assert isinstance(wrapped, _BraindecodeFeaturesWrapper)
    # __getattr__ delegates methods/attrs to wrapped model
    assert wrapped.apply_max_norm_constraints() == "applied"
    assert wrapped._custom_state == "ready"
    with pytest.raises(AttributeError):
        _ = wrapped.does_not_exist

    out = wrapped(torch.randn(2, 4, 64))
    assert out.shape == (2, 8)


def test_eeg_module_mixin_n_outputs_none_fallback_keeps_wrapper() -> None:
    """Models reading n_outputs in __init__ fall back to n_outputs=1 but keep pre-hook."""

    class _StrictNOutputsModel(EEGModuleMixin, nn.Module):
        def __init__(
            self, n_chans: int = 4, n_times: int = 64, n_outputs: int | None = 2
        ):
            if n_outputs is None:
                raise ValueError("n_outputs must not be None")
            super().__init__(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs)
            self.backbone = nn.Linear(n_chans, 6)
            self.final_layer = nn.Linear(6, n_outputs)

        def forward(
            self, x: torch.Tensor, subject_id: torch.Tensor | None = None
        ) -> torch.Tensor:
            feat = self.backbone(x.mean(dim=-1))
            if subject_id is not None:
                feat = feat + subject_id.float().unsqueeze(-1) * 0.0
            return self.final_layer(feat)

    class _Cfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _StrictNOutputsModel

    wrapped = _Cfg().build(n_spatial_locations=4, n_temporal_samples=64, n_outputs=None)
    assert isinstance(wrapped, _BraindecodeFeaturesWrapper)
    assert not isinstance(wrapped.model.final_layer, nn.Identity)
    # *args, **kwargs forwarding works through wrapper
    out = wrapped(torch.randn(3, 4, 64), subject_id=torch.tensor([0, 1, 2]))
    assert out.shape == (3, 6)


def test_waveform_codec_excluded_from_features_wrapper() -> None:
    class SEANetDecoder(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class BioCodec(EEGModuleMixin, nn.Module):
        def __init__(
            self, n_chans: int = 2, n_times: int = 64, n_outputs: int | None = 2
        ):
            super().__init__(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs)
            self.final_layer = SEANetDecoder()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _BioCodecCfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = BioCodec

    with pytest.raises(ValueError, match="BioCodecDownstream"):
        _BioCodecCfg().build(n_spatial_locations=2, n_temporal_samples=64, n_outputs=None)

    class _CustomCodec(EEGModuleMixin, nn.Module):
        def __init__(
            self, n_chans: int = 2, n_times: int = 64, n_outputs: int | None = 2
        ):
            super().__init__(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs)
            self.final_layer = SEANetDecoder()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _CustomCodecCfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _CustomCodec

    with pytest.raises(ValueError, match="BioCodecDownstream"):
        _CustomCodecCfg().build(
            n_spatial_locations=2, n_temporal_samples=64, n_outputs=None
        )


def test_forward_method_and_spectral_norm_modules() -> None:
    class _MultiEntryModel(EEGModuleMixin, nn.Module):
        def __init__(
            self, n_chans: int = 4, n_times: int = 32, n_outputs: int | None = 3
        ):
            super().__init__(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs)
            self.spatial = nn.Linear(n_chans, 8)
            self.fc = nn.Linear(8, 8)
            self.final_layer = nn.Linear(8, n_outputs or 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.final_layer(self.fc(self.spatial(x.mean(-1))))

        def decode_frames(self, x: torch.Tensor) -> torch.Tensor:
            return self.final_layer(self.fc(self.spatial(x.transpose(1, 2))))

        def forward_modalities(
            self, eeg: torch.Tensor, fnirs: torch.Tensor
        ) -> torch.Tensor:
            return self.final_layer(self.fc(self.spatial((eeg + fnirs).mean(-1))))

    class _Cfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _MultiEntryModel

    # spectral_norm applies to fc, does not touch spatial unless listed
    sup_decode = _Cfg(
        forward_method="decode_frames",
        spectral_norm_modules=["fc"],
    ).build(n_spatial_locations=4, n_temporal_samples=32, n_outputs=3)
    assert hasattr(sup_decode.model.fc, "parametrizations")
    assert not hasattr(sup_decode.model.spatial, "parametrizations")
    assert sup_decode(torch.randn(2, 4, 32)).shape == (2, 32, 3)

    sup_mod = _Cfg(forward_method="forward_modalities").build(
        n_spatial_locations=4, n_temporal_samples=32, n_outputs=3
    )
    assert sup_mod(torch.randn(2, 4, 32), torch.randn(2, 4, 32)).shape == (2, 3)

    with pytest.raises(ValueError, match="matched no weighted submodule"):
        _Cfg(spectral_norm_modules=["nonexistent"]).build(
            n_spatial_locations=4, n_temporal_samples=32, n_outputs=3
        )


def test_spd_learn_coord_guards_and_hf_download(mocker, tmp_path: Path) -> None:
    seen: dict[str, tp.Any] = {}

    class _MockMendr(nn.Module):
        def __init__(self, n_chans: int = 4, n_outputs: int = 2) -> None:
            super().__init__()
            self.classifier = nn.Linear(n_chans, n_outputs)

        def load_pretrained_encoder(self, path: str) -> None:
            seen["loaded_path"] = path

        def forward(
            self, x: torch.Tensor, coords: torch.Tensor | None = None
        ) -> torch.Tensor:
            seen["coords"] = coords
            return self.classifier(x.mean(-1))

    class _MockMendrCfg(spd_learn.BaseSpdLearnModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _MockMendr

    fake_ckpt = tmp_path / "pretrained.pth"
    fake_ckpt.write_bytes(b"mock")
    hf_dl = mocker.patch("huggingface_hub.hf_hub_download", return_value=str(fake_ckpt))
    model = _MockMendrCfg(
        from_pretrained_name="MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations",
        from_pretrained_revision="main",
        pretrained_filename="pretrained.pth",
    ).build(n_spatial_locations=4, n_temporal_samples=16, n_outputs=2)
    hf_dl.assert_called_once_with(
        repo_id="MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations",
        filename="pretrained.pth",
        revision="main",
    )
    assert seen["loaded_path"] == str(fake_ckpt)

    x = torch.randn(2, 4, 16)
    # 1. Valid metric head-frame coords: no warning
    metric_pos = torch.tensor(
        [
            [
                [-0.08, 0.02, 0.05],
                [0.08, -0.02, 0.04],
                [0.0, 0.09, 0.02],
                [0.0, -0.09, 0.01],
            ]
        ]
    ).expand(2, -1, -1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(x, channel_positions=metric_pos)
    assert not caught
    assert seen["coords"] is metric_pos

    # 2. Invalid shape (not 3D last dim): warns once and skips coords
    pos_2d = torch.randn(2, 4, 2)
    with pytest.warns(UserWarning, match="Expected 3D channel_positions"):
        model(x, channel_positions=pos_2d)
    assert seen["coords"] is None

    # 3. INVALID_POS_VALUE or non-finite: skips coords
    bad_pos = torch.full((2, 4, 3), INVALID_POS_VALUE)
    model(x, channel_positions=bad_pos)
    assert seen["coords"] is None

    # 4. Unit-range [0, 1] min-max coords: warns once by default, raises if require_metric_coords
    unit_pos = torch.tensor(
        [[[0.0, 0.1, 0.2], [0.9, 0.8, 0.7], [0.5, 0.5, 0.5], [0.2, 0.9, 0.1]]]
    ).expand(2, -1, -1)
    with pytest.warns(UserWarning, match="min-max normalized"):
        model(x, channel_positions=unit_pos)

    strict_model = _MockMendrCfg(require_metric_coords=True).build(
        n_spatial_locations=4, n_temporal_samples=16, n_outputs=2
    )
    with pytest.raises(ValueError, match="min-max normalized"):
        strict_model(x, channel_positions=unit_pos)


def test_pretrained_converters_registry_and_loading(mocker, tmp_path: Path) -> None:
    expected_converters = {
        # 10 permissive MIT / CC-BY-4.0
        "hear",
        "singlem",
        "neurolm",
        "physiowave",
        "dcrnn",
        "eegmamba",
        "sleepgpt",
        "ndt3",
        "mtm",
        "eegresnet_attention",
        # 5 available non-commercial / unmirrored
        "lead",
        "lumamba",
        "neurogpt",
        "seegnificant",
        "cambrain",
    }
    assert expected_converters <= set(CONVERTERS)
    assert expected_converters <= set(pretrained_converters.CHECKPOINT_REGISTRY)
    assert (
        pretrained_converters.CHECKPOINT_REGISTRY["lumamba"].weights_only_code_untouched
        is True
    )
    # R1 exclusion: braindecode#2118 must be absent everywhere
    assert "neuroshieldfm" not in {k.lower() for k in CONVERTERS}
    assert "neuroshieldfm" not in {
        k.lower() for k in pretrained_converters.UNAVAILABLE_CHECKPOINTS
    }

    class _DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(4, 4))
            self.head = nn.Linear(4, 2)

    for conv_name in expected_converters:
        model = _DummyBackbone()
        target_w = torch.full((4, 4), 2.5)
        target_b = torch.full((4,), -0.5)
        ckpt_dict: dict[str, tp.Any] = {
            "state_dict": {
                "module.encoder.0.weight": target_w,
                "module.encoder.0.bias": target_b,
                "head.weight": torch.zeros(2, 99),  # shape mismatch / head ignored
            }
        }
        if conv_name == "singlem":
            ckpt_dict = {
                "encoder_state_dict": {
                    "0.weight": target_w,
                    "0.bias": target_b,
                    "classifier.weight": torch.zeros(2, 99),
                }
            }
        elif conv_name == "cambrain":
            ckpt_dict = {
                "ema_encoder": {
                    "encoder.0.weight": target_w,
                    "encoder.0.bias": target_b,
                    "predictor.weight": torch.zeros(4, 4),
                }
            }

        ckpt_file = tmp_path / f"{conv_name}.pt"
        torch.save(ckpt_dict, ckpt_file)
        load_pretrained_with_converter(model, conv_name, repo_or_path=ckpt_file)
        torch.testing.assert_close(model.encoder[0].weight, target_w)
        torch.testing.assert_close(model.encoder[0].bias, target_b)

    # Test HF Hub .safetensors download mock + BaseBrainDecodeModel integration
    sf_path = tmp_path / "model.safetensors"
    w_val = torch.ones(4, 4) * 3.0
    save_file({"encoder.0.weight": w_val, "encoder.0.bias": torch.zeros(4)}, str(sf_path))
    hf_dl = mocker.patch("huggingface_hub.hf_hub_download", return_value=str(sf_path))

    class _BDMock(EEGModuleMixin, nn.Module):
        def __init__(
            self, n_chans: int = 4, n_times: int = 16, n_outputs: int = 2
        ) -> None:
            super().__init__(n_chans=n_chans, n_times=n_times, n_outputs=n_outputs)
            self.encoder = nn.Sequential(nn.Linear(4, 4))
            self.final_layer = nn.Linear(4, n_outputs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.final_layer(self.encoder(x.mean(-1)))

    class _BDCfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _BDMock

    loaded_bd = _BDCfg(from_pretrained_converter="ndt3").build(
        n_spatial_locations=4, n_temporal_samples=16, n_outputs=2
    )
    hf_dl.assert_called_once()
    torch.testing.assert_close(loaded_bd.encoder[0].weight, w_val)

    # Test URL checkpoint mock
    url_file = tmp_path / "sleepgpt.pt"
    torch.save(
        {"model": {"encoder.0.weight": w_val, "encoder.0.bias": torch.ones(4)}}, url_file
    )
    url_mock = mocker.patch(
        "torch.hub.load_state_dict_from_url",
        return_value=torch.load(url_file, map_location="cpu", weights_only=True),
    )
    m_url = _DummyBackbone()
    load_pretrained_with_converter(m_url, "sleepgpt")
    url_mock.assert_called_once()
    torch.testing.assert_close(m_url.encoder[0].weight, w_val)


def test_biocodec_downstream_build_and_forward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _DummyQuantizer(nn.Module):
        def __init__(self, dim: int = 32) -> None:
            super().__init__()
            self.dim = dim

        def decode(self, codes: torch.Tensor) -> torch.Tensor:
            b, c, n_tok = codes.shape
            return torch.randn(b, c, n_tok, self.dim)

    class _DummyBioCodec(nn.Module):
        def __init__(
            self, n_chans: int = 4, n_times: int = 100, sfreq: float = 100.0
        ) -> None:
            super().__init__()
            self.proj = nn.Conv1d(n_chans, n_chans, kernel_size=1)
            for p in self.proj.parameters():
                p.requires_grad_(False)
            self.quantizer = _DummyQuantizer(dim=32)

        @classmethod
        def from_pretrained(cls, repo_id: str, **kwargs: tp.Any) -> _DummyBioCodec:
            init_kw = {
                k: kwargs[k] for k in ("n_chans", "n_times", "sfreq") if k in kwargs
            }
            return cls(**init_kw)

        def tokenize(self, x: torch.Tensor) -> torch.Tensor:
            b, c, t = x.shape
            _ = self.proj(x)
            return torch.zeros(b, c, max(1, t // 10), dtype=torch.long)

    monkeypatch.setattr(braindecode.models, "BioCodec", _DummyBioCodec, raising=False)

    # 1. freeze_codec=True without pretrained weights must raise ValueError
    unloaded_cfg = BaseModelConfig.model_validate(
        {
            "name": "BioCodecDownstream",
            "d_model": 32,
            "n_heads": 4,
            "n_temporal_layers": 1,
            "n_channel_layers": 1,
            "freeze_codec": True,
        }
    )
    ctx = BrainModelBuildContext(
        n_spatial_locations=4,
        n_temporal_samples=100,
        n_outputs=3,
        frequency=100.0,
    )
    with pytest.raises(ValueError, match="requires pretrained weights"):
        unloaded_cfg.build_from_context(ctx)

    # 2. Raw .pt checkpoint in from_pretrained_name auto-selects "biocodec" converter
    raw_pt = tmp_path / "biocodec_ckpt.pt"
    expected_w = torch.full((4, 4, 1), 1.75)
    torch.save(
        {
            "state_dict": {
                "proj.weight": expected_w,
                "proj.bias": torch.zeros(4),
            }
        },
        raw_pt,
    )
    cfg = BaseModelConfig.model_validate(
        {
            "name": "BioCodecDownstream",
            "d_model": 32,
            "n_heads": 4,
            "n_temporal_layers": 1,
            "n_channel_layers": 1,
            "from_pretrained_name": str(raw_pt),
        }
    )
    assert isinstance(cfg, BioCodecDownstream)
    checked = check_build_params_are_context_backed("neuraltrain")
    assert "BioCodecDownstream" in checked

    model = cfg.build_from_context(ctx)
    torch.testing.assert_close(model.codec.proj.weight, expected_w)
    model.train()
    assert not model.codec.training
    assert all(not p.requires_grad for p in model.codec.parameters())

    x = torch.randn(2, 4, 100)
    logits = model(x)
    assert logits.shape == (2, 3)
    logits.sum().backward()
    assert model.head.weight.grad is not None

    feats = model(x, return_features=True)
    assert feats.shape == (2, 32)

    headless = cfg.build_from_context(
        BrainModelBuildContext(
            n_spatial_locations=4,
            n_temporal_samples=100,
            n_outputs=None,
            frequency=100.0,
        )
    )
    assert headless(x).shape == (2, 32)

    # 3. Braindecode-native from_pretrained repo/dir and freeze_codec=False unfreeze
    native_cfg = BioCodecDownstream(
        d_model=32,
        n_heads=4,
        n_temporal_layers=1,
        n_channel_layers=1,
        from_pretrained_name="braindecode/biocodec-pretrained",
    )
    native_built = native_cfg.build_from_context(ctx)
    assert native_built(x).shape == (2, 3)

    unfrozen_cfg = BioCodecDownstream(
        d_model=32,
        n_heads=4,
        n_temporal_layers=1,
        n_channel_layers=1,
        freeze_codec=False,
    )
    unfrozen_built = unfrozen_cfg.build_from_context(ctx)
    assert all(p.requires_grad for p in unfrozen_built.codec.parameters())


def test_p0_zero_key_pretrained_rejections_logging_and_spd_local_ckpt(
    mocker, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """P0.2 & P0.3: 0-key load rejection, key-count logging, local spd_learn ckpt,
    feature_key='tokens', and bypassed final_layer freezing."""

    class _TokenBDModel(EEGModuleMixin, nn.Module):
        def __init__(
            self,
            n_chans: int | None = 4,
            n_times: int | None = 32,
            n_outputs: int | None = 2,
            chs_info: list[dict[str, tp.Any]] | None = None,
            input_window_seconds: float | None = None,
            sfreq: float | None = None,
        ) -> None:
            super().__init__(
                n_chans=n_chans,
                n_times=n_times,
                n_outputs=n_outputs,
                chs_info=chs_info,
                input_window_seconds=input_window_seconds,
                sfreq=sfreq,
            )
            self.encoder = nn.Conv1d(self.n_chans, 8, kernel_size=1)
            self.final_layer = nn.Linear(8, n_outputs or 1)

        def forward(
            self, x: torch.Tensor, return_features: bool = False
        ) -> torch.Tensor | dict[str, torch.Tensor]:
            tokens = self.encoder(x).transpose(1, 2)  # (B, 32, 8)
            pooled = tokens.mean(dim=1)  # (B, 8)
            if return_features:
                return {"features": pooled, "tokens": tokens}
            return self.final_layer(pooled)

    class _TokenBDCfg(BaseBrainDecodeModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _TokenBDModel

    # 1. Converter matching 0 keys raises RuntimeError instead of silently continuing
    bad_ckpt = tmp_path / "incompatible.pt"
    torch.save({"state_dict": {"unrelated.layer.weight": torch.ones(9, 9)}}, bad_ckpt)
    with pytest.raises(RuntimeError, match="matched 0/"):
        load_pretrained_with_converter(_TokenBDModel(), "brainpro", repo_or_path=bad_ckpt)

    # 2. Valid converter logs Loaded matched/total keys
    good_ckpt = tmp_path / "good.pt"
    torch.save(
        {
            "state_dict": {
                "encoder.weight": torch.ones(8, 4, 1),
                "encoder.bias": torch.zeros(8),
            }
        },
        good_ckpt,
    )
    caplog.set_level("INFO", logger=pretrained_converters.LOGGER.name)
    load_pretrained_with_converter(_TokenBDModel(), "hear", repo_or_path=good_ckpt)
    assert "Loaded 2/4 keys (missing=2, unexpected=0)" in caplog.text

    # 3. Native EEGModuleMixin.from_pretrained logs matched keys and rejects 0-key loads
    native_dir = tmp_path / "native_bd"
    native_dir.mkdir()
    m_save = _TokenBDModel(n_chans=4, n_times=32, n_outputs=2)
    m_save.save_pretrained(str(native_dir))
    caplog.clear()
    caplog.set_level("INFO", logger="neuraltrain.models.base")
    loaded_native = _TokenBDCfg(
        from_pretrained_name=str(native_dir / "model.safetensors")
    ).build(n_spatial_locations=4, n_temporal_samples=32, n_outputs=2)
    assert isinstance(loaded_native, _TokenBDModel)
    assert "Loaded 4/4 keys" in caplog.text

    empty_dir = tmp_path / "empty_bd"
    empty_dir.mkdir()
    (empty_dir / "config.json").write_text(
        (native_dir / "config.json").read_text(encoding="utf8"), encoding="utf8"
    )
    save_file({"wrong_key": torch.ones(1)}, str(empty_dir / "model.safetensors"))
    with pytest.raises(RuntimeError, match="loaded 0/"):
        _TokenBDCfg(from_pretrained_name=str(empty_dir)).build(
            n_spatial_locations=4, n_temporal_samples=32, n_outputs=2
        )

    # 4. feature_key='tokens' returns 3D tokens & freezes bypassed final_layer
    wrapped_tok = _TokenBDCfg(feature_key="tokens").build(
        n_spatial_locations=4, n_temporal_samples=32, n_outputs=None
    )
    assert isinstance(wrapped_tok, _BraindecodeFeaturesWrapper)
    assert wrapped_tok(torch.randn(2, 4, 32)).shape == (2, 32, 8)
    assert all(not p.requires_grad for p in wrapped_tok.model.final_layer.parameters())
    assert all(p.requires_grad for p in wrapped_tok.model.encoder.parameters())

    # 5. BaseSpdLearnModel loads local file without calling hf_hub_download + chs_info fallback
    seen_spd: dict[str, tp.Any] = {}

    class _LocalMendr(nn.Module):
        def __init__(self, n_chans: int = 2, n_outputs: int = 2) -> None:
            super().__init__()
            self.enc = nn.Linear(n_chans, 4)
            self.classifier = nn.Linear(4, n_outputs)

        def load_pretrained_encoder(
            self, path: str
        ) -> tuple[list[str], list[str], list[str]]:
            seen_spd["path"] = path
            if "empty" in path:
                return ([], ["bad"], [])
            return (["enc.weight", "enc.bias"], [], ["enc"])

        def forward(
            self, x: torch.Tensor, coords: torch.Tensor | None = None
        ) -> torch.Tensor:
            seen_spd["coords"] = coords
            return self.classifier(self.enc(x.mean(-1)))

    class _LocalMendrCfg(spd_learn.BaseSpdLearnModel):
        _MODEL_CLASS: tp.ClassVar[tp.Any] = _LocalMendr

    local_mendr_ckpt = tmp_path / "local_mendr.pth"
    local_mendr_ckpt.write_bytes(b"ckpt")
    hf_spy = mocker.patch(
        "huggingface_hub.hf_hub_download",
        side_effect=AssertionError("hf_hub_download must not run for local file"),
    )
    chs_info_metric = [
        {"ch_name": "C3", "loc": [-0.06, 0.0, 0.06] + [0.0] * 9},
        {"ch_name": "C4", "loc": [0.06, 0.0, 0.06] + [0.0] * 9},
    ]
    built_spd = _LocalMendrCfg(
        from_pretrained_name=str(local_mendr_ckpt),
        from_pretrained_converter="mendr",
        require_metric_coords=True,
    ).build(
        n_spatial_locations=2,
        n_temporal_samples=16,
        n_outputs=2,
        chs_info=chs_info_metric,
    )
    hf_spy.assert_not_called()
    assert seen_spd["path"] == str(local_mendr_ckpt)

    # Min-max [0, 1] batch positions are replaced by metric chs_info fallback without raising
    minmax_pos = torch.tensor([[[0.0, 0.1, 0.2], [1.0, 0.9, 0.8]]])
    built_spd(torch.randn(1, 2, 16), channel_positions=minmax_pos)
    torch.testing.assert_close(
        seen_spd["coords"], torch.tensor([[[-0.06, 0.0, 0.06], [0.06, 0.0, 0.06]]])
    )

    empty_mendr_ckpt = tmp_path / "empty_mendr.pth"
    empty_mendr_ckpt.write_bytes(b"empty")
    with pytest.raises(RuntimeError, match="loaded 0/"):
        _LocalMendrCfg(from_pretrained_name=str(empty_mendr_ckpt)).build(
            n_spatial_locations=2, n_temporal_samples=16, n_outputs=2
        )

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for pretrained checkpoint converters and fallback loaders."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from neuraltrain.models import pretrained_converters as pc


class _MissingExternalObj:
    def __init__(self, val: int) -> None:
        self.val = val


def test_registry_metadata_and_exclusions() -> None:
    expected = {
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
        "biocodec",
        "cambrain",
        "lead",
        "lumamba",
        "neurogpt",
        "seegnificant",
        "brainpro",
        "mendr",
    }
    assert expected <= set(pc.CHECKPOINT_REGISTRY)
    assert expected <= set(pc.CONVERTERS)
    assert pc.CHECKPOINT_REGISTRY["lumamba"].weights_only_code_untouched is True
    assert pc.CHECKPOINT_REGISTRY["neurolm"].default_filename == "checkpoints/VQ.pt"
    assert (
        pc.CHECKPOINT_REGISTRY["neurogpt"].default_filename
        == "pretrained_model/pytorch_model.bin"
    )
    assert (
        pc.CHECKPOINT_REGISTRY["lumamba"].default_filename
        == "LuMamba_LeJEPA_reconstruction_128slices.safetensors"
    )
    assert (
        pc.CHECKPOINT_REGISTRY["eegresnet_attention"].default_filename
        == "models/resnet_attention/model.safetensors"
    )
    assert "BioCodec" not in pc.UNAVAILABLE_CHECKPOINTS
    assert "neuroshieldfm" not in {k.lower() for k in pc.CONVERTERS}
    assert "neuroshieldfm" not in {k.lower() for k in pc.UNAVAILABLE_CHECKPOINTS}


def test_url_weights_only_false_fallback_and_zip_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(4, 4))

    # Legacy numpy-scalar / pickled-object checkpoint requiring weights_only=False
    legacy_ckpt = tmp_path / "legacy.pt"
    torch.save(
        {
            "state_dict": {
                "encoder.0.weight": torch.ones(4, 4) * 7.0,
                "encoder.0.bias": torch.zeros(4),
            },
            "meta": np.float64(1.0),
        },
        legacy_ckpt,
    )

    calls: list[bool] = []

    def _fake_load_url(url: str, *, map_location: str, weights_only: bool):
        calls.append(weights_only)
        return torch.load(
            legacy_ckpt, map_location=map_location, weights_only=weights_only
        )

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", _fake_load_url)
    model = _Tiny()
    pc.load_pretrained_with_converter(
        model, "sleepgpt", repo_or_path="https://example.org/ckpt.pt"
    )
    assert calls == [True, False]
    torch.testing.assert_close(model.encoder[0].weight, torch.ones(4, 4) * 7.0)

    # Zip archive containing a .ckpt file
    inner_buf = io.BytesIO()
    torch.save(
        {
            "state_dict": {
                "transformer.encoder.0.weight": torch.ones(4, 4) * 5.0,
                "transformer.encoder.0.bias": torch.ones(4),
            }
        },
        inner_buf,
    )
    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("inner.ckpt", inner_buf.getvalue())

    model_zip = _Tiny()
    pc.load_pretrained_with_converter(model_zip, "sleepgpt", repo_or_path=zip_path)
    torch.testing.assert_close(model_zip.encoder[0].weight, torch.ones(4, 4) * 5.0)


def test_stub_unpickler_fallback_on_missing_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _TinyNdt3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.start_token = nn.Parameter(torch.zeros(4))
            self.space_embedding = nn.Embedding(4, 4)

    ckpt_path = tmp_path / "missing_mod.ckpt"
    torch.save(
        {
            "state_dict": {
                "start_of_sentence": torch.ones(4) * 2.0,
                "backbone.space_encoder.weight": torch.ones(6, 4) * 3.0,
            },
            "hyper_parameters": _MissingExternalObj(42),
        },
        ckpt_path,
    )
    # Remove the class from module globals so torch.load(..., weights_only=False)
    # hits ModuleNotFoundError/AttributeError and triggers the stub fallback if module missing.
    monkeypatch.setitem(
        _MissingExternalObj.__dict__ if False else globals(),
        "_MissingExternalObj",
        _MissingExternalObj,
    )

    def _raise_mod_not_found(path: Path, map_location: str, weights_only: bool, **kw):
        if "pickle_module" not in kw:
            if weights_only:
                raise RuntimeError("weights_only unsupported")
            raise ModuleNotFoundError("No module named 'omegaconf'")
        return real_torch_load(
            path, map_location=map_location, weights_only=weights_only, **kw
        )

    real_torch_load = torch.load
    monkeypatch.setattr(torch, "load", _raise_mod_not_found)
    model = _TinyNdt3()
    pc.load_pretrained_with_converter(model, "ndt3", repo_or_path=ckpt_path)
    torch.testing.assert_close(model.start_token, torch.ones(4) * 2.0)
    assert model.space_embedding.weight.shape == (4, 4)
    torch.testing.assert_close(model.space_embedding.weight, torch.ones(4, 4) * 3.0)


def test_architecture_converters_remap_expected_keys(tmp_path: Path) -> None:
    # 1. EEGMamba
    class _MockEEGMamba(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embedding = nn.ModuleDict({"mask_encoding": nn.Linear(2, 2)})
            self.layers = nn.ModuleList(
                [nn.ModuleDict({"fn": nn.ModuleList([nn.LayerNorm(2), nn.Linear(2, 2)])})]
            )
            self.norm_f = nn.LayerNorm(2)

    m_em = _MockEEGMamba()
    w = torch.full((2, 2), 9.0)
    res_em = pc.CONVERTERS["eegmamba"](
        {
            "encoder.layers.0.norm.weight": torch.ones(2) * 2.0,
            "encoder.layers.0.mixer.weight": w,
            "encoder.norm_f.weight": torch.ones(2) * 3.0,
        },
        m_em,
    )
    assert set(res_em) == {
        "layers.0.fn.0.weight",
        "layers.0.fn.1.weight",
        "norm_f.weight",
    }

    # 2. CaMBRAIN (mamba_fwd + swiglu w1/w3 concat)
    class _MockCaMBRAIN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mamba_blocks = nn.ModuleList([nn.Linear(2, 2)])
            self.swiglu_blocks = nn.ModuleList(
                [nn.ModuleList([nn.Linear(2, 4, bias=False)])]
            )

    m_cb = _MockCaMBRAIN()
    res_cb = pc.CONVERTERS["cambrain"](
        {
            "model.mamba_blocks.0.mamba_fwd.weight": torch.ones(2, 2),
            "model.swiglu_blocks.0.w1.weight": torch.ones(2, 2),
            "model.swiglu_blocks.0.w3.weight": torch.ones(2, 2) * 2.0,
        },
        m_cb,
    )
    assert set(res_cb) == {"mamba_blocks.0.weight", "swiglu_blocks.0.0.weight"}
    torch.testing.assert_close(res_cb["swiglu_blocks.0.0.weight"][:2], torch.ones(2, 2))
    torch.testing.assert_close(
        res_cb["swiglu_blocks.0.0.weight"][2:], torch.ones(2, 2) * 2.0
    )

    # 3. BioCodec (_orig_mod + .model. + .conv.conv. + codebook)
    class _MockBioCodec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.ModuleList([nn.ModuleDict({"conv": nn.Conv1d(1, 2, 3)})])
            self.quantizer = nn.ModuleDict({"layers": nn.ModuleList([nn.Linear(2, 2)])})
            self.quantizer["layers"][0].register_buffer("codebook", torch.zeros(4, 2))
            self.final_layer = nn.ModuleList(
                [nn.ModuleDict({"conv": nn.Conv1d(2, 1, 3)})]
            )

    m_bc = _MockBioCodec()
    sf_bc = tmp_path / "biocodec.safetensors"
    save_file(
        {
            "_orig_mod.encoder.model.0.conv.conv.weight": torch.ones(2, 1, 3),
            "_orig_mod.quantizer.vq.layers.0._codebook.embed": torch.ones(4, 2) * 4.0,
            "_orig_mod.decoder.model.0.conv.conv.weight": torch.ones(1, 2, 3) * 5.0,
        },
        str(sf_bc),
    )
    pc.load_pretrained_with_converter(m_bc, "biocodec", repo_or_path=sf_bc)
    torch.testing.assert_close(m_bc.encoder[0]["conv"].weight, torch.ones(2, 1, 3))
    torch.testing.assert_close(
        m_bc.quantizer["layers"][0].codebook, torch.ones(4, 2) * 4.0
    )
    torch.testing.assert_close(
        m_bc.final_layer[0]["conv"].weight, torch.ones(1, 2, 3) * 5.0
    )

    # 4. DCRNN (transpose weight)
    class _MockDCRNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cells = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "gates": nn.ModuleDict(
                                {"projection": nn.Linear(4, 2, bias=False)}
                            ),
                        }
                    )
                ]
            )
            self.cells[0].register_parameter("gate_bias", nn.Parameter(torch.zeros(2)))

    m_dc = _MockDCRNN()
    res_dc = pc.CONVERTERS["dcrnn"](
        {
            "model_state": {
                "encoder.encoding_cells.0.dconv_gate.weight": torch.ones(4, 2) * 6.0,
                "encoder.encoding_cells.0.dconv_gate.biases": torch.ones(2),
            }
        },
        m_dc,
    )
    assert res_dc["cells.0.gates.projection.weight"].shape == (2, 4)

    # 5. EEGResNetAttention (stem + layer{1..4} + se unsqueeze + temporal_attn.norm)
    class _MockEEGResNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.ModuleList(
                [
                    nn.ModuleList([nn.ModuleList([nn.Conv1d(1, 2, 3)])]),
                    nn.Identity(),
                    nn.ModuleDict(
                        {
                            "main": nn.ModuleList([nn.Conv1d(2, 2, 3)]),
                            "se": nn.ModuleDict({"fc1": nn.Conv2d(2, 1, 1, bias=False)}),
                        }
                    ),
                ]
            )
            self.norm = nn.LayerNorm(2)

    m_er = _MockEEGResNet()
    res_er = pc.CONVERTERS["eegresnet_attention"](
        {
            "stem.branch1.0.weight": torch.ones(2, 1, 3),
            "layer1.0.conv1.weight": torch.ones(2, 2, 3),
            "layer1.0.se.fc.0.weight": torch.ones(1, 2),
            "temporal_attn.norm.weight": torch.ones(2),
        },
        m_er,
    )
    assert set(res_er) == {
        "backbone.0.0.0.weight",
        "backbone.2.main.0.weight",
        "backbone.2.se.fc1.weight",
        "norm.weight",
    }

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pretrained checkpoint converters and Hub/URL loaders for Braindecode models.

Supports permissive (MIT / Apache-2.0 / CC-BY-4.0) pretrained checkpoints as well
as available non-commercial / unmirrored checkpoints (``LEAD``, ``LuMamba``
[weights-only, no model code modification], ``NeuroGPT``, ``SEEGNificant``,
``NDT3``, ``BrainPro``, ``CaMBRAIN``, ``BioCodec``, ``MENDR``).
"""

from __future__ import annotations

import dataclasses
import functools
import io
import logging
import pickle
import re
import types
import typing as tp
import zipfile
from pathlib import Path

import torch
from torch import nn

LOGGER = logging.getLogger(__name__)

ConverterFn = tp.Callable[[dict[str, tp.Any], nn.Module], dict[str, torch.Tensor]]

CONVERTERS: dict[str, ConverterFn] = {}

_DEFAULT_KEYS = ("state_dict", "model")
_DEFAULT_STRIP = ("module.", "model.")
_DEFAULT_DROP = ("head.", "classifier.", "final_layer.")


@dataclasses.dataclass(frozen=True)
class PretrainedCheckpointSpec:
    """Declarative metadata and state-dict remapping rules for a checkpoint."""

    name: str
    converter: str
    source: tp.Literal["hf", "url", "figshare", "github"]
    repo_or_url: str
    default_filename: str | None = None
    license: str = "MIT"
    weights_only_code_untouched: bool = False
    notes: str = ""
    state_dict_keys: tuple[str, ...] = _DEFAULT_KEYS
    strip_prefixes: tuple[str, ...] = _DEFAULT_STRIP
    drop_prefixes: tuple[str, ...] = _DEFAULT_DROP
    extra_prefixes: tuple[str, ...] = ("",)


CHECKPOINT_REGISTRY: dict[str, PretrainedCheckpointSpec] = {
    # Permissive (MIT / Apache-2.0 / CC-BY-4.0) checkpoints
    "hear": PretrainedCheckpointSpec(
        name="HEAR",
        converter="hear",
        source="github",
        repo_or_url="https://github.com/OrangeP0P/hear/raw/main/weights/base/checkpoint.pth",
        default_filename="checkpoint.pth",
        license="MIT",
        state_dict_keys=("student", "model", "state_dict"),
        strip_prefixes=("module.", "student.", "teacher.", "model."),
        drop_prefixes=(
            "head.",
            "classifier.",
            "final_layer.",
            "lm_head.",
            "projection_head.",
        ),
        notes="braindecode#2159 HEAR encoder checkpoint from GitHub OrangeP0P/HEAR",
    ),
    "singlem": PretrainedCheckpointSpec(
        name="SingLEM",
        converter="singlem",
        source="github",
        repo_or_url="https://github.com/ttlabtuat/SingLEM/raw/main/SingLEM/checkpoints/singlem_downstream_excluded.pt",
        default_filename="singlem_downstream_excluded.pt",
        license="MIT",
        state_dict_keys=("encoder_state_dict", "encoder", "state_dict", "model"),
        drop_prefixes=("head.", "classifier.", "fc.", "final_layer."),
        extra_prefixes=("", "encoder."),
        notes="braindecode#1998 SingLEM encoder_state_dict from GitHub ttlabtuat/SingLEM",
    ),
    "neurolm": PretrainedCheckpointSpec(
        name="NeuroLM",
        converter="neurolm",
        source="hf",
        repo_or_url="Weibang/NeuroLM",
        default_filename="checkpoints/VQ.pt",
        license="CC-BY-4.0",
        state_dict_keys=("model", "state_dict"),
        strip_prefixes=("module.", "_orig_mod.", "VQ.", "encoder.", "model."),
        drop_prefixes=(
            "decoder.",
            "lm_head.",
            "gpt.",
            "head.",
            "final_layer.",
            "cls_head.",
            "domain_classifier.",
            "wte.",
        ),
        extra_prefixes=("", "vq.", "encoder."),
        notes="braindecode#2143 NeuroLM VQ-tokenizer backbone checkpoint (Weibang/NeuroLM)",
    ),
    "physiowave": PretrainedCheckpointSpec(
        name="PhysioWave",
        converter="physiowave",
        source="hf",
        repo_or_url="ForeverBlue/EEG",
        default_filename="eeg_c1_encoder.pth",
        license="Apache-2.0",
        state_dict_keys=("model", "model_state_dict", "state_dict", "encoder"),
        drop_prefixes=("mask_token", "recon_head.", "decoder.", "head.", "final_layer."),
        notes=(
            "braindecode#1996: ForeverBlue/EEG (PhysioWave-T, arXiv:2611.08969) differs "
            "architecturally from Braindecode's PhysioWave v1 (arXiv:2506.10351); "
            "v1 ecg.pth/emg.pth live on Google Drive 1CobMgFT1WIOAHfz1j7Yij3BL6kkjm59k"
        ),
    ),
    "dcrnn": PretrainedCheckpointSpec(
        name="DCRNN",
        converter="dcrnn",
        source="github",
        repo_or_url="https://github.com/tsy935/eeg-gnn-ssl/raw/main/pretrained/pretrained_distance_graph_12s.pth.tar",
        default_filename="pretrained_distance_graph_12s.pth.tar",
        license="MIT",
        state_dict_keys=("model_state", "state_dict", "model"),
        drop_prefixes=("decoder.", "fc.", "head.", "final_layer."),
        extra_prefixes=("", "encoder."),
        notes="braindecode#2007 Dist-DCRNN 12s encoder checkpoint from GitHub tsy935/eeg-gnn-ssl",
    ),
    "eegmamba": PretrainedCheckpointSpec(
        name="EEGMamba",
        converter="eegmamba",
        source="hf",
        repo_or_url="weighting666/EEGMamba",
        default_filename="pretrained_EEGMamba.pth",
        license="MIT",
        state_dict_keys=("model", "state_dict", "model_state_dict"),
        strip_prefixes=("module.", "backbone.", "model."),
        drop_prefixes=("proj_out.", "classifier.", "head.", "final_layer."),
        notes="braindecode#2014 EEGMamba TUEG pretrained backbone weights (weighting666/EEGMamba)",
    ),
    "sleepgpt": PretrainedCheckpointSpec(
        name="SleepGPT",
        converter="sleepgpt",
        source="figshare",
        repo_or_url="https://ndownloader.figshare.com/articles/30626870/versions/1",
        default_filename="ModelCheckpoint-epoch=79-val_acc=0.0000-val_score=4.2305.ckpt",
        license="CC-BY-4.0",
        state_dict_keys=("state_dict", "model_state_dict", "model"),
        strip_prefixes=("module.", "transformer.", "model."),
        drop_prefixes=(
            "mask_token",
            "Masked_docoder.",
            "Masked_docoder_fft.",
            "head.",
            "classifier.",
            "final_layer.",
        ),
        notes="braindecode#2172 SleepGPT Figshare 10.6084/m9.figshare.30626870 (Large preset)",
    ),
    "ndt3": PretrainedCheckpointSpec(
        name="NDT3",
        converter="ndt3",
        source="hf",
        repo_or_url="joel99/ndt3",
        default_filename="l2ulo75e/checkpoints/val-epoch=254-val_loss=0.4149.ckpt",
        license="CC-BY-NC-4.0",
        state_dict_keys=("state_dict", "model", "model_state_dict"),
        strip_prefixes=("module.", "model.", "backbone."),
        drop_prefixes=(
            "behavior_head.",
            "covariate_head.",
            "classifier.",
            "head.",
            "final_layer.",
        ),
        notes="braindecode#1975 NDT3 45M 2kh pretrained backbone (joel99/ndt3)",
    ),
    "mtm": PretrainedCheckpointSpec(
        name="MtM",
        converter="mtm",
        source="hf",
        repo_or_url="ibl-foundation-model/multi-NDT2-MtM-34-sessions",
        default_filename="model_best.pt",
        license="MIT",
        state_dict_keys=("state_dict", "model", "encoder"),
        notes="braindecode#2112 MtM IBL NDT2 multi-session backbone checkpoint",
    ),
    "eegresnet_attention": PretrainedCheckpointSpec(
        name="EEGResNetAttention",
        converter="eegresnet_attention",
        source="hf",
        repo_or_url="SenuaLab/EEG-IED-Detection",
        default_filename="models/resnet_attention/model.safetensors",
        license="CC-BY-4.0",
        notes="braindecode#2032 EEGResNetAttention IED checkpoint (SenuaLab/EEG-IED-Detection)",
    ),
    "biocodec": PretrainedCheckpointSpec(
        name="BioCodec",
        converter="biocodec",
        source="github",
        repo_or_url="https://github.com/klean2050/BioCodec-release/raw/main/biocodec_ckpt.pt",
        default_filename="biocodec_ckpt.pt",
        license="MIT",
        state_dict_keys=("model_state_dict", "state_dict", "model"),
        strip_prefixes=("module.", "_orig_mod.", "model."),
        notes="braindecode#2075 BioCodec pretrained codec checkpoint from GitHub klean2050/BioCodec-release",
    ),
    "cambrain": PretrainedCheckpointSpec(
        name="CaMBRAIN",
        converter="cambrain",
        source="hf",
        repo_or_url="Anyon99/CaMBRAIN",
        default_filename="ema_jepa_swiglu_full.safetensors",
        license="MIT",
        state_dict_keys=(
            "ema_encoder",
            "target_encoder",
            "context_encoder",
            "student",
            "state_dict",
            "model",
        ),
        strip_prefixes=("module.", "ema_encoder.", "target_encoder.", "model."),
        drop_prefixes=(
            "arm_predictor.",
            "jepa_predictor.",
            "predictor.",
            "head.",
            "classifier.",
            "final_layer.",
        ),
        notes="braindecode#2115 CaMBRAIN ema_jepa_swiglu_full checkpoint (Anyon99/CaMBRAIN)",
    ),
    # Available non-commercial / unmirrored / external-license checkpoints
    "lead": PretrainedCheckpointSpec(
        name="LEAD",
        converter="lead",
        source="hf",
        repo_or_url="YiheWang/LEAD",
        default_filename="checkpoints/LEAD/pretrain/LEAD/P-11-b1024-p50-g16-learnable-3D/nh8_el12_dm128_df256_seed41/checkpoint.pth",
        license="CC-BY-NC-SA-4.0",
        state_dict_keys=("model", "state_dict"),
        strip_prefixes=("module.", "backbone.", "model."),
        notes="braindecode#2147 LEAD non-commercial checkpoint (YiheWang/LEAD)",
    ),
    "lumamba": PretrainedCheckpointSpec(
        name="LuMamba",
        converter="lumamba",
        source="hf",
        repo_or_url="PulpBio/LuMamba",
        default_filename="LuMamba_LeJEPA_reconstruction_128slices.safetensors",
        license="CC-BY-ND-4.0",
        weights_only_code_untouched=True,
        state_dict_keys=("model", "state_dict"),
        strip_prefixes=("module.", "model."),
        drop_prefixes=("decoder_head.", "head.", "classifier.", "final_layer."),
        notes="braindecode#2168 LuMamba weights-only loader (CC-BY-ND-4.0, no model code modification)",
    ),
    "neurogpt": PretrainedCheckpointSpec(
        name="NeuroGPT",
        converter="neurogpt",
        source="hf",
        repo_or_url="wenhuic/Neuro-GPT",
        default_filename="pretrained_model/pytorch_model.bin",
        license="GPL-3.0",
        notes="braindecode#2139 Neuro-GPT checkpoint (wenhuic/Neuro-GPT)",
    ),
    "seegnificant": PretrainedCheckpointSpec(
        name="SEEGNificant",
        converter="seegnificant",
        source="github",
        repo_or_url="https://github.com/gmentz/seegnificant/raw/master/models/pretrained_seegnificant_21_subjets_seed_0.pt",
        default_filename="pretrained_seegnificant_21_subjets_seed_0.pt",
        license="Upstream",
        state_dict_keys=("model_state_dict", "state_dict", "model"),
        drop_prefixes=("taskHeads.", "head.", "classifier.", "final_layer."),
        notes="braindecode#2149 SEEGNificant multi-seed checkpoint (gmentz/seegnificant)",
    ),
    "brainpro": PretrainedCheckpointSpec(
        name="BrainPro",
        converter="brainpro",
        source="hf",
        repo_or_url="dycs/BrainPro-V1",
        default_filename="brainpro-base.pth",
        license="CBCR-1.0",
        state_dict_keys=("model", "state_dict", "model_state_dict"),
        strip_prefixes=("module.", "backbone.", "model."),
        drop_prefixes=("decoders.", "head.", "classifier.", "final_layer."),
        notes=(
            "braindecode#2131: dycs/BrainPro-V1 weights target upstream yi-ding-cs/BrainPro "
            "(encoders.{0,1,2}), incompatible with Braindecode's clean-room BrainPro"
        ),
    ),
    "mendr": PretrainedCheckpointSpec(
        name="MENDR",
        converter="mendr",
        source="hf",
        repo_or_url="MatthewChen37/MENDR-Manifold-Embedded-Neural-Data-Representations",
        default_filename="pretrained.pth",
        license="MIT",
        state_dict_keys=("state_dict", "model"),
        drop_prefixes=("filter_bank.n_", "filter_bank.window", "head.", "classifier."),
        notes="spdlearn/spd_learn#119 MENDR pretrained encoder (MIT)",
    ),
}

#: Models whose pretrained weights are pending release or currently unavailable.
UNAVAILABLE_CHECKPOINTS: dict[str, str] = {
    "NeurDuoEEG": "braindecode#2114 weights marked 'coming soon'",
    "NSP": "braindecode#2045 no public pretrained weights released",
    "CoCoTEEG": "braindecode#2116 no public pretrained weights released",
    "PHASE": "braindecode#2117 no public pretrained weights released",
    "UniDMFM": "braindecode#2136 no public pretrained weights released",
    "EEG2Rep": "braindecode#2137 no public pretrained weights released",
    "KASTBAR": "braindecode#2146 no public pretrained weights released",
    "Neuro2Semantic": "braindecode#2150 no public pretrained weights released",
    "MaskediEEGSSL": "braindecode#2151 no public pretrained weights released",
    "BIT": "braindecode#2154 no public pretrained weights released",
    "MdJPT": "braindecode#2156 no public pretrained weights released",
    "MiSTR": "braindecode#2160 no public pretrained weights released",
    "UniNTFM": "braindecode#2169 no public pretrained weights released",
    "Neural2Speech2": "braindecode#2171 no public pretrained weights released",
}


def register_converter(name: str) -> tp.Callable[[ConverterFn], ConverterFn]:
    """Decorator registering a checkpoint converter under *name*."""

    def decorator(fn: ConverterFn) -> ConverterFn:
        CONVERTERS[name] = fn
        return fn

    return decorator


def _walk_module_tensors(
    obj: tp.Any, prefix: str = "", out: dict[str, torch.Tensor] | None = None
) -> dict[str, torch.Tensor]:
    if out is None:
        out = {}
    if isinstance(obj, tp.Mapping):
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                out[f"{prefix}{k}"] = v
            elif isinstance(v, tp.Mapping) or hasattr(v, "__dict__"):
                _walk_module_tensors(v, f"{prefix}{k}.", out)
    elif hasattr(obj, "__dict__"):
        d = obj.__dict__
        if "_parameters" in d or "_modules" in d:
            for k, v in (d.get("_parameters") or {}).items():
                if isinstance(v, torch.Tensor):
                    out[f"{prefix}{k}"] = v
            for k, v in (d.get("_buffers") or {}).items():
                if isinstance(v, torch.Tensor):
                    out[f"{prefix}{k}"] = v
            for k, v in (d.get("_modules") or {}).items():
                _walk_module_tensors(v, f"{prefix}{k}.", out)
        else:
            for k, v in d.items():
                if isinstance(v, torch.Tensor):
                    out[f"{prefix}{k}"] = v
                elif isinstance(v, tp.Mapping) or hasattr(v, "__dict__"):
                    _walk_module_tensors(v, f"{prefix}{k}.", out)
    return out


def _extract_state_dict(
    raw: tp.Mapping[str, tp.Any], preferred_keys: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    cur: tp.Any = raw
    for _ in range(3):
        if not isinstance(cur, tp.Mapping):
            if hasattr(cur, "__dict__"):
                return _walk_module_tensors(cur)
            break
        if cur and all(isinstance(v, torch.Tensor) for v in cur.values()):
            return {str(k): v for k, v in cur.items()}
        for key in (
            *preferred_keys,
            "state_dict",
            "model_state_dict",
            "model_state",
            "model",
            "encoder",
            "net",
        ):
            if key in cur and (
                isinstance(cur[key], tp.Mapping) or hasattr(cur[key], "__dict__")
            ):
                cur = cur[key]
                break
        else:
            break
    if isinstance(cur, tp.Mapping):
        tensors = {str(k): v for k, v in cur.items() if isinstance(v, torch.Tensor)}
        if tensors:
            return tensors
        return _walk_module_tensors(cur)
    if hasattr(cur, "__dict__"):
        return _walk_module_tensors(cur)
    raise ValueError(
        f"Could not extract tensor state_dict from checkpoint of type {type(raw).__name__}."
    )


def _strip_prefixes(key: str, prefixes: tuple[str, ...]) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if prefix and key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _match_candidates(
    candidates: tp.Mapping[str, torch.Tensor],
    model: nn.Module,
    *,
    drop_prefixes: tuple[str, ...] = _DEFAULT_DROP,
    extra_prefixes: tuple[str, ...] = ("",),
) -> dict[str, torch.Tensor]:
    model_sd = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    for key, tensor in candidates.items():
        if key.startswith(drop_prefixes):
            continue
        for prefix in extra_prefixes:
            cand = f"{prefix}{key}"
            if cand in model_sd and tuple(model_sd[cand].shape) == tuple(tensor.shape):
                matched[cand] = tensor
                break
    return matched


def _convert_by_spec(
    raw_ckpt: dict[str, tp.Any],
    model: nn.Module,
    spec: PretrainedCheckpointSpec,
) -> dict[str, torch.Tensor]:
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    stripped = {
        _strip_prefixes(raw_key, spec.strip_prefixes): tensor
        for raw_key, tensor in sd.items()
    }
    return _match_candidates(
        stripped,
        model,
        drop_prefixes=spec.drop_prefixes,
        extra_prefixes=spec.extra_prefixes,
    )


for _key, _spec in CHECKPOINT_REGISTRY.items():
    CONVERTERS[_key] = functools.partial(_convert_by_spec, spec=_spec)


@register_converter("hear")
def _convert_hear(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["hear"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        if raw_key.startswith(("lm_head.", "projection_head.")):
            continue
        key = _strip_prefixes(raw_key, spec.strip_prefixes)
        if key.startswith("norm."):
            remapped[f"fc_norm.{key[len('norm.') :]}"] = tensor
        remapped[key] = tensor
    return _match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes)


@register_converter("singlem")
def _convert_singlem(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["singlem"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    cnn_map = {
        "cnn.conv1.": "cnn.0.",
        "cnn.LN1.": "cnn.2.",
        "cnn.conv2.": "cnn.6.",
        "cnn.LN2.": "cnn.8.",
        "cnn.conv3.": "cnn.12.",
    }
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, ("module.", "model."))
        for old, new in cnn_map.items():
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        else:
            if key == "Embedding.emb_token":
                key = "summary_token"
            elif key.startswith("Embedding.pos_embedding."):
                key = "local_pos." + key[len("Embedding.pos_embedding.") :]
            elif key.startswith("Embedding.linear_proj."):
                key = "local_input." + key[len("Embedding.linear_proj.") :]
            elif key.startswith("TransformerEncoder.ln_final."):
                key = "norm." + key[len("TransformerEncoder.ln_final.") :]
            elif key.startswith("DimRedLayer."):
                key = "readout." + key[len("DimRedLayer.") :]
            else:
                m = re.match(
                    r"^(?:Embedding\.Emb_Transformer_layers|TransformerEncoder\.Transformer_layers)\.(\d+)\.(.+)$",
                    key,
                )
                if m:
                    idx, sub = m.groups()
                    pfx = (
                        f"local_encoder.{idx}."
                        if key.startswith("Embedding.")
                        else f"encoder.{idx}."
                    )
                    sub_map = (
                        ("ln_1.", "0.fn.0."),
                        ("self_att_heads.concat_attn.", "0.fn.1.qkv."),
                        ("self_att_heads.concat_proj.", "0.fn.1.proj."),
                        ("ln_2.", "1.fn.0."),
                        ("mlp.W_1.", "1.fn.1.0."),
                        ("mlp.W_2.", "1.fn.1.2."),
                    )
                    for old_sub, new_sub in sub_map:
                        if sub.startswith(old_sub):
                            sub = new_sub + sub[len(old_sub) :]
                            break
                    key = pfx + sub
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("neurolm")
def _convert_neurolm(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["neurolm"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        if raw_key.startswith(("_orig_mod.domain_classifier.", "_orig_mod.wte.")):
            continue
        key = _strip_prefixes(
            raw_key, ("module.", "_orig_mod.", "VQ.", "encoder.", "model.")
        )
        if key.startswith("patch_embed.conv"):
            m = re.match(r"^patch_embed\.conv(\d+)\.(.+)$", key)
            if m:
                key = f"temporal_conv.stages.{int(m.group(1)) - 1}.0.{m.group(2)}"
        elif key.startswith("patch_embed.norm"):
            m = re.match(r"^patch_embed\.norm(\d+)\.(.+)$", key)
            if m:
                key = f"temporal_conv.stages.{int(m.group(1)) - 1}.1.{m.group(2)}"
        elif key.startswith("patch_embed.l.0."):
            key = "temporal_conv.proj.0." + key[len("patch_embed.l.0.") :]
        elif key.startswith("norm."):
            key = "fc_norm." + key[len("norm.") :]
        else:
            m = re.match(r"^blocks\.(\d+)\.(.+)$", key)
            if m:
                idx, sub = m.groups()
                for old_sub, new_sub in (
                    ("ln_1.", "0.fn.0."),
                    ("attn.c_attn.", "0.fn.1.qkv."),
                    ("attn.c_proj.", "0.fn.1.proj."),
                    ("ln_2.", "1.fn.0."),
                    ("mlp.c_fc.", "1.fn.1.0."),
                    ("mlp.c_proj.", "1.fn.1.3."),
                ):
                    if sub.startswith(old_sub):
                        sub = new_sub + sub[len(old_sub) :]
                        break
                key = f"encoder.{idx}.{sub}"
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("dcrnn")
def _convert_dcrnn(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["dcrnn"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    model_sd = model.state_dict()
    for raw_key, tensor in sd.items():
        m = re.match(
            r"^encoder\.encoding_cells\.(\d+)\.(dconv_gate|dconv_candidate)\.(weight|biases)$",
            raw_key,
        )
        if not m:
            continue
        idx, kind, param = m.groups()
        if param == "biases":
            cand = (
                f"cells.{idx}.{'gate_bias' if kind == 'dconv_gate' else 'candidate_bias'}"
            )
            if cand in model_sd and tuple(model_sd[cand].shape) == tuple(tensor.shape):
                matched[cand] = tensor
        else:
            cand = f"cells.{idx}.{'gates' if kind == 'dconv_gate' else 'candidate'}.projection.weight"
            if cand in model_sd:
                if tuple(model_sd[cand].shape) == tuple(tensor.shape):
                    matched[cand] = tensor
                elif tensor.ndim == 2 and tuple(model_sd[cand].shape) == tuple(
                    tensor.t().shape
                ):
                    matched[cand] = tensor.t().contiguous()
    return matched


@register_converter("eegmamba")
def _convert_eegmamba(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["eegmamba"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, ("module.", "backbone.", "model."))
        m = re.match(r"^encoder\.layers\.(\d+)\.(norm|mixer)\.(.+)$", key)
        if m:
            idx, part, rest = m.groups()
            key = f"layers.{idx}.fn.{0 if part == 'norm' else 1}.{rest}"
        elif key.startswith("encoder.norm_f."):
            key = "norm_f." + key[len("encoder.norm_f.") :]
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("sleepgpt")
def _convert_sleepgpt(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["sleepgpt"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, spec.strip_prefixes)
        if key.startswith("patch_embed."):
            key = "tokenizer." + key[len("patch_embed.") :]
        remapped[key] = tensor
    return _match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes)


@register_converter("ndt3")
def _convert_ndt3(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["ndt3"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    model_sd = model.state_dict()
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = raw_key
        if key == "start_of_sentence":
            key = "start_token"
        elif key == "backbone.space_encoder.weight":
            key = "space_embedding.weight"
            if (
                key in model_sd
                and tensor.ndim == 2
                and tensor.shape[0] > model_sd[key].shape[0]
                and tensor.shape[1] == model_sd[key].shape[1]
            ):
                tensor = tensor[: model_sd[key].shape[0]]
        elif key == "task_pipelines.spike_infill.readin.weight":
            key = "count_embedding.weight"
        elif key.startswith("task_pipelines.kinematic_linear.inp."):
            key = (
                "behavior_embedding." + key[len("task_pipelines.kinematic_linear.inp.") :]
            )
        else:
            m = re.match(r"^backbone\.layers\.(\d+)\.(mixer|mlp)\.(.+)$", key)
            if m:
                idx, part, rest = m.groups()
                if part == "mixer":
                    for old_s, new_s in (("Wqkv.", "qkv."), ("out_proj.", "projection.")):
                        if rest.startswith(old_s):
                            rest = new_s + rest[len(old_s) :]
                            break
                key = f"layers.{idx}.{rest}"
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("mtm")
def _convert_mtm(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["mtm"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    model_sd = model.state_dict()
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, ("module.", "model.", "encoder."))
        for old_p, new_p in (
            ("embedder.embed_spikes.", "embedder.0."),
            ("embedder.projection.", "embedder.2."),
            ("embedder.embed_space_pos.", "space_embedding."),
            ("embedder.embed_time_pos.", "time_embedding."),
            ("embedder.embed_prompt.", "prompt_embedding."),
            ("embedder.embed_session.", "session_embedding."),
            ("out_norm.", "norm."),
        ):
            if key.startswith(old_p):
                key = new_p + key[len(old_p) :]
                break
        else:
            m = re.match(r"^layers\.(\d+)\.(.+)$", key)
            if m:
                idx, sub = m.groups()
                for old_sub, new_sub in (
                    ("ln1.", "0.fn.0."),
                    ("attn.query.", "0.fn.1.queries."),
                    ("attn.key.", "0.fn.1.keys."),
                    ("attn.value.", "0.fn.1.values."),
                    ("attn.out_proj.", "0.fn.1.projection.1."),
                    ("ln2.", "1.fn.0."),
                    ("mlp.up_proj.", "1.fn.1.0."),
                    ("mlp.down_proj.", "1.fn.1.3."),
                ):
                    if sub.startswith(old_sub):
                        sub = new_sub + sub[len(old_sub) :]
                        break
                key = f"layers.{idx}.{sub}"
        if (
            key in model_sd
            and tensor.ndim == 2
            and model_sd[key].ndim == 2
            and tensor.shape[1] == model_sd[key].shape[1]
            and tensor.shape[0] > model_sd[key].shape[0]
            and key
            in {
                "space_embedding.0.weight",
                "time_embedding.0.weight",
                "session_embedding.weight",
            }
        ):
            tensor = tensor[: model_sd[key].shape[0]]
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("eegresnet_attention")
def _convert_eegresnet_attention(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["eegresnet_attention"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, spec.strip_prefixes)
        if key.startswith("stem.branch"):
            m = re.match(r"^stem\.branch(\d+)\.(.+)$", key)
            if m:
                key = f"backbone.0.{int(m.group(1)) - 1}.{m.group(2)}"
        elif key.startswith("layer"):
            m = re.match(r"^layer(\d+)\.(\d+)\.(.+)$", key)
            if m:
                layer_idx, block_idx, sub = int(m.group(1)), int(m.group(2)), m.group(3)
                bb_idx = 2 + (layer_idx - 1) * 2 + block_idx
                if sub.startswith(("conv1.", "bn1.", "conv2.", "bn2.")):
                    sub = (
                        {
                            "conv1": "main.0",
                            "bn1": "main.1",
                            "conv2": "main.3",
                            "bn2": "main.4",
                        }[sub.split(".", 1)[0]]
                        + "."
                        + sub.split(".", 1)[1]
                    )
                elif sub.startswith("downsample.0."):
                    sub = "shortcut.0." + sub[len("downsample.0.") :]
                elif sub.startswith("downsample.1."):
                    sub = "shortcut.1." + sub[len("downsample.1.") :]
                elif sub == "se.fc.0.weight":
                    sub = "se.fc1.weight"
                    if tensor.ndim == 2:
                        tensor = tensor.unsqueeze(-1).unsqueeze(-1)
                elif sub == "se.fc.2.weight":
                    sub = "se.fc2.weight"
                    if tensor.ndim == 2:
                        tensor = tensor.unsqueeze(-1).unsqueeze(-1)
                key = f"backbone.{bb_idx}.{sub}"
        elif key.startswith("temporal_attn.norm."):
            key = "norm." + key[len("temporal_attn.norm.") :]
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("lead")
def _convert_lead(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["lead"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    model_sd = model.state_dict()
    sr_keys = [
        "enc_embedding.sr_embeddings.hz_200",
        "enc_embedding.sr_embeddings.hz_100",
        "enc_embedding.sr_embeddings.hz_50",
    ]
    if "enc_embedding.sr_embedding.weight" in model_sd and all(k in sd for k in sr_keys):
        stacked = torch.stack([sd[k] for k in sr_keys], dim=0)
        if tuple(stacked.shape) == tuple(
            model_sd["enc_embedding.sr_embedding.weight"].shape
        ):
            matched["enc_embedding.sr_embedding.weight"] = stacked
    return matched


@register_converter("lumamba")
def _convert_lumamba(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["lumamba"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, spec.strip_prefixes)
        if key.startswith("channel_location_embedder.0."):
            key = (
                "channel_location_embedder." + key[len("channel_location_embedder.0.") :]
            )
        remapped[key] = tensor
    return _match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes)


@register_converter("neurogpt")
def _convert_neurogpt(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["neurogpt"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    qkv_parts: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, spec.strip_prefixes)
        if key.startswith("encoder.patch_embedding.shallownet.0."):
            remapped["chunk_stem.conv_time." + key.split(".0.", 1)[1]] = tensor
        elif key.startswith("encoder.patch_embedding.shallownet.1."):
            remapped["chunk_stem.conv_spat." + key.split(".1.", 1)[1]] = tensor
        elif key.startswith("encoder.patch_embedding.shallownet.2."):
            remapped["chunk_stem.bn." + key.split(".2.", 1)[1]] = tensor
        elif key.startswith("encoder.patch_embedding.projection.0."):
            remapped["chunk_stem.proj." + key.split(".0.", 1)[1]] = tensor
        elif key.startswith("embedder.embed_model.model.0."):
            remapped["chunk_proj." + key[len("embedder.embed_model.model.0.") :]] = tensor
        elif key.startswith("decoder.transformer.ln_f."):
            remapped["final_norm." + key[len("decoder.transformer.ln_f.") :]] = tensor
        else:
            m_enc = re.match(r"^encoder\.transformer\.(\d+)\.(.+)$", key)
            if m_enc:
                idx, sub = m_enc.groups()
                m_qkv = re.match(r"^0\.fn\.1\.(queries|keys|values)\.(weight|bias)$", sub)
                if m_qkv:
                    which, wb = m_qkv.groups()
                    qkv_parts.setdefault((idx, wb), {})[which] = tensor
                elif sub.startswith("0.fn.0."):
                    remapped[f"encoder_blocks.{idx}.norm1.{sub[len('0.fn.0.') :]}"] = (
                        tensor
                    )
                elif sub.startswith("0.fn.1.projection."):
                    remapped[
                        f"encoder_blocks.{idx}.attn.proj.{sub[len('0.fn.1.projection.') :]}"
                    ] = tensor
                elif sub.startswith("1.fn.0."):
                    remapped[f"encoder_blocks.{idx}.norm2.{sub[len('1.fn.0.') :]}"] = (
                        tensor
                    )
                elif sub.startswith("1.fn.1.0."):
                    remapped[
                        f"encoder_blocks.{idx}.mlp.fc1.{sub[len('1.fn.1.0.') :]}"
                    ] = tensor
                elif sub.startswith("1.fn.1.3."):
                    remapped[
                        f"encoder_blocks.{idx}.mlp.fc2.{sub[len('1.fn.1.3.') :]}"
                    ] = tensor
                continue
            m_dec = re.match(r"^decoder\.transformer\.h\.(\d+)\.(.+)$", key)
            if m_dec:
                idx, sub = m_dec.groups()
                if sub.startswith("ln_1."):
                    remapped[f"decoder_blocks.{idx}.0.fn.0.{sub[len('ln_1.') :]}"] = (
                        tensor
                    )
                elif sub == "attn.c_attn.weight" and tensor.ndim == 2:
                    q, k, v = tensor.t().chunk(3, dim=0)
                    remapped[f"decoder_blocks.{idx}.0.fn.1.queries.weight"] = (
                        q.contiguous()
                    )
                    remapped[f"decoder_blocks.{idx}.0.fn.1.keys.weight"] = k.contiguous()
                    remapped[f"decoder_blocks.{idx}.0.fn.1.values.weight"] = (
                        v.contiguous()
                    )
                elif sub == "attn.c_attn.bias":
                    q, k, v = tensor.chunk(3, dim=0)
                    remapped[f"decoder_blocks.{idx}.0.fn.1.queries.bias"] = q.contiguous()
                    remapped[f"decoder_blocks.{idx}.0.fn.1.keys.bias"] = k.contiguous()
                    remapped[f"decoder_blocks.{idx}.0.fn.1.values.bias"] = v.contiguous()
                elif sub == "attn.c_proj.weight" and tensor.ndim == 2:
                    remapped[f"decoder_blocks.{idx}.0.fn.1.projection.weight"] = (
                        tensor.t().contiguous()
                    )
                elif sub == "attn.c_proj.bias":
                    remapped[f"decoder_blocks.{idx}.0.fn.1.projection.bias"] = tensor
                elif sub.startswith("ln_2."):
                    remapped[f"decoder_blocks.{idx}.1.fn.0.{sub[len('ln_2.') :]}"] = (
                        tensor
                    )
                elif sub == "mlp.c_fc.weight" and tensor.ndim == 2:
                    remapped[f"decoder_blocks.{idx}.1.fn.1.0.weight"] = (
                        tensor.t().contiguous()
                    )
                elif sub == "mlp.c_fc.bias":
                    remapped[f"decoder_blocks.{idx}.1.fn.1.0.bias"] = tensor
                elif sub == "mlp.c_proj.weight" and tensor.ndim == 2:
                    remapped[f"decoder_blocks.{idx}.1.fn.1.3.weight"] = (
                        tensor.t().contiguous()
                    )
                elif sub == "mlp.c_proj.bias":
                    remapped[f"decoder_blocks.{idx}.1.fn.1.3.bias"] = tensor
    for (idx, wb), parts in qkv_parts.items():
        if {"queries", "keys", "values"} <= set(parts):
            remapped[f"encoder_blocks.{idx}.attn.qkv.{wb}"] = torch.cat(
                [parts["queries"], parts["keys"], parts["values"]], dim=0
            )
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("seegnificant")
def _convert_seegnificant(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["seegnificant"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, spec.strip_prefixes)
        if key.startswith("PatchEmbedding.shallownet."):
            key = "patch_stem." + key[len("PatchEmbedding.shallownet.") :]
        else:
            m_t = re.match(
                r"^TimeTransformerEncoder\.(\d+)\._(attn_layer_norm|attn|ffn_layer_norm|ffn)\.(.+)$",
                key,
            )
            if m_t:
                idx, part, rest = m_t.groups()
                slot = {
                    "attn_layer_norm": "0.fn.0",
                    "attn": "0.fn.1",
                    "ffn_layer_norm": "1.fn.0",
                    "ffn": "1.fn.1",
                }[part]
                key = f"time_blocks.{idx}.{slot}.{rest}"
            else:
                m_s = re.match(
                    r"^SpaceTransformerEncoder\.(\d+)\._(attn_layer_norm|attn|ffn_layer_norm|ffn)\.(.+)$",
                    key,
                )
                if m_s:
                    idx, part, rest = m_s.groups()
                    slot = {
                        "attn_layer_norm": "attn_norm",
                        "attn": "attn",
                        "ffn_layer_norm": "ffn_norm",
                        "ffn": "ffn",
                    }[part]
                    key = f"space_blocks.{idx}.{slot}.{rest}"
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("cambrain")
def _convert_cambrain(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["cambrain"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    swiglu_w13: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, spec.strip_prefixes)
        m_mamba = re.match(r"^mamba_blocks\.(\d+)\.mamba_fwd\.(.+)$", key)
        if m_mamba:
            key = f"mamba_blocks.{m_mamba.group(1)}.{m_mamba.group(2)}"
        else:
            m_sw = re.match(r"^swiglu_blocks\.(\d+)\.(w1|w2|w3)\.weight$", key)
            if m_sw:
                idx, which = m_sw.groups()
                if which == "w2":
                    remapped[f"swiglu_blocks.{idx}.3.weight"] = tensor
                else:
                    swiglu_w13.setdefault(idx, {})[which] = tensor
                continue
        remapped[key] = tensor
    for idx, parts in swiglu_w13.items():
        if "w1" in parts and "w3" in parts:
            remapped[f"swiglu_blocks.{idx}.0.weight"] = torch.cat(
                [parts["w1"], parts["w3"]], dim=0
            )
    matched.update(_match_candidates(remapped, model, drop_prefixes=spec.drop_prefixes))
    return matched


@register_converter("biocodec")
def _convert_biocodec(
    raw_ckpt: dict[str, tp.Any], model: nn.Module
) -> dict[str, torch.Tensor]:
    spec = CHECKPOINT_REGISTRY["biocodec"]
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    matched = _convert_by_spec(raw_ckpt, model, spec)
    remapped: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = _strip_prefixes(raw_key, ("module.", "_orig_mod.", "model."))
        if key.startswith("encoder.model."):
            key = "encoder." + key[len("encoder.model.") :]
            key = key.replace(".conv.conv.", ".conv.")
        elif key.startswith("decoder.model."):
            key = "final_layer." + key[len("decoder.model.") :]
            key = key.replace(".conv.conv.", ".conv.").replace(
                ".convtr.convtr.", ".convtr."
            )
        elif key.startswith("quantizer.vq.layers."):
            rest = key[len("quantizer.vq.layers.") :]
            m_q = re.match(r"^(\d+)\._codebook\.embed$", rest)
            if m_q:
                key = f"quantizer.layers.{m_q.group(1)}.codebook"
            else:
                key = f"quantizer.layers.{rest}"
        remapped[key] = tensor
    matched.update(_match_candidates(remapped, model, drop_prefixes=()))
    return matched


class _StubUnpickledObject:
    """Placeholder for missing third-party classes pickled inside checkpoint metadata."""

    def __init__(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        pass

    def __setstate__(self, state: tp.Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> tp.Any:
        if module == "torch._utils" or module.startswith(
            ("torch.", "collections", "builtins", "_codecs", "copyreg", "numpy")
        ):
            return super().find_class(module, name)
        return type(f"_Stub_{name}", (_StubUnpickledObject,), {})


def _make_stub_pickle_module() -> types.ModuleType:
    proxy = types.ModuleType("_stub_pickle")
    proxy.__dict__.update(pickle.__dict__)
    proxy.Unpickler = _StubUnpickler  # type: ignore[attr-defined]
    return proxy


def _load_torch_file_with_fallbacks(path: Path) -> dict[str, tp.Any]:
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        try:
            loaded = torch.load(path, map_location="cpu", weights_only=False)
        except ModuleNotFoundError:
            loaded = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
                pickle_module=_make_stub_pickle_module(),
            )
    if isinstance(loaded, dict):
        return loaded
    if hasattr(loaded, "__dict__"):
        return {"model": _walk_module_tensors(loaded)}
    raise ValueError(
        f"Checkpoint {path} did not deserialize to a dict (got {type(loaded).__name__})."
    )


def _load_raw_checkpoint_file(path: Path) -> dict[str, tp.Any]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device="cpu"))
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            members = [
                n
                for n in zf.namelist()
                if n.endswith((".ckpt", ".pt", ".pth", ".bin", ".safetensors"))
            ]
            if not members:
                raise ValueError(f"No checkpoint file found inside archive {path}.")
            data = zf.read(members[0])
            if members[0].endswith(".safetensors"):
                from safetensors.torch import load as load_safetensors_bytes

                return dict(load_safetensors_bytes(data))
            return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    return _load_torch_file_with_fallbacks(path)


def _load_url_checkpoint(target: str) -> dict[str, tp.Any]:
    try:
        loaded = torch.hub.load_state_dict_from_url(
            target, map_location="cpu", weights_only=True
        )
    except Exception:
        try:
            loaded = torch.hub.load_state_dict_from_url(
                target, map_location="cpu", weights_only=False
            )
        except Exception:
            hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
            hub_dir.mkdir(parents=True, exist_ok=True)
            fname = Path(target.split("?", 1)[0]).name or "checkpoint.bin"
            cached = hub_dir / fname
            if not cached.is_file():
                torch.hub.download_url_to_file(target, str(cached))
            if zipfile.is_zipfile(cached) and cached.suffix != ".zip":
                with zipfile.ZipFile(cached, "r") as zf:
                    if any(
                        n.endswith((".ckpt", ".pt", ".pth", ".bin", ".safetensors"))
                        for n in zf.namelist()
                    ):
                        zip_copy = cached.with_suffix(".zip")
                        cached.replace(zip_copy)
                        return _load_raw_checkpoint_file(zip_copy)
            return _load_raw_checkpoint_file(cached)
    if isinstance(loaded, dict):
        return loaded
    if hasattr(loaded, "__dict__"):
        return {"model": _walk_module_tensors(loaded)}
    raise ValueError(f"URL {target} did not return a dict checkpoint.")


def load_pretrained_with_converter(
    model: nn.Module,
    converter_name: str,
    *,
    repo_or_path: str | Path | None = None,
    filename: str | None = None,
    revision: str | None = None,
    strict: bool = False,
) -> tp.Any:
    """Download/load a pretrained checkpoint and apply a registered converter."""
    if converter_name not in CONVERTERS:
        available = ", ".join(sorted(CONVERTERS))
        raise ValueError(
            f"Unknown pretrained converter {converter_name!r}. Available: {available}."
        )
    spec = CHECKPOINT_REGISTRY.get(converter_name)
    if repo_or_path is None:
        if spec is None:
            raise ValueError(
                f"Converter {converter_name!r} has no default registry entry; "
                "provide repo_or_path explicitly."
            )
        target = spec.repo_or_url
    else:
        target = str(repo_or_path)

    local_path = Path(target)
    resolved_filename = (
        filename or (spec.default_filename if spec else None) or "pytorch_model.bin"
    )
    if local_path.is_file():
        raw_ckpt = _load_raw_checkpoint_file(local_path)
    elif local_path.is_dir():
        candidates = [
            local_path / resolved_filename,
            local_path / Path(resolved_filename).name,
            local_path / "model.safetensors",
            local_path / "pytorch_model.bin",
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"No checkpoint file found in local directory {local_path}."
            )
        raw_ckpt = _load_raw_checkpoint_file(found)
    elif target.startswith(("http://", "https://")):
        raw_ckpt = _load_url_checkpoint(target)
    else:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=target,
            filename=resolved_filename,
            revision=revision,
        )
        raw_ckpt = _load_raw_checkpoint_file(Path(downloaded))

    total = len(model.state_dict())
    converted = CONVERTERS[converter_name](raw_ckpt, model)
    if len(converted) == 0:
        raise RuntimeError(
            f"Pretrained converter {converter_name!r} matched 0/{total} keys on "
            f"{type(model).__name__} from {target!r}."
        )
    incompatible = model.load_state_dict(converted, strict=strict)
    missing = list(getattr(incompatible, "missing_keys", ()))
    unexpected = list(getattr(incompatible, "unexpected_keys", ()))
    matched = len(converted) - len(unexpected)
    LOGGER.info(
        "Loaded %d/%d keys (missing=%d, unexpected=%d) for %s via converter=%r from %s",
        matched,
        total,
        len(missing),
        len(unexpected),
        type(model).__name__,
        converter_name,
        target,
    )
    return incompatible

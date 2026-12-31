# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pretrained checkpoint converters and Hub/URL loaders for Braindecode models.

Supports the 10 permissive (MIT / CC-BY-4.0) pretrained checkpoints as well as
available non-commercial / unmirrored checkpoints (``LEAD``, ``LuMamba`` [weights-only,
no model code modification], ``NeuroGPT``, ``SEEGNificant``, ``CaMBRAIN``).
"""

from __future__ import annotations

import dataclasses
import functools
import typing as tp
from pathlib import Path

import torch
from torch import nn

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
    # 10 permissive (MIT / CC-BY-4.0) checkpoints
    "hear": PretrainedCheckpointSpec(
        name="HEAR",
        converter="hear",
        source="hf",
        repo_or_url="OrangeP0P/HEAR",
        default_filename="weights/base/checkpoint.pth",
        state_dict_keys=("student", "model", "state_dict"),
        strip_prefixes=("module.", "student.", "teacher.", "model."),
        notes="braindecode#2159 HEAR VQ/encoder checkpoint",
    ),
    "singlem": PretrainedCheckpointSpec(
        name="SingLEM",
        converter="singlem",
        source="hf",
        repo_or_url="ttlabtuat/SingLEM",
        default_filename="singlem_downstream_excluded.pt",
        state_dict_keys=("encoder_state_dict", "encoder", "state_dict", "model"),
        drop_prefixes=("head.", "classifier.", "fc.", "final_layer."),
        extra_prefixes=("", "encoder."),
        notes="braindecode#1998 SingLEM encoder_state_dict remapping",
    ),
    "neurolm": PretrainedCheckpointSpec(
        name="NeuroLM",
        converter="neurolm",
        source="hf",
        repo_or_url="Weibang/NeuroLM",
        default_filename="VQ.pt",
        state_dict_keys=("model", "state_dict"),
        drop_prefixes=(
            "decoder.",
            "lm_head.",
            "gpt.",
            "head.",
            "final_layer.",
            "cls_head.",
        ),
        extra_prefixes=("", "vq.", "encoder."),
        notes="braindecode#2143 NeuroLM VQ-tokenizer backbone checkpoint",
    ),
    "physiowave": PretrainedCheckpointSpec(
        name="PhysioWave",
        converter="physiowave",
        source="hf",
        repo_or_url="ForeverBlue/physiowave-t",
        default_filename="pytorch_model.bin",
        state_dict_keys=("model", "state_dict", "encoder"),
        drop_prefixes=("mask_token", "recon_head.", "decoder.", "head.", "final_layer."),
        notes="braindecode#1996 PhysioWave wavelet encoder checkpoint",
    ),
    "dcrnn": PretrainedCheckpointSpec(
        name="DCRNN",
        converter="dcrnn",
        source="github",
        repo_or_url="https://github.com/tsy935/eeg-gnn-ssl/raw/main/pretrained/dist_dcrnn_12s.pt",
        default_filename="dist_dcrnn_12s.pt",
        state_dict_keys=("model_state", "state_dict", "model"),
        drop_prefixes=("decoder.", "fc.", "head.", "final_layer."),
        extra_prefixes=("", "encoder."),
        notes="braindecode#2007 Dist-DCRNN 12s/60s encoder checkpoint",
    ),
    "eegmamba": PretrainedCheckpointSpec(
        name="EEGMamba",
        converter="eegmamba",
        source="github",
        repo_or_url="https://github.com/wjq-learning/EEGMamba/raw/main/pretrained_weights.pth",
        default_filename="pretrained_weights.pth",
        state_dict_keys=("model", "state_dict", "model_state_dict"),
        strip_prefixes=("module.", "backbone.", "model."),
        drop_prefixes=("proj_out.", "classifier.", "head.", "final_layer."),
        notes="braindecode#2014 EEGMamba TUEG pretrained backbone weights",
    ),
    "sleepgpt": PretrainedCheckpointSpec(
        name="SleepGPT",
        converter="sleepgpt",
        source="figshare",
        repo_or_url="https://ndownloader.figshare.com/articles/30626870/versions/1",
        default_filename="sleepgpt_base.pt",
        license="CC-BY-4.0",
        state_dict_keys=("model_state_dict", "state_dict", "model"),
        notes="braindecode#2172 SleepGPT Figshare 10.6084/m9.figshare.30626870",
    ),
    "ndt3": PretrainedCheckpointSpec(
        name="NDT3",
        converter="ndt3",
        source="hf",
        repo_or_url="joel99/ndt3-45m",
        default_filename="model.safetensors",
        strip_prefixes=("module.", "model.", "backbone."),
        drop_prefixes=(
            "behavior_head.",
            "covariate_head.",
            "classifier.",
            "head.",
            "final_layer.",
        ),
        notes="braindecode#1975 NDT3 45M/350M pretrained backbone",
    ),
    "mtm": PretrainedCheckpointSpec(
        name="MtM",
        converter="mtm",
        source="hf",
        repo_or_url="ibl-neuro/mtm",
        default_filename="pytorch_model.bin",
        notes="braindecode#2112 MtM IBL NDT1/NDT2 backbone checkpoint",
    ),
    "eegresnet_attention": PretrainedCheckpointSpec(
        name="EEGResNetAttention",
        converter="eegresnet_attention",
        source="hf",
        repo_or_url="SenuaLab/EEG-IED-Detection",
        default_filename="pytorch_model.bin",
        notes="braindecode#2032 EEGResNetAttention IED checkpoint",
    ),
    # Available non-commercial / unmirrored checkpoints
    "lead": PretrainedCheckpointSpec(
        name="LEAD",
        converter="lead",
        source="hf",
        repo_or_url="YiheWang/LEAD",
        default_filename="pytorch_model.bin",
        license="CC-BY-NC-SA-4.0",
        state_dict_keys=("model", "state_dict"),
        strip_prefixes=("module.", "backbone.", "model."),
        notes="braindecode#2147 LEAD non-commercial checkpoint",
    ),
    "lumamba": PretrainedCheckpointSpec(
        name="LuMamba",
        converter="lumamba",
        source="hf",
        repo_or_url="PulpBio/LuMamba",
        default_filename="pytorch_model.bin",
        license="CC-BY-ND-4.0",
        weights_only_code_untouched=True,
        state_dict_keys=("model", "state_dict"),
        notes="braindecode#2168 LuMamba weights-only loader (no model code modification)",
    ),
    "neurogpt": PretrainedCheckpointSpec(
        name="NeuroGPT",
        converter="neurogpt",
        source="hf",
        repo_or_url="wenhuic/Neuro-GPT",
        default_filename="pytorch_model.bin",
        license="Upstream",
        notes="braindecode#2139 Neuro-GPT checkpoint",
    ),
    "seegnificant": PretrainedCheckpointSpec(
        name="SEEGNificant",
        converter="seegnificant",
        source="github",
        repo_or_url="https://github.com/gmentz/seegnificant/raw/main/checkpoints/seed_0.pt",
        default_filename="seed_0.pt",
        license="Upstream",
        state_dict_keys=("model_state_dict", "state_dict", "model"),
        notes="braindecode#2149 SEEGNificant multi-seed checkpoint",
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
        drop_prefixes=("head.", "classifier.", "final_layer."),
        notes="braindecode#2131 BrainPro-V1 pretrained checkpoint",
    ),
    "cambrain": PretrainedCheckpointSpec(
        name="CaMBRAIN",
        converter="cambrain",
        source="github",
        repo_or_url="https://github.com/cambrain/cambrain/raw/main/ema_jepa_swiglu_full.pt",
        default_filename="ema_jepa_swiglu_full.pt",
        license="Upstream",
        state_dict_keys=(
            "ema_encoder",
            "target_encoder",
            "context_encoder",
            "student",
            "state_dict",
        ),
        strip_prefixes=("module.", "ema_encoder.", "target_encoder.", "model."),
        drop_prefixes=("predictor.", "head.", "classifier.", "final_layer."),
        notes="braindecode#2115 CaMBRAIN ema_jepa_swiglu_full checkpoint",
    ),
}

#: Models whose pretrained weights are pending release or currently unavailable.
UNAVAILABLE_CHECKPOINTS: dict[str, str] = {
    "BioCodec": "braindecode/biocodec-pretrained pending upload (upstream klean2050/BioCodec-release MIT)",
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


def _extract_state_dict(
    raw: tp.Mapping[str, tp.Any], preferred_keys: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    cur: tp.Any = raw
    for _ in range(3):
        if not isinstance(cur, tp.Mapping):
            break
        if cur and all(isinstance(v, torch.Tensor) for v in cur.values()):
            return {str(k): v for k, v in cur.items()}
        for key in (
            *preferred_keys,
            "state_dict",
            "model_state_dict",
            "model",
            "encoder",
            "net",
        ):
            if key in cur and isinstance(cur[key], tp.Mapping):
                cur = cur[key]
                break
        else:
            break
    if isinstance(cur, tp.Mapping):
        return {str(k): v for k, v in cur.items() if isinstance(v, torch.Tensor)}
    raise ValueError(
        f"Could not extract tensor state_dict from checkpoint of type {type(raw).__name__}."
    )


def _convert_by_spec(
    raw_ckpt: dict[str, tp.Any],
    model: nn.Module,
    spec: PretrainedCheckpointSpec,
) -> dict[str, torch.Tensor]:
    sd = _extract_state_dict(raw_ckpt, spec.state_dict_keys)
    model_sd = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    for raw_key, tensor in sd.items():
        key = raw_key
        changed = True
        while changed:
            changed = False
            for prefix in spec.strip_prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        if key.startswith(spec.drop_prefixes):
            continue
        for prefix in spec.extra_prefixes:
            cand = f"{prefix}{key}"
            if cand in model_sd and tuple(model_sd[cand].shape) == tuple(tensor.shape):
                matched[cand] = tensor
                break
    return matched


for _key, _spec in CHECKPOINT_REGISTRY.items():
    CONVERTERS[_key] = functools.partial(_convert_by_spec, spec=_spec)


def _load_raw_checkpoint_file(path: Path) -> dict[str, tp.Any]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device="cpu"))
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Checkpoint {path} did not deserialize to a dict (got {type(loaded).__name__})."
        )
    return loaded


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
    if local_path.is_file():
        raw_ckpt = _load_raw_checkpoint_file(local_path)
    elif target.startswith(("http://", "https://")):
        loaded = torch.hub.load_state_dict_from_url(
            target, map_location="cpu", weights_only=True
        )
        if not isinstance(loaded, dict):
            raise ValueError(f"URL {target} did not return a dict checkpoint.")
        raw_ckpt = loaded
    else:
        from huggingface_hub import hf_hub_download

        resolved_filename = (
            filename or (spec.default_filename if spec else None) or "pytorch_model.bin"
        )
        downloaded = hf_hub_download(
            repo_id=target,
            filename=resolved_filename,
            revision=revision,
        )
        raw_ckpt = _load_raw_checkpoint_file(Path(downloaded))

    converted = CONVERTERS[converter_name](raw_ckpt, model)
    return model.load_state_dict(converted, strict=strict)

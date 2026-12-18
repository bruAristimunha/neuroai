# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""YAML-driven EEG-X v2 (``eegx_hybrid_v2``, default ``d8w64``) pretraining on HPU/GPU.

Implements the asymmetric masked autoencoder + SoftDiCT objective from
arXiv:2511.08861 / Emotiv EEG-X v2 around ``braindecode.models.EEGX`` so the
trained encoder exports directly via ``encoder.save_pretrained(...)`` and
reloads with ``EEGX.from_pretrained(..., strict=True)``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import logging
import math
import os
import re
import time
import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import mne
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from braindecode.functional import scaled_dot_product_attention, sinusoidal_positional_encoding
from braindecode.models import EEGX
from braindecode.models.eegx import _ContextLayer
from braindecode.modules import FeedForwardBlock
from braindecode.modules.layers import RMSNorm

LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s %(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

TUH_19: tuple[str, ...] = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T7",
    "T8",
    "P7",
    "P8",
    "Fz",
    "Cz",
    "Pz",
)

_LEGACY_ALIASES: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

_TUH_19_LOWER: dict[str, str] = {ch.lower(): ch for ch in TUH_19}


def normalize_tuh_channel_name(raw_name: str) -> str:
    """Normalize clinical TUH/BIDS channel names (``EEG *-REF`` + T3/T4/T5/T6)."""
    s = raw_name.strip()
    s = re.sub(r"^EEG\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"-(REF|LE|AR|AVG)$", "", s, flags=re.IGNORECASE)
    s = s.strip().upper()
    s = _LEGACY_ALIASES.get(s, s)
    return _TUH_19_LOWER.get(s.lower(), s)


def _subject_id_from_path(path: Path) -> str:
    """Extract subject ID from BIDS (``sub-XXXX``) or TUH EDF (``aaaaaaaa_s001_t000.edf``)."""
    for part in path.parts:
        if part.startswith("sub-"):
            return part
    stem = path.stem
    return stem.split("_")[0]


def discover_tuab_files(data_roots: list[str]) -> list[tuple[str, str]]:
    """Return sorted ``(filepath, subject_id)`` pairs across configured roots."""
    exts = (".edf", ".bdf", ".vhdr", ".set", ".fif")
    found: list[tuple[str, str]] = []
    for root in data_roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for p in root_path.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                found.append((str(p), _subject_id_from_path(p)))
    found.sort(key=lambda item: item[0])
    return found


def _read_raw_any(filepath: str) -> mne.io.BaseRaw:
    suffix = Path(filepath).suffix.lower()
    if suffix == ".edf":
        return mne.io.read_raw_edf(filepath, preload=True, verbose="ERROR")
    if suffix == ".bdf":
        return mne.io.read_raw_bdf(filepath, preload=True, verbose="ERROR")
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(filepath, preload=True, verbose="ERROR")
    if suffix == ".set":
        return mne.io.read_raw_eeglab(filepath, preload=True, verbose="ERROR")
    if suffix == ".fif":
        return mne.io.read_raw_fif(filepath, preload=True, verbose="ERROR")
    raise ValueError(f"Unsupported EEG format: {filepath}")


def _preprocess_one_recording(
    args: tuple[str, float, float, float, int, float, float],
) -> tuple[str, np.ndarray | None, str | None]:
    """Preprocess one recording to float16 windows ``(N, 19, n_times)``."""
    filepath, sfreq_target, l_freq, h_freq, n_times, clamp, min_sfreq = args
    try:
        raw = _read_raw_any(filepath)
        if raw.info["sfreq"] < min_sfreq:
            return filepath, None, f"low_sfreq:{raw.info['sfreq']}"

        # Map raw channel names -> canonical TUH_19
        canon_to_raw: dict[str, str] = {}
        for ch in raw.ch_names:
            norm = normalize_tuh_channel_name(ch)
            if norm in TUH_19 and norm not in canon_to_raw:
                canon_to_raw[norm] = ch

        if len(canon_to_raw) < len(TUH_19):
            missing = [c for c in TUH_19 if c not in canon_to_raw]
            return filepath, None, f"missing_channels:{len(missing)}"

        picks = [canon_to_raw[c] for c in TUH_19]
        # Important: always pick AND reorder_channels to align with TUH_19 / colin27_1005
        raw.pick(picks).reorder_channels(picks)

        # Zero-phase Hamming FIR bandpass 0.5-45 Hz + resample to 128 Hz
        raw.filter(
            l_freq=l_freq,
            h_freq=h_freq,
            fir_design="firwin",
            fir_window="hamming",
            phase="zero",
            verbose="ERROR",
        )
        if abs(raw.info["sfreq"] - sfreq_target) > 1e-3:
            raw.resample(sfreq_target, verbose="ERROR")

        data = raw.get_data().astype(np.float32, copy=False)  # (19, T)
        if not np.isfinite(data).all():
            return filepath, None, "non_finite"

        # Per-recording per-channel z-score clipped to [-15, 15]
        mean = data.mean(axis=-1, keepdims=True)
        std = data.std(axis=-1, keepdims=True)
        if (std < 1e-12).any():
            return filepath, None, "flat_channel"
        data = np.clip((data - mean) / (std + 1e-8), -clamp, clamp)

        n_win = data.shape[-1] // n_times
        if n_win < 1:
            return filepath, None, "too_short"

        trimmed = data[:, : n_win * n_times]
        windows = trimmed.reshape(len(TUH_19), n_win, n_times).transpose(1, 0, 2)
        return filepath, windows.astype(np.float16), None
    except Exception as exc:  # noqa: BLE001
        return filepath, None, f"error:{type(exc).__name__}"


def prepare_tuab_memmap_cache(cfg: dict[str, tp.Any]) -> Path:
    """Build disk-backed float16 memmap files for train and val windows."""
    data_cfg = cfg["data"]
    cache_dir = Path(data_cfg["cache_dir"])
    meta_path = cache_dir / "meta.json"
    if meta_path.exists() and not data_cfg.get("rebuild_cache", False):
        LOGGER.info("Using existing TUAB memmap cache at %s", cache_dir)
        return cache_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    primary_roots: list[str] = list(data_cfg.get("bids_roots", []))
    fallback_roots: list[str] = list(data_cfg.get("fallback_roots", []))

    files = discover_tuab_files(primary_roots)
    used_roots = primary_roots
    if not files and fallback_roots:
        LOGGER.warning(
            "No EEG files found in primary BIDS roots %s; falling back to %s",
            primary_roots,
            fallback_roots,
        )
        files = discover_tuab_files(fallback_roots)
        used_roots = fallback_roots

    if not files:
        raise FileNotFoundError(
            f"No EEG recordings found in {primary_roots} or {fallback_roots}"
        )

    max_recordings = data_cfg.get("max_recordings")
    if max_recordings is not None:
        files = files[: int(max_recordings)]

    # Subject-level train/val split (deterministic)
    seed = int(cfg.get("seed", 42))
    val_ratio = float(data_cfg.get("val_ratio", 0.1))
    subjects = sorted({subj for _, subj in files})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(subjects))
    n_val_subj = max(1, int(round(len(subjects) * val_ratio)))
    val_subjects = {subjects[i] for i in perm[:n_val_subj]}

    train_files = [fp for fp, subj in files if subj not in val_subjects]
    val_files = [fp for fp, subj in files if subj in val_subjects]
    LOGGER.info(
        "Discovered %d recordings (%d subjects): %d train files, %d val files (roots=%s)",
        len(files),
        len(subjects),
        len(train_files),
        len(val_files),
        used_roots,
    )

    sfreq = float(data_cfg.get("sfreq", 128.0))
    l_freq = float(data_cfg.get("l_freq", 0.5))
    h_freq = float(data_cfg.get("h_freq", 45.0))
    n_times = int(data_cfg.get("n_times", 1280))
    clamp = float(data_cfg.get("clamp", 15.0))
    min_sfreq = float(data_cfg.get("min_sfreq", 100.0))
    n_workers = int(data_cfg.get("preprocess_workers", min(32, os.cpu_count() or 8)))

    split_counts: dict[str, int] = {}
    skip_reasons: dict[str, int] = {}

    for split_name, split_files in (("train", train_files), ("val", val_files)):
        dat_path = cache_dir / f"{split_name}_windows.dat"
        total_windows = 0
        ok_files = 0
        t0 = time.time()
        work_items = [
            (fp, sfreq, l_freq, h_freq, n_times, clamp, min_sfreq) for fp in split_files
        ]
        with dat_path.open("wb") as fout:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                for i, (_fp, windows, err) in enumerate(
                    pool.map(_preprocess_one_recording, work_items, chunksize=4), 1
                ):
                    if err is not None or windows is None:
                        key = err or "unknown"
                        skip_reasons[key] = skip_reasons.get(key, 0) + 1
                    else:
                        fout.write(np.ascontiguousarray(windows).tobytes())
                        total_windows += int(windows.shape[0])
                        ok_files += 1
                    if i % 250 == 0 or i == len(split_files):
                        LOGGER.info(
                            "[%s] processed %d/%d files | ok=%d | windows=%d | %.1fs",
                            split_name,
                            i,
                            len(split_files),
                            ok_files,
                            total_windows,
                            time.time() - t0,
                        )
        split_counts[split_name] = total_windows

    meta = {
        "used_roots": used_roots,
        "n_chans": len(TUH_19),
        "channels": list(TUH_19),
        "n_times": n_times,
        "sfreq": sfreq,
        "dtype": "float16",
        "train_windows": split_counts["train"],
        "val_windows": split_counts["val"],
        "n_subjects_total": len(subjects),
        "n_subjects_val": len(val_subjects),
        "skip_reasons": skip_reasons,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    LOGGER.info("Saved TUAB memmap cache metadata: %s", json.dumps(meta))
    return cache_dir


class MemmapWindowDataset(Dataset):
    """Disk-backed memory-mapped dataset of ``(N, 19, n_times)`` float16 EEG windows."""

    def __init__(self, dat_path: Path, n_windows: int, n_chans: int, n_times: int) -> None:
        self.dat_path = str(dat_path)
        self.shape = (n_windows, n_chans, n_times)
        self._mm: np.memmap | None = None

    def _ensure_open(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.dat_path, dtype=np.float16, mode="r", shape=self.shape)
        return self._mm

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        arr = np.array(self._ensure_open()[idx], dtype=np.float32, copy=True)
        return torch.from_numpy(arr)


class StableAdamW(torch.optim.Optimizer):
    """AdamW with per-parameter RMS update clipping (Wortsman et al., 2023)."""

    def __init__(
        self,
        params: tp.Iterable[torch.nn.Parameter],
        lr: float = 2.4e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-9,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: tp.Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("StableAdamW does not support sparse gradients")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                # RMS stabilization: clamp update RMS to <= 1.0 (pure tensor op on HPU)
                rms = grad.pow(2).div(exp_avg_sq.div(bc2).add(eps * eps)).mean().sqrt()
                scale = (lr / bc1) / torch.clamp(rms, min=1.0)
                p.add_((exp_avg / denom).mul(-scale))
        return loss


class SoftDiCTLoss(nn.Module):
    """Random dilated-convolution soft dictionary loss (arXiv:2511.08861)."""

    def __init__(
        self,
        kernels: tuple[int, ...] = (9, 15),
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        groups: int = 8,
        n_atoms: int = 32,
        tau: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.kernels = kernels
        self.dilations = dilations
        self.groups = groups
        self.n_atoms = n_atoms
        self.tau = tau

        gen = torch.Generator().manual_seed(seed)
        self._bank_keys: list[tuple[str, int]] = []
        for k in kernels:
            for d in dilations:
                w = torch.randn(groups * n_atoms, 1, k, generator=gen, dtype=torch.float32)
                w = w - w.mean(dim=-1, keepdim=True)
                w = w / (w.norm(dim=-1, keepdim=True) + 1e-8)
                buf_name = f"bank_k{k}_d{d}"
                self.register_buffer(buf_name, w, persistent=False)
                self._bank_keys.append((buf_name, d))

    def _soft_codes(self, x: torch.Tensor, weight: torch.Tensor, dilation: int) -> torch.Tensor:
        # Run dilated conv1d + softmax in bf16 on Gaudi MME
        resp = F.conv1d(x, weight, dilation=dilation)  # (B*C, G*K, T')
        bc, _, t_out = resp.shape
        resp = resp.view(bc, self.groups, self.n_atoms, t_out)
        return F.softmax(resp / self.tau, dim=2)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        b, c, t = pred.shape
        conv_dtype = torch.bfloat16 if pred.device.type == "hpu" else torch.float32
        pred_1d = pred.to(conv_dtype).reshape(b * c, 1, t)
        tgt_1d = target.detach().to(conv_dtype).reshape(b * c, 1, t)
        total = pred_1d.new_zeros((), dtype=torch.float32)
        for buf_name, dilation in self._bank_keys:
            w = getattr(self, buf_name).to(device=pred_1d.device, dtype=conv_dtype)
            p_code = self._soft_codes(pred_1d, w, dilation)
            with torch.no_grad():
                t_code = self._soft_codes(tgt_1d, w, dilation)
            total = total + F.mse_loss(p_code, t_code).float()
        return total / len(self._bank_keys)


class _CrossAttentionPredictorLayer(nn.Module):
    """1-layer cross-attention predictor (masked queries -> visible context)."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden_dim: int,
        drop_prob: float = 0.1,
        residual_scale: float = 1e-8,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.rms_norm_eps = rms_norm_eps
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.ffn = FeedForwardBlock(
            dim,
            expansion=1,
            hidden_features=hidden_dim,
            activation=nn.GELU,
            drop_p=0.0,
            output_drop_p=drop_prob,
        )
        self.attn_norm = RMSNorm(dim, eps=rms_norm_eps)
        self.ffn_norm = RMSNorm(dim, eps=rms_norm_eps)
        self.attn_drop = nn.Dropout(drop_prob)
        self.residual_drop = nn.Dropout(drop_prob)
        self.attn_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.ffn_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, n_q, dim = queries.shape
        n_kv = context.shape[1]
        q = self.q_proj(queries).reshape(b, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = (
            self.kv_proj(context)
            .reshape(b, n_kv, 2, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        norm_dtype = torch.promote_types(q.dtype, torch.float32)
        q = F.rms_norm(q.to(norm_dtype), (self.head_dim,), None, self.rms_norm_eps).to(q.dtype)
        k = F.rms_norm(k.to(norm_dtype), (self.head_dim,), None, self.rms_norm_eps).to(k.dtype)
        attn = scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0
        )
        out = self.out_proj(attn.transpose(1, 2).reshape(b, n_q, dim))
        x = self.attn_norm(queries + self.residual_drop(self.attn_scale * out))
        return self.ffn_norm(x + self.residual_drop(self.ffn_scale * self.ffn(x)))


class EEGXPretrainModule(pl.LightningModule):
    """Asymmetric masked autoencoder + SoftDiCT pretraining for ``EEGX`` v2."""

    def __init__(self, cfg: dict[str, tp.Any]) -> None:
        super().__init__()
        self.cfg = cfg
        mcfg = cfg["model"]
        ocfg = cfg["optim"]
        lcfg = cfg["loss"]

        self.patch_size = int(mcfg.get("patch_size", 32))
        self.embed_dim = int(mcfg.get("embed_dim", 64))
        self.n_layers = int(mcfg.get("n_layers", 8))
        self.n_heads = int(mcfg.get("n_heads", 8))
        self.hidden_dim = int(mcfg.get("hidden_dim", 4 * self.embed_dim))
        self.decoder_layers = int(mcfg.get("decoder_layers", 4))
        self.drop_prob = float(mcfg.get("drop_prob", 0.1))
        self.residual_scale = float(mcfg.get("residual_scale", 1e-8))
        self.rms_norm_eps = float(mcfg.get("rms_norm_eps", 1e-6))
        self.mask_ratio = float(mcfg.get("mask_ratio", 0.75))
        self.n_times = int(cfg["data"].get("n_times", 1280))

        self.encoder = EEGX(
            n_chans=len(TUH_19),
            n_times=self.n_times,
            n_outputs=2,
            montage="tuh",
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_dim=self.hidden_dim,
            drop_prob=self.drop_prob,
            residual_scale=self.residual_scale,
            rms_norm_eps=self.rms_norm_eps,
        )

        # final_layer is unused during SSL pretraining; freeze it so DDP has no unused params
        for p in self.encoder.final_layer.parameters():
            p.requires_grad_(False)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.predictor = _CrossAttentionPredictorLayer(
            dim=self.embed_dim,
            n_heads=self.n_heads,
            hidden_dim=self.hidden_dim,
            drop_prob=self.drop_prob,
            residual_scale=self.residual_scale,
            rms_norm_eps=self.rms_norm_eps,
        )
        self.decoder = nn.Sequential(
            *[
                _ContextLayer(
                    self.embed_dim,
                    self.n_heads,
                    self.hidden_dim,
                    self.drop_prob,
                    nn.GELU,
                    self.residual_scale,
                    self.rms_norm_eps,
                )
                for _ in range(self.decoder_layers)
            ]
        )
        self.reconstruct_head = nn.Sequential(
            RMSNorm(self.embed_dim, eps=self.rms_norm_eps),
            nn.Linear(self.embed_dim, self.patch_size),
        )

        self.softdict = SoftDiCTLoss(
            kernels=tuple(lcfg.get("kernels", [9, 15])),
            dilations=tuple(lcfg.get("dilations", [1, 2, 4, 8, 16])),
            groups=int(lcfg.get("groups", 8)),
            n_atoms=int(lcfg.get("n_atoms", 32)),
            tau=float(lcfg.get("tau", 1.0)),
            seed=int(cfg.get("seed", 42)),
        )
        self.softdict_weight = float(lcfg.get("softdict_weight", 1.0))

        self.lr = float(ocfg.get("lr", 2.4e-4))
        self.min_lr = float(ocfg.get("min_lr", 1e-5))
        self.betas = tuple(float(b) for b in ocfg.get("betas", [0.9, 0.95]))
        self.eps = float(ocfg.get("eps", 1e-9))
        self.weight_decay = float(ocfg.get("weight_decay", 0.01))
        self.warmup_epochs = int(ocfg.get("warmup_epochs", 10))
        self.max_epochs = int(cfg["trainer"].get("max_epochs", 100))

    def _token_pos_embeddings(
        self, n_patches: int, n_chans: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        tok = self.encoder.tokenizer
        spatial = tok.spatial_encoding[list(tok.channel_indices)].to(device=device, dtype=dtype)
        temporal = sinusoidal_positional_encoding(
            n_patches,
            self.embed_dim,
            base=tok.temporal_freq_base,
            device=device,
            dtype=dtype,
        )
        # (1, P, C, D) -> (1, P*C, D)
        return (spatial.unsqueeze(0).unsqueeze(0) + temporal.unsqueeze(0).unsqueeze(2)).reshape(
            1, n_patches * n_chans, self.embed_dim
        )

    def forward_pretrain(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 75% masked forward pass; return ``(total_loss, raw_mse, softdict_loss)``."""
        b, c, t = x.shape
        n_patches = t // self.patch_size
        n_tokens = n_patches * c
        n_mask = int(round(n_tokens * self.mask_ratio))
        n_vis = n_tokens - n_mask

        # 1. Tokenize full input using EEGX's hybrid time+spectral tokenizer
        tokens = self.encoder.tokenizer(x)  # (B, N, D)

        # 2. Sample per-sample random permutation for 75% masking
        noise = torch.rand(b, n_tokens, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_vis = ids_shuffle[:, :n_vis]
        ids_mask = ids_shuffle[:, n_vis:]

        # 3. Visible-only encoder
        vis_tokens = torch.gather(
            tokens, dim=1, index=ids_vis.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        )
        vis_encoded = self.encoder.encoder(vis_tokens)  # (B, N_vis, D)

        # 4. 1-layer cross-attention predictor for masked tokens
        pos_embed = self._token_pos_embeddings(n_patches, c, x.device, vis_encoded.dtype)
        mask_pos = torch.gather(
            pos_embed.expand(b, -1, -1),
            dim=1,
            index=ids_mask.unsqueeze(-1).expand(-1, -1, self.embed_dim),
        )
        mask_queries = self.mask_token.to(vis_encoded.dtype).expand(b, n_mask, -1) + mask_pos
        pred_masked = self.predictor(mask_queries, vis_encoded)

        # 5. Unshuffle + 4-layer decoder
        full_tokens = torch.cat([vis_encoded, pred_masked], dim=1)
        full_tokens = torch.gather(
            full_tokens, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        )
        decoded = self.decoder(full_tokens)  # (B, N, D)
        pred_patches = self.reconstruct_head(decoded)  # (B, P*C, L)

        # Target patches in identical time-major, channel-minor order: (B, P*C, L)
        target_patches = (
            x[:, :, : n_patches * self.patch_size]
            .reshape(b, c, n_patches, self.patch_size)
            .permute(0, 2, 1, 3)
            .reshape(b, n_tokens, self.patch_size)
        )

        # Masked-patch MSE (in float32)
        pred_masked_patches = torch.gather(
            pred_patches, dim=1, index=ids_mask.unsqueeze(-1).expand(-1, -1, self.patch_size)
        )
        tgt_masked_patches = torch.gather(
            target_patches, dim=1, index=ids_mask.unsqueeze(-1).expand(-1, -1, self.patch_size)
        )
        raw_mse = F.mse_loss(pred_masked_patches.float(), tgt_masked_patches.float())

        # Reconstruct full waveform (B, C, T) for SoftDiCT
        x_hat = (
            pred_patches.reshape(b, n_patches, c, self.patch_size)
            .permute(0, 2, 1, 3)
            .reshape(b, c, n_patches * self.patch_size)
        )
        x_tgt = x[:, :, : n_patches * self.patch_size]
        dict_loss = self.softdict(x_hat, x_tgt)

        total_loss = raw_mse + self.softdict_weight * dict_loss
        return total_loss, raw_mse, dict_loss

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        del batch_idx
        loss, raw_mse, dict_loss = self.forward_pretrain(batch)
        self.log("train_raw", raw_mse, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_dict", dict_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        del batch_idx
        loss, raw_mse, dict_loss = self.forward_pretrain(batch)
        self.log("val_raw", raw_mse, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_dict", dict_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def configure_optimizers(self) -> dict[str, tp.Any]:
        optimizer = StableAdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.lr,
            betas=self.betas,  # type: ignore[arg-type]
            eps=self.eps,
            weight_decay=self.weight_decay,
        )
        warmup = max(1, self.warmup_epochs)
        total = max(warmup + 1, self.max_epochs)
        min_ratio = self.min_lr / self.lr

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup:
                return float(epoch + 1) / float(warmup)
            progress = min(1.0, float(epoch - warmup) / float(total - warmup))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


class _HistoryCSVCallback(pl.Callback):
    """Record per-epoch metrics to ``history.csv`` on rank 0."""

    def __init__(self, out_path: Path) -> None:
        super().__init__()
        self.out_path = out_path
        self.rows: list[dict[str, tp.Any]] = []

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not trainer.is_global_zero or trainer.sanity_checking:
            return
        metrics = {k: float(v.item()) if torch.is_tensor(v) else float(v) for k, v in trainer.callback_metrics.items()}
        row = {
            "epoch": int(trainer.current_epoch),
            "train_raw": metrics.get("train_raw"),
            "train_dict": metrics.get("train_dict"),
            "train_loss": metrics.get("train_loss"),
            "val_raw": metrics.get("val_raw"),
            "val_dict": metrics.get("val_dict"),
            "val_loss": metrics.get("val_loss"),
        }
        self.rows.append(row)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(self.rows)
        LOGGER.info(
            "Epoch %03d | train_raw=%.5f train_dict=%.5f | val_raw=%.5f val_dict=%.5f",
            row["epoch"],
            row["train_raw"] or float("nan"),
            row["train_dict"] or float("nan"),
            row["val_raw"] or float("nan"),
            row["val_dict"] or float("nan"),
        )


def _build_trainer(cfg: dict[str, tp.Any], out_dir: Path, callbacks: list[pl.Callback]) -> pl.Trainer:
    tcfg = cfg["trainer"]
    accelerator_name = str(tcfg.get("accelerator", "hpu"))
    precision = str(tcfg.get("precision", "bf16-mixed"))
    devices = int(tcfg.get("devices", 1))
    strategy_name = tcfg.get("strategy", "auto")

    accelerator: tp.Any = accelerator_name
    strategy: tp.Any = strategy_name
    extra: dict[str, tp.Any] = {}
    if accelerator_name == "hpu":
        try:
            import hpu_complex  # noqa: F401
            import hpu_ops  # noqa: F401
        except ImportError:
            pass
        from lightning_habana.pytorch.accelerator import HPUAccelerator
        from lightning_habana.pytorch.plugins import HPUPrecisionPlugin
        from lightning_habana.pytorch.strategies import HPUParallelStrategy

        accelerator = HPUAccelerator()
        if devices > 1 and strategy_name in (None, "auto", "hpu_parallel"):
            strategy = HPUParallelStrategy()
        elif devices == 1 and strategy_name in (None, "auto", "hpu_parallel"):
            strategy = "auto"
        if precision in ("bf16-mixed", "bf16", "16-mixed"):
            extra["plugins"] = [HPUPrecisionPlugin(precision=precision)]
        else:
            extra["precision"] = precision
    else:
        extra["precision"] = precision

    from lightning.pytorch.loggers import CSVLogger

    return pl.Trainer(
        default_root_dir=str(out_dir),
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        max_epochs=int(tcfg.get("max_epochs", 100)),
        gradient_clip_val=float(tcfg.get("gradient_clip_val", 5.0)),
        fast_dev_run=bool(tcfg.get("fast_dev_run", False)),
        limit_train_batches=tcfg.get("limit_train_batches", 1.0),
        limit_val_batches=tcfg.get("limit_val_batches", 1.0),
        num_sanity_val_steps=int(tcfg.get("num_sanity_val_steps", 0)),
        log_every_n_steps=int(tcfg.get("log_every_n_steps", 20)),
        enable_progress_bar=bool(tcfg.get("enable_progress_bar", False)),
        callbacks=callbacks,
        logger=CSVLogger(save_dir=str(out_dir), name="csv_logs"),
        **extra,
    )


def export_and_verify_encoder(
    module: EEGXPretrainModule, best_ckpt: str | None, out_dir: Path
) -> dict[str, tp.Any]:
    """Export best ``EEGX`` encoder via ``save_pretrained`` and verify strict reload."""
    if best_ckpt and Path(best_ckpt).exists():
        LOGGER.info("Reloading best checkpoint %s for export", best_ckpt)
        ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        module.load_state_dict(ckpt["state_dict"], strict=True)

    encoder = module.encoder.cpu().eval()
    export_dir = out_dir / "pretrained_encoder"
    export_dir.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(str(export_dir))

    safetensors_path = export_dir / "model.safetensors"
    sha256 = hashlib.sha256(safetensors_path.read_bytes()).hexdigest()

    reloaded = EEGX.from_pretrained(str(export_dir), strict=True)
    reloaded.eval()
    with torch.no_grad():
        x = torch.randn(2, len(TUH_19), module.n_times)
        y1 = encoder(x, return_features=True)["features"]
        y2 = reloaded(x, return_features=True)["features"]
        max_diff = float((y1 - y2).abs().max().item())
    if max_diff > 1e-5:
        raise RuntimeError(f"Reloaded EEGX mismatch: max_diff={max_diff}")

    summary = {
        "export_dir": str(export_dir),
        "safetensors_path": str(safetensors_path),
        "sha256": sha256,
        "max_reload_diff": max_diff,
    }
    (out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Exported and strictly verified pretrained_encoder: %s", json.dumps(summary))
    return summary


def run_from_config(cfg: dict[str, tp.Any]) -> None:
    seed = int(cfg.get("seed", 42))
    pl.seed_everything(seed, workers=True)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    cache_dir = prepare_tuab_memmap_cache(cfg)
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))

    train_ds = MemmapWindowDataset(
        cache_dir / "train_windows.dat",
        n_windows=int(meta["train_windows"]),
        n_chans=int(meta["n_chans"]),
        n_times=int(meta["n_times"]),
    )
    val_ds = MemmapWindowDataset(
        cache_dir / "val_windows.dat",
        n_windows=int(meta["val_windows"]),
        n_chans=int(meta["n_chans"]),
        n_times=int(meta["n_times"]),
    )

    devices = int(cfg["trainer"].get("devices", 1))
    global_batch_size = int(cfg["data"].get("batch_size", 256))
    per_device_bs = max(1, global_batch_size // devices)
    num_workers = int(cfg["data"].get("num_workers", 4))

    mp_ctx = "spawn" if num_workers > 0 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=per_device_bs,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        multiprocessing_context=mp_ctx,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=per_device_bs,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        multiprocessing_context=mp_ctx,
    )
    LOGGER.info(
        "Datasets: train=%d windows (%d batches/device), val=%d windows | per_device_bs=%d x %d devices = %d",
        len(train_ds),
        len(train_loader),
        len(val_ds),
        per_device_bs,
        devices,
        per_device_bs * devices,
    )

    module = EEGXPretrainModule(cfg)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"),
        filename="best-{epoch:03d}-{val_raw:.5f}",
        monitor="val_raw",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    patience = int(cfg["trainer"].get("patience", 10))
    callbacks: list[pl.Callback] = [
        ckpt_cb,
        EarlyStopping(monitor="val_raw", mode="min", patience=patience),
        LearningRateMonitor(logging_interval="epoch"),
        _HistoryCSVCallback(out_dir / "history.csv"),
    ]

    trainer = _build_trainer(cfg, out_dir, callbacks)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    if trainer.is_global_zero and not cfg["trainer"].get("fast_dev_run", False):
        export_and_verify_encoder(module, ckpt_cb.best_model_path or None, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain Braindecode EEGX v2 on TUAB")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--devices", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--limit-train-batches", type=float, default=None)
    parser.add_argument("--limit-val-batches", type=float, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.fast_dev_run:
        cfg["trainer"]["fast_dev_run"] = True
    if args.max_epochs is not None:
        cfg["trainer"]["max_epochs"] = args.max_epochs
    if args.devices is not None:
        cfg["trainer"]["devices"] = args.devices
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.limit_train_batches is not None:
        cfg["trainer"]["limit_train_batches"] = args.limit_train_batches
    if args.limit_val_batches is not None:
        cfg["trainer"]["limit_val_batches"] = args.limit_val_batches

    if args.prepare_only:
        prepare_tuab_memmap_cache(cfg)
        return
    run_from_config(cfg)


if __name__ == "__main__":
    main()

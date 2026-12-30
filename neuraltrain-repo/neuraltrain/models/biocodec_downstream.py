# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Downstream classifier/regressor over frozen ``BioCodec`` discrete tokens."""

from __future__ import annotations

import contextlib
import inspect
import typing as tp
from pathlib import Path

import pydantic
import torch
from torch import nn

from .base import BaseBrainModelConfig


def _make_encoder(d_model: int, n_heads: int, n_layers: int, dropout: float) -> nn.Module:
    if n_layers <= 0:
        return nn.Identity()
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=4 * d_model,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=n_layers)


class BioCodecDownstreamModel(nn.Module):
    """Factorized temporal + channel transformer over frozen ``BioCodec`` tokens."""

    def __init__(
        self,
        codec: nn.Module,
        *,
        code_dim: int = 128,
        d_model: int = 128,
        n_heads: int = 4,
        n_temporal_layers: int = 2,
        n_channel_layers: int = 1,
        dropout: float = 0.1,
        n_outputs: int | None = None,
        freeze_codec: bool = True,
    ) -> None:
        super().__init__()
        self.codec = codec
        self.freeze_codec = freeze_codec
        if freeze_codec:
            for param in self.codec.parameters():
                param.requires_grad = False
            self.codec.eval()
        self.input_proj = (
            nn.Identity() if code_dim == d_model else nn.Linear(code_dim, d_model)
        )
        self.temporal_encoder = _make_encoder(
            d_model, n_heads, n_temporal_layers, dropout
        )
        self.channel_encoder = _make_encoder(d_model, n_heads, n_channel_layers, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head: nn.Module | None = (
            nn.Linear(d_model, n_outputs) if n_outputs is not None else None
        )

    def train(self, mode: bool = True) -> tp.Self:
        super().train(mode)
        if self.freeze_codec:
            self.codec.eval()
        return self

    def forward(self, x: torch.Tensor, *, return_features: bool = False) -> torch.Tensor:
        with torch.no_grad() if self.freeze_codec else contextlib.nullcontext():
            codes = self.codec.tokenize(x)  # type: ignore[operator]
            emb = self.codec.quantizer.decode(codes)  # type: ignore[union-attr, operator]
        if emb.ndim == 3:
            emb = emb.unsqueeze(1)
        if emb.ndim != 4:
            raise ValueError(
                f"Expected decoded BioCodec embeddings (B, C, N_tok, D_q), got {tuple(emb.shape)}."
            )
        b, c, n_tok, _ = emb.shape
        h = self.input_proj(emb)
        d = h.shape[-1]
        h_t = self.temporal_encoder(h.reshape(b * c, n_tok, d)).reshape(b, c, n_tok, d)
        h_c = (
            self.channel_encoder(h_t.permute(0, 2, 1, 3).reshape(b * n_tok, c, d))
            .reshape(b, n_tok, c, d)
            .permute(0, 2, 1, 3)
        )
        pooled = self.norm(h_c.mean(dim=(1, 2)))
        if return_features or self.head is None:
            return pooled
        return tp.cast(torch.Tensor, self.head(pooled))


class BioCodecDownstream(BaseBrainModelConfig):
    """Downstream model config wrapping a frozen ``BioCodec`` waveform tokenizer."""

    d_model: int = 128
    n_heads: int = 4
    n_temporal_layers: int = 2
    n_channel_layers: int = 1
    dropout: float = 0.1
    freeze_codec: bool = True
    codec_kwargs: dict[str, tp.Any] = pydantic.Field(default_factory=dict)
    from_pretrained_name: str | None = None
    from_pretrained_revision: str | None = None
    pretrained_filename: str | None = None
    pretrained_checkpoint: str | None = None

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        import braindecode.models as bd_models

        codec_cls = getattr(bd_models, "BioCodec", None)
        if codec_cls is None:
            raise ImportError("braindecode.models.BioCodec is not installed.")
        if self.from_pretrained_name is None and (
            self.from_pretrained_revision is not None
            or self.pretrained_filename is not None
        ):
            raise ValueError(
                "from_pretrained_revision and pretrained_filename require from_pretrained_name."
            )

        params = inspect.signature(codec_cls.__init__).parameters
        candidates: dict[str, tp.Any] = {
            "n_chans": n_spatial_locations,
            "n_times": n_temporal_samples,
            **({"sfreq": frequency} if frequency is not None else {}),
        }
        init_kwargs = self.codec_kwargs | {
            k: v
            for k, v in candidates.items()
            if k in params and k not in self.codec_kwargs
        }
        if self.from_pretrained_name is not None:
            if self.from_pretrained_revision is not None:
                init_kwargs["revision"] = self.from_pretrained_revision
            if self.pretrained_filename is not None:
                init_kwargs["filename"] = self.pretrained_filename
            codec = codec_cls.from_pretrained(self.from_pretrained_name, **init_kwargs)
        else:
            codec = codec_cls(**init_kwargs)
            if self.pretrained_checkpoint is not None:
                ckpt = torch.load(
                    Path(self.pretrained_checkpoint),
                    map_location="cpu",
                    weights_only=True,
                )
                sd = (
                    ckpt.get("state_dict", ckpt.get("model", ckpt))
                    if isinstance(ckpt, dict)
                    else ckpt
                )
                codec.load_state_dict(sd, strict=False)

        quantizer = getattr(codec, "quantizer", None)
        code_dim = int(
            getattr(codec, "code_dim", None)
            or getattr(quantizer, "dim", None)
            or getattr(codec, "d_model", None)
            or 128
        )
        return BioCodecDownstreamModel(
            codec,
            code_dim=code_dim,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_temporal_layers=self.n_temporal_layers,
            n_channel_layers=self.n_channel_layers,
            dropout=self.dropout,
            n_outputs=n_outputs,
            freeze_codec=self.freeze_codec,
        )

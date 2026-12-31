# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import logging
import typing as tp

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics import Metric

from neuralset.dataloader import Batch
from neuraltrain.losses import losses as nt_losses
from neuraltrain.metrics import metrics as nt_metrics
from neuraltrain.optimizers import LightningOptimizer
from neuraltrain.utils import StandardScaler

from . import data
from .callbacks import UnfreezeAtEpoch
from .modules import DownstreamWrapperModel
from .transforms import CspProjectedModel

LOGGER = logging.getLogger(__name__)
_SET_METRICS = (nt_metrics.PooledMetric, nt_metrics.RetrievalSetMetric)
_GROUPED_METRICS = (nt_metrics.PerGroupMetric, *_SET_METRICS)
_SPLITS = ("train", "val", "test")
_PRED_KEYS = ("logits", "out", "preds", "pred")
_AUX_LOSS_KEYS = (
    "aux_loss",
    "graph_loss",
    "reg_loss",
    "kl_loss",
    "vq_loss",
    "commitment_loss",
    "feature_smoothing",
    "degree",
    "sparse",
)


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Peel benchmark/adapter wrappers to reach the underlying brain model."""
    seen: set[int] = set()
    cur = model
    while id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, DownstreamWrapperModel):
            cur = cur.wrapped_model
            continue
        get_base = getattr(cur, "get_base_model", None)
        if callable(get_base):
            base = get_base()
            if isinstance(base, nn.Module) and base is not cur:
                cur = base
                continue
        if (
            isinstance(cur, CspProjectedModel)
            or type(cur).__name__ == "_BraindecodeFeaturesWrapper"
        ):
            inner = getattr(cur, "model", None)
            if isinstance(inner, nn.Module) and inner is not cur:
                cur = inner
                continue
        break
    return cur


class BrainModule(pl.LightningModule):
    """
    PyTorch Lightning module that trains and evaluates a brain model.

    Parameters
    ----------
    model : nn.Module
        The brain model to be trained.
    loss : nn.Module
        The loss function.
    metrics : dict[str, Metric]
        Metrics by ``<split>/<name>`` (split: ``train``, ``val`` or ``test``),
        updated at every step of their split and logged at the end of each
        epoch. Grouped metrics read their ``group_by`` batch field; a metric
        returning a dict of values (e.g. ``RetrievalSetMetric``) logs each as
        ``<split>/<name>/<key>``.
    target_scaler : nn.Module | None, optional
        A scaler to apply to the target values.
    ch_names : list[str] | None, optional
        Names of the channels the model receives, passed to every forward call
        of a model that names ``ch_names`` -- models keyed by electrode name
        (e.g. LaBraM) cannot get that from ``channel_positions``.
    log_rate_offset : torch.Tensor | None, optional
        Per-output log rates added to the model's outputs, which the loss reads as log
        rates: the model predicts its departure from them, starting near 0, as a
        target scaler has it predict standardized values.
    """

    def __init__(
        self,
        model: nn.Module,
        loss: nn.Module,
        metrics: dict[str, Metric],
        lightning_optimizer_config: LightningOptimizer,
        target_scaler: StandardScaler | None = None,
        ch_names: list[str] | None = None,
        log_rate_offset: torch.Tensor | None = None,
        monitor: str | None = None,
        pos_scale: float = 1.0,
        mni_coord_scale: float = 1000.0,
        output_layout: tp.Literal["auto", "channel_major", "time_major"] = "auto",
        target_alignment: tp.Literal[
            "right_tail", "center_crop", "center", "none"
        ] = "right_tail",
        ignore_first_n_steps: int = 0,
        ignore_target_value: float | None = None,
        param_regularizers: list[dict[str, tp.Any]] | None = None,
        process_id: int | None = None,
    ):
        super().__init__()
        self._pos_scale = float(pos_scale) if pos_scale else 1.0
        self._mni_coord_scale = float(mni_coord_scale)
        self._output_layout = output_layout
        raw_inner = _unwrap_model(model)
        if target_alignment == "right_tail" and (
            getattr(raw_inner, "conv_crop", 0) > 0
            or getattr(raw_inner, "lstm_crop", 0) > 0
        ):
            LOGGER.info(
                "%s uses symmetric temporal context cropping (conv_crop=%s, lstm_crop=%s); "
                "switching target_alignment from 'right_tail' to 'center_crop'.",
                type(raw_inner).__name__,
                getattr(raw_inner, "conv_crop", 0),
                getattr(raw_inner, "lstm_crop", 0),
            )
            self._target_alignment: tp.Literal[
                "right_tail", "center_crop", "center", "none"
            ] = "center_crop"
        else:
            self._target_alignment = target_alignment
        self._ignore_first_n_steps = int(ignore_first_n_steps)
        self._ignore_target_value = ignore_target_value
        self._param_regularizers = list(param_regularizers or [])
        self._process_id = process_id
        self._monitor = monitor
        self._last_aux_loss: torch.Tensor | None = None

        self._infer_forward_params(model)
        self.model = model
        self._ch_names = ch_names
        self.log_rate_offset: torch.Tensor | None
        self.register_buffer("log_rate_offset", log_rate_offset)

        self.loss = loss
        self.target_scaler = target_scaler
        self.lightning_optimizer_config = lightning_optimizer_config

        unsplit = [
            name
            for name in metrics
            if (parts := name.partition("/"))[0] not in _SPLITS or not parts[2]
        ]
        if unsplit:
            raise ValueError(
                f"Metric names must start with their split, one of {_SPLITS}, "
                f"then a name (e.g. 'val/acc'), got {unsplit}"
            )
        self.metrics = nn.ModuleDict(metrics)
        self._group_fields = {"subject_id"} | {
            metric.group_by
            for metric in metrics.values()
            if isinstance(metric, _GROUPED_METRICS)
        }

    def _infer_forward_params(self, model: nn.Module) -> None:
        """Check which additional inputs the model's forward method requires."""
        outer_inner = model
        has_preprocessor = False
        adapter_needs_positions = False
        adapter_needs_subject = False
        if isinstance(model, DownstreamWrapperModel):
            has_preprocessor = model.preprocessor is not None
            adapter_needs_positions = (
                model.channel_adapter is not None and model._adapter_needs_positions
            )
            adapter_needs_subject = (
                adapter_needs_positions or model._adapter_needs_subject
            )
            outer_inner = model.wrapped_model
        sig_model = _unwrap_model(model)
        forward_sig = inspect.signature(sig_model.forward)
        params = forward_sig.parameters
        if type(outer_inner).__name__ == "_BraindecodeFeaturesWrapper":
            self._input_name = "x"
        else:
            self._input_name = list(params.keys())[0]
        self._forward_param_names = set(params.keys())
        self._requires_subject = "subject_ids" in params or adapter_needs_subject
        self._takes_subject_index = "subject_index" in params
        self._takes_sessions = "session_ids" in params
        self._takes_task_ids = "task_ids" in params
        positions = params.get("channel_positions")
        self._requires_channel_positions = (
            (positions is not None and positions.default is inspect.Parameter.empty)
            or has_preprocessor
            or adapter_needs_positions
        )
        self._position_aliases = [name for name in ("coords", "pos") if name in params]
        self._takes_mni_coords = "mni_coords" in params
        self._takes_ch_mask = "ch_mask" in params
        self._takes_mask = "mask" in params
        self._length_aliases = [
            name for name in ("lengths", "seq_lengths") if name in params
        ]
        self._takes_process_id = "process_id" in params
        self._requires_ch_names = "ch_names" in params
        self._optional_inputs = [
            name
            for name in (*data.CHANNEL_FEATURES, "sample_times", "channel_positions")
            if name in params
        ]
        self._takes_neuro_variants = "neuro_variants" in params

    def _forward_inputs(self, batch: Batch) -> dict[str, tp.Any]:
        inputs: dict[str, tp.Any] = {self._input_name: batch.data["neuro"]}
        if self._requires_subject:
            subject_id = batch.data["subject_id"]
            if subject_id.ndim == 2 and subject_id.shape[-1] == 1:
                subject_id = subject_id.squeeze(-1)
            inputs["subject_ids"] = subject_id
        if self._takes_subject_index and "subject_id" in batch.data:
            subject_id = batch.data["subject_id"]
            if subject_id.ndim == 2 and subject_id.shape[-1] == 1:
                subject_id = subject_id.squeeze(-1)
            inputs["subject_index"] = subject_id
        if self._takes_sessions and "session_id" in batch.data:
            session_id = batch.data["session_id"]
            if session_id.ndim == 2 and session_id.shape[-1] == 1:
                session_id = session_id.squeeze(-1)
            inputs["session_ids"] = session_id
        if self._takes_task_ids and "task_ids" in batch.data:
            inputs["task_ids"] = batch.data["task_ids"]
        if self._requires_channel_positions:
            inputs["channel_positions"] = batch.data["channel_positions"]
        if "channel_positions" in batch.data:
            for alias in self._position_aliases:
                inputs[alias] = batch.data["channel_positions"]
            if self._takes_mni_coords:
                inputs["mni_coords"] = (
                    batch.data["channel_positions"] / self._pos_scale
                ) * self._mni_coord_scale
        if self._takes_ch_mask:
            ch_mask = batch.data.get("neuro.ch_mask", batch.data.get("ch_mask"))
            if ch_mask is not None:
                inputs["ch_mask"] = ch_mask
        if self._takes_mask:
            mask = batch.data.get("neuro.mask", batch.data.get("mask"))
            if mask is not None:
                inputs["mask"] = mask
        if self._length_aliases:
            lengths = batch.data.get("neuro.lengths", batch.data.get("lengths"))
            if lengths is not None:
                for alias in self._length_aliases:
                    inputs[alias] = lengths
        if self._takes_process_id:
            if "process_id" in batch.data:
                inputs["process_id"] = batch.data["process_id"]
            elif self._process_id is not None:
                inputs["process_id"] = self._process_id
        if self._requires_ch_names and self._ch_names is not None:
            inputs["ch_names"] = self._ch_names
        for name in self._optional_inputs:
            if name in batch.data:
                inputs[name] = batch.data[name]
        variants = data.batch_neuro_variants(batch.data)
        if self._takes_neuro_variants and variants:
            inputs["neuro_variants"] = variants
        return inputs

    def model_forward(self, batch: Batch) -> torch.Tensor:
        self._last_aux_loss = None
        inputs = self._forward_inputs(batch)
        extra = data.batch_extra_neuro(batch.data)
        raw_model = _unwrap_model(self.model)

        out: tp.Any
        if extra:
            rem_extra: dict[str, torch.Tensor] = {}
            for name, tensor in extra.items():
                if name in self._forward_param_names:
                    inputs[name] = tensor
                else:
                    rem_extra[name] = tensor
            forward_modalities = getattr(raw_model, "forward_modalities", None)
            if rem_extra and callable(forward_modalities):
                if (
                    type(self.model).__name__ == "_BraindecodeFeaturesWrapper"
                    and getattr(self.model, "forward_method", "forward")
                    == "forward_modalities"
                ):
                    out = self.model(inputs[self._input_name], *rem_extra.values())
                else:
                    fm_params = inspect.signature(forward_modalities).parameters
                    if all(k in fm_params for k in rem_extra):
                        out = forward_modalities(inputs[self._input_name], **rem_extra)
                    else:
                        out = forward_modalities(
                            inputs[self._input_name], *rem_extra.values()
                        )
            else:
                if rem_extra:
                    x = inputs[self._input_name]
                    cat_parts = [x]
                    for tensor in rem_extra.values():
                        if tensor.ndim == x.ndim and tensor.shape[0] == x.shape[0]:
                            if tensor.shape[2:] == x.shape[2:]:
                                cat_parts.append(tensor.to(x.dtype))
                            elif tensor.ndim == 3 and x.ndim == 3:
                                resized = F.interpolate(
                                    tensor.float(),
                                    size=x.shape[-1],
                                    mode="linear",
                                    align_corners=False,
                                ).to(x.dtype)
                                cat_parts.append(resized)
                    if len(cat_parts) > 1:
                        inputs[self._input_name] = torch.cat(cat_parts, dim=1)
                out = self.model(**inputs)
        else:
            out = self.model(**inputs)

        if isinstance(out, dict):
            pred_key = next(
                (k for k in _PRED_KEYS if k in out and isinstance(out[k], torch.Tensor)),
                None,
            )
            if pred_key is None:
                pred_key = next(
                    k
                    for k, v in out.items()
                    if isinstance(v, torch.Tensor) and v.ndim >= 2
                )
            aux_terms = [
                v.sum()
                for k, v in out.items()
                if k != pred_key and k in _AUX_LOSS_KEYS and isinstance(v, torch.Tensor)
            ]
            if aux_terms:
                self._last_aux_loss = torch.stack(aux_terms).sum()
            out = out[pred_key]

        if self.log_rate_offset is not None:
            out = out + self.log_rate_offset
        return tp.cast(torch.Tensor, out)

    def _align_target_time(
        self, y_true: torch.Tensor, target_len: int, time_dim: int
    ) -> torch.Tensor:
        t_len = y_true.shape[time_dim]
        if target_len == t_len:
            return y_true
        if target_len > t_len:
            raise ValueError(
                f"Prediction spans {target_len} frames but its target only {t_len}."
            )
        if self._target_alignment == "none":
            raise ValueError(
                f"target_alignment='none' requires matching lengths, got "
                f"pred={target_len} vs target={t_len}."
            )
        if self._target_alignment in ("center_crop", "center"):
            start = (t_len - target_len) // 2
            return y_true.narrow(time_dim, start, target_len)
        return y_true.narrow(time_dim, t_len - target_len, target_len)

    def _compute_param_reg_loss(self, device: torch.device) -> torch.Tensor | None:
        if not self._param_regularizers:
            return None
        terms: list[torch.Tensor] = []
        named_params = list(self.model.named_parameters())
        for reg in self._param_regularizers:
            pattern = str(reg["pattern"])
            weight = float(reg["weight"])
            norm = reg.get("norm", 2)
            squared = bool(reg.get("squared", False))
            if weight == 0.0:
                continue
            for name, param in named_params:
                if not param.requires_grad:
                    continue
                if pattern in name:
                    if squared:
                        val = param.float().pow(2).sum()
                    else:
                        val = param.float().norm(p=norm)
                    terms.append(weight * val)
        if not terms:
            return torch.tensor(0.0, device=device)
        return torch.stack(terms).sum()

    def _run_step(
        self, batch: Batch, step_name: str, batch_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del batch_idx
        y_true = batch.data["target"]

        if self.target_scaler is not None:
            y_true = self.target_scaler.transform(y_true)
        if y_true.ndim == 3 and y_true.shape[1] == 1:
            y_true = y_true.squeeze(1)

        log_kwargs: dict[str, tp.Any] = {
            "on_step": step_name == "train",
            "on_epoch": True,
            "logger": True,
            "prog_bar": True,
            "batch_size": y_true.shape[0],
            "sync_dist": self.trainer.world_size > 1,
        }

        y_pred = self.model_forward(batch)

        metric_pred, metric_true = y_pred, y_true
        dense_metric_pred: torch.Tensor | None = None
        dense_metric_true: torch.Tensor | None = None
        loss_pred, loss_true = y_pred, y_true
        metric_groups = {field: batch.data[field] for field in self._group_fields}

        is_ce = isinstance(
            self.loss, (nn.CrossEntropyLoss, nt_losses.SubjectLevelCrossEntropyLoss)
        )
        is_dense_event_loss = isinstance(
            self.loss, (nt_losses.MaskedBCEWithLogitsLoss, nt_losses.GeneralizedDiceLoss)
        )

        if isinstance(self.loss, nn.CTCLoss):
            if y_pred.ndim == 3:
                transpose_ctc = False
                if self._output_layout == "channel_major":
                    transpose_ctc = True
                elif self._output_layout == "auto":
                    n_outputs = getattr(_unwrap_model(self.model), "n_outputs", None)
                    if n_outputs is not None:
                        transpose_ctc = (
                            y_pred.shape[1] == n_outputs and y_pred.shape[2] != n_outputs
                        )
                    else:
                        exp_pred = y_pred.detach().float().exp()
                        dim1_is_logprob = torch.allclose(
                            exp_pred.sum(dim=1),
                            torch.ones_like(exp_pred[:, 0, :]),
                            atol=1e-3,
                        ) and not torch.allclose(
                            exp_pred.sum(dim=2),
                            torch.ones_like(exp_pred[:, :, 0]),
                            atol=1e-3,
                        )
                        blank_matches_dim1 = (
                            self.loss.blank > 0
                            and y_pred.shape[1] == self.loss.blank + 1
                            and y_pred.shape[2] != self.loss.blank + 1
                        )
                        min_classes = max(
                            int(y_true.max().item()) + 1 if y_true.numel() else 0,
                            self.loss.blank + 1,
                        )
                        bounds_match_dim1 = (
                            y_pred.shape[2] < min_classes <= y_pred.shape[1]
                        )
                        transpose_ctc = (
                            dim1_is_logprob or blank_matches_dim1 or bounds_match_dim1
                        )
                if transpose_ctc:
                    y_pred = y_pred.transpose(1, 2)
            # time-major (B, T, C) log-probs, blank-padded labels and their lengths
            blank = self.loss.blank
            y_true = y_true.long()
            target_lengths = (y_true != blank).sum(dim=-1)
            input_lengths = torch.full(
                (y_true.shape[0],),
                y_pred.shape[1],
                dtype=torch.long,
                device=y_pred.device,
            )
            loss = self.loss(
                y_pred.transpose(0, 1), y_true, input_lengths, target_lengths
            )
            metric_pred, metric_true = y_pred, y_true
        elif is_ce:
            if y_pred.ndim == 2:
                if y_true.ndim == 2:
                    y_true = (
                        y_true.squeeze(1).long()
                        if y_true.shape[1] == 1
                        else y_true.argmax(dim=1)
                    )
                else:
                    y_true = y_true.long()
                loss_pred = metric_pred = y_pred
                loss_true = metric_true = y_true
            elif y_pred.ndim == 3:
                if self._output_layout == "time_major":
                    y_pred = y_pred.transpose(1, 2)
                n_classes, pred_len = y_pred.shape[1], y_pred.shape[2]
                if y_true.ndim == 3:
                    if y_true.shape[1] == n_classes:
                        y_true = self._align_target_time(y_true, pred_len, time_dim=2)
                        y_true = y_true.argmax(dim=1)
                    elif y_true.shape[2] == n_classes:
                        y_true = self._align_target_time(y_true, pred_len, time_dim=1)
                        y_true = y_true.argmax(dim=-1)
                    else:
                        raise ValueError(
                            f"3D CrossEntropy prediction shape {tuple(y_pred.shape)} "
                            f"incompatible with target shape {tuple(y_true.shape)}."
                        )
                elif y_true.ndim == 2:
                    y_true = self._align_target_time(y_true, pred_len, time_dim=1)
                valid = torch.ones_like(y_true, dtype=torch.bool)
                if y_true.is_floating_point():
                    valid &= ~torch.isnan(y_true)
                if self._ignore_target_value is not None:
                    valid &= y_true != self._ignore_target_value
                if self._ignore_first_n_steps > 0:
                    valid[:, : self._ignore_first_n_steps] = False
                loss_pred = y_pred.movedim(1, -1)[valid]
                loss_true = y_true[valid].long()
                metric_pred, metric_true = loss_pred, loss_true
                metric_groups = {
                    key: groups.reshape(-1, 1).expand_as(valid)[valid]
                    for key, groups in metric_groups.items()
                }
            else:
                loss_pred, loss_true = y_pred, y_true.long()
                metric_pred, metric_true = loss_pred, loss_true

            if loss_true.numel() == 0:
                loss = loss_pred.sum()
            elif isinstance(self.loss, nt_losses.SubjectLevelCrossEntropyLoss):
                loss = self.loss(
                    loss_pred, loss_true, subject_ids=batch.data.get("subject_id")
                )
            else:
                loss = self.loss(loss_pred, loss_true)
        else:
            if isinstance(self.loss, nn.BCEWithLogitsLoss):
                y_true = y_true.to(y_pred.dtype).clamp(max=1.0)
                loss_true = y_true
                metric_true = y_true

            if y_pred.ndim == 3 and y_true.ndim == 2:
                if self._output_layout == "time_major":
                    y_pred = y_pred.transpose(1, 2)
                pred_len = y_pred.shape[2]
                y_true = self._align_target_time(y_true, pred_len, time_dim=1)
                if self._ignore_first_n_steps > 0:
                    y_true = y_true.clone()
                    y_true[:, : self._ignore_first_n_steps] = (
                        -1.0
                        if self._ignore_target_value is None
                        else self._ignore_target_value
                    )
                if isinstance(self.loss, nn.BCEWithLogitsLoss) and y_pred.shape[1] == 1:
                    loss_pred = y_pred.squeeze(1)
                    loss_true = y_true
                else:
                    loss_pred = y_pred
                    loss_true = y_true

                dense_metric_pred = y_pred.detach()
                dense_metric_true = y_true

                valid = ~torch.isnan(y_true.float())
                if self._ignore_target_value is not None:
                    valid &= y_true != self._ignore_target_value
                elif is_dense_event_loss:
                    valid &= y_true != -1
                if self._ignore_first_n_steps > 0:
                    valid[:, : self._ignore_first_n_steps] = False

                if y_pred.shape[1] == 1:
                    metric_pred = y_pred.squeeze(1)[valid]
                elif y_pred.shape[1] == 2:
                    if (y_pred < 0).any():
                        metric_pred = torch.softmax(y_pred, dim=1)[:, 1][valid]
                    else:
                        denom = y_pred.sum(dim=1).clamp(min=1e-12)
                        metric_pred = (y_pred[:, 1] / denom)[valid]
                else:
                    metric_pred = y_pred.movedim(1, -1)[valid]
                metric_true = y_true[valid]
                if isinstance(self.loss, nn.BCEWithLogitsLoss) or is_dense_event_loss:
                    metric_true = metric_true.int()
                metric_groups = {
                    key: groups.reshape(-1, 1).expand_as(valid)[valid]
                    for key, groups in metric_groups.items()
                }
            elif y_pred.ndim == 3 and y_true.ndim == 3:
                is_cm = self._output_layout == "channel_major" or (
                    self._output_layout == "auto" and is_dense_event_loss
                )
                if is_cm:
                    if y_pred.shape[1] != y_true.shape[1]:
                        raise ValueError(
                            f"Prediction carries {y_pred.shape[1]} channels but its "
                            f"target {y_true.shape[1]}."
                        )
                    y_true = self._align_target_time(y_true, y_pred.shape[2], time_dim=2)
                    valid = ~y_true.isnan().any(dim=1)
                    if self._ignore_first_n_steps > 0:
                        valid[:, : self._ignore_first_n_steps] = False
                    if self._ignore_target_value is not None:
                        valid &= (y_true != self._ignore_target_value).all(dim=1)
                    elif is_dense_event_loss:
                        valid &= (y_true != -1).all(dim=1)
                    if is_dense_event_loss:
                        loss_pred, loss_true = y_pred, y_true
                        dense_metric_pred = y_pred.detach()
                        dense_metric_true = y_true
                        metric_pred = y_pred.movedim(1, -1)[valid]
                        metric_true = y_true.movedim(1, -1)[valid].int()
                    else:
                        metric_pred = loss_pred = y_pred.movedim(1, -1)[valid]
                        metric_true = loss_true = y_true.movedim(1, -1)[valid]
                    metric_groups = {
                        key: groups.reshape(-1, 1).expand_as(valid)[valid]
                        for key, groups in metric_groups.items()
                    }
                else:
                    # A dense prediction is time-major (B, T, C) -- braindecode's
                    # convention -- while an extracted target is channel-major (B, C, T).
                    y_true = y_true.transpose(1, 2)
                    if y_pred.shape[-1] != y_true.shape[-1]:
                        raise ValueError(
                            f"Prediction carries {y_pred.shape[-1]} outputs per frame but "
                            f"its target {y_true.shape[-1]}; the head is sized from the "
                            f"target's channel axis in build_brain_model."
                        )
                    y_true = self._align_target_time(y_true, y_pred.shape[1], time_dim=1)
                    # NaN marks a frame the study could not label (e.g. unresolved
                    # inverse kinematics); it must reach neither the loss nor a metric.
                    valid = ~y_true.isnan().any(dim=-1)
                    if self._ignore_first_n_steps > 0:
                        valid[:, : self._ignore_first_n_steps] = False
                    if self._ignore_target_value is not None:
                        valid &= (y_true != self._ignore_target_value).all(dim=-1)
                    metric_pred = loss_pred = y_pred[valid]
                    metric_true = loss_true = y_true[valid]
                    # Metric rows are frames, not windows: (B, 1) -> (B, T).
                    metric_groups = {
                        key: groups.reshape(-1, 1).expand_as(valid)[valid]
                        for key, groups in metric_groups.items()
                    }
                    y_pred = y_pred.masked_fill(~valid.unsqueeze(-1), torch.nan)
                    y_pred = y_pred.reshape(y_pred.shape[0], -1)
                    y_true = y_true.reshape(y_true.shape[0], -1)

            if loss_true.numel() == 0:
                # Every frame unlabelled: a zero still attached to the graph.
                loss = loss_pred.sum()
            else:
                if isinstance(self.loss, nn.BCEWithLogitsLoss):
                    loss_true = loss_true.to(loss_pred.dtype)
                loss = self.loss(loss_pred, loss_true)

        if isinstance(loss, dict):  # named terms and their "total" (e.g. MultiLoss)
            for k, v in loss.items():
                suffix = "" if k == "total" else f"_{k}"
                self.log(f"{step_name}/loss{suffix}", v, **log_kwargs)
            loss = loss["total"]
        else:
            self.log(f"{step_name}/loss", loss, **log_kwargs)

        if self._last_aux_loss is not None:
            aux_loss = self._last_aux_loss
            self._last_aux_loss = None
            self.log(f"{step_name}/aux_loss", aux_loss, **log_kwargs)
            loss = loss + aux_loss

        if step_name == "train":
            reg_loss = self._compute_param_reg_loss(loss.device)
            if reg_loss is not None:
                self.log("train/reg_loss", reg_loss, **log_kwargs)
                loss = loss + reg_loss

        if (
            isinstance(self.loss, nn.BCEWithLogitsLoss)
            and not metric_true.dtype == torch.int32
        ):
            metric_true = metric_true.int()  # ConfusionMatrix rejects floats
        # Updated here, logged per epoch (a log call moves a Metric's whole state);
        # detached, or list states (AUROC's) keep every step's autograd graph.
        metric_pred = metric_pred.detach()
        for metric_name, metric in self.metrics.items():
            assert isinstance(metric, Metric)
            if not metric_name.startswith(f"{step_name}/"):
                continue
            if (
                isinstance(metric, nt_metrics.EventIoUF1)
                and dense_metric_pred is not None
            ):
                assert dense_metric_true is not None
                metric.update(dense_metric_pred, dense_metric_true)
            elif metric_true.numel():
                if isinstance(metric, _GROUPED_METRICS):
                    metric.update(metric_pred, metric_true, metric_groups)
                else:
                    metric.update(metric_pred, metric_true)

        return loss, y_pred, y_true

    def _log_metrics(self, step_name: str) -> None:
        for metric_name, metric in self.metrics.items():
            assert isinstance(metric, Metric)
            if (
                not metric_name.startswith(f"{step_name}/")
                or not metric.update_called
                or "confusion_matrix" in metric_name
            ):
                continue
            if isinstance(metric, _SET_METRICS):
                values = {f"{metric_name}/{k}": v for k, v in metric.compute().items()}
                sync_dist = self.trainer.world_size > 1
                self.log_dict(values, prog_bar=True, sync_dist=sync_dist)
                metric.reset()
            else:
                self.log(metric_name, metric, prog_bar=True)

    def on_train_epoch_end(self) -> None:
        self._log_metrics("train")

    def on_validation_epoch_end(self) -> None:
        self._log_metrics("val")

    def on_test_epoch_end(self) -> None:
        self._log_metrics("test")

    def on_fit_start(self) -> None:
        # trainer.validate leaves inference-tensor states; fit validates under no_grad
        for metric in self.metrics.values():
            assert isinstance(metric, Metric)
            metric.reset()

    def training_step(self, batch: Batch, batch_idx: int):
        loss, _, _ = self._run_step(batch, step_name="train", batch_idx=batch_idx)
        return loss

    def validation_step(self, batch, batch_idx: int):
        _, y_pred, y_true = self._run_step(batch, step_name="val", batch_idx=batch_idx)
        return y_pred, y_true

    def test_step(self, batch, batch_idx: int):
        _, y_pred, y_true = self._run_step(batch, step_name="test", batch_idx=batch_idx)
        return y_pred, y_true

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: tp.Any,
        optimizer_closure: tp.Callable[[], tp.Any] | None = None,
    ) -> None:
        super().optimizer_step(
            epoch, batch_idx, optimizer, optimizer_closure=optimizer_closure
        )
        raw_model = _unwrap_model(self.model)
        apply_fn = getattr(raw_model, "apply_max_norm_constraints", None)
        if callable(apply_fn):
            apply_fn()

    def configure_callbacks(self) -> list[pl.Callback]:
        if (
            isinstance(self.model, DownstreamWrapperModel)
            and self.model.unfreeze_at_epoch is not None
        ):
            return [UnfreezeAtEpoch(self.model)]
        return []

    def configure_optimizers(self):  # type: ignore[override]
        scheduler_build_kwargs: dict[str, tp.Any] = {}
        if self.lightning_optimizer_config.scheduler is not None:
            total_steps = int(self.trainer.estimated_stepping_batches)
            max_epochs = self.trainer.max_epochs
            name = type(self.lightning_optimizer_config.scheduler).__name__
            if name == "TwoPhaseCosine":
                if not (
                    isinstance(self.model, DownstreamWrapperModel)
                    and self.model.unfreeze_at_epoch is not None
                ):
                    raise ValueError(
                        "TwoPhaseCosine schedules the backbone around its unfreeze: "
                        "set downstream_model_wrapper.unfreeze_at_epoch."
                    )
                assert max_epochs is not None and max_epochs > 0, (
                    "TwoPhaseCosine needs max_epochs"
                )
                scheduler_build_kwargs["total_steps"] = total_steps
                scheduler_build_kwargs["unfreeze_step"] = (
                    total_steps * self.model.unfreeze_at_epoch // max_epochs
                )
            elif name == "WarmupStableDecay":
                scheduler_build_kwargs["total_steps"] = total_steps
            else:
                scheduler_build_kwargs["total_steps"] = total_steps
                if max_epochs is not None:
                    scheduler_build_kwargs["max_epochs"] = max_epochs
                if (
                    name == "CosineAnnealingLR"
                    and self.lightning_optimizer_config.interval == "step"
                ):
                    scheduler_build_kwargs["T_max"] = total_steps

        use_param_groups = (
            getattr(self.lightning_optimizer_config, "layer_decay", None) is not None
            or getattr(self.lightning_optimizer_config, "head_lr_multiplier", 1.0) != 1.0
            or bool(
                getattr(self.lightning_optimizer_config, "no_weight_decay_patterns", ())
            )
        )
        if use_param_groups:
            if any(p.requires_grad for p in self.loss.parameters()):
                params: tp.Any = [
                    (n, p) for n, p in self.model.named_parameters() if p.requires_grad
                ] + [
                    (f"loss.{n}", p)
                    for n, p in self.loss.named_parameters()
                    if p.requires_grad
                ]
            else:
                params = self.model
        else:
            params = self.parameters()

        return self.lightning_optimizer_config.build(
            params,
            monitor=self._monitor,
            **scheduler_build_kwargs,
        )

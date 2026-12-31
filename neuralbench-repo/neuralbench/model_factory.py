# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Building and initializing the brain model of an experiment."""

import inspect
import logging
import math
import typing as tp
from copy import copy

import torch
from lightning.pytorch.loggers import WandbLogger
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchinfo import summary

import neuralset as ns
from neuralset.events.utils import extract_events
from neuraltrain.losses import BaseLoss
from neuraltrain.losses.base import BaseTorchLoss
from neuraltrain.models.base import (
    BaseBrainModelConfig,
    BaseModelConfig,
    BrainModelBuildContext,
)
from neuraltrain.models.common import INVALID_POS_VALUE, ChannelMerger, SubjectLayers
from neuraltrain.utils import StandardScaler

from . import data
from .baselines import (
    BaseFitOnceModelConfig,
    ChannelReduction,
    FitOnceBuildContext,
)
from .modules import DownstreamWrapper
from .pl_module import _unwrap_model
from .transforms import ChannelSubsetDataset, CspProjectedModel, CspSpatialProjection
from .utils import (
    get_neuro_and_targets_from_dataset,
    get_targets_from_dataset,
    load_checkpoint,
)

LOGGER = logging.getLogger(__name__)


def reads_log_rates(loss: BaseLoss | None) -> bool:
    """Whether *loss* reads the predictions as log rates of count targets
    (``PoissonNLLLoss(log_input=True)``)."""
    return (
        isinstance(loss, BaseTorchLoss)
        and type(loss).__name__ == "PoissonNLLLoss"
        and bool(loss.kwargs.get("log_input", True))
    )


def _infer_neuro_shape(neuro: torch.Tensor) -> tuple[int, int]:
    """Return spatial location count and temporal length without reshaping data."""
    if neuro.ndim < 3:
        raise ValueError(
            "Neuro tensors must have batch, spatial, and temporal axes; "
            f"got shape {tuple(neuro.shape)}."
        )
    spatial_shape = tuple(neuro.shape[1:-1])
    n_spatial_locations = math.prod(spatial_shape)
    if len(spatial_shape) > 1:
        LOGGER.info(
            "Treating multidimensional spatial shape %s as %d locations "
            "for model construction; input tensor remains unflattened.",
            spatial_shape,
            n_spatial_locations,
        )
    return n_spatial_locations, int(neuro.shape[-1])


def build_dummy_batch(
    brain_model: torch.nn.Module,
    batch: tp.Any,
    downstream_model_wrapper: DownstreamWrapper | None,
    ch_names: list[str] | None = None,
    pos_scale: float = 1.0,
    mni_coord_scale: float = 1000.0,
) -> tuple[dict[str, tp.Any], str]:
    """Build a single-sample dummy batch from *batch* for lazy-layer init and model summary.

    Returns the dummy batch dict and the name of the primary input parameter.
    """
    sig_model = _unwrap_model(brain_model)
    forward_sig = inspect.signature(sig_model.forward)
    params = forward_sig.parameters
    if type(brain_model).__name__ == "_BraindecodeFeaturesWrapper":
        input_name = "x"
    else:
        input_name = list(params.keys())[0]
    dummy_batch: dict[str, tp.Any] = {
        input_name: batch.data["neuro"][:1].to("cpu"),
    }
    if "subject_ids" in params:
        subject_id = batch.data["subject_id"][:1].to("cpu")
        if subject_id.ndim == 2 and subject_id.shape[-1] == 1:
            subject_id = subject_id.squeeze(-1)
        dummy_batch["subject_ids"] = subject_id
    if "subject_index" in params and "subject_id" in batch.data:
        subject_id = batch.data["subject_id"][:1].to("cpu")
        if subject_id.ndim == 2 and subject_id.shape[-1] == 1:
            subject_id = subject_id.squeeze(-1)
        dummy_batch["subject_index"] = subject_id
    if "session_ids" in params and "session_id" in batch.data:
        session_id = batch.data["session_id"][:1].to("cpu")
        if session_id.ndim == 2 and session_id.shape[-1] == 1:
            session_id = session_id.squeeze(-1)
        dummy_batch["session_ids"] = session_id
    if "task_ids" in params and "task_ids" in batch.data:
        dummy_batch["task_ids"] = batch.data["task_ids"][:1].to("cpu")
    if "channel_positions" in params and "channel_positions" in batch.data:
        dummy_batch["channel_positions"] = batch.data["channel_positions"][:1].to("cpu")
    if "channel_positions" in batch.data:
        for alias in ("coords", "pos"):
            if alias in params:
                dummy_batch[alias] = batch.data["channel_positions"][:1].to("cpu")
        if "mni_coords" in params:
            scale = float(pos_scale) if pos_scale else 1.0
            dummy_batch["mni_coords"] = (
                batch.data["channel_positions"][:1].to("cpu") / scale
            ) * float(mni_coord_scale)
    if "ch_mask" in params:
        ch_mask = batch.data.get("neuro.ch_mask", batch.data.get("ch_mask"))
        if ch_mask is not None:
            dummy_batch["ch_mask"] = ch_mask[:1].to("cpu")
        elif params["ch_mask"].default is inspect.Parameter.empty:
            n_ch = int(dummy_batch[input_name].shape[1])
            dummy_batch["ch_mask"] = torch.ones((1, n_ch), dtype=torch.bool)
    if "mask" in params:
        mask = batch.data.get("neuro.mask", batch.data.get("mask"))
        if mask is not None:
            dummy_batch["mask"] = mask[:1].to("cpu")
    for length_key in ("lengths", "seq_lengths"):
        if length_key in params:
            lengths = batch.data.get("neuro.lengths", batch.data.get("lengths"))
            if lengths is not None:
                dummy_batch[length_key] = lengths[:1].to("cpu")
    if "process_id" in params:
        if "process_id" in batch.data:
            dummy_batch["process_id"] = batch.data["process_id"][:1].to("cpu")
        elif params["process_id"].default is inspect.Parameter.empty:
            dummy_batch["process_id"] = 0
    if ch_names is not None and "ch_names" in params:
        dummy_batch["ch_names"] = ch_names
    extra = data.batch_extra_neuro(batch.data)
    for mod_name, mod_tensor in extra.items():
        if mod_name in params:
            dummy_batch[mod_name] = mod_tensor[:1].to("cpu")
        elif (
            type(brain_model).__name__ == "_BraindecodeFeaturesWrapper"
            and getattr(brain_model, "forward_method", None) == "forward_modalities"
        ):
            fm = getattr(sig_model, "forward_modalities", None)
            if callable(fm):
                fm_params = inspect.signature(fm).parameters
                if mod_name in fm_params:
                    dummy_batch[mod_name] = mod_tensor[:1].to("cpu")
    adapter = (
        downstream_model_wrapper.channel_adapter_config
        if downstream_model_wrapper is not None
        else None
    )
    for name in data.CHANNEL_FEATURES:
        param = params.get(name)
        if param is None:
            continue
        if name not in batch.data:
            if param.default is inspect.Parameter.empty:
                raise ValueError(
                    f"forward() of {type(brain_model).__name__} requires {name}, "
                    f"but the task extracts none; set data.{name}"
                )
            continue
        if adapter is not None:
            raise ValueError(
                f"forward() of {type(brain_model).__name__} reads {name}, one entry "
                f"per dataset channel, but the channel adapter mixes the channels; "
                f"unset data.{name} or the adapter"
            )
        dummy_batch[name] = batch.data[name][:1].to("cpu")
    param = params.get("sample_times")
    if param is not None:
        if "sample_times" in batch.data:
            dummy_batch["sample_times"] = batch.data["sample_times"][:1].to("cpu")
        elif param.default is inspect.Parameter.empty:
            raise ValueError(
                f"forward() of {type(brain_model).__name__} requires sample_times, "
                "but the task extracts none; set data.sample_times"
            )

    # inputs of the adapter itself, even if the inner model doesn't require them
    if isinstance(adapter, (ChannelMerger, SubjectLayers)):
        if isinstance(adapter, ChannelMerger) and "channel_positions" not in dummy_batch:
            dummy_batch["channel_positions"] = batch.data["channel_positions"][:1].to(
                "cpu"
            )
        if "subject_ids" not in dummy_batch:
            subject_id = batch.data["subject_id"][:1].to("cpu")
            if subject_id.ndim == 2 and subject_id.shape[-1] == 1:
                subject_id = subject_id.squeeze(-1)
            dummy_batch["subject_ids"] = subject_id

    # The preprocessor may resize the input (``min_temporal_samples``), so both the
    # lazy-layer init and the wrapper's output-shape probe have to see its output;
    # shapes don't depend on ``preprocess_after_adapter``, so it runs first here.
    if (
        downstream_model_wrapper is not None
        and downstream_model_wrapper.on_the_fly_preprocessor is not None
    ):
        preprocessor = downstream_model_wrapper.on_the_fly_preprocessor.build()
        with torch.no_grad():
            x, ch_pos = preprocessor(
                dummy_batch[input_name], dummy_batch.get("channel_positions")
            )
        dummy_batch[input_name] = x
        if ch_pos is not None and "channel_positions" in dummy_batch:
            dummy_batch["channel_positions"] = ch_pos
        times = dummy_batch.get("sample_times")
        if times is not None and times.shape[1] != x.shape[-1]:
            raise ValueError(
                "the on-the-fly preprocessor resamples the windows, which "
                "sample_times no longer match; unset data.sample_times"
            )

    return dummy_batch, input_name


def init_lazy_layers(
    brain_model: torch.nn.Module,
    dummy_batch: dict[str, tp.Any],
    input_name: str,
    downstream_model_wrapper: DownstreamWrapper | None,
) -> None:
    """Run a forward pass to materialize lazy layers.

    When a channel adapter is configured the input tensor is replaced
    with one that has the adapter's target channel count.
    Only parameters accepted by ``brain_model.forward`` are passed.
    """
    with torch.no_grad():
        brain_model.eval()
        model_sig = inspect.signature(brain_model.forward)
        model_param_names = set(model_sig.parameters.keys())
        has_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in model_sig.parameters.values()
        )
        if has_var_kwargs:
            init_batch = dict(dummy_batch)
        else:
            init_batch = {k: v for k, v in dummy_batch.items() if k in model_param_names}
        n_adapted = (
            downstream_model_wrapper.n_adapter_target_channels
            if downstream_model_wrapper is not None
            else None
        )
        if n_adapted is not None:
            x = init_batch[input_name]
            assert x is not None
            init_batch[input_name] = torch.randn(x.shape[0], n_adapted, *x.shape[2:])
        brain_model(**init_batch)
        brain_model.train()


def _model_summary(model: torch.nn.Module, dummy_batch: dict[str, tp.Any]) -> tp.Any:
    """Summarize *model* on *dummy_batch* with dense transformer intermediates.

    A direct ``torchinfo.summary()`` call can fail when an eval-mode
    ``nn.TransformerEncoder`` uses ``src_key_padding_mask``: the encoder
    may pass nested tensors to its layers, but torchinfo's hooks cannot
    read their ``size()``. This wrapper disables nested-tensor conversion
    for the summary and restores each encoder's original setting afterwards.
    """
    encoder_settings = [
        (module, module.use_nested_tensor)
        for module in model.modules()
        if isinstance(module, torch.nn.TransformerEncoder)
    ]
    try:
        for encoder, _ in encoder_settings:
            encoder.use_nested_tensor = False
        return summary(
            model,
            # non-tensor kwargs bypass torchinfo's input-memory accounting
            input_data={
                k: v for k, v in dummy_batch.items() if isinstance(v, torch.Tensor)
            },
            **{k: v for k, v in dummy_batch.items() if not isinstance(v, torch.Tensor)},
            col_names=("output_size", "num_params", "trainable"),
            row_settings=("hide_recursive_layers",),
            verbose=0,
        )
    finally:
        for encoder, use_nested_tensor in encoder_settings:
            encoder.use_nested_tensor = use_nested_tensor


def _unaugmented_dataset(dataset: ns.SegmentDataset) -> ns.SegmentDataset:
    clean_ds = copy(dataset)
    clean_ds.extractors = {
        name: data._without_augmentations(ext)
        for name, ext in clean_ds.extractors.items()
    }
    clean_ds.joint_batch_transforms = ()
    return clean_ds


def _load_unaugmented_neuro_targets(
    dataset: ns.SegmentDataset,
) -> tuple[torch.Tensor, torch.Tensor]:
    return get_neuro_and_targets_from_dataset(_unaugmented_dataset(dataset))


def _fit_mean_std_buffers(
    feat_fn: tp.Callable[[torch.Tensor], torch.Tensor],
    mean_buf: torch.Tensor,
    std_buf: torch.Tensor,
    train_loader: DataLoader,
) -> None:
    """Stream unaugmented training batches through *feat_fn* to populate *mean_buf*/*std_buf*."""
    dataset = train_loader.dataset
    if isinstance(dataset, ns.SegmentDataset):
        clean = _unaugmented_dataset(dataset)
        clean.extractors = {"neuro": clean.extractors["neuro"]}
        stream_loader = clean.build_dataloader(
            batch_size=train_loader.batch_size,
            num_workers=train_loader.num_workers,
            shuffle=False,
        )
    else:
        stream_loader = train_loader

    mean_buf.zero_()
    std_buf.fill_(1.0)
    target_shape = tuple(mean_buf.shape)
    total_sum: torch.Tensor | None = None
    total_sq: torch.Tensor | None = None
    total_count = 0
    reduce_dims: tuple[int, ...] | None = None

    with torch.no_grad():
        for batch in stream_loader:
            feats = feat_fn(batch.data["neuro"]).double()
            if reduce_dims is None:
                if feats.shape[1:] == target_shape:
                    reduce_dims = (0,)
                elif len(target_shape) == feats.ndim:
                    reduce_dims = tuple(
                        i for i in range(feats.ndim) if i == 0 or target_shape[i] == 1
                    )
                else:
                    non_one = [d for d in target_shape if d != 1]
                    if non_one:
                        kept_axes: list[int] = []
                        start_ax = 1
                        for dim_val in non_one:
                            match_ax = next(
                                (
                                    i
                                    for i in range(start_ax, feats.ndim)
                                    if feats.shape[i] == dim_val
                                ),
                                None,
                            )
                            if match_ax is None:
                                kept_axes = []
                                break
                            kept_axes.append(match_ax)
                            start_ax = match_ax + 1
                        if len(kept_axes) == len(non_one):
                            kept_set = set(kept_axes)
                            reduce_dims = tuple(
                                i for i in range(feats.ndim) if i not in kept_set
                            )
                    if reduce_dims is None:
                        reduce_dims = (0,)
            batch_sum = feats.sum(
                dim=reduce_dims, keepdim=len(target_shape) == feats.ndim
            )
            batch_sq = (feats**2).sum(
                dim=reduce_dims, keepdim=len(target_shape) == feats.ndim
            )
            n_elems = 1
            for d in reduce_dims:
                n_elems *= feats.shape[d]
            total_count += n_elems
            if total_sum is None:
                total_sum = batch_sum
                total_sq = batch_sq
            else:
                assert total_sq is not None
                total_sum = total_sum + batch_sum
                total_sq = total_sq + batch_sq

    if total_sum is not None and total_sq is not None and total_count > 0:
        mean = total_sum / total_count
        var = (total_sq / total_count) - mean**2
        std = torch.sqrt(torch.clamp(var, min=0.0)).clamp(min=1e-6)
        mean_buf.copy_(mean.reshape(target_shape).to(mean_buf.dtype))
        std_buf.copy_(std.reshape(target_shape).to(std_buf.dtype))


def _calibrate_spectral_buffers(
    raw_model: torch.nn.Module, train_loader: DataLoader
) -> None:
    """Populate train-fold-only spectral/feature normalization buffers on *raw_model*."""
    was_training = raw_model.training
    raw_model.eval()
    try:
        log_spec = getattr(raw_model, "log_spectrogram", None)
        if (
            callable(log_spec)
            and isinstance(getattr(log_spec, "mean", None), torch.Tensor)
            and isinstance(getattr(log_spec, "std", None), torch.Tensor)
        ):
            _fit_mean_std_buffers(log_spec, log_spec.mean, log_spec.std, train_loader)
            LOGGER.info(
                "%s: calibrated log_spectrogram mean/std from training split.",
                type(raw_model).__name__,
            )

        for mean_name, std_name, fn_names in (
            (
                "spectral_mean",
                "spectral_std",
                (
                    "compute_spectrogram",
                    "extract_spectral_features",
                    "spectrogram",
                    "_spectra",
                ),
            ),
            (
                "feature_mean",
                "feature_std",
                (
                    "extract_features",
                    "compute_features",
                    "_extract_features",
                    "_compute_features",
                ),
            ),
            (
                "_feature_mean",
                "_feature_std",
                (
                    "extract_features",
                    "compute_features",
                    "_extract_features",
                    "_compute_features",
                ),
            ),
        ):
            mean_buf = getattr(raw_model, mean_name, None)
            std_buf = getattr(raw_model, std_name, None)
            if isinstance(mean_buf, torch.Tensor) and isinstance(std_buf, torch.Tensor):
                feat_fn = next(
                    (
                        getattr(raw_model, name)
                        for name in fn_names
                        if callable(getattr(raw_model, name, None))
                    ),
                    None,
                )
                if (
                    feat_fn is None
                    and mean_name in ("feature_mean", "_feature_mean")
                    and isinstance(getattr(raw_model, "frame_size", None), int)
                    and isinstance(getattr(raw_model, "log_eps", None), (int, float))
                ):
                    frame_size = int(getattr(raw_model, "frame_size"))
                    log_eps = float(getattr(raw_model, "log_eps"))

                    def _dcrnn_log_fft_features(
                        x: torch.Tensor,
                        _fs: int = frame_size,
                        _eps: float = log_eps,
                    ) -> torch.Tensor:
                        frames = x.unfold(-1, _fs, _fs).float()
                        amp = torch.fft.rfft(frames, dim=-1)[..., : _fs // 2].abs()
                        return torch.where(
                            amp == 0,
                            torch.tensor(_eps, dtype=amp.dtype, device=amp.device),
                            amp,
                        ).log()

                    feat_fn = _dcrnn_log_fft_features
                if feat_fn is not None:
                    _fit_mean_std_buffers(feat_fn, mean_buf, std_buf, train_loader)
                    LOGGER.info(
                        "%s: calibrated %s/%s from training split.",
                        type(raw_model).__name__,
                        mean_name,
                        std_name,
                    )
    finally:
        raw_model.train(was_training)


_PRETRAINED_CONFIG_ATTRS: tuple[str, ...] = (
    "from_pretrained_name",
    "pretrained_checkpoint",
    "from_pretrained_converter",
    "checkpoint",
    "checkpoint_path",
    "weights_path",
    "pickle_path",
    "model_id",
    "repo_id",
)


def _has_pretrained_weights(
    brain_model_config: BaseModelConfig,
    pretrained_weights_fname: str | None,
) -> bool:
    if pretrained_weights_fname:
        return True
    if bool(getattr(brain_model_config, "pretrained", False)):
        return True
    for attr in _PRETRAINED_CONFIG_ATTRS:
        val = getattr(brain_model_config, attr, None)
        if val is not None and val != "":
            return True
    inner_kwargs = getattr(brain_model_config, "kwargs", None)
    if isinstance(inner_kwargs, dict):
        if bool(inner_kwargs.get("pretrained", False)):
            return True
        for attr in _PRETRAINED_CONFIG_ATTRS:
            if inner_kwargs.get(attr):
                return True
    return False


def _extract_metric_3d_ch_locs(
    *,
    pos_extractor: tp.Any,
    neuro_extractor: tp.Any,
    dataset: tp.Any,
    batch: tp.Any,
    ch_names: list[str],
    has_metric_head_positions: bool,
) -> tuple[tuple[float, ...], ...] | None:
    """Resolve 3D head-frame metric electrode locations (in meters) for ``chs_info``.

    Even when ``ChannelPositions.normalize == "min_max"`` keeps ``batch.data["channel_positions"]``
    in ``[0, 1]`` for ``ChannelMerger``/``FourierEmb`` models, 3D spatial-coordinate
    Braindecode models need true unnormalized head-frame metric coordinates in
    ``ctx.chs_info[i]["loc"]``.  2D layout extractors (``n_spatial_dims == 2``)
    carry no 3D geometry and continue returning ``None``.
    """
    pos0: torch.Tensor | None = None
    if has_metric_head_positions and "channel_positions" in batch.data:
        raw_pos = batch.data["channel_positions"]
        if (
            isinstance(raw_pos, torch.Tensor)
            and raw_pos.ndim == 3
            and raw_pos.shape[1] == len(ch_names)
            and raw_pos.shape[2] >= 3
        ):
            pos0 = raw_pos[0, :, :3].detach().cpu()
    elif (
        isinstance(pos_extractor, ns.extractors.ChannelPositions)
        and pos_extractor.n_spatial_dims == 3
        and not pos_extractor.include_optodes
        and isinstance(neuro_extractor, ns.extractors.MneRaw)
    ):
        try:
            events = extract_events(batch.segments[:1], types=neuro_extractor.event_types)
        except Exception:
            events = []
        if events:
            metric_base = ns.extractors.ChannelPositions(
                event_types=pos_extractor.event_types,
                n_spatial_dims=3,
                layout_or_montage_name=pos_extractor.layout_or_montage_name,
                include_ref_eeg=False,
                normalize=None,
                factor=1.0,
                coord_frame="head",
                zero_unknown=False,
                unknown_recordings=pos_extractor.unknown_recordings,
            )
            candidates = [metric_base]
            if pos_extractor.layout_or_montage_name is None:
                candidates.append(
                    ns.extractors.ChannelPositions(
                        event_types=pos_extractor.event_types,
                        n_spatial_dims=3,
                        layout_or_montage_name="standard_1005",
                        include_ref_eeg=False,
                        normalize=None,
                        factor=1.0,
                        coord_frame="head",
                        zero_unknown=False,
                        unknown_recordings=True,
                    )
                )
            for cand in candidates:
                try:
                    built_pos = cand.build(neuro_extractor)
                    static_pos = built_pos.get_static(events[0])
                except Exception:
                    continue
                if (
                    isinstance(dataset, ChannelSubsetDataset)
                    and isinstance(dataset.kept, list)
                    and static_pos.shape[0] > len(ch_names)
                ):
                    static_pos = static_pos[dataset.kept]
                if (
                    static_pos.ndim == 2
                    and static_pos.shape[0] == len(ch_names)
                    and static_pos.shape[1] >= 3
                    and (static_pos[:, :3] != INVALID_POS_VALUE).any()
                    and (static_pos[:, :3].abs().sum() > 0)
                ):
                    pos0 = static_pos[:, :3].detach().cpu()
                    break

    if pos0 is None:
        return None
    rows: list[tuple[float, ...]] = []
    has_valid = False
    for row in pos0.tolist():
        if all(math.isfinite(v) and v != INVALID_POS_VALUE for v in row) and any(
            v != 0.0 for v in row
        ):
            rows.append((float(row[0]), float(row[1]), float(row[2])))
            has_valid = True
        else:
            rows.append((float("nan"), float("nan"), float("nan")))
    return tuple(rows) if has_valid else None


def build_brain_model(
    *,
    brain_model_config: BaseModelConfig,
    downstream_model_wrapper: DownstreamWrapper | None,
    pretrained_weights_fname: str | None,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    wandb_logger: WandbLogger | None = None,
    loss: BaseLoss | None = None,
    target_scaler: StandardScaler | None = None,
    output_per_time_step: bool = False,
    csp_projection: CspSpatialProjection | None = None,
) -> tuple[torch.nn.Module, int, int, list[str] | None]:
    """Build, initialize (lazy layers, pretrained weights), optionally wrap, and
    summarize a brain model.

    ``val_loader`` is only read by the fit-once baselines, fit on train and val
    together so that they see the labeled data the trained models see (val
    through early stopping). ``target_scaler``, fitted on train only, scales
    their targets as the evaluation loop does. ``output_per_time_step`` gives the
    model the target's time bins, and makes a downstream probe read each time step
    apart (see ``Experiment``).

    Returns ``(model, n_total_params, n_trainable_params, ch_names)``, the last
    being the names of the channels the model receives (``None`` when the
    dataset does not name them, or when a channel adapter reshapes them), for
    models that read channel identity by name rather than by position.
    """
    batch = next(iter(train_loader))
    neuro = batch.data["neuro"]
    n_spatial_locations, n_temporal_samples = _infer_neuro_shape(neuro)
    LOGGER.info(f"Neuro shape: {neuro.shape}")
    LOGGER.info(f"Target shape: {batch.data['target'].shape}")

    feat = batch.data["target"]
    target_extractor = getattr(train_loader.dataset, "extractors", {}).get("target")
    # a target whose shape hides the head width gives it as n_classes (CTC labels
    # of SequenceLabelEncoder), possibly under a meta-extractor's .extractor
    leaf = target_extractor
    while (
        leaf is not None and not hasattr(leaf, "n_classes") and hasattr(leaf, "extractor")
    ):
        leaf = leaf.extractor
    if leaf is not None and hasattr(leaf, "n_classes"):
        n_outputs = leaf.n_classes
    elif (
        output_per_time_step
        and (feat.ndim == 2 or (feat.ndim == 3 and feat.shape[1] == 1))
        and isinstance(target_extractor, ns.extractors.EventMaskExtractor)
    ):
        # dense binary/event mask (B, T) or (B, 1, T): one scalar output per time step
        n_outputs = 1
    elif feat.ndim == 3 and feat.shape[1] > 1:
        # dense (B, C, T) target: one output per channel (_run_step transposes it)
        n_outputs = feat.shape[1]
    else:
        n_outputs = feat.shape[-1]
    # a target binned flat over time: its bins (n_outputs = bins x outputs per bin),
    # where the task needs an output per time step; else one flat vector per window
    target_bins: int | None = None
    if output_per_time_step and isinstance(
        target_extractor, ns.extractors.TimeAggregatedExtractor
    ):
        target_bins = target_extractor.n_groups_concat

    # the data's rate and channel names, for the models reading them (CoSpectra, LaBraM)
    frequency: float | None = None
    ch_names: list[str] | None = None
    mesh: str | None = None
    neuro_extractor = getattr(train_loader.dataset, "extractors", {}).get("neuro")
    if neuro_extractor is not None:
        freq = getattr(neuro_extractor, "frequency", None)
        if isinstance(freq, (int, float)) and not isinstance(freq, bool):
            frequency = float(freq)
        if isinstance(train_loader.dataset, ChannelSubsetDataset):
            # its batches are as wide as the kept channels, per_recording included
            ch_names = train_loader.dataset.ch_names
        # per_recording: batch width varies and slots carry no channel name
        elif getattr(neuro_extractor, "channel_order", None) == "per_recording":
            n_spatial_locations = neuro_extractor._max_channel_slots()
        elif hasattr(neuro_extractor, "_channels"):
            ch_names = list(neuro_extractor._channels.keys())
            # Some extractors may fold a second axis into the spatial one (e.g.
            # channel x frequency flattening for spectrogram extractors
            if len(ch_names) != n_spatial_locations:
                LOGGER.warning(
                    "Neuro extractor names %d channels but the spatial axis is %d "
                    "wide; dropping channel names.",
                    len(ch_names),
                    n_spatial_locations,
                )
                ch_names = None
        # Surface-sampled data (e.g. fMRI on fsaverage) exposes a mesh
        # resolution that surface models need; carry its enum name as a string.
        mesh_attr = getattr(neuro_extractor, "mesh_resolution", None)
        if mesh_attr is not None:
            mesh = mesh_attr.name if hasattr(mesh_attr, "name") else str(mesh_attr)

    dataset_ch_names = ch_names  # the adapter's input, for its name-matched init
    n_dataset_channels = int(n_spatial_locations)  # the widest recording's
    csp_layer: torch.nn.Conv1d | None = None
    if csp_projection is not None:
        X_csp, y_csp = _load_unaugmented_neuro_targets(train_loader.dataset)  # type: ignore[arg-type]
        csp_layer = csp_projection.fit_layer(X_csp, y_csp)
        n_spatial_locations = csp_projection.n_components
        ch_names = None
        LOGGER.info(
            "CspSpatialProjection: fitted (%d -> %d) on %d training trials.",
            n_dataset_channels,
            n_spatial_locations,
            len(X_csp),
        )
    # an adapter sets the width the model sees, of channels without names
    if downstream_model_wrapper is not None:
        adapter_target = downstream_model_wrapper.n_adapter_target_channels
        if adapter_target is not None:
            n_spatial_locations = adapter_target
            ch_names = None

    # the CTC blank index (e.g. emg/typing), for the models predicting label sequences
    ctc_blank_idx: int | None = None
    if isinstance(loss, BaseTorchLoss) and type(loss).__name__ == "CTCLoss":
        ctc_blank_idx = int(loss.kwargs.get("blank", 0))
    # Poisson counts read as log rates, for DummyPredictor's mean
    log_rate_targets = reads_log_rates(loss)

    # BIOT produces no standalone classification output suitable for the
    # benchmark; it must be paired with a downstream wrapper.
    if downstream_model_wrapper is None:
        assert type(brain_model_config).__name__ != "BIOT", (
            "BIOT requires a downstream_model_wrapper"
        )

    # Fit data of the fit-once baselines, loaded only by those needing it.
    fit_loaders = [loader for loader in (train_loader, val_loader) if loader is not None]
    fit_label = "train" if val_loader is None else "train + val"

    def _scaled_targets(targets: torch.Tensor) -> torch.Tensor:
        return target_scaler.transform(targets) if target_scaler is not None else targets

    def _cat(parts: list[torch.Tensor]) -> torch.Tensor:
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _load_targets() -> torch.Tensor:
        ys = [get_targets_from_dataset(loader.dataset) for loader in fit_loaders]  # type: ignore[arg-type]
        sizes = " + ".join(str(len(y)) for y in ys)
        LOGGER.info("DummyPredictor: fitting on %s = %s targets.", fit_label, sizes)
        return _scaled_targets(_cat(ys))

    def _load_neuro_targets() -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [
            get_neuro_and_targets_from_dataset(loader.dataset)  # type: ignore[arg-type]
            for loader in fit_loaders
        ]
        sizes = " + ".join(str(len(X)) for X, _ in pairs)
        LOGGER.info("SklearnBaseline: fitting on %s = %s trials.", fit_label, sizes)
        return _cat([X for X, _ in pairs]), _scaled_targets(_cat([y for _, y in pairs]))

    def _load_reduced_neuro_targets(
        reduce_fn: ChannelReduction,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stream the fit pool, every train and val trial once and unaugmented,
        reducing each batch's channel axis as it lands.

        Materializing ``(N, C, T)`` first is not an option on the iEEG contact
        union (~220 GiB), so the reduction runs per batch and only its output
        is kept.  Positions ride along so the reduction can tell a recorded
        contact from a union slot the recording never filled.
        """
        features, targets = [], []
        for loader in fit_loaders:
            assert isinstance(loader.dataset, ns.SegmentDataset)
            dataset = copy(loader.dataset)
            dataset.extractors = {
                name: data._without_augmentations(dataset.extractors[name])
                for name in ("neuro", "target", "channel_positions")
            }
            sequential = dataset.build_dataloader(
                batch_size=loader.batch_size, num_workers=loader.num_workers
            )
            for batch in sequential:
                positions = batch.data["channel_positions"]
                features.append(reduce_fn(batch.data["neuro"], positions).detach().cpu())
                targets.append(batch.data["target"].detach().cpu())
        X, y = torch.cat(features, dim=0), _scaled_targets(torch.cat(targets, dim=0))
        LOGGER.info(
            "SklearnBaseline: streamed %d trials into reduced features %s.",
            int(X.shape[0]),
            tuple(X.shape[1:]),
        )
        return X, y

    # 1) Build the brain model. Fit-once baselines get the richer
    # FitOnceBuildContext (lazy fit-data materializers + CTC blank index);
    # all other models get the general context.
    assert isinstance(brain_model_config, BaseBrainModelConfig), (
        f"{type(brain_model_config).__name__} is not a BaseBrainModelConfig; "
        "only brain-model configs can be built by the neuralbench factory."
    )
    # a probe-less wrapper only reshapes the channel axis: the model keeps its head
    resolved_n_outputs = (
        None
        if downstream_model_wrapper is not None
        and downstream_model_wrapper.probe_config is not None
        else n_outputs
    )
    # Extract per-channel 3D head-frame coordinates (in meters) for ctx.chs_info[i]["loc"].
    # When ChannelPositions is min_max-normalized in batch.data["channel_positions"],
    # 3D extractors still resolve unnormalized head-frame metric locations from the
    # recording header / montage without mutating batch.data["channel_positions"].
    ch_locs: tuple[tuple[float, ...], ...] | None = None
    pos_extractor = getattr(train_loader.dataset, "extractors", {}).get(
        "channel_positions"
    )
    pos_scale = (
        float(getattr(pos_extractor, "factor", 1.0) or 1.0)
        if pos_extractor is not None
        and getattr(pos_extractor, "normalize", "min_max") is None
        else 1.0
    )
    has_metric_head_positions = (
        pos_extractor is not None
        and getattr(pos_extractor, "normalize", "min_max") is None
        and getattr(pos_extractor, "factor", 1.0) == 1.0
        and getattr(pos_extractor, "coord_frame", "head") == "head"
        and not getattr(pos_extractor, "zero_unknown", False)
    )
    if csp_layer is None and ch_names is not None and pos_extractor is not None:
        ch_locs = _extract_metric_3d_ch_locs(
            pos_extractor=pos_extractor,
            neuro_extractor=neuro_extractor,
            dataset=train_loader.dataset,
            batch=batch,
            ch_names=ch_names,
            has_metric_head_positions=has_metric_head_positions,
        )

    ctx: BrainModelBuildContext
    if isinstance(brain_model_config, BaseFitOnceModelConfig):
        ctx = FitOnceBuildContext(
            n_spatial_locations=int(n_spatial_locations),
            n_temporal_samples=int(n_temporal_samples),
            n_outputs=resolved_n_outputs,
            frequency=frequency,
            ch_names=ch_names,
            ch_locs=ch_locs,
            mesh=mesh,
            target_bins=target_bins,
            ctc_blank_idx=ctc_blank_idx,
            log_rate_targets=log_rate_targets,
            load_targets=_load_targets,
            load_neuro_targets=_load_neuro_targets,
            load_reduced_neuro_targets=_load_reduced_neuro_targets,
        )
    else:
        ctx = BrainModelBuildContext(
            n_spatial_locations=int(n_spatial_locations),
            n_temporal_samples=int(n_temporal_samples),
            n_outputs=resolved_n_outputs,
            frequency=frequency,
            ch_names=ch_names,
            ch_locs=ch_locs,
            mesh=mesh,
            target_bins=target_bins,
            ctc_blank_idx=ctc_blank_idx,
        )
    brain_model = brain_model_config.build_from_context(ctx)
    if csp_layer is not None:
        brain_model = CspProjectedModel(csp_layer, brain_model)

    # Train-fold-only calibration hooks (strictly train_loader, never val/test).
    raw_model = _unwrap_model(brain_model)
    if (
        resolved_n_outputs == 1
        and loss is not None
        and type(loss).__name__ in ("MaskedBCEWithLogitsLoss", "BCEWithLogitsLoss")
    ):
        raw_final = getattr(raw_model, "final_layer", None)
        if (
            isinstance(raw_final, torch.nn.Sequential)
            and len(raw_final) >= 2
            and isinstance(raw_final[-1], torch.nn.ReLU)
        ):
            raw_final[-1] = torch.nn.Identity()
            LOGGER.warning(
                "%s: replaced terminal ReLU in final_layer with Identity for 1-logit %s.",
                type(raw_model).__name__,
                type(loss).__name__,
            )
    set_prototypes_fn = getattr(raw_model, "set_prototypes", None)
    if callable(set_prototypes_fn):
        X_proto, y_proto = _load_unaugmented_neuro_targets(train_loader.dataset)  # type: ignore[arg-type]
        n_proto_classes: int | None = None
        if y_proto.ndim == 2:
            if y_proto.shape[1] == 1:
                y_proto = y_proto.squeeze(-1)
            else:
                n_proto_classes = y_proto.shape[1]
                y_proto = y_proto.argmax(dim=-1)
        elif y_proto.ndim == 1 and y_proto.numel() > 0:
            n_proto_classes = int(y_proto.max().item()) + 1
        if type(raw_model).__name__ == "ERPXTTN" and (n_proto_classes or 0) > 2:
            LOGGER.warning(
                "Skipping ERPXTTN.set_prototypes for %d > 2 classes.",
                n_proto_classes,
            )
        else:
            set_prototypes_fn(X_proto, y_proto)
            LOGGER.info(
                "%s: initialized prototypes from %d training trials.",
                type(raw_model).__name__,
                len(X_proto),
            )

    fit_templates_fn = getattr(raw_model, "fit_templates", None)
    if callable(fit_templates_fn):
        X_tpl, y_tpl = _load_unaugmented_neuro_targets(train_loader.dataset)  # type: ignore[arg-type]
        if y_tpl.ndim == 2:
            y_tpl = y_tpl.squeeze(-1) if y_tpl.shape[1] == 1 else y_tpl.argmax(dim=-1)
        fit_templates_fn(X_tpl, y_tpl)
        LOGGER.info(
            "%s: fitted templates from %d training trials.",
            type(raw_model).__name__,
            len(X_tpl),
        )

    _calibrate_spectral_buffers(raw_model, train_loader)

    # 2) Initialize lazy layers
    dummy_batch, input_name = build_dummy_batch(
        brain_model,
        batch,
        downstream_model_wrapper,
        ch_names,
        pos_scale=pos_scale,
    )
    if downstream_model_wrapper is not None and isinstance(
        downstream_model_wrapper.channel_adapter_config, SubjectLayers
    ):  # sized on the dummy batch, which must be as wide as the widest recording
        n_missing = n_dataset_channels - dummy_batch[input_name].shape[1]
        dummy_batch[input_name] = F.pad(dummy_batch[input_name], (0, 0, 0, n_missing))
    init_lazy_layers(brain_model, dummy_batch, input_name, downstream_model_wrapper)

    # 3) Load pretrained weights
    if pretrained_weights_fname is not None:
        brain_model = load_checkpoint(brain_model, pretrained_weights_fname, LOGGER)

    # 4) Wrap for downstream task
    if downstream_model_wrapper is not None:
        LOGGER.info("Wrapping brain model for downstream task...")
        ctc_duration = None
        if ctc_blank_idx is not None:
            if frequency is None:
                raise ValueError("A CTC loss needs the neuro extractor's frequency")
            ctc_duration = n_temporal_samples / frequency
        brain_model = downstream_model_wrapper.build(
            brain_model,
            dummy_batch,
            n_outputs,
            input_channel_names=dataset_ch_names,
            output_per_time_step=output_per_time_step,
            target_bins=target_bins,
            ctc_duration=ctc_duration,
        )

    # 5) Log model summary.
    model_summary = _model_summary(brain_model, dummy_batch)
    LOGGER.info("Model summary:\n%s", model_summary)
    n_total_params: int = model_summary.total_params
    n_trainable_params: int = model_summary.trainable_params
    if not isinstance(
        brain_model_config, BaseFitOnceModelConfig
    ) and not _has_pretrained_weights(brain_model_config, pretrained_weights_fname):
        excluded_frozen = 0
        if csp_layer is not None:
            excluded_frozen += sum(
                p.numel() for p in csp_layer.parameters() if not p.requires_grad
            )
        inner_wrapped = (
            brain_model.wrapped_model
            if hasattr(brain_model, "wrapped_model")
            else brain_model
        )
        if (
            type(inner_wrapped).__name__ == "_BraindecodeFeaturesWrapper"
            and getattr(inner_wrapped, "extract_features", False)
            and isinstance(getattr(raw_model, "final_layer", None), torch.nn.Module)
        ):
            excluded_frozen += sum(
                p.numel()
                for p in raw_model.final_layer.parameters()
                if not p.requires_grad
            )
        n_total_check = max(0, n_total_params - excluded_frozen)
        if n_total_check > 0 and (n_trainable_params / max(n_total_check, 1)) < 0.5:
            raise ValueError(
                "Refusing to train a >50% frozen randomly initialized backbone without "
                f"pretrained weights ({n_trainable_params}/{n_total_check} trainable "
                f"params on {type(brain_model_config).__name__})."
            )
    if wandb_logger is not None:
        # Not experiment.config[...]: outside rank zero that attribute is a dummy
        # method, so assigning to it raises TypeError under DDP.
        wandb_logger.log_hyperparams(
            {
                "n_total_params": n_total_params,
                "n_trainable_params": n_trainable_params,
            }
        )

    return brain_model, n_total_params, n_trainable_params, ch_names

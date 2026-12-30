# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest
import torch

import neuralset as ns
from neuralset.events import etypes


def _make_eeg_event(
    tmp_path: Path,
    data: np.ndarray,
    sfreq: float,
    ch_names: list[str] | None = None,
    ch_types: str | list[str] = "eeg",
    name: str = "rec",
    montage: str | None = None,
) -> tuple[etypes.Eeg, Path]:
    if ch_names is None:
        ch_names = [f"CH{i}" for i in range(data.shape[0])]
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info, verbose=False)
    if montage is not None:
        raw.set_montage(montage, on_missing="ignore", verbose=False)
    fif = tmp_path / f"{name}-raw.fif"
    raw.save(fif, overwrite=True, verbose=False)
    event = etypes.Eeg(
        start=0.0,
        duration=data.shape[1] / sfreq,
        frequency=sfreq,
        timeline=name,
        filepath=str(fif),
        subject=name,
    )
    return event, fif


def test_psg_extractor_and_dict_filter(tmp_path: Path) -> None:
    sfreq = 100.0
    duration = 10.0
    t = np.arange(int(sfreq * duration)) / sfreq
    # EEG: 10 Hz + 40 Hz; EOG: 2 Hz + 25 Hz; EMG: 2 Hz + 35 Hz; ECG: 5 Hz; MISC: 1 Hz
    sig_eeg = np.sin(2 * np.pi * 10.0 * t) + np.sin(2 * np.pi * 40.0 * t)
    sig_eog = np.sin(2 * np.pi * 2.0 * t) + np.sin(2 * np.pi * 25.0 * t)
    sig_emg = np.sin(2 * np.pi * 2.0 * t) + np.sin(2 * np.pi * 35.0 * t)
    sig_ecg = np.sin(2 * np.pi * 5.0 * t)
    sig_misc = np.sin(2 * np.pi * 1.0 * t)
    data = np.vstack([sig_eeg, sig_eog, sig_emg, sig_ecg, sig_misc])
    ch_names = ["Cz", "EOG1", "EMG1", "ECG1", "RESP1"]
    ch_types = ["eeg", "eog", "emg", "ecg", "misc"]

    event, _ = _make_eeg_event(
        tmp_path,
        data,
        sfreq,
        ch_names=ch_names,
        ch_types=ch_types,
        name="psg",
        montage="colin27_1020",
    )

    psg = ns.extractors.PsgExtractor(
        filter={
            "eeg": (0.5, 20.0),
            "eog": (0.5, 10.0),
            "emg": (15.0, None),
            "seeg": (1.0, 40.0),  # absent type: ignored gracefully
        },
        filter_method="iir",
    )
    assert psg.event_types == "Eeg"
    ta = next(psg._get_data([event]))
    assert ta.ch_names == ch_names

    # Verify per-channel-type filtering attenuated the out-of-band components
    freqs = np.fft.rfftfreq(ta.data.shape[-1], 1.0 / sfreq)
    spec = np.abs(np.fft.rfft(ta.data, axis=-1))
    f10, f40 = np.argmin(np.abs(freqs - 10.0)), np.argmin(np.abs(freqs - 40.0))
    f2, f25 = np.argmin(np.abs(freqs - 2.0)), np.argmin(np.abs(freqs - 25.0))
    f35 = np.argmin(np.abs(freqs - 35.0))
    assert spec[0, f10] > 5 * spec[0, f40]  # EEG lowpassed < 20 Hz
    assert spec[1, f2] > 5 * spec[1, f25]  # EOG lowpassed < 10 Hz
    assert spec[2, f35] > 5 * spec[2, f2]  # EMG highpassed > 15 Hz

    # ChannelPositions with unknown_recordings=True, zero_unknown=True
    ch_pos = ns.extractors.ChannelPositions(
        neuro=psg,
        n_spatial_dims=3,
        normalize=None,
        unknown_recordings=True,
        zero_unknown=True,
    )
    ch_pos.prepare([event])
    pos = ch_pos(event, start=0.0, duration=1.0)
    assert pos.shape == (5, 3)
    assert pos[0].abs().sum() > 0  # Cz has a known 3D position
    torch.testing.assert_close(pos[1:], torch.zeros(4, 3))

    # Recording with zero known positions at all
    event_unknown, _ = _make_eeg_event(
        tmp_path,
        data[:3],
        sfreq,
        ch_names=["A", "B", "C"],
        ch_types=["eeg", "eog", "emg"],
        name="psg_nopos",
    )
    ch_pos_unk = ns.extractors.ChannelPositions(
        neuro=ns.extractors.PsgExtractor(),
        n_spatial_dims=3,
        normalize=None,
        unknown_recordings=True,
        zero_unknown=True,
    )
    ch_pos_unk.prepare([event_unknown])
    torch.testing.assert_close(
        ch_pos_unk(event_unknown, start=0.0, duration=1.0), torch.zeros(3, 3)
    )


def test_channel_slots_per_recording_emits_ch_mask(tmp_path: Path) -> None:
    sfreq = 100.0
    ev1, _ = _make_eeg_event(
        tmp_path,
        np.ones((3, 200)),
        sfreq,
        ch_names=["Cz", "Fz", "Oz"],
        name="rec1",
    )
    ev2, _ = _make_eeg_event(
        tmp_path,
        2.0 * np.ones((5, 200)),
        sfreq,
        ch_names=["Fp1", "Fp2", "F3", "F4", "C3"],
        name="rec2",
    )
    df = ns.events.standardize_events(pd.DataFrame([ev1.to_dict(), ev2.to_dict()]))
    segments = ns.segments.list_segments(df, triggers=df.type == "Eeg", duration=1.0)

    neuro = ns.extractors.PsgExtractor(channel_order="per_recording")
    ds = ns.SegmentDataset({"neuro": neuro}, segments)
    ds.prepare()
    batch = ds.load_all()

    assert batch.data["neuro"].shape == (2, 5, 100)
    assert "neuro.ch_mask" in batch.data
    ch_mask = batch.data["neuro.ch_mask"]
    assert ch_mask.dtype == torch.bool
    assert ch_mask.shape == (2, 5)
    assert ch_mask[0].tolist() == [True, True, True, False, False]
    assert ch_mask[1].tolist() == [True, True, True, True, True]
    assert torch.equal(batch.to("cpu").data["neuro.ch_mask"], ch_mask)


def test_eeg_band_features_de_psd_packing_baseline_lds(tmp_path: Path) -> None:
    sfreq = 200.0
    duration = 12.0
    t = np.arange(int(sfreq * duration)) / sfreq
    rng = np.random.default_rng(42)
    # Channel 0: strong 10 Hz (alpha); Channel 1: strong 20 Hz (beta) + noise
    x0 = 2.0 * np.sin(2 * np.pi * 10.0 * t) + 0.05 * rng.standard_normal(len(t))
    x1 = 2.0 * np.sin(2 * np.pi * 20.0 * t) + 0.05 * rng.standard_normal(len(t))
    # First 2s quiet baseline, last 10s stronger alpha on ch0
    x0[: int(2 * sfreq)] *= 0.1
    data = np.vstack([x0, x1])
    event, _ = _make_eeg_event(
        tmp_path, data, sfreq, ch_names=["Cz", "Pz"], name="band_eeg"
    )

    # 5-band DE single window
    ext_de = ns.extractors.EegBandFeatures(feature_kind="de")
    assert isinstance(ext_de, ns.extractors.BandFeatureExtractor)
    out_de = ext_de(event, start=3.0, duration=1.0)
    assert out_de.shape == (2, 5)
    # Alpha (idx 2) dominates ch0; Beta (idx 3) dominates ch1
    assert out_de[0].argmax().item() == 2
    assert out_de[1].argmax().item() == 3

    # 4-band DEAP setup & de_and_psd
    deap_bands = {
        "theta": (4.0, 8.0),
        "alpha": (8.0, 14.0),
        "beta": (14.0, 31.0),
        "gamma": (31.0, 45.0),
    }
    ext_deap = ns.extractors.EegBandFeatures(bands=deap_bands, feature_kind="de_and_psd")
    out_deap = ext_deap(event, start=3.0, duration=1.0)
    assert out_deap.shape == (2, 8)
    # PSD portion (second 4 features) also peaks in alpha for ch0
    assert out_deap[0, 4:].argmax().item() == 1

    # Packed vs unpacked multi-window (9s segment -> 9 windows)
    ext_packed = ns.extractors.EegBandFeatures(pack_windows=True)
    ext_unpacked = ns.extractors.EegBandFeatures(pack_windows=False)
    assert ext_packed(event, start=2.0, duration=9.0).shape == (2, 45)
    assert ext_unpacked(event, start=2.0, duration=9.0).shape == (2, 9, 5)

    # Baseline subtraction reduces baseline-band DE
    ext_bl = ns.extractors.EegBandFeatures(baseline_duration=2.0)
    out_bl = ext_bl(event, start=2.0, duration=1.0)
    assert out_bl[0, 2] > 1.0  # signal alpha >> baseline alpha
    assert abs(out_bl[1, 3]) < abs(out_de[1, 3])  # ch1 had same amplitude in baseline

    # LDS smoothing reduces window-to-window jitter
    noisy = rng.standard_normal((2, int(sfreq * 10)))
    ev_noisy, _ = _make_eeg_event(
        tmp_path, noisy, sfreq, ch_names=["Cz", "Pz"], name="band_noisy"
    )
    raw_seq = ns.extractors.EegBandFeatures(pack_windows=False, lds_smoothing=False)(
        ev_noisy, start=0.0, duration=10.0
    )
    lds_seq = ns.extractors.EegBandFeatures(
        pack_windows=False, lds_smoothing=True, lds_transition_cov=0.01, lds_obs_cov=1.0
    )(ev_noisy, start=0.0, duration=10.0)
    assert lds_seq.shape == raw_seq.shape == (2, 10, 5)
    assert lds_seq.diff(dim=1).var() < raw_seq.diff(dim=1).var()

    # Single-window LDS smoothing still works via causal context
    lds_single = ns.extractors.EegBandFeatures(lds_smoothing=True)(
        ev_noisy, start=5.0, duration=1.0
    )
    assert lds_single.shape == (2, 5)
    assert torch.isfinite(lds_single).all()

    # Non-aligned seg_start - event.start aligns the final causal window with [seg_start, seg_start + duration)
    unsmoothed_unaligned = ns.extractors.EegBandFeatures(lds_smoothing=False)(
        ev_noisy, start=5.37, duration=1.0
    )
    lds_unaligned = ns.extractors.EegBandFeatures(
        lds_smoothing=True, lds_transition_cov=1.0, lds_obs_cov=1e-9
    )(ev_noisy, start=5.37, duration=1.0)
    torch.testing.assert_close(lds_unaligned, unsmoothed_unaligned, rtol=1e-4, atol=1e-4)

    # Cache UID stability: band-feature-only fields do not change raw cache UID
    assert ext_de.infra.uid() == ext_bl.infra.uid() == ext_lds_uid(ext_unpacked)


def ext_lds_uid(ext: ns.extractors.EegBandFeatures) -> str:
    return ext.infra.uid()


def test_lifted_whitening_and_euclidean_alignment() -> None:
    rng = np.random.default_rng(123)
    mix = rng.normal(size=(4, 4))
    raw_sig = mix @ rng.normal(size=(4, 1000))
    raw = mne.io.RawArray(
        raw_sig, mne.create_info(["C1", "C2", "C3", "C4"], 100.0, "eeg"), verbose=False
    )
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=100.0))

    # Whitening lifted onto EegExtractor (4-ch and 1-ch)
    eeg_white = ns.extractors.EegExtractor(
        whitening=ns.extractors.Whitening(shrinkage=1e-6)
    )
    ta_w = eeg_white._preprocess_raw(raw.copy(), event)
    np.testing.assert_allclose(np.cov(ta_w.data), np.eye(4), atol=1e-4)

    raw_1ch = mne.io.RawArray(
        raw_sig[:1], mne.create_info(["C1"], 100.0, "eeg"), verbose=False
    )
    ta_w1 = eeg_white._preprocess_raw(raw_1ch, event)
    assert ta_w1.data.shape == (1, 1000)
    assert np.isclose(np.var(ta_w1.data[0], ddof=1), 1.0, atol=1e-3)

    # Euclidean Alignment on EegExtractor: (X @ X.T) / T == I (including Volts 1e-5 scale)
    eeg_ea = ns.extractors.EegExtractor(euclidean_align=True)
    for scale in (1.0, 1e-5):
        raw_scaled = mne.io.RawArray(
            raw_sig * scale,
            mne.create_info(["C1", "C2", "C3", "C4"], 100.0, "eeg"),
            verbose=False,
        )
        ta_ea = eeg_ea._preprocess_raw(raw_scaled, event)
        cov_ea = (ta_ea.data @ ta_ea.data.T) / ta_ea.data.shape[1]
        np.testing.assert_allclose(cov_ea, np.eye(4), atol=1e-4)


@pytest.mark.parametrize("filter_method", ["iir", "fir"])
def test_filter_phase_forward_is_causal(filter_method: tp.Literal["iir", "fir"]) -> None:
    sfreq = 100.0
    n_times = 1000
    data = np.zeros((1, n_times), dtype=np.float64)
    impulse_idx = 500
    data[0, impulse_idx] = 1.0
    raw = mne.io.RawArray(data, mne.create_info(["Cz"], sfreq, "eeg"), verbose=False)
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))

    ext_fwd = ns.extractors.EegExtractor(
        filter=(2.0, 20.0),
        filter_method=filter_method,
        filter_phase="forward",
    )
    out_fwd = np.asarray(ext_fwd._preprocess_raw(raw.copy(), event).data)[0]
    # Strictly causal: zero before impulse
    np.testing.assert_allclose(out_fwd[:impulse_idx], 0.0, atol=1e-6)
    assert np.abs(out_fwd[impulse_idx:]).max() > 1e-3

    ext_zero = ns.extractors.EegExtractor(
        filter=(2.0, 20.0),
        filter_method=filter_method,
        filter_phase="zero",
    )
    out_zero = np.asarray(ext_zero._preprocess_raw(raw.copy(), event).data)[0]
    # Zero-phase leaks before the impulse
    assert np.abs(out_zero[:impulse_idx]).max() > 1e-3


def test_scalers_and_asinh_scale() -> None:
    sfreq = 100.0
    rng = np.random.default_rng(7)
    data = rng.normal(loc=2.0, scale=3.0, size=(2, 600))
    data_future_perturbed = data.copy()
    data_future_perturbed[:, 400:] += 100.0
    info = mne.create_info(["C1", "C2"], sfreq, "eeg")
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))

    # MedianMAD matches exact formula
    ext_mm = ns.extractors.EegExtractor(scaler="MedianMAD")
    ta_mm = ext_mm._preprocess_raw(
        mne.io.RawArray(data.copy(), info, verbose=False), event
    )
    med = np.median(data, axis=-1, keepdims=True)
    mad = np.median(np.abs(data - med), axis=-1, keepdims=True)
    expected_mm = (data - med) / (1.4826 * mad + 1e-6)
    np.testing.assert_allclose(ta_mm.data, expected_mm, rtol=1e-5, atol=1e-5)

    # EMS and CausalRQN are strictly causal
    for scaler in ("EMS", "CausalRQN"):
        ext = ns.extractors.EegExtractor(
            scaler=scaler,  # type: ignore[arg-type]
            causal_rqn_window_s=2.0,
        )
        out_orig = ext._preprocess_raw(
            mne.io.RawArray(data.copy(), info, verbose=False), event
        ).data
        out_fut = ext._preprocess_raw(
            mne.io.RawArray(data_future_perturbed.copy(), info, verbose=False), event
        ).data
        assert np.isfinite(out_orig).all()
        np.testing.assert_allclose(
            out_orig[:, :400],
            out_fut[:, :400],
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"{scaler} must not depend on future samples",
        )

    # asinh_scale
    scale = 20e-6
    raw_v = mne.io.RawArray(data * 1e-5, info, verbose=False)
    ta_asinh = ns.extractors.EegExtractor(asinh_scale=scale)._preprocess_raw(raw_v, event)
    np.testing.assert_allclose(
        ta_asinh.data, np.arcsinh((data * 1e-5) / scale), rtol=1e-5, atol=1e-5
    )


def test_emg_envelope_and_mu_law_chain() -> None:
    sfreq = 500.0
    t = np.arange(2000) / sfreq
    burst = ((t >= 1.0) & (t < 3.0)) * 0.5 * np.sin(2 * np.pi * 100.0 * t)
    raw = mne.io.RawArray(
        burst[None], mne.create_info(["EMG1"], sfreq, "emg"), verbose=False
    )
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))

    ext = ns.extractors.EmgExtractor(
        rectify=True,
        envelope_lowpass=2.0,
        envelope_clip=(0.0, 0.1),
        mu_law=8.0,
    )
    env = np.asarray(ext._preprocess_raw(raw, event).data)[0]
    upper_bound = np.log1p(8.0 * 0.1) / np.log1p(8.0)
    assert env.min() >= 0.0
    assert env.max() <= upper_bound + 1e-6
    assert env[750:1250].mean() > 0.1
    assert env[:250].max() < 1e-5

    with pytest.raises(ValueError, match="envelope_clip"):
        ns.extractors.EmgExtractor(envelope_clip=(0.2, 0.1))


def test_fnirs_notch_filter_mayer_wave() -> None:
    sfreq = 10.0
    t = np.arange(600) / sfreq
    mayer = 2.0 * np.sin(2 * np.pi * 0.1 * t)
    task = 0.5 * np.sin(2 * np.pi * 0.5 * t)
    info = mne.create_info(["S1_D1 hbo", "S1_D1 hbr"], sfreq, ["hbo", "hbr"])
    raw = mne.io.RawArray(np.vstack([mayer + task, mayer - task]), info, verbose=False)
    event = tp.cast(etypes.MneRaw, SimpleNamespace(frequency=sfreq))

    ext_plain = ns.extractors.FnirsExtractor(frequency=sfreq)
    ext_notch = ns.extractors.FnirsExtractor(frequency=sfreq, notch_filter=0.1)
    y_plain = ext_plain._preprocess_raw(raw.copy(), event).data
    y_notch = ext_notch._preprocess_raw(raw.copy(), event).data

    freqs = np.fft.rfftfreq(y_notch.shape[-1], 1.0 / sfreq)
    idx_01 = np.argmin(np.abs(freqs - 0.1))
    idx_05 = np.argmin(np.abs(freqs - 0.5))
    spec_plain = np.abs(np.fft.rfft(y_plain, axis=-1))
    spec_notch = np.abs(np.fft.rfft(y_notch, axis=-1))
    assert spec_notch[0, idx_01] < 0.1 * spec_plain[0, idx_01]
    assert spec_notch[0, idx_05] > 0.8 * spec_plain[0, idx_05]

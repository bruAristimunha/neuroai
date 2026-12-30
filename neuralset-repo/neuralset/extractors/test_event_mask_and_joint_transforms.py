# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import neuralset as ns
from neuralset import dataloader as dl
from neuralset.extractors import batch_transforms as bt
from neuralset.segments import list_segments


def test_event_mask_extractor_positive_ignore_and_downsampled() -> None:
    events = pd.DataFrame(
        [
            {
                "type": "Stimulus",
                "start": 0.0,
                "duration": 1.0,
                "timeline": "tl0",
                "label": "normal",
            },
            {
                "type": "Stimulus",
                "start": 0.2,
                "duration": 0.3,
                "timeline": "tl0",
                "label": "arousal",
            },
            {
                "type": "Stimulus",
                "start": 0.6,
                "duration": 0.2,
                "timeline": "tl0",
                "label": "unscored",
            },
        ]
    )

    ext = ns.extractors.EventMaskExtractor(
        event_types="Stimulus",
        event_field="label",
        positive_values=("arousal",),
        ignore_values=("unscored",),
        frequency=100.0,
        output_frequency=10.0,
        unscored_value=-1.0,
        dtype="float32",
    )
    ext.prepare(events)
    out = ext(events, start=0.0, duration=1.0)
    assert out.shape == (1, 10)
    assert out.dtype == torch.float32
    expected = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0]])
    torch.testing.assert_close(out, expected)

    # allow_missing=True on non-overlapping window
    empty = ext(events, start=10.0, duration=0.5)
    assert empty.shape == (1, 5)
    assert (empty == 0.0).all()

    # int64 dtype and event_field=None (all matching events positive)
    ext_int = ns.extractors.EventMaskExtractor(
        event_types="Word",
        frequency=10.0,
        dtype="int64",
    )
    words = pd.DataFrame(
        [
            {
                "type": "Word",
                "text": "hi",
                "start": 0.1,
                "duration": 0.3,
                "timeline": "tl0",
            }
        ]
    )
    out_int = ext_int(words, start=0.0, duration=0.5)
    assert out_int.dtype == torch.int64
    assert out_int.tolist() == [[0, 1, 1, 1, 0]]

    # Pydantic validation via BaseExtractor discriminator
    built = ns.extractors.BaseExtractor.model_validate(
        {
            "name": "EventMaskExtractor",
            "event_types": "Stimulus",
            "frequency": 50.0,
            "output_frequency": 25.0,
        }
    )
    assert isinstance(built, ns.extractors.EventMaskExtractor)


def test_padding_emits_mask_and_lengths_without_breaking_existing_mask() -> None:
    samples = [torch.ones(2, 3), torch.ones(2, 5)]
    padded = bt.Padding(dim=-1).run({"": samples})
    assert "mask" in padded and "lengths" in padded
    mask = bt.stack(padded["mask"])
    lengths = bt.stack(padded["lengths"])
    assert mask.dtype == torch.bool and mask.shape == (2, 5)
    assert lengths.dtype == torch.int64 and lengths.tolist() == [3, 5]
    assert mask[0].tolist() == [True, True, True, False, False]
    assert mask[1].tolist() == [True, True, True, True, True]

    # Caller-provided "mask" is preserved untouched (no synthetic overwrite)
    user_mask = [torch.ones(1, 3), torch.ones(1, 5)]
    preserved = bt.Padding(dim=-1).run({"": samples, "mask": user_mask})
    assert "lengths" not in preserved
    assert bt.stack(preserved["mask"]).shape == (2, 1, 5)


def test_ssl_batch_transforms_deterministic_and_physically_valid() -> None:
    torch.manual_seed(0)
    sfreq = 100.0
    n_times = 200
    t = torch.arange(n_times) / sfreq
    # 10 Hz + 30 Hz signal
    sig = torch.sin(2 * np.pi * 10.0 * t) + torch.sin(2 * np.pi * 30.0 * t)
    x = sig.unsqueeze(0).repeat(4, 3, 1)  # (4, 3, 200)
    samples = [x[i] for i in range(4)]

    # TemporalJitter: deterministic with seed, zero mode & roll mode
    tj1 = ns.extractors.TemporalJitter(max_shift_samples=10, p=1.0, mode="roll", seed=42)
    tj2 = ns.extractors.TemporalJitter(max_shift_samples=10, p=1.0, mode="roll", seed=42)
    out_tj1 = tj1.run({"": samples})[""]
    out_tj2 = tj2.run({"": samples})[""]
    torch.testing.assert_close(out_tj1, out_tj2)
    assert not torch.allclose(out_tj1[0], x[0])

    tj_zero = ns.extractors.TemporalJitter(
        max_shift_samples=5, p=1.0, mode="zero", seed=7
    )
    out_zero = tj_zero.run({"": samples})[""]
    assert out_zero.shape == x.shape

    # ChannelKill: zeros dropped channels WITHOUT rescaling remaining ones
    ck = ns.extractors.ChannelKill(p=0.5, seed=123)
    out_ck = ck.run({"": samples})[""]
    is_zero = (out_ck == 0).all(dim=-1)
    assert is_zero.any() and (~is_zero).any()
    torch.testing.assert_close(out_ck[~is_zero], x[~is_zero])

    # RandomBandStop: deterministic & attenuates target frequencies
    rbs1 = ns.extractors.RandomBandStop(
        sfreq=sfreq, min_freq=8.0, max_freq=12.0, bandwidth=4.0, p=1.0, seed=99
    )
    rbs2 = ns.extractors.RandomBandStop(
        sfreq=sfreq, min_freq=8.0, max_freq=12.0, bandwidth=4.0, p=1.0, seed=99
    )
    out_rbs1 = rbs1.run({"": samples})[""]
    out_rbs2 = rbs2.run({"": samples})[""]
    torch.testing.assert_close(out_rbs1, out_rbs2)
    freqs = torch.fft.rfftfreq(n_times, 1.0 / sfreq)
    f10 = int(torch.argmin(torch.abs(freqs - 10.0)))
    spec_in = torch.fft.rfft(x, dim=-1).abs()
    spec_out = torch.fft.rfft(out_rbs1, dim=-1).abs()
    assert spec_out[:, :, f10].mean() < 0.2 * spec_in[:, :, f10].mean()

    # PhaseJitter: preserves magnitude spectrum while changing waveform phase
    pj = ns.extractors.PhaseJitter(max_rad=0.8, p=1.0, seed=11)
    out_pj = pj.run({"": samples})[""]
    assert not torch.allclose(out_pj, x)
    torch.testing.assert_close(
        torch.fft.rfft(out_pj, dim=-1).abs(),
        torch.fft.rfft(x, dim=-1).abs(),
        rtol=1e-4,
        atol=1e-4,
    )


def test_cutcat_and_mixup_math() -> None:
    x = torch.arange(4 * 2 * 20, dtype=torch.float32).reshape(4, 2, 20)
    y_idx = torch.tensor([[0], [1], [2], [0]], dtype=torch.long)

    cutcat = ns.extractors.CutCat(p=1.0, n_cuts=2, num_classes=3, seed=5)
    out_cc = cutcat({"neuro": x, "target": y_idx})
    assert out_cc["neuro"].shape == x.shape
    assert out_cc["target"].shape == (4, 3)
    assert out_cc["target"].dtype == torch.float32
    torch.testing.assert_close(out_cc["target"].sum(dim=-1), torch.ones(4))

    mixup = ns.extractors.Mixup(alpha=0.4, p=1.0, num_classes=3, seed=5)
    out_mx = mixup({"neuro": x, "target": y_idx})
    assert out_mx["neuro"].shape == x.shape
    assert out_mx["target"].shape == (4, 3)
    torch.testing.assert_close(out_mx["target"].sum(dim=-1), torch.ones(4))

    # Deterministic repeatability
    cutcat2 = ns.extractors.CutCat(p=1.0, n_cuts=2, num_classes=3, seed=5)
    out_cc2 = cutcat2({"neuro": x, "target": y_idx})
    torch.testing.assert_close(out_cc["neuro"], out_cc2["neuro"])
    torch.testing.assert_close(out_cc["target"], out_cc2["target"])


def test_segment_dataset_joint_batch_transforms_and_subselect() -> None:
    rows: list[dict[str, tp.Any]] = []
    for k in range(6):
        rows.append(
            {
                "type": "Stimulus",
                "timeline": "tl0",
                "start": float(k * 2),
                "duration": 1.0,
                "label": f"cls{k % 3}",
            }
        )
    df = ns.events.standardize_events(pd.DataFrame(rows))
    segments = list_segments(df, triggers=df.type == "Stimulus", start=0.0, duration=1.0)

    pulse = ns.extractors.Pulse(
        event_types="Stimulus",
        frequency=20.0,
        aggregation="sum",
        batch_transform=bt.Padding(length=24),
    )
    label = ns.extractors.LabelEncoder(
        event_types="Stimulus",
        event_field="label",
        return_one_hot=False,
    )
    label.prepare(df)

    mix = ns.extractors.Mixup(
        alpha=0.4,
        p=1.0,
        neuro_key="neuro",
        target_key="target",
        num_classes=3,
        seed=17,
    )
    ds = dl.SegmentDataset(
        {"neuro": pulse, "target": label},
        segments,
        joint_batch_transforms=[mix],
    )
    assert ds.joint_batch_transforms == (mix,)

    loader = DataLoader(ds, batch_size=3, collate_fn=ds.collate_fn)
    batch = next(iter(loader))
    assert batch.data["neuro"].shape == (3, 1, 24)
    assert batch.data["neuro.mask"].shape == (3, 24)
    assert batch.data["neuro.lengths"].tolist() == [20, 20, 20]
    assert batch.data["target"].shape == (3, 3)
    assert batch.data["target"].dtype == torch.float32
    torch.testing.assert_close(batch.data["target"].sum(dim=-1), torch.ones(3))
    assert all(isinstance(v, torch.Tensor) for v in batch.data.values())
    moved = batch.to("cpu")
    assert set(moved.data) == set(batch.data)

    # _subselect / .select preserves joint_batch_transforms
    sub = ds.select([0, 1, 2, 3])
    assert sub.joint_batch_transforms == (mix,)
    sub_batch = next(iter(DataLoader(sub, batch_size=2, collate_fn=sub.collate_fn)))
    assert sub_batch.data["target"].shape == (2, 3)
    torch.testing.assert_close(sub_batch.data["target"].sum(dim=-1), torch.ones(2))

    # Segmenter validates and forwards joint_batch_transforms into SegmentDataset
    segmenter = dl.Segmenter.model_validate(
        {
            "trigger_query": "type == 'Stimulus'",
            "duration": 1.0,
            "extractors": {"neuro": pulse, "target": label},
            "joint_batch_transforms": [
                {"name": "CutCat", "p": 1.0, "n_cuts": 2, "num_classes": 3, "seed": 3}
            ],
        }
    )
    seg_ds = segmenter.apply(df)
    assert len(seg_ds.joint_batch_transforms) == 1
    assert isinstance(seg_ds.joint_batch_transforms[0], ns.extractors.CutCat)
    seg_batch = next(iter(DataLoader(seg_ds, batch_size=3, collate_fn=seg_ds.collate_fn)))
    assert seg_batch.data["target"].shape == (3, 3)
    torch.testing.assert_close(seg_batch.data["target"].sum(dim=-1), torch.ones(3))

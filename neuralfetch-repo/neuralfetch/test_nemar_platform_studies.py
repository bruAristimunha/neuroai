# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import sys
import types
import typing as tp
from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import mne
import numpy as np
import pandas as pd
import pytest
from scipy import io as sio

import neuralset as ns
from neuralfetch import bids, download
from neuralfetch.studies import (
    nemar_studies,
    open_external_studies,
    sivakumar2024emg2qwerty,
)
from neuralset.events import etypes
from neuralset.events.testing.examplemultimodal import _make_fnirs

ALL_NEW_STUDY_CLASSES: list[type[ns.Study]] = [
    # nemar_emg (5)
    nemar_studies.Jiang2021Hyser,
    nemar_studies.Malesevic2021Hdsemg,
    nemar_studies.Fruchtman2022Frl,
    nemar_studies.Pradhan2022Grabmyo,
    nemar_studies.Atzori2014Ninapro,
    # nemar_ieeg_speech (7)
    nemar_studies.Verwoert2022SingleWordDutch,
    nemar_studies.Verwoert2023SpeechTargets,
    nemar_studies.Willett2021Handwriting,
    nemar_studies.Willett2023SpeechB2t24,
    nemar_studies.Card2024SpeechB2t25,
    nemar_studies.Kunz2025InnerSpeech,
    nemar_studies.He2025VocalMind,
    # nemar_ieeg_clinical (4)
    nemar_studies.VanBlooijs2023SpesCcep,
    nemar_studies.Nejedly2020MayoContinuous,
    nemar_studies.Andrzejak2001Bonn,
    nemar_studies.Andrzejak2012BernBarcelona,
    # nemar_sleep (3)
    nemar_studies.Khalighi2016Isruc,
    nemar_studies.Lee2024Boas,
    nemar_studies.Wei2024Anphy,
    # nemar_clinical_eeg (9)
    nemar_studies.Lin2025Vepiset,
    nemar_studies.Stevenson2019Nicu,
    nemar_studies.Bhagubai2025Seizeit2,
    nemar_studies.Singh2023PdRs,
    nemar_studies.Salisbury2020Fepcr1,
    nemar_studies.Salisbury2020Fepcr2,
    nemar_studies.Chenot2024McefRs,
    nemar_studies.Dzianok2024PearlNeuro,
    nemar_studies.Chamanzar2020Migrainedb,
    # nemar_cognitive_eeg (8)
    nemar_studies.Lim2018Stew,
    nemar_studies.Cao2019Driving,
    nemar_studies.Lee2020BcicTrack3,
    nemar_studies.Liu2020BetaSsvep,
    nemar_studies.Mishra2023Dens,
    nemar_studies.Xu2024EmoeegMc,
    nemar_studies.Bollens2023Sparrkulee,
    nemar_studies.Mesgarani2024MovAad,
    # nemar_eeg_fnirs (2)
    nemar_studies.Shin2017SimultaneousEegFnirsA,
    nemar_studies.Shin2017SimultaneousEegFnirsB,
    # open_external_studies (20)
    open_external_studies.Das2016Kul,
    open_external_studies.Fuglsang2017Dtu,
    open_external_studies.Ni2024Mmaad,
    open_external_studies.Pei2021NlbArea2Bump,
    open_external_studies.Pei2021NlbMcMaze,
    open_external_studies.Pei2021NlbMcRtt,
    open_external_studies.Pei2021NlbDmfcRsg,
    open_external_studies.ODoherty2017Sabes,
    open_external_studies.Karpowicz2024Falcon,
    open_external_studies.Ibl2024BrainwideSpikes,
    open_external_studies.Guillot2020DodH,
    open_external_studies.Guillot2020DodO,
    open_external_studies.Terzano2001CapSleep,
    open_external_studies.Penzel2000ApneaEcg,
    open_external_studies.Mantegna2026LibriBrain,
    open_external_studies.BaronaReyes2020EmgEpn612,
    open_external_studies.Zhu2021WearableSsvep,
    open_external_studies.Vicchietti2023Adfsu,
    open_external_studies.Alves2022Adsz,
    open_external_studies.Escudero2006Apava,
    open_external_studies.Citi2010PhysionetP300,
]


def _write_brainvision(vhdr: Path, names: list[str], sfreq: float = 100.0) -> None:
    vhdr.parent.mkdir(parents=True, exist_ok=True)
    stem = vhdr.stem
    channels = "".join(f"Ch{i}={n},,0.1,µV\n" for i, n in enumerate(names, 1))
    vhdr.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        f"[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n"
        f"MarkerFile={stem}.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={len(names)}\nSamplingInterval={int(1e6 / sfreq)}\n"
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n"
        f"[Channel Infos]\n{channels}",
        encoding="utf8",
    )
    vhdr.with_suffix(".vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n"
        f"[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n"
        "[Marker Infos]\nMk1=New Segment,,1,1,0\n",
        encoding="utf8",
    )
    np.zeros((int(sfreq * 2), len(names)), np.float32).tofile(vhdr.with_suffix(".eeg"))


def _write_bids_meta(root: Path, *, dataset_type: str = "raw") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps(
            {"Name": root.name, "BIDSVersion": "1.8.0", "DatasetType": dataset_type}
        ),
        encoding="utf8",
    )


def test_catalog_registers_all_59_studies_and_excludes_private() -> None:
    assert len(ALL_NEW_STUDY_CLASSES) == 59
    catalog = ns.Study.catalog()
    for cls in ALL_NEW_STUDY_CLASSES:
        assert cls.__name__ in catalog, f"{cls.__name__} missing from Study.catalog()"
        assert catalog[cls.__name__] is cls
        assert cls._info is not None
        assert cls._info.event_types_in_query
    # Ensure NeuroShieldFM is excluded
    assert "NeuroShieldFM" not in catalog
    assert not any("neuroshield" in name.lower() for name in catalog)


def test_bidsemg_no_collision_with_emg2qwerty(tmp_path: Path) -> None:
    # Event namespace keeps sivakumar2024emg2qwerty.BidsEmg
    assert etypes.Event._CLASSES["BidsEmg"] is sivakumar2024emg2qwerty.BidsEmg
    # Study namespace keeps BidsEmg as an unregistered study base class
    assert "BidsEmg" not in ns.Study.catalog()
    assert bids.BidsEmg.device == "Emg"
    assert bids.BidsEmg.BIDS_DATATYPE == "emg"
    assert bids.BidsEmg.BIDS_SUFFIX == "emg"
    with pytest.raises(TypeError, match="BidsEmg cannot be instantiated directly"):
        bids.BidsEmg(path=tmp_path)


def test_bidsemg_loads_vhdr_and_coerces_eeg_fallback(tmp_path: Path) -> None:
    class _TestEmg(bids.BidsEmg):
        pass

    root = tmp_path / "_TestEmg"
    _write_bids_meta(root)
    vhdr = root / "sub-01" / "emg" / "sub-01_task-grip_emg.vhdr"
    _write_brainvision(vhdr, ["EMG1", "EMG2"])

    study = _TestEmg(path=tmp_path)
    tls = list(study.iter_timelines())
    assert len(tls) == 1
    assert tls[0]["extension"] == ".vhdr"
    raw = study._load_raw(tls[0])
    assert raw.get_channel_types() == ["emg", "emg"]


def test_allow_derivative_root_behavior(tmp_path: Path) -> None:
    class _RawOnly(bids.BidsEeg):
        pass

    class _AllowDeriv(bids.BidsEeg):
        ALLOW_DERIVATIVE_ROOT: tp.ClassVar[bool] = True

    for cls, expected in [(_RawOnly, False), (_AllowDeriv, True)]:
        d = tmp_path / cls.__name__ / "download" / "nm999999"
        _write_bids_meta(d, dataset_type="derivative")
        assert cls._is_raw_bids_root(d) is expected


def test_pearl_neuro_excludes_func(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_on = MagicMock()
    monkeypatch.setattr(download, "Openneuro", mock_on)
    study = nemar_studies.Dzianok2024PearlNeuro(path=tmp_path)
    study._download(overwrite=False)
    mock_on.assert_called_once()
    assert mock_on.call_args.kwargs["exclude"] == ["func/**"]


@pytest.mark.parametrize("cls", ALL_NEW_STUDY_CLASSES, ids=lambda c: c.__name__)
def test_all_new_studies_download_mocked(
    cls: type[ns.Study], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for backend_name in (
        "Nemar",
        "Openneuro",
        "Zenodo",
        "Dandi",
        "Physionet",
        "Figshare",
        "Osf",
        "Huggingface",
    ):
        monkeypatch.setattr(download, backend_name, MagicMock())
    inst = cls(path=tmp_path)
    inst._download(overwrite=True)
    called = any(
        getattr(download, b).called
        for b in (
            "Nemar",
            "Openneuro",
            "Zenodo",
            "Dandi",
            "Physionet",
            "Figshare",
            "Osf",
            "Huggingface",
        )
    )
    assert called, f"{cls.__name__}._download() did not invoke a download backend"


def test_nemar_emg_studies_synthetic(tmp_path: Path) -> None:
    for cls, dataset_type in [
        (nemar_studies.Jiang2021Hyser, "raw"),
        (nemar_studies.Atzori2014Ninapro, "derivative"),
    ]:
        inst = cls(path=tmp_path, query="timeline_index < 1")
        root = inst.path / "download" / cls.dataset_name
        _write_bids_meta(root, dataset_type=dataset_type)
        emg_dir = root / "sub-01" / "emg"
        stem = emg_dir / "sub-01_task-gestures_emg"
        _write_brainvision(stem.with_suffix(".vhdr"), ["EMG1", "EMG2"], sfreq=100.0)
        pd.DataFrame(
            [{"onset": 0.1, "duration": 0.5, "trial_type": "fist", "value": 2}]
        ).to_csv(emg_dir / "sub-01_task-gestures_events.tsv", sep="\t", index=False)
        df = inst.run()
        assert set(df["type"]) == {"Emg", "Action"}
        assert df.loc[df["type"] == "Action", "code"].iloc[0] == 2
        ev = tp.cast(
            etypes.Emg, ns.events.Event.from_dict(df[df["type"] == "Emg"].iloc[0])
        )
        assert ev.read().get_channel_types() == ["emg", "emg"]


def test_nemar_ieeg_speech_and_clinical_synthetic(tmp_path: Path) -> None:
    speech = nemar_studies.Verwoert2022SingleWordDutch(
        path=tmp_path, query="timeline_index < 1"
    )
    root = speech.path / "download" / speech.dataset_name
    _write_bids_meta(root)
    ieeg_dir = root / "sub-01" / "ieeg"
    _write_brainvision(
        ieeg_dir / "sub-01_task-words_ieeg.vhdr", ["SEEG1", "SEEG2"], sfreq=100.0
    )
    pd.DataFrame(
        [
            {"onset": 0.2, "duration": 0.6, "trial_type": "hond"},
            {"onset": 1.0, "duration": 0.4, "trial_type": "n/a"},
        ]
    ).to_csv(ieeg_dir / "sub-01_task-words_events.tsv", sep="\t", index=False)
    df_s = speech.run()
    assert set(df_s["type"]) == {"Ieeg", "Word"}
    assert df_s.loc[df_s["type"] == "Word", "text"].tolist() == ["hond"]
    assert df_s.loc[df_s["type"] == "Word", "language"].iloc[0] == "nl"

    bonn = nemar_studies.Andrzejak2001Bonn(path=tmp_path, query="timeline_index < 1")
    b_root = bonn.path / "download" / bonn.dataset_name
    _write_bids_meta(b_root)
    _write_brainvision(
        b_root / "sub-01" / "ieeg" / "sub-01_task-S_ieeg.vhdr", ["CH1"], sfreq=100.0
    )
    df_b = bonn.run()
    assert set(df_b["type"]) == {"Ieeg", "Seizure"}
    assert df_b.loc[df_b["type"] == "Seizure", "state"].iloc[0] == "seiz"


def test_nemar_sleep_clinical_and_cognitive_synthetic(tmp_path: Path) -> None:
    sleep = nemar_studies.Khalighi2016Isruc(path=tmp_path, query="timeline_index < 1")
    s_root = sleep.path / "download" / sleep.dataset_name
    _write_bids_meta(s_root)
    _write_brainvision(
        s_root / "sub-01" / "eeg" / "sub-01_task-sleep_eeg.vhdr",
        ["C3", "C4"],
        sfreq=100.0,
    )
    pd.DataFrame(
        [
            {"onset": 0.0, "duration": 1.0, "trial_type": "Sleep stage 2"},
            {"onset": 1.0, "duration": 1.0, "trial_type": "REM"},
        ]
    ).to_csv(
        s_root / "sub-01" / "eeg" / "sub-01_task-sleep_events.tsv",
        sep="\t",
        index=False,
    )
    df_sl = sleep.run()
    assert set(df_sl["type"]) == {"Eeg", "SleepStage"}
    assert df_sl.loc[df_sl["type"] == "SleepStage", "stage"].tolist() == ["N2", "R"]

    clin = nemar_studies.Stevenson2019Nicu(path=tmp_path, query="timeline_index < 1")
    c_root = clin.path / "download" / clin.dataset_name
    _write_bids_meta(c_root)
    pd.DataFrame([{"participant_id": "sub-01", "group": "seizure", "age": 0.1}]).to_csv(
        c_root / "participants.tsv", sep="\t", index=False
    )
    _write_brainvision(
        c_root / "sub-01" / "eeg" / "sub-01_task-nic_eeg.vhdr",
        ["Fp1", "Fp2"],
        sfreq=100.0,
    )
    pd.DataFrame([{"onset": 0.2, "duration": 0.8, "trial_type": "seizure"}]).to_csv(
        c_root / "sub-01" / "eeg" / "sub-01_task-nic_events.tsv",
        sep="\t",
        index=False,
    )
    df_c = clin.run()
    assert set(df_c["type"]) == {"Eeg", "Seizure"}
    assert df_c.loc[df_c["type"] == "Eeg", "diagnosis"].iloc[0] == "seizure"

    cog = nemar_studies.Lee2020BcicTrack3(path=tmp_path, query="timeline_index < 1")
    g_root = cog.path / "download" / cog.dataset_name
    _write_bids_meta(g_root)
    _write_brainvision(
        g_root / "sub-01" / "eeg" / "sub-01_task-imagined_eeg.vhdr",
        ["Cz"],
        sfreq=100.0,
    )
    pd.DataFrame([{"onset": 0.2, "duration": 0.5, "trial_type": "hello"}]).to_csv(
        g_root / "sub-01" / "eeg" / "sub-01_task-imagined_events.tsv",
        sep="\t",
        index=False,
    )
    df_g = cog.run()
    assert set(df_g["type"]) == {"Eeg", "Word"}
    assert df_g.loc[df_g["type"] == "Word", "text"].iloc[0] == "hello"


@pytest.mark.parametrize(
    "cls,expected_category",
    [
        (nemar_studies.Shin2017SimultaneousEegFnirsA, "motor_imagery"),
        (nemar_studies.Shin2017SimultaneousEegFnirsB, "mental_arithmetic"),
    ],
)
def test_shin2017_simultaneous_emits_both_eeg_and_fnirs(
    cls: type[nemar_studies._Shin2017SimultaneousBase],
    expected_category: str,
    tmp_path: Path,
) -> None:
    inst = cls(path=tmp_path, query="timeline_index < 1")
    root = inst.path / "download" / cls.dataset_name
    _write_bids_meta(root)
    _write_brainvision(
        root / "sub-01" / "eeg" / "sub-01_task-mi_eeg.vhdr", ["C3", "C4"], sfreq=100.0
    )
    nirs_dir = root / "sub-01" / "nirs"
    nirs_dir.mkdir(parents=True, exist_ok=True)
    _make_fnirs(nirs_dir, "sub-01_task-mi_nirs.snirf", 4, 10.0, np.random.RandomState(0))
    pd.DataFrame([{"onset": 0.2, "duration": 0.5, "trial_type": "LMI"}]).to_csv(
        root / "sub-01" / "eeg" / "sub-01_task-mi_events.tsv", sep="\t", index=False
    )

    df = inst.run()
    assert set(df["type"]) == {"Eeg", "Fnirs", "Stimulus"}
    assert df["timeline"].nunique() == 1
    assert df.loc[df["type"] == "Stimulus", "task_category"].iloc[0] == expected_category
    eeg_ev = tp.cast(
        etypes.Eeg, ns.events.Event.from_dict(df[df["type"] == "Eeg"].iloc[0])
    )
    fnirs_ev = tp.cast(
        etypes.Fnirs, ns.events.Event.from_dict(df[df["type"] == "Fnirs"].iloc[0])
    )
    assert len(eeg_ev.read().ch_names) == 2
    assert len(fnirs_ev.read().ch_names) > 0


def test_open_external_aad_and_clinical_studies_synthetic(tmp_path: Path) -> None:
    kul = open_external_studies.Das2016Kul(path=tmp_path, query="timeline_index < 1")
    (kul.path / "download").mkdir(parents=True)
    sio.savemat(
        kul.path / "download" / "S1.mat",
        {"fsample": 128.0, "data": np.random.randn(4, 256)},
    )
    df_kul = kul.run()
    assert set(df_kul["type"]) == {"Eeg", "Stimulus"}

    adfsu = open_external_studies.Vicchietti2023Adfsu(
        path=tmp_path, query="timeline_index < 1"
    )
    (adfsu.path / "download" / "AD").mkdir(parents=True)
    pd.DataFrame({"Fp1": np.zeros(128), "Fp2": np.zeros(128)}).to_csv(
        adfsu.path / "download" / "AD" / "sub_01.csv", index=False
    )
    df_ad = adfsu.run()
    assert set(df_ad["type"]) == {"Eeg"}
    assert df_ad["diagnosis"].iloc[0] == "alzheimers"

    epn = open_external_studies.BaronaReyes2020EmgEpn612(
        path=tmp_path, query="timeline_index < 1"
    )
    (epn.path / "download").mkdir(parents=True)
    (epn.path / "download" / "user1.json").write_text(
        json.dumps(
            {
                "trainingSamples": {
                    "idx_0": {
                        "gestureName": "waveIn",
                        "emg": {"ch0": [0.1] * 200, "ch1": [0.2] * 200},
                    }
                }
            }
        ),
        encoding="utf8",
    )
    df_epn = epn.run()
    assert set(df_epn["type"]) == {"Emg", "Action"}


def test_open_external_spikes_and_sleep_and_meg_synthetic(tmp_path: Path) -> None:
    # NLB NWB
    nlb = open_external_studies.Pei2021NlbMcMaze(
        path=tmp_path, query="timeline_index < 1"
    )
    nwb_fp = nlb.path / "download" / "000128" / "sub-Jenkins" / "sub-Jenkins_ses-01.nwb"
    nwb_fp.parent.mkdir(parents=True)
    with h5py.File(nwb_fp, "w") as f:
        u = f.create_group("units")
        u.create_dataset("id", data=np.array([0, 1]))
        u.create_dataset("spike_times", data=np.array([0.1, 0.5, 0.2]))
        u.create_dataset("spike_times_index", data=np.array([2, 3]))
        tr = f.create_group("intervals/trials")
        tr.create_dataset("start_time", data=np.array([0.0]))
        tr.create_dataset("stop_time", data=np.array([1.0]))
        beh = f.create_group("processing/behavior/hand_vel")
        beh.create_dataset("data", data=np.zeros((200, 2), dtype=np.float32))
    df_nlb = nlb.run()
    assert set(df_nlb["type"]) == {"Spikes", "Kinematics", "Stimulus"}
    sp_ev = tp.cast(
        etypes.Spikes,
        ns.events.Event.from_dict(df_nlb[df_nlb["type"] == "Spikes"].iloc[0]),
    )
    assert sp_ev.read().n_times == 200

    # Sabes HDF5 .mat
    sabes = open_external_studies.ODoherty2017Sabes(
        path=tmp_path, query="timeline_index < 1"
    )
    sabes_fp = sabes.path / "download" / "indy_20160407_02.mat"
    sabes_fp.parent.mkdir(parents=True)
    with h5py.File(sabes_fp, "w") as f:
        f.create_dataset("t", data=np.linspace(0.0, 2.0, 501))
        f.create_dataset("cursor_pos", data=np.zeros((501, 2), dtype=np.float32))
        f.create_dataset("spikes", data=np.ones((3, 200), dtype=np.float64))
    df_sabes = sabes.run()
    assert set(df_sabes["type"]) == {"Spikes", "Kinematics"}

    # DOD-H
    dod = open_external_studies.Guillot2020DodH(path=tmp_path, query="timeline_index < 1")
    dod_fp = dod.path / "download" / "dodh" / "sub01.h5"
    dod_fp.parent.mkdir(parents=True)
    with h5py.File(dod_fp, "w") as f:
        sig = f.create_group("signals/eeg")
        sig.attrs["fs"] = 100.0
        sig.create_dataset("C3_M2", data=np.zeros(6000))
        f.create_dataset("hypnogram", data=np.array([0, 2]))
    df_dod = dod.run()
    assert set(df_dod["type"]) == {"Eeg", "SleepStage"}
    assert df_dod.loc[df_dod["type"] == "SleepStage", "stage"].tolist() == ["W", "N2"]

    # Apnea-ECG (mock wfdb)
    apnea = open_external_studies.Penzel2000ApneaEcg(
        path=tmp_path, query="timeline_index < 1"
    )
    ap_root = apnea.path / "download" / "apnea-ecg" / "1.0.0"
    ap_root.mkdir(parents=True)
    (ap_root / "a01.hea").write_text("a01 1 100 6000\n", encoding="utf8")
    (ap_root / "a01.apn").write_bytes(b"")
    fake_wfdb = types.SimpleNamespace(
        rdrecord=lambda path: types.SimpleNamespace(
            p_signal=np.zeros((6000, 1)), units=["mV"], sig_name=["ECG"], fs=100.0
        ),
        rdann=lambda path, ext: types.SimpleNamespace(
            sample=np.array([0, 6000]), symbol=["N", "A"], fs=100.0
        ),
    )
    with patch.dict(sys.modules, {"wfdb": fake_wfdb}):
        df_ap = apnea.run()
        assert set(df_ap["type"]) == {"Ecg", "Stimulus"}
        assert df_ap.loc[df_ap["type"] == "Stimulus", "description"].tolist() == [
            "normal",
            "apnea",
        ]

    # LibriBrain MEG
    libri = open_external_studies.Mantegna2026LibriBrain(
        path=tmp_path, query="timeline_index < 1"
    )
    lib_dir = libri.path / "download"
    lib_dir.mkdir(parents=True)
    raw_meg = mne.io.RawArray(
        np.zeros((2, 200)),
        mne.create_info(["MEG01", "MEG02"], 100.0, "mag"),
        verbose="ERROR",
    )
    raw_meg.save(lib_dir / "sub-01_task-book_meg.fif", overwrite=True, verbose="ERROR")
    pd.DataFrame([{"onset": 0.1, "duration": 0.3, "word": "alice"}]).to_csv(
        lib_dir / "sub-01_task-book_events.tsv", sep="\t", index=False
    )
    df_lib = libri.run()
    assert set(df_lib["type"]) == {"Meg", "Word"}
    assert df_lib.loc[df_lib["type"] == "Word", "text"].iloc[0] == "alice"


def test_chen2023large_and_dan2023bids_nemar_bids_layouts(tmp_path: Path):
    from neuralfetch.studies.chen2023large import Chen2023Large
    from neuralfetch.studies.dan2023bids import Dan2023Bids

    # Chen2023Large BIDS layout (nm000112)
    chen = Chen2023Large(path=tmp_path, query="timeline_index < 1")
    chen_eeg = chen.path / "download" / "sub-000" / "eeg"
    chen_eeg.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "onset": 1.0,
                "duration": 0.0,
                "trial_type": "Experiment start",
                "emotion_label": "n/a",
                "binary_label": "n/a",
                "video_index": "n/a",
            },
            {
                "onset": 10.0,
                "duration": 30.0,
                "trial_type": "Blue",
                "emotion_label": "\\",
                "binary_label": "neutral",
                "video_index": 13,
            },
            {
                "onset": 50.0,
                "duration": 30.0,
                "trial_type": "My Neighbor Totoro",
                "emotion_label": "Joy",
                "binary_label": "positive",
                "video_index": 23,
            },
        ]
    ).to_csv(
        chen_eeg / "sub-000_task-watchingVideoClips_events.tsv", sep="\t", index=False
    )
    raw_chen = mne.io.RawArray(
        np.zeros((2, 1000)) * 1e-6,
        mne.create_info(["Fp1", "Fp2"], 100.0, "eeg"),
        verbose="ERROR",
    )
    with patch("mne.io.read_raw_bdf", return_value=raw_chen):
        df_chen = chen.run()
    stim = df_chen[df_chen["type"] == "Stimulus"]
    assert stim["description"].tolist() == ["neutral", "joy"]
    assert stim["video_index"].tolist() == ["13", "23"]
    assert stim["subject"].iloc[0] == "Chen2023Large/sub000"

    # Dan2023Bids sub-chbXX task-rest layout (with and without _events.tsv)
    dan = Dan2023Bids(path=tmp_path)
    dan_eeg = dan.path / "download" / "BIDS_CHB-MIT" / "sub-chb01" / "eeg"
    dan_eeg.mkdir(parents=True)
    (dan_eeg / "sub-chb01_task-rest_run-5_eeg.edf").write_bytes(b"")
    (dan_eeg / "sub-chb01_task-rest_run-15_eeg.edf").write_bytes(b"")
    pd.DataFrame(
        [{"onset": 100.0, "duration": 20.0, "trial_type": "seizure", "value": 1}]
    ).to_csv(dan_eeg / "sub-chb01_task-rest_run-15_events.tsv", sep="\t", index=False)

    tls = list(dan.iter_timelines())
    assert tls == [
        {"subject": "chb01", "run": "5", "task": "rest"},
        {"subject": "chb01", "run": "15", "task": "rest"},
    ]
    ev_no_sz = dan._load_timeline_events(tls[0])
    assert ev_no_sz["type"].tolist() == ["Eeg"]
    ev_sz = dan._load_timeline_events(tls[1])
    assert ev_sz["type"].tolist() == ["Eeg", "Seizure"]
    assert ev_sz.loc[ev_sz["type"] == "Seizure", "state"].iloc[0] == "seiz"


def test_bidseeg_coerces_untyped_misc_channels_to_eeg() -> None:
    raw = mne.io.RawArray(
        np.zeros((3, 50)) * 1e-6,
        mne.create_info(["Fp1", "Fz", "VEOG"], 100.0, "misc"),
        verbose="ERROR",
    )
    coerced = bids.BidsEeg._coerce_untyped_eeg(raw)
    assert coerced.get_channel_types() == ["eeg", "eeg", "misc"]

    typed_raw = mne.io.RawArray(
        np.zeros((2, 50)) * 1e-6,
        mne.create_info(["Fp1", "Status"], 100.0, ["eeg", "misc"]),
        verbose="ERROR",
    )
    unchanged = bids.BidsEeg._coerce_untyped_eeg(typed_raw)
    assert unchanged.get_channel_types() == ["eeg", "misc"]


def test_bidsemg_prefers_gesture_columns_and_skips_boundary_rows(tmp_path: Path) -> None:
    hyser = nemar_studies.Jiang2021Hyser(path=tmp_path)
    h_ds = hyser.path / "download" / hyser.dataset_name
    _write_bids_meta(h_ds)
    h_root = h_ds / "sub-01" / "emg"
    _write_brainvision(h_root / "sub-01_task-gesture12_emg.vhdr", ["EMG1"], sfreq=100.0)
    pd.DataFrame(
        [
            {
                "onset": 0.0,
                "duration": 1.0,
                "trial_type": "dynamic_trial1_task1",
                "value": "dynamic_trial1_task1",
                "gesture_id": 12,
                "gesture_name": "pinch",
            },
            {
                "onset": 5.0,
                "duration": 0.0,
                "trial_type": "boundary",
                "value": "boundary",
                "gesture_id": float("nan"),
                "gesture_name": float("nan"),
            },
        ]
    ).to_csv(h_root / "sub-01_task-gesture12_events.tsv", sep="\t", index=False)
    ev_h = hyser._load_timeline_events(list(hyser.iter_timelines())[0])
    act_h = ev_h[ev_h["type"] == "Action"]
    assert act_h["code"].tolist() == [12]
    assert act_h["description"].tolist() == ["pinch"]

    mal = nemar_studies.Malesevic2021Hdsemg(path=tmp_path)
    m_ds = mal.path / "download" / mal.dataset_name
    _write_bids_meta(m_ds)
    m_root = m_ds / "sub-01" / "emg"
    _write_brainvision(m_root / "sub-01_task-iso_emg.vhdr", ["EMG1"], sfreq=100.0)
    pd.DataFrame(
        [
            {
                "onset": 1.0,
                "duration": 2.0,
                "trial_type": "cue_gesture_07",
                "gesture_code": 7,
            },
            {
                "onset": 1.5,
                "duration": 2.0,
                "trial_type": "force_adjusted_gesture_07",
                "gesture_code": 7,
            },
        ]
    ).to_csv(m_root / "sub-01_task-iso_events.tsv", sep="\t", index=False)
    ev_m = mal._load_timeline_events(list(mal.iter_timelines())[0])
    act_m = ev_m[ev_m["type"] == "Action"]
    assert act_m["code"].tolist() == [7, 7]

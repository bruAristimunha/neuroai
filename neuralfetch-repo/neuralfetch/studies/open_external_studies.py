# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Open non-NEMAR studies across Zenodo, DANDI, PhysioNet, Figshare, OSF, and HuggingFace.

Note on excluded gated / DUA-restricted / private datasets (Category C):
    The following cohorts require manual DUA/EULA approval or private access and
    are intentionally NOT auto-downloaded here: SEED, SEED-IV, SEED-V, SEED-VII,
    SEED-VIG, DEAP, DREAMER, SHHS, MrOS, MESA, STAGES, MASS, MODA, CAUEEG,
    CNBPM, Kaggle-ERN, MEEG, EmoBrain, AVED, BCI IV-1, GAL, Trujillo 2020,
    and private clinical cohorts (SRH-LEI, HUST-MIND, TMVED-3, SEEGNificant,
    Neuro2Semantic, Neural2Speech2, PHASE, NTU Covert Speech).
"""

import json
import re
import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd
from scipy import io as sio

from neuralfetch import download
from neuralset import utils as nutils
from neuralset.events import study

_SLEEP_MAP: dict[str, str] = {
    "0": "W",
    "w": "W",
    "wake": "W",
    "sleep stage w": "W",
    "1": "N1",
    "n1": "N1",
    "s1": "N1",
    "sleep stage 1": "N1",
    "sleep stage n1": "N1",
    "2": "N2",
    "n2": "N2",
    "s2": "N2",
    "sleep stage 2": "N2",
    "sleep stage n2": "N2",
    "3": "N3",
    "4": "N3",
    "n3": "N3",
    "n4": "N3",
    "s3": "N3",
    "s4": "N3",
    "sleep stage 3": "N3",
    "sleep stage 4": "N3",
    "sleep stage n3": "N3",
    "5": "R",
    "r": "R",
    "rem": "R",
    "sleep stage r": "R",
    "sleep stage rem": "R",
}


def _subject_from_path(path: Path) -> str:
    match = re.search(r"(sub-[A-Za-z0-9]+|[sS]\d{1,3}|subject[_-]?\d+)", path.stem)
    if match:
        return match.group(1).removeprefix("sub-")
    return path.stem


def _infer_diagnosis_from_path(path: Path) -> str | None:
    text = str(path).lower()
    if any(tok in text for tok in ("alzheimer", "_ad", "/ad/", "ad_")):
        return "alzheimers"
    if any(tok in text for tok in ("schizo", "_sz", "/sz/", "sz_")):
        return "schizophrenia"
    if any(tok in text for tok in ("control", "healthy", "_hc", "/hc/", "normal")):
        return "healthy"
    return None


def _read_mat_or_mne_eeg(
    fpath: Path, default_sfreq: float = 250.0, ch_type: str = "eeg"
) -> mne.io.BaseRaw:
    suffix = fpath.suffix.lower()
    if suffix in {".edf", ".bdf", ".fif", ".set", ".vhdr"}:
        with nutils.ignore_all():
            return mne.io.read_raw(fpath, verbose="ERROR")
    if suffix == ".csv":
        df = pd.read_csv(fpath)
        num = df.select_dtypes(include=[np.number])
        arr = num.to_numpy(dtype=np.float64).T
        if np.nanmax(np.abs(arr)) > 1.0:
            arr = arr * 1e-6
        info = mne.create_info(list(num.columns), default_sfreq, ch_type)
        return mne.io.RawArray(arr, info, verbose="ERROR")
    if suffix == ".npz":
        npz = np.load(fpath, allow_pickle=False)
        key = next((k for k in ("data", "eeg", "emg", "X", "signals") if k in npz), None)
        if key is None:
            key = npz.files[0]
        arr = np.asarray(npz[key], dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.reshape(arr.shape[1], -1)
        elif arr.shape[0] > arr.shape[1]:
            arr = arr.T
        sfreq = float(npz["sfreq"]) if "sfreq" in npz else default_sfreq
        names = [f"{ch_type.upper()}{i}" for i in range(arr.shape[0])]
        return mne.io.RawArray(
            arr, mne.create_info(names, sfreq, ch_type), verbose="ERROR"
        )
    if suffix == ".mat":
        mat = sio.loadmat(fpath, squeeze_me=True, struct_as_record=False)
        sfreq = default_sfreq
        for k in ("fs", "fsample", "srate", "sfreq", "Fs"):
            if k in mat and np.isscalar(mat[k]):
                sfreq = float(mat[k])
                break
        mat_arr: np.ndarray | None = None
        for k in ("data", "eeg", "EEG", "emg", "EMG", "X", "signal", "signals"):
            if k in mat:
                candidate = mat[k]
                if hasattr(candidate, "data"):
                    candidate = candidate.data
                arr_cand = np.asarray(candidate, dtype=np.float64)
                if arr_cand.ndim >= 2:
                    mat_arr = arr_cand
                    break
        if mat_arr is None:
            for k, v in mat.items():
                if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim >= 2:
                    mat_arr = np.asarray(v, dtype=np.float64)
                    break
        if mat_arr is None:
            raise ValueError(f"Could not find 2D signal array in {fpath}")
        if mat_arr.ndim > 2:
            # Collapse trials/blocks onto continuous time axis while keeping channels first
            mat_arr = np.moveaxis(mat_arr, 0, -1).reshape(mat_arr.shape[1], -1)
        elif mat_arr.shape[0] > mat_arr.shape[1]:
            mat_arr = mat_arr.T
        if np.nanmax(np.abs(mat_arr)) > 1.0:
            mat_arr = mat_arr * 1e-6
        names = [f"{ch_type.upper()}{i}" for i in range(mat_arr.shape[0])]
        return mne.io.RawArray(
            mat_arr, mne.create_info(names, sfreq, ch_type), verbose="ERROR"
        )
    raise ValueError(f"Unsupported recording format: {fpath}")


# ---------------------------------------------------------------------------
# Auditory Attention Decoding (Zenodo)
# ---------------------------------------------------------------------------


class _ZenodoAadStudy(study.Study, register=False):
    """Base for Zenodo auditory attention decoding EEG studies."""

    ZENODO_RECORD_ID: tp.ClassVar[str]
    ZENODO_STUDY_NAME: tp.ClassVar[str]
    DEFAULT_SFREQ: tp.ClassVar[float] = 128.0
    EXTENSIONS: tp.ClassVar[tuple[str, ...]] = (".mat", ".edf", ".fif", ".set")

    def _download(self, overwrite: bool = False) -> None:
        download.Zenodo(
            study=self.ZENODO_STUDY_NAME,
            dset_dir=self.path,
            record_id=self.ZENODO_RECORD_ID,
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        files = sorted(
            p
            for p in dl_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in self.EXTENSIONS
        )
        for fp in files:
            yield {
                "subject": _subject_from_path(fp),
                "recording": fp.stem,
                "relpath": str(fp.relative_to(dl_dir)),
            }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = self.path / "download" / timeline["relpath"]
        return _read_mat_or_mne_eeg(
            fpath, default_sfreq=self.DEFAULT_SFREQ, ch_type="eeg"
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self.path / "download" / timeline["relpath"]
        eeg_row = {
            "type": "Eeg",
            "start": 0.0,
            "filepath": study.SpecialLoader(
                method=self._load_raw, timeline=timeline
            ).to_json(),
        }
        rows: list[dict[str, tp.Any]] = [eeg_row]
        events_tsv = fpath.with_name(f"{fpath.stem}_events.tsv")
        if events_tsv.exists():
            ev = pd.read_csv(events_tsv, sep="\t")
            for _, r in ev.iterrows():
                rows.append(
                    {
                        "type": "Stimulus",
                        "start": float(r["onset"]),
                        "duration": float(r.get("duration", 1.0)),
                        "description": str(r.get("trial_type", "attended")),
                        "code": int(r["code"])
                        if "code" in r and pd.notna(r["code"])
                        else -100,
                    }
                )
        else:
            raw = self._load_raw(timeline)
            rows.append(
                {
                    "type": "Stimulus",
                    "start": 0.0,
                    "duration": float(raw.n_times / raw.info["sfreq"]),
                    "description": "auditory_attention",
                    "code": 0,
                }
            )
        return pd.DataFrame(rows)


class Das2016Kul(_ZenodoAadStudy):
    """KUL Auditory Attention Decoding EEG Dataset (Zenodo 3401750)."""

    ZENODO_RECORD_ID: tp.ClassVar[str] = "3401750"
    ZENODO_STUDY_NAME: tp.ClassVar[str] = "KUL-AAD"
    DEFAULT_SFREQ: tp.ClassVar[float] = 128.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("KUL-AAD", "Das2016")
    url: tp.ClassVar[str] = "https://zenodo.org/records/3401750"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "64-channel EEG from 16 participants in a two-speaker auditory attention "
        "decoding task (KUL)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=16,
        num_timelines=16,
        event_types_in_query={"Eeg", "Stimulus"},
        frequency=128.0,
    )


class Fuglsang2017Dtu(_ZenodoAadStudy):
    """DTU Auditory Attention Decoding EEG Dataset (Zenodo 1199011)."""

    ZENODO_RECORD_ID: tp.ClassVar[str] = "1199011"
    ZENODO_STUDY_NAME: tp.ClassVar[str] = "DTU-AAD"
    DEFAULT_SFREQ: tp.ClassVar[float] = 512.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("DTU-AAD", "Fuglsang2017")
    url: tp.ClassVar[str] = "https://zenodo.org/records/1199011"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "64-channel EEG from 18 participants in a selective auditory attention "
        "decoding paradigm (DTU)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=18,
        num_timelines=18,
        event_types_in_query={"Eeg", "Stimulus"},
        frequency=512.0,
    )


class Ni2024Mmaad(_ZenodoAadStudy):
    """MMAAD Multimodal Auditory Attention Decoding Dataset (Zenodo 17552254)."""

    ZENODO_RECORD_ID: tp.ClassVar[str] = "17552254"
    ZENODO_STUDY_NAME: tp.ClassVar[str] = "MMAAD"
    DEFAULT_SFREQ: tp.ClassVar[float] = 250.0
    EXTENSIONS: tp.ClassVar[tuple[str, ...]] = (".mat", ".edf", ".fif", ".set", ".npz")
    aliases: tp.ClassVar[tuple[str, ...]] = ("MMAAD",)
    url: tp.ClassVar[str] = "https://zenodo.org/records/17552254"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Multimodal auditory attention decoding EEG dataset (MMAAD)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Eeg", "Stimulus"},
    )


# ---------------------------------------------------------------------------
# Spikes / Neural Latents Benchmark / FALCON / Sabes / IBL (DANDI / Zenodo / HF)
# ---------------------------------------------------------------------------


def _nwb_ragged_units(units: h5py.Group) -> tuple[list[np.ndarray], list[str]]:
    ids = units["id"][:] if "id" in units else np.arange(len(units["spike_times_index"]))
    names = [f"unit_{uid}" for uid in ids]
    spike_times = units["spike_times"][:]
    if "spike_times_index" in units:
        idx = np.asarray(units["spike_times_index"][:], dtype=np.int64)
        # NWB VectorIndex stores cumulative end offsets (or start offsets)
        if len(idx) == len(ids) and idx[-1] == len(spike_times):
            splits = np.split(spike_times, idx[:-1])
        else:
            splits = np.split(spike_times, idx)
        return [np.asarray(s, dtype=np.float64) for s in splits[: len(ids)]], names
    return [np.asarray(spike_times, dtype=np.float64)], names[:1]


class _DandiNwbSpikesStudy(study.Study, register=False):
    """Shared DANDI NWB spike-train + optional kinematics + trial-interval loader."""

    DANDISET_ID: tp.ClassVar[str]
    DANDISET_VERSION: tp.ClassVar[str] = "draft"
    SPIKE_BIN_FREQUENCY: tp.ClassVar[float] = 200.0
    BEHAVIOR_FREQUENCY: tp.ClassVar[float] = 200.0

    def _download(self, overwrite: bool = False) -> None:
        download.Dandi(
            study=self.DANDISET_ID,
            version=self.DANDISET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def _nwb_root(self) -> Path:
        cand = self.path / "download" / self.DANDISET_ID
        return cand if cand.exists() else self.path / "download"

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self._nwb_root()
        for fp in sorted(root.rglob("*.nwb")):
            sub_m = re.search(r"sub-([^_/]+)", fp.name)
            ses_m = re.search(r"ses-([^_/]+)", fp.name)
            yield {
                "subject": sub_m.group(1) if sub_m else fp.parent.name,
                "session": ses_m.group(1) if ses_m else fp.stem,
                "relpath": str(fp.relative_to(root)),
            }

    def _nwb_path(self, timeline: dict[str, tp.Any]) -> Path:
        return self._nwb_root() / timeline["relpath"]

    def _recording_duration(self, nwb: h5py.File) -> float:
        if "intervals/trials/stop_time" in nwb:
            stops = nwb["intervals/trials/stop_time"][:]
            if len(stops):
                return float(np.max(stops))
        if "units/spike_times" in nwb:
            st = nwb["units/spike_times"][:]
            if len(st):
                return float(np.max(st)) + 1.0 / self.SPIKE_BIN_FREQUENCY
        return 1.0

    def _load_spikes(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            duration = self._recording_duration(nwb)
            n_samples = max(1, int(round(duration * self.SPIKE_BIN_FREQUENCY)))
            if "units" in nwb:
                unit_spikes, names = _nwb_ragged_units(nwb["units"])
            else:
                unit_spikes, names = [np.zeros(0)], ["unit_0"]
        counts = np.zeros((len(names), n_samples), dtype=np.float64)
        for row, times in enumerate(unit_spikes):
            bins = np.floor(times * self.SPIKE_BIN_FREQUENCY).astype(int)
            valid = bins[(bins >= 0) & (bins < n_samples)]
            np.add.at(counts[row], valid, 1.0)
        info = mne.create_info(names, self.SPIKE_BIN_FREQUENCY)
        return mne.io.RawArray(counts, info, verbose="ERROR")

    def _load_kinematics(self, timeline: dict[str, tp.Any]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            if "processing/behavior" not in nwb:
                return out
            beh = nwb["processing/behavior"]
            for name, obj in beh.items():
                if isinstance(obj, h5py.Group) and "data" in obj:
                    arr = np.asarray(obj["data"][:], dtype=np.float32)
                    if arr.ndim == 1:
                        arr = arr[:, None]
                    out[name] = arr
                elif isinstance(obj, h5py.Group):
                    for sub_name, sub_obj in obj.items():
                        if isinstance(sub_obj, h5py.Group) and "data" in sub_obj:
                            arr = np.asarray(sub_obj["data"][:], dtype=np.float32)
                            if arr.ndim == 1:
                                arr = arr[:, None]
                            out[f"{name}/{sub_name}"] = arr
        return out

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        with h5py.File(self._nwb_path(timeline), "r") as nwb:
            duration = self._recording_duration(nwb)
            has_beh = "processing/behavior" in nwb and bool(
                self._has_behavior_arrays(nwb["processing/behavior"])
            )
            beh_len = self._behavior_length(nwb) if has_beh else 0
            trial_rows: list[dict[str, tp.Any]] = []
            if "intervals/trials" in nwb:
                trials = nwb["intervals/trials"]
                starts = trials["start_time"][:]
                stops = trials["stop_time"][:]
                for idx, (st, sp) in enumerate(zip(starts, stops, strict=True)):
                    dur = max(0.0, float(sp - st))
                    trial_rows.append(
                        {
                            "type": "Stimulus",
                            "start": float(st),
                            "duration": dur,
                            "description": f"trial_{idx}",
                            "code": idx,
                        }
                    )

        rows: list[dict[str, tp.Any]] = [
            {
                "type": "Spikes",
                "start": 0.0,
                "duration": duration,
                "frequency": self.SPIKE_BIN_FREQUENCY,
                "filepath": study.SpecialLoader(
                    method=self._load_spikes, timeline=timeline
                ).to_json(),
            }
        ]
        if has_beh and beh_len > 0:
            rows.append(
                {
                    "type": "Kinematics",
                    "start": 0.0,
                    "duration": beh_len / self.BEHAVIOR_FREQUENCY,
                    "frequency": self.BEHAVIOR_FREQUENCY,
                    "filepath": study.SpecialLoader(
                        method=self._load_kinematics, timeline=timeline
                    ).to_json(),
                }
            )
        rows.extend(trial_rows)
        return pd.DataFrame(rows)

    @staticmethod
    def _has_behavior_arrays(beh: h5py.Group) -> bool:
        for obj in beh.values():
            if isinstance(obj, h5py.Group) and "data" in obj:
                return True
            if isinstance(obj, h5py.Group) and any(
                isinstance(sub, h5py.Group) and "data" in sub for sub in obj.values()
            ):
                return True
        return False

    @staticmethod
    def _behavior_length(nwb: h5py.File) -> int:
        beh = nwb["processing/behavior"]
        for obj in beh.values():
            if isinstance(obj, h5py.Group) and "data" in obj:
                return int(obj["data"].shape[0])
            if isinstance(obj, h5py.Group):
                for sub in obj.values():
                    if isinstance(sub, h5py.Group) and "data" in sub:
                        return int(sub["data"].shape[0])
        return 0


class Pei2021NlbArea2Bump(_DandiNwbSpikesStudy):
    """NLB'21 Area2_Bump Macaque Somatosensory Spike Dataset (DANDI 000127)."""

    DANDISET_ID: tp.ClassVar[str] = "000127"
    aliases: tp.ClassVar[tuple[str, ...]] = ("NLB-Area2Bump", "000127")
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000127"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Neural Latents Benchmark Area2_Bump macaque somatosensory cortex spikes."
    )
    bibtex: tp.ClassVar[str] = """
    @inproceedings{pei2021neural,
        title={Neural Latents Benchmark '21: Evaluating latent variable models of neural population activity},
        author={Pei, Felix and Ye, Joel and Zoltowski, David and Wu, Anqi and Chowdhury, Raeed H and Sohn, Hansem and O'Doherty, Joseph E and Miller, Lee E and Jazayeri, Mehrdad and Pillow, Jonathan and Pandarinath, Chethan},
        booktitle={Advances in Neural Information Processing Systems (Datasets and Benchmarks)},
        year={2021}
    }
    """
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Spikes", "Kinematics", "Stimulus"},
        frequency=200.0,
    )


class Pei2021NlbMcMaze(_DandiNwbSpikesStudy):
    """NLB'21 MC_Maze Macaque Motor Cortex Spike Dataset (DANDI 000128)."""

    DANDISET_ID: tp.ClassVar[str] = "000128"
    aliases: tp.ClassVar[tuple[str, ...]] = ("NLB-MCMaze", "000128")
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000128"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Neural Latents Benchmark MC_Maze macaque motor cortex spike recordings."
    )
    bibtex: tp.ClassVar[str] = Pei2021NlbArea2Bump.bibtex
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Spikes", "Kinematics", "Stimulus"},
        frequency=200.0,
    )


class Pei2021NlbMcRtt(_DandiNwbSpikesStudy):
    """NLB'21 MC_RTT Continuous Reaching Spike Dataset (DANDI 000129)."""

    DANDISET_ID: tp.ClassVar[str] = "000129"
    aliases: tp.ClassVar[tuple[str, ...]] = ("NLB-MCRTT", "000129")
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000129"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Neural Latents Benchmark MC_RTT continuous random-target reaching spikes."
    )
    bibtex: tp.ClassVar[str] = Pei2021NlbArea2Bump.bibtex
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Spikes", "Kinematics", "Stimulus"},
        frequency=200.0,
    )


class Pei2021NlbDmfcRsg(_DandiNwbSpikesStudy):
    """NLB'21 DMFC_RSG Timing Interval Spike Dataset (DANDI 000130)."""

    DANDISET_ID: tp.ClassVar[str] = "000130"
    aliases: tp.ClassVar[tuple[str, ...]] = ("NLB-DMFCRSG", "000130")
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000130"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Neural Latents Benchmark DMFC_RSG ready-set-go timing neural spikes."
    )
    bibtex: tp.ClassVar[str] = Pei2021NlbArea2Bump.bibtex
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Spikes", "Stimulus"},
        frequency=200.0,
    )


class Karpowicz2024Falcon(_DandiNwbSpikesStudy):
    """FALCON Few-Shot Motor Decoding Benchmark (H1: DANDI 000954).

    Sibling FALCON dandisets on DANDI: H2 ``000950``, M2 ``000953``, B1 ``001046``.
    """

    DANDISET_ID: tp.ClassVar[str] = "000954"
    SIBLING_DANDISETS: tp.ClassVar[dict[str, str]] = {
        "H1": "000954",
        "H2": "000950",
        "M2": "000953",
        "B1": "001046",
    }
    aliases: tp.ClassVar[tuple[str, ...]] = ("FALCON", "FALCON-H1", "000954")
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000954"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "FALCON few-shot intracortical motor decoding benchmark (H1, DANDI 000954)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Spikes", "Kinematics", "Stimulus"},
        frequency=200.0,
    )


class ODoherty2017Sabes(study.Study):
    """Macaque M1/S1 Nonhuman Primate Reaching Spikes & Kinematics (Zenodo 583331)."""

    SPIKE_BIN_FREQUENCY: tp.ClassVar[float] = 100.0
    KINEMATICS_FREQUENCY: tp.ClassVar[float] = 250.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("Sabes", "SabesReaching")
    url: tp.ClassVar[str] = "https://zenodo.org/records/583331"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Chronic M1/S1 spike recordings and cursor/finger kinematics during "
        "self-paced reaching in macaques."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=2,
        event_types_in_query={"Spikes", "Kinematics"},
        frequency=100.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Zenodo(
            study="Sabes",
            dset_dir=self.path,
            record_id="583331",
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        for fp in sorted(dl_dir.rglob("*.mat")):
            subject = fp.stem.split("_")[0]
            yield {
                "subject": subject,
                "session": fp.stem,
                "relpath": str(fp.relative_to(dl_dir)),
            }

    def _mat_path(self, timeline: dict[str, tp.Any]) -> Path:
        return self.path / "download" / timeline["relpath"]

    def _session_duration(self, timeline: dict[str, tp.Any]) -> float:
        fp = self._mat_path(timeline)
        with h5py.File(fp, "r") as f:
            if "t" in f:
                t = np.asarray(f["t"][:]).ravel()
                if len(t) > 1:
                    return float(t[-1] - t[0])
        return 1.0

    def _load_spikes(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        fp = self._mat_path(timeline)
        with h5py.File(fp, "r") as f:
            t = np.asarray(f["t"][:]).ravel()
            t0 = float(t[0]) if len(t) else 0.0
            duration = float(t[-1] - t0) if len(t) > 1 else 1.0
            n_samples = max(1, int(round(duration * self.SPIKE_BIN_FREQUENCY)))
            spikes_ds = f["spikes"]
            unit_spikes: list[np.ndarray] = []
            if isinstance(spikes_ds, h5py.Dataset) and spikes_ds.dtype == object:
                for ref in spikes_ds[()].ravel():
                    arr = np.asarray(f[ref][:], dtype=np.float64).ravel()
                    unit_spikes.append(arr - t0)
            else:
                arr = np.asarray(spikes_ds[:], dtype=np.float64)
                if arr.ndim == 2:
                    return mne.io.RawArray(
                        arr,
                        mne.create_info(
                            [f"unit_{i}" for i in range(arr.shape[0])],
                            self.SPIKE_BIN_FREQUENCY,
                        ),
                        verbose="ERROR",
                    )
        counts = np.zeros((max(1, len(unit_spikes)), n_samples), dtype=np.float64)
        for row, times in enumerate(unit_spikes):
            bins = np.floor(times * self.SPIKE_BIN_FREQUENCY).astype(int)
            valid = bins[(bins >= 0) & (bins < n_samples)]
            np.add.at(counts[row], valid, 1.0)
        names = [f"unit_{i}" for i in range(counts.shape[0])]
        return mne.io.RawArray(
            counts, mne.create_info(names, self.SPIKE_BIN_FREQUENCY), verbose="ERROR"
        )

    def _load_kinematics(self, timeline: dict[str, tp.Any]) -> dict[str, np.ndarray]:
        fp = self._mat_path(timeline)
        out: dict[str, np.ndarray] = {}
        with h5py.File(fp, "r") as f:
            for key in ("cursor_pos", "finger_pos"):
                if key in f:
                    arr = np.asarray(f[key][:], dtype=np.float32)
                    if (
                        arr.ndim == 2
                        and arr.shape[0] < arr.shape[1]
                        and arr.shape[0] <= 6
                    ):
                        arr = arr.T
                    out[key] = arr
        return out

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fp = self._mat_path(timeline)
        with h5py.File(fp, "r") as f:
            t = np.asarray(f["t"][:]).ravel()
            duration = float(t[-1] - t[0]) if len(t) > 1 else 1.0
            n_kin = len(t)
            kin_freq = (
                float((n_kin - 1) / duration)
                if n_kin > 1 and duration > 0
                else self.KINEMATICS_FREQUENCY
            )
        return pd.DataFrame(
            [
                {
                    "type": "Spikes",
                    "start": 0.0,
                    "duration": duration,
                    "frequency": self.SPIKE_BIN_FREQUENCY,
                    "filepath": study.SpecialLoader(
                        method=self._load_spikes, timeline=timeline
                    ).to_json(),
                },
                {
                    "type": "Kinematics",
                    "start": 0.0,
                    "duration": duration,
                    "frequency": kin_freq,
                    "filepath": study.SpecialLoader(
                        method=self._load_kinematics, timeline=timeline
                    ).to_json(),
                },
            ]
        )


class Ibl2024BrainwideSpikes(study.Study):
    """International Brain Laboratory Brain-Wide Map Spikes (HF nerdslab/ibl-bwb-mtm)."""

    SPIKE_BIN_FREQUENCY: tp.ClassVar[float] = 50.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("IBL-BWM", "ibl-bwb-mtm")
    url: tp.ClassVar[str] = "https://huggingface.co/datasets/nerdslab/ibl-bwb-mtm"
    licence: tp.ClassVar[str] = "MIT"
    description: tp.ClassVar[str] = (
        "IBL brain-wide Neuropixels spike-count and behavioral recordings."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Spikes"},
        frequency=50.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Huggingface(
            org="nerdslab",
            study="ibl-bwb-mtm",
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        for fp in sorted(dl_dir.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in {".nwb", ".h5", ".npz"}:
                yield {
                    "subject": _subject_from_path(fp),
                    "session": fp.stem,
                    "relpath": str(fp.relative_to(dl_dir)),
                }

    def _load_spikes(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        fp = self.path / "download" / timeline["relpath"]
        if fp.suffix.lower() == ".npz":
            npz = np.load(fp, allow_pickle=False)
            key = next(
                (k for k in ("spikes", "spike_counts", "data") if k in npz), npz.files[0]
            )
            arr = np.asarray(npz[key], dtype=np.float64)
            if arr.ndim == 3:
                arr = arr.reshape(arr.shape[1], -1)
            elif arr.shape[0] > arr.shape[1]:
                arr = arr.T
            sfreq = float(npz["sfreq"]) if "sfreq" in npz else self.SPIKE_BIN_FREQUENCY
            names = [f"unit_{i}" for i in range(arr.shape[0])]
            return mne.io.RawArray(arr, mne.create_info(names, sfreq), verbose="ERROR")
        with h5py.File(fp, "r") as f:
            if "units" in f:
                unit_spikes, names = _nwb_ragged_units(f["units"])
                max_t = max((float(s.max()) for s in unit_spikes if len(s)), default=1.0)
                n_samples = max(1, int(round(max_t * self.SPIKE_BIN_FREQUENCY)))
                counts = np.zeros((len(names), n_samples), dtype=np.float64)
                for row, times in enumerate(unit_spikes):
                    bins = np.floor(times * self.SPIKE_BIN_FREQUENCY).astype(int)
                    valid = bins[(bins >= 0) & (bins < n_samples)]
                    np.add.at(counts[row], valid, 1.0)
                return mne.io.RawArray(
                    counts,
                    mne.create_info(names, self.SPIKE_BIN_FREQUENCY),
                    verbose="ERROR",
                )
            key = next(
                (k for k in ("spikes", "spike_counts", "data") if k in f),
                next(iter(f.keys())),
            )
            arr = np.asarray(f[key][:], dtype=np.float64)
            if arr.shape[0] > arr.shape[1]:
                arr = arr.T
            names = [f"unit_{i}" for i in range(arr.shape[0])]
            return mne.io.RawArray(
                arr, mne.create_info(names, self.SPIKE_BIN_FREQUENCY), verbose="ERROR"
            )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        raw = self._load_spikes(timeline)
        duration = float(raw.n_times / raw.info["sfreq"])
        return pd.DataFrame(
            [
                {
                    "type": "Spikes",
                    "start": 0.0,
                    "duration": duration,
                    "frequency": float(raw.info["sfreq"]),
                    "filepath": study.SpecialLoader(
                        method=self._load_spikes, timeline=timeline
                    ).to_json(),
                }
            ]
        )


# ---------------------------------------------------------------------------
# Sleep & ECG (Zenodo / PhysioNet)
# ---------------------------------------------------------------------------


class _DreemOpenDatasetBase(study.Study, register=False):
    """Shared Zenodo 15900394 loader for Dreem Open Datasets (DOD-H & DOD-O)."""

    SUBSET: tp.ClassVar[str]  # "dodh" or "dodo"
    DEFAULT_SFREQ: tp.ClassVar[float] = 250.0
    _HYPNO_CODES: tp.ClassVar[dict[int, str]] = {
        0: "W",
        1: "N1",
        2: "N2",
        3: "N3",
        4: "R",
    }

    def _download(self, overwrite: bool = False) -> None:
        download.Zenodo(
            study="DreemOpenDatasets",
            dset_dir=self.path,
            record_id="15900394",
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        all_h5 = sorted(dl_dir.rglob("*.h5"))
        matched = [p for p in all_h5 if self.SUBSET in str(p).lower()]
        candidates = matched or all_h5
        for fp in candidates:
            yield {
                "subject": fp.stem,
                "relpath": str(fp.relative_to(dl_dir)),
            }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        fp = self.path / "download" / timeline["relpath"]
        ch_arrays: list[np.ndarray] = []
        ch_names: list[str] = []
        ch_types: list[str] = []
        sfreq = self.DEFAULT_SFREQ
        with h5py.File(fp, "r") as f:
            if "signals" in f and isinstance(f["signals"], h5py.Group):
                for group_name, grp in f["signals"].items():
                    ctype = (
                        group_name.lower()
                        if group_name.lower() in {"eeg", "eog", "emg", "ecg"}
                        else "misc"
                    )
                    if isinstance(grp, h5py.Group):
                        if "fs" in grp.attrs:
                            sfreq = float(grp.attrs["fs"])
                        for ch_name, ds in grp.items():
                            ch_arrays.append(np.asarray(ds[:], dtype=np.float64).ravel())
                            ch_names.append(str(ch_name))
                            ch_types.append(ctype)
                    elif isinstance(grp, h5py.Dataset):
                        arr = np.asarray(grp[:], dtype=np.float64)
                        if arr.ndim == 1:
                            arr = arr[None, :]
                        for idx, row in enumerate(arr):
                            ch_arrays.append(row)
                            ch_names.append(f"{group_name}_{idx}")
                            ch_types.append(ctype)
            else:
                key = next(iter(f.keys()))
                arr = np.asarray(f[key][:], dtype=np.float64)
                if arr.shape[0] > arr.shape[1]:
                    arr = arr.T
                for idx, row in enumerate(arr):
                    ch_arrays.append(row)
                    ch_names.append(f"EEG_{idx}")
                    ch_types.append("eeg")
        data = np.vstack(ch_arrays)
        if np.nanmax(np.abs(data)) > 1.0:
            data = data * 1e-6
        info = mne.create_info(ch_names, sfreq, ch_types)
        return mne.io.RawArray(data, info, verbose="ERROR")

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fp = self.path / "download" / timeline["relpath"]
        rows: list[dict[str, tp.Any]] = [
            {
                "type": "Eeg",
                "start": 0.0,
                "filepath": study.SpecialLoader(
                    method=self._load_raw, timeline=timeline
                ).to_json(),
            }
        ]
        with h5py.File(fp, "r") as f:
            if "hypnogram" in f:
                hyp = np.asarray(f["hypnogram"][:]).ravel()
                for idx, code in enumerate(hyp):
                    stage = self._HYPNO_CODES.get(int(code))
                    if stage is not None:
                        rows.append(
                            {
                                "type": "SleepStage",
                                "start": float(idx * 30.0),
                                "duration": 30.0,
                                "stage": stage,
                            }
                        )
        return pd.DataFrame(rows)


class Guillot2020DodH(_DreemOpenDatasetBase):
    """Dreem Open Dataset - Healthy (DOD-H, Zenodo 15900394)."""

    SUBSET: tp.ClassVar[str] = "dodh"
    aliases: tp.ClassVar[tuple[str, ...]] = ("DOD-H",)
    url: tp.ClassVar[str] = "https://zenodo.org/records/15900394"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Whole-night PSG recordings from 25 healthy participants (DOD-H)."
    )
    bibtex: tp.ClassVar[str] = """
    @article{guillot2020dreem,
        title={Dreem Open Datasets: Multi-scored sleep datasets to compare human and automated sleep staging},
        author={Guillot, Antoine and Sauvet, Fabien and During, Emmanuel H and Thorey, Valentin},
        journal={IEEE Transactions on Neural Systems and Rehabilitation Engineering},
        volume={28},
        number={9},
        pages={1955--1965},
        year={2020},
        doi={10.1109/TNSRE.2020.3011181}
    }
    """
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=25,
        num_timelines=25,
        event_types_in_query={"Eeg", "SleepStage"},
        frequency=250.0,
    )


class Guillot2020DodO(_DreemOpenDatasetBase):
    """Dreem Open Dataset - Obstructive Sleep Apnea (DOD-O, Zenodo 15900394)."""

    SUBSET: tp.ClassVar[str] = "dodo"
    aliases: tp.ClassVar[tuple[str, ...]] = ("DOD-O",)
    url: tp.ClassVar[str] = "https://zenodo.org/records/15900394"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Whole-night PSG recordings from 55 obstructive sleep apnea patients (DOD-O)."
    )
    bibtex: tp.ClassVar[str] = Guillot2020DodH.bibtex
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=55,
        num_timelines=55,
        event_types_in_query={"Eeg", "SleepStage"},
        frequency=250.0,
    )


class Terzano2001CapSleep(study.Study):
    """CAP Sleep Database (PhysioNet capslpdb/1.0.0)."""

    _PHYSIONET_STUDY: tp.ClassVar[str] = "capslpdb"
    _PHYSIONET_VERSION: tp.ClassVar[str] = "1.0.0"
    aliases: tp.ClassVar[tuple[str, ...]] = ("CAPSleep", "capslpdb")
    url: tp.ClassVar[str] = "https://physionet.org/content/capslpdb/1.0.0/"
    licence: tp.ClassVar[str] = "ODC-By-1.0"
    description: tp.ClassVar[str] = (
        "108 polysomnographic recordings from healthy and sleep-disorder "
        "participants (CAP Sleep Database)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=108,
        num_timelines=108,
        event_types_in_query={"Eeg", "SleepStage"},
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Physionet(
            study=self._PHYSIONET_STUDY,
            version=self._PHYSIONET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def _root(self) -> Path:
        return self.path / "download" / self._PHYSIONET_STUDY / self._PHYSIONET_VERSION

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self._root()
        for edf in sorted(root.rglob("*.edf")):
            yield {
                "subject": edf.stem,
                "relpath": str(edf.relative_to(root)),
            }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fp = self._root() / timeline["relpath"]
        with nutils.ignore_all():
            return mne.io.read_raw_edf(fp, verbose="ERROR")

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fp = self._root() / timeline["relpath"]
        rows: list[dict[str, tp.Any]] = [
            {
                "type": "Eeg",
                "start": 0.0,
                "filepath": study.SpecialLoader(
                    method=self._load_raw, timeline=timeline
                ).to_json(),
            }
        ]
        txt_path = fp.with_suffix(".txt")
        if txt_path.exists():
            lines = txt_path.read_text(encoding="utf8", errors="ignore").splitlines()
            epoch_idx = 0
            for line in lines:
                parts = line.strip().split("\t") if "\t" in line else line.strip().split()
                if not parts:
                    continue
                for tok in parts:
                    stage = _SLEEP_MAP.get(tok.strip().lower())
                    if stage is not None:
                        rows.append(
                            {
                                "type": "SleepStage",
                                "start": float(epoch_idx * 30.0),
                                "duration": 30.0,
                                "stage": stage,
                            }
                        )
                        epoch_idx += 1
                        break
        else:
            raw = self._load_raw(timeline)
            for ann in raw.annotations:
                stage = _SLEEP_MAP.get(str(ann["description"]).strip().lower())
                if stage is not None:
                    dur = float(ann["duration"]) if ann["duration"] > 0 else 30.0
                    rows.append(
                        {
                            "type": "SleepStage",
                            "start": float(ann["onset"]),
                            "duration": dur,
                            "stage": stage,
                        }
                    )
        return pd.DataFrame(rows)


class Penzel2000ApneaEcg(study.Study):
    """Apnea-ECG Database (PhysioNet apnea-ecg/1.0.0)."""

    _PHYSIONET_STUDY: tp.ClassVar[str] = "apnea-ecg"
    _PHYSIONET_VERSION: tp.ClassVar[str] = "1.0.0"
    aliases: tp.ClassVar[tuple[str, ...]] = ("Apnea-ECG", "apnea-ecg")
    url: tp.ClassVar[str] = "https://physionet.org/content/apnea-ecg/1.0.0/"
    licence: tp.ClassVar[str] = "ODC-By-1.0"
    description: tp.ClassVar[str] = (
        "70 overnight single-lead ECG recordings with minute-by-minute sleep "
        "apnea annotations."
    )
    bibtex: tp.ClassVar[str] = """
    @inproceedings{penzel2000apnea,
        title={The apnea-ECG database},
        author={Penzel, Thomas and Moody, George B and Mark, Roger G and Goldberger, Ary L and Peter, J Hermann},
        booktitle={Computers in Cardiology},
        pages={255--258},
        year={2000}
    }
    """
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=70,
        num_timelines=70,
        event_types_in_query={"Ecg", "Stimulus"},
        frequency=100.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Physionet(
            study=self._PHYSIONET_STUDY,
            version=self._PHYSIONET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def _root(self) -> Path:
        return self.path / "download" / self._PHYSIONET_STUDY / self._PHYSIONET_VERSION

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self._root()
        for hea in sorted(root.rglob("*.hea")):
            if hea.stem.endswith("er"):
                continue
            yield {
                "subject": hea.stem,
                "relpath": str(hea.with_suffix("").relative_to(root)),
            }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        import wfdb  # type: ignore[import-untyped]

        rec_path = str(self._root() / timeline["relpath"])
        record = wfdb.rdrecord(rec_path)
        data = np.asarray(record.p_signal, dtype=np.float64).T
        units = [str(u) for u in (record.units or [])]
        for idx, unit in enumerate(units):
            if unit == "mV":
                data[idx] *= 1e-3
            elif unit == "uV":
                data[idx] *= 1e-6
        ch_types = ["ecg"] * data.shape[0]
        info = mne.create_info(list(record.sig_name), float(record.fs), ch_types)
        return mne.io.RawArray(data, info, verbose="ERROR")

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        rec_base = self._root() / timeline["relpath"]
        rows: list[dict[str, tp.Any]] = [
            {
                "type": "Ecg",
                "start": 0.0,
                "filepath": study.SpecialLoader(
                    method=self._load_raw, timeline=timeline
                ).to_json(),
            }
        ]
        if rec_base.with_suffix(".apn").exists():
            import wfdb  # type: ignore[import-untyped]

            ann = wfdb.rdann(str(rec_base), "apn")
            fs = float(getattr(ann, "fs", 100.0) or 100.0)
            for sample, sym in zip(ann.sample, ann.symbol, strict=True):
                label = "apnea" if str(sym).upper() == "A" else "normal"
                rows.append(
                    {
                        "type": "Stimulus",
                        "start": float(sample) / fs,
                        "duration": 60.0,
                        "description": label,
                        "code": 1 if label == "apnea" else 0,
                    }
                )
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# MEG / EMG / EEG (HuggingFace / Zenodo / Figshare / OSF / PhysioNet)
# ---------------------------------------------------------------------------


class Mantegna2026LibriBrain(study.Study):
    """LibriBrain2 MEG Speech Listening Dataset (HF pnpl/LibriBrain2).

    Experimental Design:
        - MEG recordings during naturalistic English audiobook speech listening
            * Stimulus language: English
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("LibriBrain", "LibriBrain2")
    url: tp.ClassVar[str] = "https://huggingface.co/datasets/pnpl/LibriBrain2"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Longitudinal single-subject MEG recordings during English audiobook listening."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Meg", "Word"},
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Huggingface(
            org="pnpl",
            study="LibriBrain2",
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        for fp in sorted(dl_dir.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in {".fif", ".h5"}:
                yield {
                    "subject": _subject_from_path(fp),
                    "session": fp.stem,
                    "relpath": str(fp.relative_to(dl_dir)),
                }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fp = self.path / "download" / timeline["relpath"]
        if fp.suffix.lower() == ".fif":
            with nutils.ignore_all():
                return mne.io.read_raw_fif(fp, allow_maxshield=True, verbose="ERROR")
        with h5py.File(fp, "r") as f:
            key = next((k for k in ("data", "meg", "X") if k in f), next(iter(f.keys())))
            arr = np.asarray(f[key][:], dtype=np.float64)
            if arr.shape[0] > arr.shape[1]:
                arr = arr.T
            sfreq = float(f.attrs.get("sfreq", 250.0))
            names = [f"MEG{i:04d}" for i in range(arr.shape[0])]
            return mne.io.RawArray(
                arr, mne.create_info(names, sfreq, "mag"), verbose="ERROR"
            )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fp = self.path / "download" / timeline["relpath"]
        rows: list[dict[str, tp.Any]] = [
            {
                "type": "Meg",
                "start": 0.0,
                "filepath": study.SpecialLoader(
                    method=self._load_raw, timeline=timeline
                ).to_json(),
            }
        ]
        stem = fp.name.removesuffix(fp.suffix).removesuffix("_meg")
        events_tsv = fp.with_name(f"{stem}_events.tsv")
        if events_tsv.exists():
            ev = pd.read_csv(events_tsv, sep="\t")
            text_col = next(
                (c for c in ("word", "text", "trial_type") if c in ev.columns), None
            )
            if text_col is not None:
                for _, r in ev.iterrows():
                    txt = str(r[text_col]).strip()
                    if txt and txt.lower() not in {"nan", "n/a"}:
                        rows.append(
                            {
                                "type": "Word",
                                "start": float(r["onset"]),
                                "duration": float(r.get("duration", 0.2)),
                                "text": txt,
                                "language": "en",
                                "modality": "heard",
                            }
                        )
        return pd.DataFrame(rows)


class BaronaReyes2020EmgEpn612(study.Study):
    """EMG-EPN-612 Hand Gesture Surface EMG Dataset (Zenodo 4243260)."""

    DEFAULT_SFREQ: tp.ClassVar[float] = 200.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("EMG-EPN-612",)
    url: tp.ClassVar[str] = "https://zenodo.org/records/4243260"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "8-channel Myo armband surface EMG from 612 participants performing "
        "5 hand gestures plus relax at 200 Hz."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=612,
        event_types_in_query={"Emg", "Action"},
        frequency=200.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Zenodo(
            study="EMG-EPN-612",
            dset_dir=self.path,
            record_id="4243260",
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        for fp in sorted(dl_dir.rglob("*")):
            if (
                fp.is_file()
                and fp.suffix.lower() in {".json", ".mat", ".npz", ".edf"}
                and fp.name != "dataset_description.json"
            ):
                yield {
                    "subject": _subject_from_path(fp),
                    "session": fp.stem,
                    "relpath": str(fp.relative_to(dl_dir)),
                }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fp = self.path / "download" / timeline["relpath"]
        if fp.suffix.lower() != ".json":
            return _read_mat_or_mne_eeg(
                fp, default_sfreq=self.DEFAULT_SFREQ, ch_type="emg"
            )
        payload = json.loads(fp.read_text(encoding="utf8"))
        samples = payload.get("trainingSamples") or payload.get("testingSamples") or {}
        if isinstance(samples, dict) and samples:
            chunks: list[np.ndarray] = []
            for entry in samples.values():
                if isinstance(entry, dict) and "emg" in entry:
                    emg = entry["emg"]
                    if isinstance(emg, dict):
                        arr = np.vstack(
                            [np.asarray(emg[k], dtype=np.float64) for k in sorted(emg)]
                        )
                    else:
                        arr = np.asarray(emg, dtype=np.float64)
                        if arr.shape[0] > arr.shape[1]:
                            arr = arr.T
                    chunks.append(arr)
            data = np.hstack(chunks) if chunks else np.zeros((8, 200), dtype=np.float64)
        else:
            data = np.zeros((8, 200), dtype=np.float64)
        names = [f"EMG{i + 1}" for i in range(data.shape[0])]
        return mne.io.RawArray(
            data, mne.create_info(names, self.DEFAULT_SFREQ, "emg"), verbose="ERROR"
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fp = self.path / "download" / timeline["relpath"]
        rows: list[dict[str, tp.Any]] = [
            {
                "type": "Emg",
                "start": 0.0,
                "filepath": study.SpecialLoader(
                    method=self._load_raw, timeline=timeline
                ).to_json(),
            }
        ]
        if fp.suffix.lower() == ".json":
            payload = json.loads(fp.read_text(encoding="utf8"))
            samples = (
                payload.get("trainingSamples") or payload.get("testingSamples") or {}
            )
            cursor = 0.0
            label_codes: dict[str, int] = {}
            if isinstance(samples, dict):
                for entry in samples.values():
                    if not isinstance(entry, dict) or "emg" not in entry:
                        continue
                    emg = entry["emg"]
                    if isinstance(emg, dict):
                        n_samp = len(next(iter(emg.values())))
                    else:
                        arr = np.asarray(emg)
                        n_samp = max(arr.shape)
                    dur = float(n_samp) / self.DEFAULT_SFREQ
                    gesture = str(entry.get("gestureName", "gesture"))
                    code = label_codes.setdefault(gesture, len(label_codes))
                    rows.append(
                        {
                            "type": "Action",
                            "start": cursor,
                            "duration": dur,
                            "description": gesture,
                            "code": code,
                        }
                    )
                    cursor += dur
        return pd.DataFrame(rows)


class Zhu2021WearableSsvep(study.Study):
    """Wearable SSVEP BCI Dataset (Figshare 13560281)."""

    DEFAULT_SFREQ: tp.ClassVar[float] = 250.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("WearableSSVEP",)
    url: tp.ClassVar[str] = "https://figshare.com/articles/dataset/13560281"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "8-channel wearable EEG SSVEP dataset across 102 participants and 12 targets."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=102,
        event_types_in_query={"Eeg", "Stimulus"},
        frequency=250.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Figshare(study="13560281", dset_dir=self.path).download(
            overwrite=overwrite
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        for fp in sorted(dl_dir.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in {".mat", ".edf", ".set", ".npz"}:
                yield {
                    "subject": _subject_from_path(fp),
                    "session": fp.stem,
                    "relpath": str(fp.relative_to(dl_dir)),
                }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        return _read_mat_or_mne_eeg(
            self.path / "download" / timeline["relpath"],
            default_sfreq=self.DEFAULT_SFREQ,
            ch_type="eeg",
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        raw = self._load_raw(timeline)
        dur = float(raw.n_times / raw.info["sfreq"])
        return pd.DataFrame(
            [
                {
                    "type": "Eeg",
                    "start": 0.0,
                    "filepath": study.SpecialLoader(
                        method=self._load_raw, timeline=timeline
                    ).to_json(),
                },
                {
                    "type": "Stimulus",
                    "start": 0.0,
                    "duration": dur,
                    "description": "ssvep",
                    "code": 0,
                },
            ]
        )


class _ClinicalExternalEegBase(study.Study, register=False):
    """Shared loader for external clinical resting-state EEG studies."""

    DEFAULT_SFREQ: tp.ClassVar[float] = 128.0

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        for fp in sorted(dl_dir.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in {
                ".edf",
                ".set",
                ".mat",
                ".csv",
                ".npz",
            }:
                yield {
                    "subject": _subject_from_path(fp),
                    "session": fp.stem,
                    "relpath": str(fp.relative_to(dl_dir)),
                }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        return _read_mat_or_mne_eeg(
            self.path / "download" / timeline["relpath"],
            default_sfreq=self.DEFAULT_SFREQ,
            ch_type="eeg",
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fp = self.path / "download" / timeline["relpath"]
        row: dict[str, tp.Any] = {
            "type": "Eeg",
            "start": 0.0,
            "filepath": study.SpecialLoader(
                method=self._load_raw, timeline=timeline
            ).to_json(),
        }
        diag = _infer_diagnosis_from_path(fp)
        if diag is not None:
            row["diagnosis"] = diag
        return pd.DataFrame([row])


class Vicchietti2023Adfsu(_ClinicalExternalEegBase):
    """ADFSU Alzheimer's Disease Resting-State EEG Dataset (OSF 2v5md)."""

    DEFAULT_SFREQ: tp.ClassVar[float] = 128.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("ADFSU",)
    url: tp.ClassVar[str] = "https://osf.io/2v5md/"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "19-channel resting-state EEG from Alzheimer's disease and healthy controls."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Eeg"},
        frequency=128.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Osf(study="2v5md", dset_dir=self.path).download(overwrite=overwrite)


class Alves2022Adsz(_ClinicalExternalEegBase):
    """ADSZ Alzheimer's & Schizophrenia EEG Dataset (Figshare 19091771)."""

    DEFAULT_SFREQ: tp.ClassVar[float] = 128.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("ADSZ",)
    url: tp.ClassVar[str] = "https://figshare.com/articles/dataset/19091771"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Resting-state EEG recordings across Alzheimer's, schizophrenia, and controls."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        event_types_in_query={"Eeg"},
        frequency=128.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Figshare(study="19091771", dset_dir=self.path).download(
            overwrite=overwrite
        )


class Escudero2006Apava(_ClinicalExternalEegBase):
    """APAVA Alzheimer's Disease EEG Dataset (OSF jbysn)."""

    DEFAULT_SFREQ: tp.ClassVar[float] = 256.0
    aliases: tp.ClassVar[tuple[str, ...]] = ("APAVA",)
    url: tp.ClassVar[str] = "https://osf.io/jbysn/"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "16-channel EEG at 256 Hz from 23 subjects (12 Alzheimer's, 11 controls)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=23,
        event_types_in_query={"Eeg"},
        frequency=256.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Osf(study="jbysn", dset_dir=self.path).download(overwrite=overwrite)


class Citi2010PhysionetP300(study.Study):
    """PhysioNet ERP-Based BCI (P300 Speller) Database (PhysioNet erpbci/1.0.0)."""

    _PHYSIONET_STUDY: tp.ClassVar[str] = "erpbci"
    _PHYSIONET_VERSION: tp.ClassVar[str] = "1.0.0"
    aliases: tp.ClassVar[tuple[str, ...]] = ("PhysioNetP300", "erpbci")
    url: tp.ClassVar[str] = "https://physionet.org/content/erpbci/1.0.0/"
    licence: tp.ClassVar[str] = "ODC-By-1.0"
    description: tp.ClassVar[str] = (
        "64-channel EEG at 2048 Hz from 12 participants operating a P300 ERP speller."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_subjects=12,
        event_types_in_query={"Eeg", "Stimulus"},
        frequency=2048.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Physionet(
            study=self._PHYSIONET_STUDY,
            version=self._PHYSIONET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def _root(self) -> Path:
        return self.path / "download" / self._PHYSIONET_STUDY / self._PHYSIONET_VERSION

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self._root()
        for edf in sorted(root.rglob("*.edf")):
            yield {
                "subject": _subject_from_path(edf),
                "session": edf.stem,
                "relpath": str(edf.relative_to(root)),
            }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fp = self._root() / timeline["relpath"]
        with nutils.ignore_all():
            return mne.io.read_raw_edf(fp, verbose="ERROR")

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        raw = self._load_raw(timeline)
        rows: list[dict[str, tp.Any]] = [
            {
                "type": "Eeg",
                "start": 0.0,
                "filepath": study.SpecialLoader(
                    method=self._load_raw, timeline=timeline
                ).to_json(),
            }
        ]
        for ann in raw.annotations:
            desc = str(ann["description"]).strip()
            is_target = "tgt" in desc.lower() or "target" in desc.lower()
            rows.append(
                {
                    "type": "Stimulus",
                    "start": float(ann["onset"]),
                    "duration": float(ann["duration"]) if ann["duration"] > 0 else 0.5,
                    "description": "target" if is_target else "nontarget",
                    "code": 1 if is_target else 0,
                }
            )
        return pd.DataFrame(rows)

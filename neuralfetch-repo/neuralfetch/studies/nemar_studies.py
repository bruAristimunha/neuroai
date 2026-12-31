# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative NEMAR and OpenNeuro BIDS studies across EMG, iEEG, Sleep, and EEG.

Follows the compact factory pattern of :mod:`neuralfetch.studies.openneuro_nemar_fnirs`
so each modality shares one clean event loader and all 38 BIDS-ready studies are
defined from a single metadata table.
"""

from __future__ import annotations

import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import bids, download
from neuralset import utils as nutils
from neuralset.events import study

_SEIZURE_LABELS: dict[str, str] = {
    "seiz": "seiz",
    "seizure": "seiz",
    "sz": "seiz",
    "ictal": "seiz",
    "gnsz": "gnsz",
    "fnsz": "fnsz",
    "spsz": "spsz",
    "cpsz": "cpsz",
    "absz": "absz",
    "tnsz": "tnsz",
    "cnsz": "cnsz",
    "tcsz": "tcsz",
    "atsz": "atsz",
    "mysz": "mysz",
    "nesz": "nesz",
    "bckg": "bckg",
    "interictal": "bckg",
    "background": "bckg",
    "nonseizure": "bckg",
    "non-seizure": "bckg",
}

_SLEEP_STAGE_MAP: dict[str, str] = {
    "w": "W",
    "wake": "W",
    "awake": "W",
    "stage w": "W",
    "sleep stage w": "W",
    "0": "W",
    "n1": "N1",
    "s1": "N1",
    "1": "N1",
    "nrem1": "N1",
    "stage 1": "N1",
    "stage n1": "N1",
    "sleep stage 1": "N1",
    "sleep stage n1": "N1",
    "n2": "N2",
    "s2": "N2",
    "2": "N2",
    "nrem2": "N2",
    "stage 2": "N2",
    "stage n2": "N2",
    "sleep stage 2": "N2",
    "sleep stage n2": "N2",
    "n3": "N3",
    "n4": "N3",
    "s3": "N3",
    "s4": "N3",
    "3": "N3",
    "4": "N3",
    "nrem3": "N3",
    "stage 3": "N3",
    "stage 4": "N3",
    "stage n3": "N3",
    "sleep stage 3": "N3",
    "sleep stage 4": "N3",
    "sleep stage n3": "N3",
    "r": "R",
    "rem": "R",
    "5": "R",
    "stage r": "R",
    "stage rem": "R",
    "sleep stage r": "R",
    "sleep stage rem": "R",
}


def _normalize_sleep_stage(value: tp.Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    s = str(value).strip().lower()
    if s in _SLEEP_STAGE_MAP:
        return _SLEEP_STAGE_MAP[s]
    if s.startswith("sleep stage "):
        return _SLEEP_STAGE_MAP.get(s.removeprefix("sleep stage ").strip())
    return None


def _map_seizure_rows(events: pd.DataFrame, *, bonn_sets: bool = False) -> pd.DataFrame:
    """Convert recognizable seizure-labeled Stimulus rows to Seizure events."""
    stim_mask = events["type"] == "Stimulus"
    if not stim_mask.any():
        return events
    device_rows = events.loc[~stim_mask]
    stim = events.loc[stim_mask].copy()
    norm = (
        stim.get("description", pd.Series("", index=stim.index))
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    def _to_state(label: str) -> str | None:
        if label in _SEIZURE_LABELS:
            return _SEIZURE_LABELS[label]
        if any(tok in label for tok in ("seiz", "ictal", "sz")):
            return "bckg" if ("non" in label or "inter" in label) else "seiz"
        if bonn_sets:
            if label in {"s", "set_s", "set-s"}:
                return "seiz"
            if label in {"z", "o", "n", "f", "set_z", "set_o", "set_n", "set_f"}:
                return "bckg"
        return None

    states = norm.map(_to_state)
    seiz_mask = states.notna()
    out = [device_rows]
    if seiz_mask.any():
        seiz_df = stim.loc[seiz_mask].copy()
        seiz_df["type"] = "Seizure"
        seiz_df["state"] = states.loc[seiz_mask]
        out.append(seiz_df)
    if (~seiz_mask).any():
        out.append(stim.loc[~seiz_mask])
    return pd.concat(out, ignore_index=True)


def _link_stimulus_audio(
    stim: pd.DataFrame, root: Path, fpath: Path, modality: str = "heard"
) -> list[dict[str, tp.Any]]:
    rows: list[dict[str, tp.Any]] = []
    if "filepath" not in stim.columns:
        return rows
    for _, row in stim.iterrows():
        sf = row.get("filepath")
        if isinstance(sf, str) and sf.lower().endswith((".wav", ".flac")):
            cand = root / "stimuli" / sf
            if not cand.exists():
                cand = fpath.parent / sf
            if cand.exists():
                rows.append(
                    {
                        "type": "Audio",
                        "start": float(row["start"]),
                        "filepath": str(cand),
                        "modality": modality,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Modality base classes
# ---------------------------------------------------------------------------


class _BidsEmgStudy(bids.BidsEmg, register=False):
    """Shared BIDS-EMG gesture event mapper emitting Emg + Action events."""

    @staticmethod
    def _coerce_code(value: tp.Any, fallback_idx: int) -> int:
        if value is None or pd.isna(value):
            return fallback_idx
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return fallback_idx

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        stim_mask = events["type"] == "Stimulus"
        if not stim_mask.any():
            return events
        stim_rows = events.loc[stim_mask].copy()
        if "gesture_id" in stim_rows.columns:
            stim_rows = stim_rows.loc[stim_rows["gesture_id"].notna()].copy()
        elif "gesture_code" in stim_rows.columns:
            stim_rows = stim_rows.loc[stim_rows["gesture_code"].notna()].copy()
        desc_col = next(
            (
                col
                for col in (
                    "gesture_name",
                    "description",
                    "gesture",
                    "label",
                    "movement",
                    "value",
                )
                if col in stim_rows.columns
            ),
            None,
        )
        desc_series = (
            stim_rows[desc_col]
            if desc_col is not None
            else pd.Series("gesture", index=stim_rows.index)
        )
        descriptions = desc_series.fillna("").astype(str).str.strip()
        non_boundary = descriptions.str.lower() != "boundary"
        stim_rows = stim_rows.loc[non_boundary].copy()
        descriptions = descriptions.loc[non_boundary]
        if stim_rows.empty:
            return events.loc[~stim_mask].copy()
        descriptions = descriptions.where(descriptions != "", "gesture")
        unique_labels = {
            lbl: idx for idx, lbl in enumerate(sorted(descriptions.unique()))
        }
        code_col = next(
            (
                col
                for col in ("gesture_code", "gesture_id", "code", "value")
                if col in stim_rows.columns
            ),
            None,
        )
        codes = (
            [
                self._coerce_code(val, unique_labels[desc])
                for val, desc in zip(stim_rows[code_col], descriptions, strict=True)
            ]
            if code_col is not None
            else [unique_labels[desc] for desc in descriptions]
        )
        stim_rows["type"] = "Action"
        stim_rows["description"] = descriptions
        stim_rows["code"] = codes
        return pd.concat([events.loc[~stim_mask], stim_rows], ignore_index=True)


class _BidsIeegSpeechStudy(bids.BidsIeeg, register=False):
    """Shared BIDS-iEEG speech/text/audio event mapper."""

    LANGUAGE: tp.ClassVar[str] = "en"
    DEFAULT_TEXT_TYPE: tp.ClassVar[tp.Literal["Word", "Sentence", "Phoneme"]] = "Word"
    TEXT_MODALITY: tp.ClassVar[
        tp.Literal["spoken", "imagined", "written", "heard", "read"]
    ] = "spoken"

    def _find_companion_audio(
        self, timeline: dict[str, tp.Any], fpath: Path
    ) -> list[Path]:
        candidates: list[Path] = []
        stem = fpath.stem.removesuffix(f"_{self.BIDS_SUFFIX}")
        for ext in (".wav", ".flac"):
            direct = fpath.with_name(f"{stem}_audio{ext}")
            if direct.exists():
                candidates.append(direct)
        beh_bp = self._get_bids_path(timeline, datatype="beh", suffix="beh")
        for ext in (".wav", ".flac"):
            beh_audio = beh_bp.fpath.with_suffix(ext)
            if beh_audio.exists() and beh_audio not in candidates:
                candidates.append(beh_audio)
        return candidates

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        fpath = self._get_bids_path(timeline).fpath
        stim_mask = events["type"] == "Stimulus"
        out_frames: list[pd.DataFrame] = [events.loc[~stim_mask]]
        if stim_mask.any():
            stim = events.loc[stim_mask].copy()
            text_col = next(
                (
                    c
                    for c in (
                        "sentence",
                        "text",
                        "word",
                        "phoneme",
                        "target",
                        "cue",
                        "description",
                    )
                    if c in stim.columns and stim[c].notna().any()
                ),
                None,
            )
            if text_col is not None:
                texts = stim[text_col].fillna("").astype(str).str.strip()
                valid = (texts != "") & (texts.str.lower() != "n/a")
                if valid.any():
                    text_df = stim.loc[valid].copy()
                    etype = (
                        "Sentence"
                        if text_col == "sentence"
                        else (
                            "Phoneme" if text_col == "phoneme" else self.DEFAULT_TEXT_TYPE
                        )
                    )
                    text_df["type"] = etype
                    text_df["text"] = texts.loc[valid]
                    text_df["language"] = self.LANGUAGE
                    text_df["modality"] = self.TEXT_MODALITY
                    out_frames.append(text_df)
            audio_rows = _link_stimulus_audio(
                stim,
                self._timeline_bids_root(timeline),
                fpath,
                modality="spoken" if self.TEXT_MODALITY == "spoken" else "heard",
            )
            if audio_rows:
                out_frames.append(pd.DataFrame(audio_rows))
        for audio_path in self._find_companion_audio(timeline, fpath):
            out_frames.append(
                pd.DataFrame(
                    [
                        {
                            "type": "Audio",
                            "start": 0.0,
                            "filepath": str(audio_path),
                            "modality": "spoken",
                        }
                    ]
                )
            )
        return pd.concat(out_frames, ignore_index=True)


class _BidsIeegClinicalStudy(bids.BidsIeeg, register=False):
    """BIDS clinical iEEG loader with optional seizure normalization."""

    SEIZURE_EVENTS: tp.ClassVar[bool] = False
    BONN_FALLBACK: tp.ClassVar[bool] = False

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        if self.SEIZURE_EVENTS:
            events = _map_seizure_rows(events, bonn_sets=self.BONN_FALLBACK)
        if self.BONN_FALLBACK and not (events["type"] == "Seizure").any():
            task = str(timeline.get("task") or "").lower()
            state = "seiz" if task in {"s", "seizure", "ictal"} else "bckg"
            events = pd.concat(
                [
                    events,
                    pd.DataFrame(
                        [
                            {
                                "type": "Seizure",
                                "start": 0.0,
                                "duration": 23.6,
                                "state": state,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
        return events


class _BidsSleepStudy(bids.BidsEeg, register=False):
    """Shared BIDS sleep-stage normalizer emitting Eeg + SleepStage events."""

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        stim_mask = events["type"] == "Stimulus"
        device_rows = events.loc[~stim_mask]
        if stim_mask.any():
            stim = events.loc[stim_mask].copy()
            stages = pd.Series(pd.NA, index=stim.index, dtype=object)
            for col in ("stage", "sleep_stage", "description", "value"):
                if col in stim.columns:
                    stages = stages.fillna(stim[col].map(_normalize_sleep_stage))
            valid = stages.notna()
            if valid.any():
                sleep_df = stim.loc[valid].copy()
                sleep_df["type"] = "SleepStage"
                sleep_df["stage"] = stages.loc[valid].astype(str)
                sleep_df["duration"] = sleep_df.get("duration", 30.0)
                sleep_df["duration"] = sleep_df["duration"].fillna(30.0)
                return pd.concat([device_rows, sleep_df], ignore_index=True)
        raw = self._load_raw(timeline)
        if len(raw.annotations):
            ann = raw.annotations.to_data_frame(time_format=None).rename(
                columns={"onset": "start"}
            )
            ann["stage"] = ann["description"].map(_normalize_sleep_stage)
            ann = ann.dropna(subset=["stage"])
            if not ann.empty:
                ann["type"] = "SleepStage"
                ann["duration"] = ann["duration"].where(ann["duration"] > 0, 30.0)
                return pd.concat(
                    [device_rows, ann[["type", "start", "duration", "stage"]]],
                    ignore_index=True,
                )
        return events


class _BidsClinicalEegStudy(bids.BidsEeg, register=False):
    """Shared BIDS clinical EEG loader enriching Eeg rows from participants.tsv."""

    SEIZURE_EVENTS: tp.ClassVar[bool] = False
    DEFAULT_DIAGNOSIS: tp.ClassVar[str | None] = None

    def _participant_metadata(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        participants_tsv = self._timeline_bids_root(timeline) / "participants.tsv"
        if not participants_tsv.exists():
            return {"diagnosis": self.DEFAULT_DIAGNOSIS} if self.DEFAULT_DIAGNOSIS else {}
        try:
            df = pd.read_csv(participants_tsv, sep="\t")
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            return {}
        if "participant_id" not in df.columns:
            return {}
        sub = self._bids_subject(timeline)
        sub_id = sub if sub.startswith("sub-") else f"sub-{sub}"
        matched = df[df["participant_id"].astype(str).isin({sub_id, sub})]
        if matched.empty:
            return {}
        row = matched.iloc[0]
        meta: dict[str, tp.Any] = {}
        for col in df.columns:
            if col == "participant_id" or pd.isna(row[col]):
                continue
            val, low = row[col], col.lower()
            if low in {"group", "diagnosis", "dx", "condition", "status"}:
                meta.setdefault("diagnosis", str(val).strip())
                meta["group"] = str(val).strip()
            elif low == "age":
                meta["age"] = val
            elif low in {"sex", "gender"}:
                meta["gender"] = str(val).strip().lower()
            else:
                meta[col] = val
        if "diagnosis" not in meta and self.DEFAULT_DIAGNOSIS:
            meta["diagnosis"] = self.DEFAULT_DIAGNOSIS
        return meta

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        meta = self._participant_metadata(timeline)
        if meta:
            eeg_mask = events["type"] == self.device
            for key, val in meta.items():
                if key not in events.columns:
                    events.loc[eeg_mask, key] = val
                else:
                    events.loc[eeg_mask, key] = events.loc[eeg_mask, key].fillna(val)
        return _map_seizure_rows(events) if self.SEIZURE_EVENTS else events


class _BidsCognitiveEegStudy(bids.BidsEeg, register=False):
    """Shared BIDS cognitive EEG loader with optional audio/imagined-word linking."""

    IMAGINED_WORDS: tp.ClassVar[bool] = False

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        stim_mask = events["type"] == "Stimulus"
        if not stim_mask.any():
            return events
        stim = events.loc[stim_mask].copy()
        if "code" not in stim.columns and "value" in stim.columns:
            codes = pd.to_numeric(stim["value"], errors="coerce")
            if codes.notna().any():
                stim["code"] = codes.fillna(-100).astype(int)
        if self.IMAGINED_WORDS:
            col = next(
                (
                    c
                    for c in ("word", "text", "description", "value")
                    if c in stim.columns
                ),
                None,
            )
            if col is not None:
                texts = stim[col].fillna("").astype(str).str.strip()
                valid = (texts != "") & (texts.str.lower() != "n/a")
                if valid.any():
                    word_df = stim.loc[valid].copy()
                    word_df["type"] = "Word"
                    word_df["text"] = texts.loc[valid]
                    word_df["language"] = "en"
                    word_df["modality"] = "imagined"
                    return pd.concat([events.loc[~stim_mask], word_df], ignore_index=True)
        extra_audio = _link_stimulus_audio(
            stim, self._timeline_bids_root(timeline), self._get_bids_path(timeline).fpath
        )
        frames = [events.loc[~stim_mask], stim]
        if extra_audio:
            frames.append(pd.DataFrame(extra_audio))
        return pd.concat(frames, ignore_index=True)


class _Shin2017SimultaneousBase(download.NemarMixin, bids.BidsEeg, register=False):
    """Dual-modality BIDS study emitting paired ``Eeg`` and ``Fnirs`` rows per timeline."""

    TASK_CATEGORY: tp.ClassVar[str]
    _LABEL_MAP: tp.ClassVar[dict[str, tuple[str, int]]] = {
        "lmi": ("left_hand", 0),
        "left": ("left_hand", 0),
        "left_hand": ("left_hand", 0),
        "rmi": ("right_hand", 1),
        "right": ("right_hand", 1),
        "right_hand": ("right_hand", 1),
        "ma": ("subtraction", 0),
        "subtraction": ("subtraction", 0),
        "mental_arithmetic": ("subtraction", 0),
        "bl": ("rest", 1),
        "rest": ("rest", 1),
        "baseline": ("rest", 1),
    }

    def _get_fnirs_bids_path(self, timeline: dict[str, tp.Any]) -> tp.Any:
        from mne_bids import get_bids_path_from_fname

        bp = self._get_bids_path(timeline, datatype="nirs", suffix="nirs")
        bp.update(extension=".snirf")
        if bp.fpath.exists():
            return bp
        sub_dir = (
            self._timeline_bids_root(timeline) / f"sub-{self._bids_subject(timeline)}"
        )
        search_dirs = [
            *(
                [sub_dir / f"ses-{timeline['session']}" / "nirs"]
                if timeline.get("session")
                else []
            ),
            sub_dir / "nirs",
        ]
        candidates: list[Path] = []
        for d in search_dirs:
            if d.is_dir():
                candidates = sorted(d.glob("*_nirs.snirf"))
                if candidates:
                    break
        if not candidates:
            candidates = sorted(sub_dir.rglob("*_nirs.snirf"))
        if not candidates:
            raise FileNotFoundError(
                f"Paired fNIRS SNIRF file not found for EEG timeline {timeline} under {sub_dir}."
            )
        task, run = timeline.get("task"), timeline.get("run")
        for cand in candidates:
            if (not task or f"task-{task}" in cand.name) and (
                not run or f"run-{run}" in cand.name
            ):
                return get_bids_path_from_fname(cand)
        if task:
            for cand in candidates:
                if f"task-{task}" in cand.name:
                    return get_bids_path_from_fname(cand)
        return get_bids_path_from_fname(candidates[0])

    def _load_fnirs_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        from mne_bids import read_raw_bids

        bp = self._get_fnirs_bids_path(timeline)
        with nutils.ignore_all():
            try:
                raw = read_raw_bids(bp, on_ch_mismatch="warn", verbose="ERROR")
            except (ValueError, RuntimeError, AssertionError, KeyError):
                raw = mne.io.read_raw_snirf(bp.fpath, verbose="ERROR")
        return bids.study._td_moments_as_cw(raw)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        fnirs_bp = self._get_fnirs_bids_path(timeline)
        fnirs_row = pd.DataFrame(
            [
                {
                    "type": "Fnirs",
                    "start": 0.0,
                    "filepath": study.SpecialLoader(
                        method=self._load_fnirs_raw, timeline=timeline
                    ).to_json(),
                }
            ]
        )
        if not (events["type"] == "Stimulus").any():
            snirf_events = self._find_events_tsv(fnirs_bp.fpath)
            if snirf_events is not None:
                events = pd.concat(
                    [events, self._parse_bids_events(snirf_events)], ignore_index=True
                )
        stim_mask = events["type"] == "Stimulus"
        if stim_mask.any():
            stim = events.loc[stim_mask].copy()
            desc = (
                stim.get("description", pd.Series("", index=stim.index))
                .fillna("")
                .astype(str)
                .str.strip()
            )
            mapped = desc.str.lower().map(self._LABEL_MAP)
            if mapped.notna().any():
                stim["description"] = [
                    m[0] if isinstance(m, tuple) else d
                    for m, d in zip(mapped, desc, strict=True)
                ]
                stim["code"] = [
                    m[1] if isinstance(m, tuple) else c
                    for m, c in zip(
                        mapped,
                        stim.get("code", pd.Series(-100, index=stim.index)),
                        strict=True,
                    )
                ]
            stim["task_category"] = self.TASK_CATEGORY
            events = pd.concat([events.loc[~stim_mask], stim], ignore_index=True)
        return pd.concat([events, fnirs_row], ignore_index=True)


# ---------------------------------------------------------------------------
# Declarative 38-study NEMAR / OpenNeuro catalog
# ---------------------------------------------------------------------------


def _make_bids_study(
    name: str,
    base: type[study.Study],
    dataset_name: str,
    *,
    source: tp.Literal["nemar", "openneuro"] = "nemar",
    aliases: tuple[str, ...] = (),
    licence: str = "CC-BY-4.0",
    description: str = "",
    events: set[str] | None = None,
    num_subjects: int | None = None,
    num_timelines: int | None = None,
    frequency: float | None = None,
    **extra: tp.Any,
) -> type[study.Study]:
    mixin = download.NemarMixin if source == "nemar" else download.OpenneuroMixin
    url = (
        f"https://nemar.org/dataexplorer/detail?dataset_id={dataset_name}"
        if source == "nemar"
        else f"https://openneuro.org/datasets/{dataset_name}"
    )
    bases: tuple[type, ...] = (base,) if issubclass(base, mixin) else (mixin, base)
    info_kwargs: dict[str, tp.Any] = {}
    if num_subjects is not None:
        info_kwargs["num_subjects"] = num_subjects
    if num_timelines is not None:
        info_kwargs["num_timelines"] = num_timelines
    if events is not None:
        info_kwargs["event_types_in_query"] = events
    if frequency is not None:
        info_kwargs["frequency"] = frequency
    annotations: dict[str, tp.Any] = {
        "dataset_name": tp.ClassVar[str],
        "aliases": tp.ClassVar[tuple[str, ...]],
        "url": tp.ClassVar[str],
        "licence": tp.ClassVar[str],
        "description": tp.ClassVar[str],
    }
    for key in extra:
        annotations[key] = tp.ClassVar[tp.Any]
    doc = description or f"{name} ({dataset_name})."
    if events and (events & {"Word", "Sentence", "Text"}):
        lang_map = {"en": "English", "nl": "Dutch", "zh": "Mandarin Chinese"}
        lang_label = lang_map.get(str(extra.get("LANGUAGE", "en")), "English")
        doc = f"{doc}\n\nStimulus language: {lang_label}"
    ns: dict[str, tp.Any] = {
        "__module__": __name__,
        "__qualname__": name,
        "__annotations__": annotations,
        "__doc__": doc,
        "dataset_name": dataset_name,
        "aliases": (*aliases, dataset_name) if dataset_name not in aliases else aliases,
        "url": url,
        "licence": licence,
        "description": description,
        "_info": study.StudyInfo(**info_kwargs),
        **extra,
    }
    cls = type(name, bases, ns)
    globals()[name] = cls
    return cls


_SPECS: tuple[tuple[str, type[study.Study], str, dict[str, tp.Any]], ...] = (
    # --- EMG gestures (5) ---
    (
        "Jiang2021Hyser",
        _BidsEmgStudy,
        "nm000108",
        dict(
            aliases=("HYSER",),
            num_subjects=20,
            frequency=2048.0,
            events={"Emg", "Action"},
            description="256-channel HD-sEMG across 34 hand gestures and multi-DoF tasks.",
        ),
    ),
    (
        "Malesevic2021Hdsemg",
        _BidsEmgStudy,
        "nm001325",
        dict(
            aliases=("HD-sEMG-65",),
            num_subjects=20,
            frequency=2048.0,
            events={"Emg", "Action"},
            description="128-channel HD-sEMG from 20 subjects performing 65 hand gestures.",
        ),
    ),
    (
        "Fruchtman2022Frl",
        _BidsEmgStudy,
        "nm000105",
        dict(
            aliases=("FRL-EMG",),
            frequency=2000.0,
            events={"Emg", "Action"},
            description="Surface EMG gesture recordings from the FRL release on NEMAR.",
        ),
    ),
    (
        "Pradhan2022Grabmyo",
        _BidsEmgStudy,
        "nm001106",
        dict(
            aliases=("GRABMyo",),
            licence="ODC-By-1.0",
            num_subjects=43,
            frequency=2048.0,
            events={"Emg", "Action"},
            description="28-channel sEMG from 43 subjects across 3 sessions and 17 hand gestures.",
        ),
    ),
    (
        "Atzori2014Ninapro",
        _BidsEmgStudy,
        "nm001298",
        dict(
            aliases=("NinaPro",),
            ALLOW_DERIVATIVE_ROOT=True,
            num_subjects=40,
            frequency=2000.0,
            events={"Emg", "Action"},
            description="BIDS-formatted NinaPro surface EMG recordings during hand movements.",
        ),
    ),
    # --- iEEG speech & handwriting (7) ---
    (
        "Verwoert2022SingleWordDutch",
        _BidsIeegSpeechStudy,
        "nm000371",
        dict(
            aliases=("SingleWordDutch",),
            licence="CC0-1.0",
            LANGUAGE="nl",
            DEFAULT_TEXT_TYPE="Word",
            TEXT_MODALITY="spoken",
            num_subjects=10,
            frequency=1024.0,
            events={"Ieeg", "Word"},
            description="Intracranial sEEG and synchronized audio during overt Dutch word speaking.",
        ),
    ),
    (
        "Verwoert2023SpeechTargets",
        _BidsIeegSpeechStudy,
        "nm000628",
        dict(
            aliases=("SpeechTargets",),
            ALLOW_DERIVATIVE_ROOT=True,
            LANGUAGE="nl",
            DEFAULT_TEXT_TYPE="Word",
            TEXT_MODALITY="spoken",
            events={"Ieeg", "Word"},
            description="Intracranial sEEG recordings during Dutch speech target production.",
        ),
    ),
    (
        "Willett2021Handwriting",
        _BidsIeegSpeechStudy,
        "nm001426",
        dict(
            aliases=("HandwritingBCI",),
            LANGUAGE="en",
            DEFAULT_TEXT_TYPE="Sentence",
            TEXT_MODALITY="written",
            num_subjects=1,
            events={"Ieeg", "Sentence"},
            description="Intracortical motor-cortex recordings during attempted handwriting.",
        ),
    ),
    (
        "Willett2023SpeechB2t24",
        _BidsIeegSpeechStudy,
        "nm001430",
        dict(
            aliases=("B2T24",),
            LANGUAGE="en",
            DEFAULT_TEXT_TYPE="Sentence",
            TEXT_MODALITY="spoken",
            num_subjects=1,
            events={"Ieeg", "Sentence"},
            description="Intracortical speech neuroprosthesis recordings (Brain-to-Text '24).",
        ),
    ),
    (
        "Card2024SpeechB2t25",
        _BidsIeegSpeechStudy,
        "nm001427",
        dict(
            aliases=("B2T25",),
            LANGUAGE="en",
            DEFAULT_TEXT_TYPE="Sentence",
            TEXT_MODALITY="spoken",
            num_subjects=1,
            events={"Ieeg", "Sentence"},
            description="Intracortical speech neuroprosthesis recordings (Brain-to-Text '25).",
        ),
    ),
    (
        "Kunz2025InnerSpeech",
        _BidsIeegSpeechStudy,
        "nm001428",
        dict(
            aliases=("InnerSpeechBCI",),
            ALLOW_DERIVATIVE_ROOT=True,
            LANGUAGE="en",
            DEFAULT_TEXT_TYPE="Word",
            TEXT_MODALITY="imagined",
            events={"Ieeg", "Word"},
            description="Intracortical motor-cortex recordings during English inner and overt speech.",
        ),
    ),
    (
        "He2025VocalMind",
        _BidsIeegSpeechStudy,
        "nm000251",
        dict(
            aliases=("VocalMind",),
            LANGUAGE="zh",
            DEFAULT_TEXT_TYPE="Word",
            TEXT_MODALITY="spoken",
            events={"Ieeg", "Word"},
            description="Intracranial sEEG recordings during Mandarin speech production (VocalMind).",
        ),
    ),
    # --- iEEG clinical (4) ---
    (
        "VanBlooijs2023SpesCcep",
        _BidsIeegClinicalStudy,
        "ds004080",
        dict(
            source="openneuro",
            aliases=("SPES-CCEP",),
            licence="CC0-1.0",
            num_subjects=74,
            frequency=2048.0,
            events={"Ieeg", "Stimulus"},
            description="Single-pulse electrical stimulation (SPES) CCEP iEEG recordings.",
        ),
    ),
    (
        "Nejedly2020MayoContinuous",
        _BidsIeegClinicalStudy,
        "nm000414",
        dict(
            aliases=("MayoContinuous",),
            licence="CC0-1.0",
            SEIZURE_EVENTS=True,
            events={"Ieeg", "Seizure"},
            description="Continuous clinical iEEG recordings from epilepsy patients at Mayo Clinic.",
        ),
    ),
    (
        "Andrzejak2001Bonn",
        _BidsIeegClinicalStudy,
        "nm000353",
        dict(
            aliases=("BonnEEG",),
            SEIZURE_EVENTS=True,
            BONN_FALLBACK=True,
            num_subjects=5,
            frequency=173.61,
            events={"Ieeg", "Seizure"},
            description="Bonn five-set epilepsy EEG/iEEG recordings (healthy, interictal, ictal).",
        ),
    ),
    (
        "Andrzejak2012BernBarcelona",
        _BidsIeegClinicalStudy,
        "nm000359",
        dict(
            aliases=("BernBarcelona",),
            num_subjects=5,
            frequency=512.0,
            events={"Ieeg", "Stimulus"},
            description="Focal and non-focal intracranial EEG recordings from 5 epilepsy patients.",
        ),
    ),
    # --- Sleep PSG (3) ---
    (
        "Khalighi2016Isruc",
        _BidsSleepStudy,
        "nm000111",
        dict(
            aliases=("ISRUC-Sleep", "ISRUC"),
            num_subjects=118,
            frequency=200.0,
            events={"Eeg", "SleepStage"},
            description="Whole-night polysomnography sleep-staging recordings from ISRUC-Sleep.",
        ),
    ),
    (
        "Lee2024Boas",
        _BidsSleepStudy,
        "ds005555",
        dict(
            source="openneuro",
            aliases=("BOAS",),
            licence="CC0-1.0",
            num_subjects=128,
            num_timelines=128,
            frequency=256.0,
            events={"Eeg", "SleepStage"},
            description="128 whole-night PSG and headband EEG sleep recordings (BOAS).",
        ),
    ),
    (
        "Wei2024Anphy",
        _BidsSleepStudy,
        "nm001316",
        dict(
            aliases=("ANPHY-Sleep",),
            num_subjects=29,
            frequency=1000.0,
            events={"Eeg", "SleepStage"},
            description="High-density whole-night sleep EEG/PSG recordings from 29 healthy adults.",
        ),
    ),
    # --- Clinical EEG (9) ---
    (
        "Lin2025Vepiset",
        _BidsClinicalEegStudy,
        "nm001113",
        dict(
            aliases=("VEPISET",),
            ALLOW_DERIVATIVE_ROOT=True,
            SEIZURE_EVENTS=True,
            events={"Eeg", "Seizure"},
            description="Clinical epilepsy scalp EEG dataset (VEPISET) on NEMAR.",
        ),
    ),
    (
        "Stevenson2019Nicu",
        _BidsClinicalEegStudy,
        "nm001121",
        dict(
            aliases=("NICU-Neonatal",),
            SEIZURE_EVENTS=True,
            num_subjects=79,
            num_timelines=79,
            frequency=256.0,
            events={"Eeg", "Seizure"},
            description="Multi-channel neonatal EEG recordings from 79 term infants with seizures.",
        ),
    ),
    (
        "Bhagubai2025Seizeit2",
        _BidsClinicalEegStudy,
        "ds005873",
        dict(
            source="openneuro",
            aliases=("SeizeIT2",),
            SEIZURE_EVENTS=True,
            events={"Eeg", "Seizure"},
            description="Wearable and scalp epilepsy EEG monitoring dataset (SeizeIT2).",
        ),
    ),
    (
        "Singh2023PdRs",
        _BidsClinicalEegStudy,
        "ds004584",
        dict(
            source="openneuro",
            aliases=("PD-RS",),
            licence="CC0-1.0",
            num_subjects=149,
            frequency=500.0,
            events={"Eeg"},
            description="Resting-state 64-channel EEG from 149 Parkinson's disease and control subjects.",
        ),
    ),
    (
        "Salisbury2020Fepcr1",
        _BidsClinicalEegStudy,
        "ds003944",
        dict(
            source="openneuro",
            aliases=("FEPCR1",),
            licence="CC0-1.0",
            events={"Eeg", "Stimulus"},
            description="First-episode psychosis clinical EEG dataset 1 (OpenNeuro ds003944).",
        ),
    ),
    (
        "Salisbury2020Fepcr2",
        _BidsClinicalEegStudy,
        "ds003947",
        dict(
            source="openneuro",
            aliases=("FEPCR2",),
            licence="CC0-1.0",
            events={"Eeg", "Stimulus"},
            description="First-episode psychosis clinical EEG dataset 2 (OpenNeuro ds003947).",
        ),
    ),
    (
        "Chenot2024McefRs",
        _BidsClinicalEegStudy,
        "ds005305",
        dict(
            source="openneuro",
            aliases=("MCEF-RS",),
            licence="CC0-1.0",
            events={"Eeg"},
            description="Resting-state clinical EEG dataset (MCEF-RS, OpenNeuro ds005305).",
        ),
    ),
    (
        "Dzianok2024PearlNeuro",
        _BidsClinicalEegStudy,
        "ds004796",
        dict(
            source="openneuro",
            aliases=("PEARL-Neuro",),
            licence="CC0-1.0",
            download_exclude=("func/**",),
            num_subjects=79,
            frequency=1000.0,
            events={"Eeg", "Stimulus"},
            description="PEARL-Neuro resting and cognitive EEG from 79 adults (excludes fMRI).",
        ),
    ),
    (
        "Chamanzar2020Migrainedb",
        _BidsClinicalEegStudy,
        "nm000349",
        dict(
            aliases=("MigraineDB",),
            licence="CC0-1.0",
            events={"Eeg", "Stimulus"},
            description="High-density EEG recordings from migraine patients and controls.",
        ),
    ),
    # --- Cognitive, SSVEP, emotion, AAD EEG (8) ---
    (
        "Lim2018Stew",
        _BidsCognitiveEegStudy,
        "nm001964",
        dict(
            aliases=("STEW",),
            ALLOW_DERIVATIVE_ROOT=True,
            num_subjects=48,
            frequency=128.0,
            events={"Eeg", "Stimulus"},
            description="14-channel EEG from 48 subjects at rest and during SIMKAP workload.",
        ),
    ),
    (
        "Cao2019Driving",
        _BidsCognitiveEegStudy,
        "nm000275",
        dict(
            aliases=("SustainedDriving",),
            licence="CC0-1.0",
            num_subjects=27,
            frequency=500.0,
            events={"Eeg", "Stimulus"},
            description="32-channel EEG from 27 participants during sustained-attention driving.",
        ),
    ),
    (
        "Lee2020BcicTrack3",
        _BidsCognitiveEegStudy,
        "nm000113",
        dict(
            aliases=("BCIC2020-Track3",),
            IMAGINED_WORDS=True,
            num_subjects=15,
            frequency=256.0,
            events={"Eeg", "Word"},
            description="64-channel EEG from 15 participants during imagined English speech.",
        ),
    ),
    (
        "Liu2020BetaSsvep",
        _BidsCognitiveEegStudy,
        "nm000129",
        dict(
            aliases=("BETA-SSVEP",),
            num_subjects=70,
            frequency=250.0,
            events={"Eeg", "Stimulus"},
            description="64-channel 40-target SSVEP BCI benchmark across 70 participants.",
        ),
    ),
    (
        "Mishra2023Dens",
        _BidsCognitiveEegStudy,
        "ds003751",
        dict(
            source="openneuro",
            aliases=("DENS",),
            licence="CC0-1.0",
            num_subjects=40,
            frequency=250.0,
            events={"Eeg", "Stimulus"},
            description="128-channel affective EEG during naturalistic emotional stimuli (DENS).",
        ),
    ),
    (
        "Xu2024EmoeegMc",
        _BidsCognitiveEegStudy,
        "ds005540",
        dict(
            source="openneuro",
            aliases=("EmoEEG-MC",),
            licence="CC0-1.0",
            events={"Eeg", "Stimulus"},
            description="Multi-context emotion EEG dataset (EmoEEG-MC, OpenNeuro ds005540).",
        ),
    ),
    (
        "Bollens2023Sparrkulee",
        _BidsCognitiveEegStudy,
        "nm000238",
        dict(
            aliases=("SparrKULee",),
            num_subjects=85,
            events={"Eeg", "Stimulus"},
            description="64-channel speech-listening EEG from 85 participants (SparrKULee).",
        ),
    ),
    (
        "Mesgarani2024MovAad",
        _BidsCognitiveEegStudy,
        "nm002125",
        dict(
            aliases=("MovAAD",),
            events={"Eeg", "Stimulus"},
            description="64-channel EEG for moving-speaker auditory attention decoding (MovAAD).",
        ),
    ),
    # --- Simultaneous EEG + fNIRS (2) ---
    (
        "Shin2017SimultaneousEegFnirsA",
        _Shin2017SimultaneousBase,
        "nm000267",
        dict(
            aliases=("Shin2017SimultaneousA",),
            licence="GPL-3.0",
            TASK_CATEGORY="motor_imagery",
            num_subjects=29,
            frequency=200.0,
            events={"Eeg", "Fnirs", "Stimulus"},
            description="Simultaneous EEG and fNIRS from 29 participants during motor imagery.",
        ),
    ),
    (
        "Shin2017SimultaneousEegFnirsB",
        _Shin2017SimultaneousBase,
        "nm000268",
        dict(
            aliases=("Shin2017SimultaneousB",),
            licence="GPL-3.0",
            TASK_CATEGORY="mental_arithmetic",
            num_subjects=29,
            frequency=200.0,
            events={"Eeg", "Fnirs", "Stimulus"},
            description="Simultaneous EEG and fNIRS from 29 participants during mental arithmetic.",
        ),
    ),
)

for _name, _base, _dset, _cfg in _SPECS:
    _make_bids_study(_name, _base, _dset, **_cfg)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import mne
import pandas as pd
from mne_bids import BIDSPath

from neuralfetch import download
from neuralfetch.utils.montage import set_bipolar_montage
from neuralset.events import study


class Dan2023Bids(study.Study):
    """CHB-MIT: EEG recordings during seizure monitoring in pediatric participants.

    This BIDS-formatted version of the CHB-MIT Scalp EEG Database contains long-term
    EEG monitoring recordings from pediatric participants (ages 1.5-22) with
    intractable seizures at Children's Hospital Boston. Participants were monitored
    for up to several days following withdrawal of anti-seizure medication to
    characterize seizures and assess candidacy for surgical intervention.

    Experimental Design:
        - EEG recordings (18-channel, 256 Hz)
        - 23 participants (22 unique individuals; 5 males, 17 females)
        - Multiple recording sessions with varying numbers of runs per participant
        - Paradigm: continuous seizure monitoring
            * Long-term EEG recording during anti-seizure medication withdrawal
            * Seizure events annotated in BIDS events files

    Notes:
        - Subject 21 in the original dataset was consolidated as a second session
          of subject 01 in this BIDS version.
        - The original dataset was collected at Children's Hospital Boston and
          published on PhysioNet (doi: 10.13026/C2K01R).
        - Channel count varies across participants; 18 channels reflects the
          reference timeline (timeline_index 144).
        - Channels are bipolar (double banana montage); each is positioned at its
          first electrode in MNE's ``standard_1020`` montage (Fp1-F7 at Fp1).
    """

    url: tp.ClassVar[str] = "https://zenodo.org/records/10259996"

    aliases: tp.ClassVar[tuple[str, ...]] = ("CHB-MIT Scalp EEG Database", "CHB-MIT")

    licence: tp.ClassVar[str] = "ODC-By-1.0"
    bibtex: tp.ClassVar[str] = """
    @misc{dan2023bids,
        author={Dan, Jonathan and Shoeb, Ali},
        title={BIDS CHB-MIT Scalp EEG Database},
        month=Dec,
        year=2023,
        publisher={EPFL},
        version={v1.0.0},
        doi={10.5281/zenodo.10259996},
        url={https://doi.org/10.5281/zenodo.10259996},
    }

    @misc{guttag2010chb,
        title={{{CHB-MIT Scalp EEG Database}}},
        author={Guttag, John},
        date={2010},
        publisher={physionet.org},
        doi={10.13026/C2K01R},
        url={https://physionet.org/content/chbmit/},
    }
    """
    description: tp.ClassVar[str] = """
    This database, collected at the Children's Hospital Boston, consists of EEG recordings from pediatric participants with intractable seizures.
    Participants were monitored for up to several days following withdrawal of anti-seizure medication in order to characterize their seizures and assess their candidacy for surgical intervention.
    The recordings are grouped into 23 cases and were collected from 22 participants (5 males, ages 3-22; and 17 females, ages 1.5-19).
    """
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        # subject 1 was originally reported under two subject ids. this version of the dataset consolidates into one id, two sessions.
        num_timelines=686,
        num_subjects=23,
        query="timeline_index == 144",  # timeline with 1 seizure
        num_events_in_query=2,
        event_types_in_query={"Eeg", "Seizure"},
        data_shape=(18, 921600),
        frequency=256,
    )
    _SUBJECT_RUNS: tp.ClassVar[dict[str, list[list[int]]]] = {
        "01": [list(range(42)), list(range(33))],
        "02": [list(range(36))],
        "03": [list(range(38))],
        "04": [list(range(42))],
        "05": [list(range(39))],
        "06": [list(range(18))],
        "07": [list(range(19))],
        "08": [list(range(20))],
        "09": [list(range(19))],
        "10": [list(range(25))],
        "11": [list(range(35))],
        "12": [list(range(24))],
        "13": [list(range(33))],
        "14": [list(range(26))],
        "15": [list(range(40))],
        "16": [list(range(19))],
        "17": [list(range(21))],
        "18": [list(range(36))],
        "19": [list(range(30))],
        "20": [list(range(29))],
        # subject 21 in the original study was actually
        # the second session of subject 1.
        "22": [list(range(31))],
        "23": [list(range(9))],
        "24": [list(range(22))],
    }

    def _download(self, overwrite: bool = False) -> None:
        zenodo = download.Zenodo(
            study="CHB-MIT-EEG-Corpus", dset_dir=self.path, record_id="10259996"
        )
        zenodo.download(overwrite=overwrite)

    def _is_chb_rest_layout(self) -> bool:
        root = self.path / "download" / "BIDS_CHB-MIT"
        return not (root / "sub-01").is_dir() and (root / "sub-chb01").is_dir()

    def _get_bids_path(self, timeline: dict[str, tp.Any]) -> BIDSPath:
        """Returns the BIDS path for a study"""
        tl = timeline
        bids_path = BIDSPath(
            subject=tl["subject"],
            session=tl.get("session") or None,
            task=tl["task"],
            run=tl["run"],
            root=self.path / "download" / "BIDS_CHB-MIT",
            datatype="eeg",
        )
        return bids_path

    def iter_timelines(self):
        if self._is_chb_rest_layout():
            root = self.path / "download" / "BIDS_CHB-MIT"
            for sub_dir in sorted(
                p for p in root.iterdir() if p.is_dir() and p.name.startswith("sub-")
            ):
                eeg_dir = sub_dir / "eeg"
                if not eeg_dir.is_dir():
                    continue
                subj = sub_dir.name.removeprefix("sub-")
                edfs = sorted(
                    eeg_dir.glob(f"sub-{subj}_task-*_run-*_eeg.edf"),
                    key=lambda p: int(p.stem.split("_run-")[1].split("_")[0]),
                )
                for edf in edfs:
                    parts = dict(
                        part.split("-", 1) for part in edf.stem.split("_") if "-" in part
                    )
                    yield dict(
                        subject=subj,
                        run=parts["run"],
                        task=parts["task"],
                    )
            return

        for sub_id, sessions in self._SUBJECT_RUNS.items():
            for ii, runs in enumerate(sessions, 1):
                ses_id = f"{ii:02d}"
                for jj in runs:
                    run_id = f"{jj:02d}"
                    yield dict(
                        subject=sub_id, session=ses_id, run=run_id, task="szMonitoring"
                    )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        if self._is_chb_rest_layout():
            tl = timeline
            ev_path = (
                self.path
                / "download"
                / "BIDS_CHB-MIT"
                / f"sub-{tl['subject']}"
                / "eeg"
                / f"sub-{tl['subject']}_task-{tl['task']}_run-{tl['run']}_events.tsv"
            )
        else:
            bids_path = self._get_bids_path(timeline)
            bids_path.update(suffix="events", extension=".tsv")
            ev_path = bids_path.fpath

        if ev_path.exists():
            events = pd.read_csv(ev_path, sep="\t")
            events.rename(columns={"onset": "start"}, inplace=True)
            col = "eventType" if "eventType" in events.columns else "trial_type"
            events["state"] = (
                events[col]
                .astype(str)
                .map(
                    lambda x: (
                        "seiz" if x.startswith("sz") or x.lower() == "seizure" else x
                    )
                )
            )
            events["type"] = "Seizure"
            events = events[["type", "start", "duration", "state"]]

            # Neuralset convention: remove "background" events as they correspond to no event.
            # Instead, use events transforms to add them back if desired.
            events = events[events.state != "bckg"]
        else:
            events = pd.DataFrame(columns=["type", "start", "duration", "state"])

        info = study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()
        eeg = dict(type="Eeg", filepath=info, start=0)
        events = pd.concat([pd.DataFrame([eeg]), events], ignore_index=True)

        return events

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        # not read_raw_bids: its sidecar .lock files fail EACCES on a shared copy
        if self._is_chb_rest_layout():
            tl = timeline
            edf_path = (
                self.path
                / "download"
                / "BIDS_CHB-MIT"
                / f"sub-{tl['subject']}"
                / "eeg"
                / f"sub-{tl['subject']}_task-{tl['task']}_run-{tl['run']}_eeg.edf"
            )
        else:
            edf_path = (
                self._get_bids_path(timeline).update(suffix="eeg", extension=".edf").fpath
            )
        raw = mne.io.read_raw_edf(edf_path, verbose=False)
        # EEG uses a double banana bipolar montage
        mne.rename_channels(
            raw.info, mapping=lambda x: x.replace("FP", "Fp").replace("Z", "z")
        )
        set_bipolar_montage(raw, "standard_1020")
        return raw

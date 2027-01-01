"""Dataset loaders with strict separation between training, test, and eval labels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

CHANNELS = (
    "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8",
    "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6", "P2",
)
NUM_CHANNELS = 17
NUM_SAMPLES = 1500
SAMPLE_RATE_HZ = 500.0
ALL_SUBJECTS = ("sub-01", "sub-02", "sub-03", "sub-04", "sub-05", "sub-06")
EVAL_SUBJECTS = ("sub-01", "sub-02", "sub-03", "sub-04")
BLIND_SUBJECTS = ("sub-05", "sub-06")
TRAIN_VIDEO_IDS = np.arange(1, 1001, dtype=np.int64)
CANDIDATE_IDS = np.arange(1001, 1103, dtype=np.int64)


@dataclass(frozen=True)
class SubjectTrainData:
    subject_id: str
    eeg: NDArray[np.float32]
    video_ids: NDArray[np.int64]


@dataclass(frozen=True)
class SubjectTestData:
    subject_id: str
    eeg: NDArray[np.float32]


def load_train_subject(data_root: str | Path, subject_id: str) -> SubjectTrainData:
    path = Path(data_root) / "trn" / f"{subject_id}_trn.npz"
    with np.load(path, allow_pickle=False) as arc:
        keys = sorted(arc.files, key=lambda k: int(k))
        if not keys:
            raise ValueError(f"Empty training archive: {path}")
        video_ids = np.asarray([int(k) for k in keys], dtype=np.int64)
        eeg = np.stack([np.asarray(arc[k], dtype=np.float32) for k in keys])
    if eeg.shape[1:] != (NUM_CHANNELS, NUM_SAMPLES) or not np.isfinite(eeg).all():
        raise ValueError(f"Invalid training EEG for {subject_id}: {eeg.shape}")
    return SubjectTrainData(subject_id=subject_id, eeg=eeg, video_ids=video_ids)


def load_test_subject(data_root: str | Path, subject_id: str, expected_trials: int = 102) -> SubjectTestData:
    path = Path(data_root) / "tst" / f"{subject_id}_tst.npy"
    eeg = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if eeg.shape != (expected_trials, NUM_CHANNELS, NUM_SAMPLES) or not np.isfinite(eeg).all():
        raise ValueError(f"Invalid test EEG for {subject_id}: {eeg.shape}")
    return SubjectTestData(subject_id=subject_id, eeg=eeg)


def load_eval_labels(
    data_root: str | Path,
    subjects: tuple[str, ...] = EVAL_SUBJECTS,
) -> dict[str, NDArray[np.int64]]:
    """Load ground-truth stimulus IDs for dev evaluation subjects only."""
    out: dict[str, NDArray[np.int64]] = {}
    for sub in subjects:
        if sub in BLIND_SUBJECTS:
            raise ValueError("Withheld blind subject labels cannot be accessed")
        out[sub] = np.asarray(
            np.load(Path(data_root) / "tst_stim" / f"{sub}_tst_stim.npy", allow_pickle=False),
            dtype=np.int64,
        )
    return out

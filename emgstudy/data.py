"""Loading, windowing and hand-crafted features for the UCI 'EMG data for gestures' dataset.

Raw file format (per the UCI description): 10 columns =
time [ms], 8 EMG channels, class (0 unmarked, 1 rest, 2 fist, 3 flexion,
4 extension, 5 radial dev., 6 ulnar dev., 7 extended palm).
Files live in <data_dir>/<subject>/<series>_raw_data_*.txt (two series per subject).
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

N_CH = 8
FEATURE_GROUPS = ["rms", "mav", "wl", "zc", "ssc"]


def load_recordings(data_dir):
    recs = []
    for f in sorted(glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True)):
        subj_name = os.path.basename(os.path.dirname(f))
        m = re.match(r"(\d+)_raw", os.path.basename(f))
        if not subj_name.isdigit() or m is None:
            continue
        df = pd.read_csv(f, sep=r"\s+", header=None)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()  # drops a header row if present
        if df.shape[1] != 10:
            raise ValueError(f"{f}: expected 10 columns, got {df.shape[1]}")
        a = df.to_numpy(dtype=np.float64)
        recs.append(dict(subject=int(subj_name), series=int(m.group(1)), t=a[:, 0],
                         signal=a[:, 1:9].astype(np.float32), label=a[:, 9].astype(int), path=f))
    if not recs:
        raise FileNotFoundError(f"No '<subject>/<n>_raw*.txt' files found under {data_dir}")
    return recs


def estimate_fs(recs):
    d = np.concatenate([np.diff(r["t"]) for r in recs[:10]])
    d = d[d > 0]
    return 1000.0 / float(np.median(d))


@dataclass
class Windows:
    W: np.ndarray        # (N, T, 8) raw windows
    y: np.ndarray        # (N,) class index (0..K-1)
    subj: np.ndarray     # (N,) subject id
    series: np.ndarray   # (N,) recording series (1 or 2)
    rec: np.ndarray      # (N,) recording id
    run: np.ndarray      # (N,) id of the contiguous label run the window came from
    start: np.ndarray    # (N,) start sample inside the recording
    classes: tuple
    fs: float
    win_len: int
    step: int

    @property
    def step_sec(self):
        return self.step / self.fs

    @property
    def rest_index(self):
        return self.classes.index(1)


def make_windows(recs, classes, win_ms, step_ms, fs):
    win_len = max(8, int(round(win_ms * fs / 1000)))
    step = max(1, int(round(step_ms * fs / 1000)))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    Ws, ys, ss, se, rc, rn, st = [], [], [], [], [], [], []
    run_counter = 0
    for rec_id, r in enumerate(recs):
        lab, sig = r["label"], r["signal"]
        bounds = np.r_[0, np.flatnonzero(np.diff(lab) != 0) + 1, len(lab)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            run_counter += 1
            c = lab[a]
            if c not in cls_to_idx or b - a < win_len:
                continue  # windows never cross a label boundary
            starts = np.arange(a, b - win_len + 1, step)
            idx = starts[:, None] + np.arange(win_len)[None, :]
            Ws.append(sig[idx])
            n = len(starts)
            ys.append(np.full(n, cls_to_idx[c])); ss.append(np.full(n, r["subject"]))
            se.append(np.full(n, r["series"])); rc.append(np.full(n, rec_id))
            rn.append(np.full(n, run_counter)); st.append(starts)
    cat = np.concatenate
    return Windows(cat(Ws).astype(np.float32), cat(ys), cat(ss), cat(se), cat(rc), cat(rn), cat(st),
                   tuple(classes), fs, win_len, step)


def extract_features(W, groups=FEATURE_GROUPS, chunk=20000):
    """RMS, MAV, waveform length, zero crossings, slope-sign changes per channel."""
    out = []
    for i in range(0, len(W), chunk):
        w = W[i:i + chunk].astype(np.float32)
        d = np.diff(w, axis=1)
        thr = 0.1 * w.std(axis=1, keepdims=True)  # scale-free dead-band against noise
        f = {
            "rms": np.sqrt((w ** 2).mean(1)),
            "mav": np.abs(w).mean(1),
            "wl": np.abs(d).sum(1),
            "zc": (((w[:, :-1] * w[:, 1:]) < 0) & (np.abs(d) >= thr)).sum(1),
            "ssc": (((d[:, :-1] * d[:, 1:]) < 0) &
                    ((np.abs(d[:, :-1]) >= thr) | (np.abs(d[:, 1:]) >= thr))).sum(1),
        }
        out.append(np.concatenate([f[g] for g in groups], axis=1).astype(np.float32))
    return np.concatenate(out)


def feature_names(groups=FEATURE_GROUPS):
    return [f"{g}_ch{c}" for g in groups for c in range(N_CH)]


def select_groups(F, keep, all_groups=FEATURE_GROUPS):
    cols = [i for i, n in enumerate(feature_names(all_groups)) if n.split("_")[0] in keep]
    return F[:, cols]


class ChannelScaler:
    """Per-channel z-score for raw windows, fitted on training windows only."""

    def fit(self, W):
        self.mean = W.mean(axis=(0, 1), keepdims=True)
        self.std = W.std(axis=(0, 1), keepdims=True) + 1e-12
        return self

    def transform(self, W):
        return ((W - self.mean) / self.std).astype(np.float32)


def subject_folds(subjects, n_folds, seed):
    """Deterministic subject -> fold map (same subjects always land in the same fold)."""
    uniq = np.unique(subjects)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {s: i % n_folds for i, s in enumerate(uniq)}
    return np.array([fold_of[s] for s in subjects])


def subject_standardise(F, subj):
    """Per-subject z-score of features using that subject's own (unlabelled) windows."""
    out = np.empty_like(F)
    for s in np.unique(subj):
        m = subj == s
        out[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-9)
    return out

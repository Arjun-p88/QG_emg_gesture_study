"""False-activation analysis on out-of-fold probabilities.

"Rest" is the state where nothing should fire. A decision rule is
  1. causal moving-average of class probabilities over the last m windows (same recording), then
  2. fire the arg-max class only if its probability >= tau, otherwise output rest.
We report, as tau and m vary:
  fa_windows_per_min : rest windows classified as a gesture, per minute of rest time
  fa_events_per_min  : distinct bursts of false firing per minute of rest time (overlap-robust)
  gesture_recall     : gesture windows classified as the correct gesture
  gesture_miss       : gesture windows that ended up as 'rest' (missed)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

TAUS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SMOOTH = [1, 3, 5, 9]


def smooth_probs(P, rec, start, m):
    if m <= 1:
        return P
    order = np.lexsort((start, rec))
    Ps, recs = P[order], rec[order]
    out = np.empty_like(Ps)
    for r in np.unique(recs):
        idx = np.flatnonzero(recs == r)
        x = Ps[idx]
        cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
        n = np.arange(1, len(x) + 1)
        lo = np.maximum(0, n - m)
        out[idx] = (cs[n] - cs[lo]) / (n - lo)[:, None]
    res = np.empty_like(out)
    res[order] = out
    return res


def decide(P, tau, rest_idx):
    pred = P.argmax(1)
    return np.where(P.max(1) < tau, rest_idx, pred)


def rates(y, pred, run, rec, start, step_sec, rest_idx):
    rest = y == rest_idx
    rest_minutes = rest.sum() * step_sec / 60.0
    fire = (pred != rest_idx) & rest
    order = np.lexsort((start, rec))
    fo, ro = fire[order], run[order]
    prev = np.r_[False, fo[:-1]] & np.r_[False, ro[1:] == ro[:-1]]
    events = int((fo & ~prev).sum())
    g = ~rest
    return dict(fa_windows_per_min=float(fire.sum() / rest_minutes),
                fa_events_per_min=float(events / rest_minutes),
                gesture_recall=float(((pred == y) & g).sum() / g.sum()),
                gesture_miss=float(((pred == rest_idx) & g).sum() / g.sum()),
                rest_minutes=float(rest_minutes))


def sweep(npz_path, taus=TAUS, smooths=SMOOTH):
    d = np.load(npz_path)
    P, y, rec, run, start = d["proba"], d["y"], d["rec"], d["run"], d["start"]
    step_sec, rest_idx = float(d["step_sec"]), int(d["rest_index"])
    rows = []
    for m in smooths:
        Pm = smooth_probs(P, rec, start, m)
        for tau in taus:
            pred = decide(Pm, tau, rest_idx)
            rows.append(dict(smooth=m, tau=tau, **rates(y, pred, run, rec, start, step_sec, rest_idx)))
    return pd.DataFrame(rows)


def run_activation(out_dir):
    frames = []
    for name in ("classical", "nn"):
        df = sweep(os.path.join(out_dir, f"oof_{name}.npz"))
        df.insert(0, "model", name)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(os.path.join(out_dir, "false_activation.csv"), index=False)
    return out

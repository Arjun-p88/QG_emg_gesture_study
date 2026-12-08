import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from emgstudy.activation import decide, rates, smooth_probs  # noqa: E402
from emgstudy.data import (estimate_fs, extract_features, load_recordings, make_windows,  # noqa: E402
                           subject_folds)
from make_synthetic import make  # noqa: E402


def _data(tmp_path, n=8):
    make(str(tmp_path), n_subjects=n, seconds_per_gesture=3)
    recs = load_recordings(str(tmp_path))
    fs = estimate_fs(recs)
    return recs, fs, make_windows(recs, (1, 2, 3, 4, 5, 6), 200, 100, fs)


def test_windows_never_cross_label_boundaries(tmp_path):
    recs, fs, win = _data(tmp_path)
    for i in np.random.default_rng(0).choice(len(win.y), 200, replace=False):
        lab = recs[win.rec[i]]["label"][win.start[i]:win.start[i] + win.win_len]
        assert len(set(lab)) == 1 and lab[0] == win.classes[win.y[i]]


def test_feature_shape(tmp_path):
    _, _, win = _data(tmp_path)
    assert extract_features(win.W).shape == (len(win.y), 5 * 8)


def test_subject_folds_are_disjoint_and_deterministic(tmp_path):
    _, _, win = _data(tmp_path)
    a, b = subject_folds(win.subj, 4, 0), subject_folds(win.subj, 4, 0)
    assert (a == b).all()
    for f in range(4):
        assert not set(win.subj[a == f]) & set(win.subj[a != f])


def test_smoothing_is_causal():
    P = np.eye(3)[[0, 0, 0, 1, 1, 1]].astype(float)
    rec, start = np.zeros(6, int), np.arange(6)
    S = smooth_probs(P, rec, start, 3)
    assert np.allclose(S[0], P[0]) and np.allclose(S[:3], P[:3])   # no look-ahead
    assert np.allclose(S[3], (P[1] + P[2] + P[3]) / 3)


def test_false_activation_rates():
    y = np.array([0, 0, 0, 0, 1, 1])
    pred = np.array([0, 2, 2, 0, 1, 0])
    run = np.array([1, 1, 1, 1, 2, 2]); rec = np.zeros(6, int); start = np.arange(6)
    r = rates(y, pred, run, rec, start, step_sec=30.0, rest_idx=0)   # 4 rest windows = 2 minutes
    assert np.isclose(r["fa_windows_per_min"], 1.0) and np.isclose(r["fa_events_per_min"], 0.5)
    assert np.isclose(r["gesture_recall"], 0.5) and np.isclose(r["gesture_miss"], 0.5)
    assert (decide(np.array([[0.4, 0.3, 0.3]]), 0.5, 0) == 0).all()


def test_end_to_end_quick(tmp_path):
    import subprocess
    data, out = tmp_path / "d", tmp_path / "out"
    make(str(data), n_subjects=8, seconds_per_gesture=3)
    root = os.path.join(os.path.dirname(__file__), "..")
    subprocess.run([sys.executable, "run_all.py", "--data_dir", str(data), "--out", str(out), "--nn", "mlp",
                    "--quick", "--n_folds", "4", "--skip_experiments"], cwd=root, check=True)
    for f in ["cv_folds.csv", "cv_summary.csv", "calibration.csv", "false_activation.csv", "run_meta.json",
              "figures/fig1_cross_subject.png", "figures/fig2_calibration.png", "figures/fig3_false_activation.png"]:
        assert (out / f).exists(), f

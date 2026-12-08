#!/usr/bin/env python
"""One command reproduces every number and figure:

    python run_all.py --data_dir data/EMG_data_for_gestures-master --nn cnn

Use --quick for a fast smoke test, and --nn mlp if PyTorch is not installed (smoke tests only).
"""
import argparse
import json
import os
import platform
import random
import sys
import time

import numpy as np

from emgstudy import activation, evaluate, plots
from emgstudy.data import estimate_fs, extract_features, load_recordings, make_windows
from emgstudy.experiments import run_experiments


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--win_ms", type=int, default=200)
    ap.add_argument("--step_ms", type=int, default=100)
    ap.add_argument("--n_folds", type=int, default=6)
    ap.add_argument("--n_trials", type=int, default=8, help="tuning budget (configs) for EACH model")
    ap.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--nn", choices=["cnn", "mlp"], default="cnn")
    ap.add_argument("--cal_reps", type=int, default=3)
    ap.add_argument("--src_cap", type=int, default=20000)
    ap.add_argument("--cal_weight", type=float, default=20.0)
    ap.add_argument("--adapt_steps", type=int, default=50)
    ap.add_argument("--skip_calibration", action="store_true")
    ap.add_argument("--skip_experiments", action="store_true")
    ap.add_argument("--quick", action="store_true")
    return ap.parse_args()


def main():
    a = parse()
    random.seed(a.seed)
    np.random.seed(a.seed)
    if a.nn == "cnn":
        import torch
        torch.manual_seed(a.seed)
    cfg = dict(seed=a.seed, win_ms=a.win_ms, step_ms=a.step_ms, n_folds=a.n_folds, n_trials=a.n_trials,
               nn_kind=a.nn, cal_ks=[0, 1, 5, 10], cal_reps=a.cal_reps, src_cap=a.src_cap,
               cal_weight=a.cal_weight, adapt_steps=a.adapt_steps, calibrate=not a.skip_calibration,
               ablate_win_ms=[100, 200, 400])
    if a.quick:
        cfg.update(n_trials=2, cal_reps=1, step_ms=a.step_ms * 4, src_cap=3000, adapt_steps=10)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)

    log("loading recordings ...")
    recs = load_recordings(a.data_dir)
    fs = estimate_fs(recs)
    win = make_windows(recs, tuple(a.classes), cfg["win_ms"], cfg["step_ms"], fs)
    log(f"{len(recs)} recordings, {len(np.unique(win.subj))} subjects, fs={fs:.1f} Hz, "
        f"window={win.win_len} samples, step={win.step}, windows={len(win.y)}")
    F = extract_features(win.W)

    evaluate.run_cv(win, F, cfg, a.out, log)
    summary = evaluate.summarise(a.out)
    activation.run_activation(a.out)
    if not a.skip_experiments:
        run_experiments(win, F, recs, cfg, a.out, log)
    plots.make_all(a.out)

    meta = dict(config=cfg, fs_hz=fs, window_samples=win.win_len, step_samples=win.step,
                n_windows=int(len(win.y)), classes=list(win.classes), python=platform.python_version(),
                argv=sys.argv, seconds=time.time() - t0)
    with open(os.path.join(a.out, "run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(summary.round(4).to_string(index=False))
    log("done -> results in", a.out)


if __name__ == "__main__":
    main()

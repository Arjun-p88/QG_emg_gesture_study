"""Cheap, paired experiments for the ablation and the negative-result section.

All variants use the SAME subject folds and a fixed random-forest configuration (no per-variant
tuning), so differences come from the studied change, not from tuning luck. Deltas are paired
per fold. NOTE: because the tuning budget is deliberately held fixed here, these numbers are a
sensitivity study, not the headline results (those come from evaluate.py).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .data import (FEATURE_GROUPS, extract_features, make_windows, select_groups, subject_folds,
                   subject_standardise)

FIXED_RF = dict(n_estimators=100, max_depth=12, min_samples_leaf=3, max_features="sqrt")


def fold_accuracies(F, y, subj, n_folds, seed):
    fold_id = subject_folds(subj, n_folds, seed)
    accs = []
    for f in range(n_folds):
        tr, te = fold_id != f, fold_id == f
        assert not set(subj[tr]) & set(subj[te])
        clf = RandomForestClassifier(**FIXED_RF, n_jobs=-1, random_state=seed).fit(F[tr], y[tr])
        accs.append(float((clf.predict(F[te]) == y[te]).mean()))
    return np.array(accs)


def run_experiments(win, F_all, recs, cfg, out_dir, log=print):
    y, subj, n_folds, seed = win.y, win.subj, cfg["n_folds"], cfg["seed"]
    results = {}
    log("[experiments] reference (all features)")
    results["reference"] = fold_accuracies(F_all, y, subj, n_folds, seed)

    # ablation: remove one feature family at a time, and keep only RMS
    for g in FEATURE_GROUPS:
        keep = [x for x in FEATURE_GROUPS if x != g]
        log(f"[experiments] drop {g}")
        results[f"drop_{g}"] = fold_accuracies(select_groups(F_all, keep), y, subj, n_folds, seed)
    log("[experiments] rms only")
    results["rms_only"] = fold_accuracies(select_groups(F_all, ["rms"]), y, subj, n_folds, seed)

    # idea to test (may or may not help -- report whatever happens): per-subject standardisation
    # using each subject's own unlabelled windows (transductive at test time).
    log("[experiments] per-subject standardisation")
    results["subject_standardise"] = fold_accuracies(subject_standardise(F_all, subj), y, subj, n_folds, seed)

    # window-length ablation (re-windows the raw recordings)
    for ms in cfg["ablate_win_ms"]:
        if ms == cfg["win_ms"]:
            continue
        log(f"[experiments] window {ms} ms")
        w2 = make_windows(recs, win.classes, ms, cfg["step_ms"], win.fs)
        results[f"window_{ms}ms"] = fold_accuracies(extract_features(w2.W), w2.y, w2.subj, n_folds, seed)

    ref = results["reference"]
    rows = []
    for name, accs in results.items():
        d = accs - ref
        rows.append(dict(variant=name, acc_mean=accs.mean(), acc_std=accs.std(ddof=1),
                         delta_vs_reference=d.mean(), delta_std=d.std(ddof=1) if len(d) > 1 else 0.0,
                         folds_better=int((d > 0).sum()), folds=len(d)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "experiments.csv"), index=False)
    return df

"""Leave-subjects-out cross-validation, tuning, and per-subject calibration curves.

Leakage controls (each is asserted or documented in README):
  * folds are made of whole subjects; train/test subject sets are asserted disjoint;
  * scalers are fitted on training subjects only;
  * hyper-parameters are chosen on an inner split of TRAINING subjects only;
  * calibration windows come from series 1 of the held-out subject, evaluation windows from
    series 2, so calibration and evaluation windows never overlap in time.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .data import ChannelScaler, subject_folds
from .models import (CNN_SPACE, MLP_SPACE, RF_SPACE, CNNModel, MLPModel, RFModel, sub,
                     tune_and_fit)


def score(y_true, proba):
    pred = proba.argmax(1)
    return float((pred == y_true).mean()), float(f1_score(y_true, pred, average="macro"))


def model_registry(nn_kind, n_classes, seed):
    if nn_kind == "cnn":
        nn_make, nn_space = (lambda p: CNNModel(p, n_classes, seed)), CNN_SPACE
    else:
        nn_make, nn_space = (lambda p: MLPModel(p, n_classes, seed)), MLP_SPACE
    return {
        "classical": (lambda p: RFModel(p, n_classes, seed), RF_SPACE),
        "nn": (nn_make, nn_space),
    }


def run_cv(win, F, cfg, out_dir, log=print):
    y, subj, K = win.y, win.subj, len(win.classes)
    fold_id = subject_folds(subj, cfg["n_folds"], cfg["seed"])
    registry = model_registry(cfg["nn_kind"], K, cfg["seed"])
    oof = {m: np.zeros((len(y), K), np.float32) for m in registry}
    fold_rows, subj_rows, cal_rows, tuning = [], [], [], {}

    for fold in range(cfg["n_folds"]):
        t_fold = time.time()
        tr, te = np.flatnonzero(fold_id != fold), np.flatnonzero(fold_id == fold)
        assert not set(subj[tr]) & set(subj[te]), "subject leakage between train and test"
        fsc = StandardScaler().fit(F[tr])
        csc = ChannelScaler().fit(win.W[tr])
        Ftr, Fte = fsc.transform(F[tr]), fsc.transform(F[te])
        Wtr, Wte = csc.transform(win.W[tr]), csc.transform(win.W[te])
        ytr, yte, str_, ste = y[tr], y[te], subj[tr], subj[te]
        log(f"[fold {fold}] train subjects={len(set(str_))} test subjects={sorted(int(s) for s in set(ste))}")

        fitted = {}
        for name, (make, space) in registry.items():
            model, info = tune_and_fit(make, space, cfg["n_trials"], Wtr, Ftr, ytr, str_, cfg["seed"] + fold)
            fitted[name] = model
            tuning[f"{name}/fold{fold}"] = info
            p = model.proba(*sub(Wte, Fte, np.arange(len(te)), model.uses))
            oof[name][te] = p
            acc, f1 = score(yte, p)
            fold_rows.append(dict(model=name, fold=fold, acc=acc, macro_f1=f1, n_test=len(te)))
            for s in np.unique(ste):
                m = ste == s
                a, f = score(yte[m], p[m])
                subj_rows.append(dict(model=name, fold=fold, subject=int(s), acc=a, macro_f1=f))
            log(f"   {name}: acc={acc:.3f} macroF1={f1:.3f} (tuning {info['seconds']:.0f}s, best={info['best']})")

        if cfg["calibrate"]:
            rng = np.random.default_rng(cfg["seed"] * 1000 + fold)
            src = rng.choice(len(tr), min(cfg["src_cap"], len(tr)), replace=False)
            for s in np.unique(ste):
                loc = np.flatnonzero(ste == s)
                pool = loc[win.series[te][loc] == 1]   # calibration windows: series 1 only
                ev = loc[win.series[te][loc] == 2]     # evaluation windows: series 2 only
                if len(pool) == 0 or len(ev) == 0:
                    continue
                for name, model in fitted.items():
                    a, f = score(yte[ev], model.proba(*sub(Wte, Fte, ev, model.uses)))
                    cal_rows.append(dict(model=name, fold=fold, subject=int(s), k=0, rep=0, acc=a, macro_f1=f))
                for rep in range(cfg["cal_reps"]):
                    for k in cfg["cal_ks"]:
                        if k == 0:
                            continue
                        picks = []
                        for c in range(K):
                            cands = pool[yte[pool] == c]
                            if len(cands):
                                picks.append(rng.choice(cands, min(k, len(cands)), replace=False))
                        cal = np.concatenate(picks)
                        assert not set(win.series[te][cal]) & set(win.series[te][ev]), "calibration/eval overlap"
                        for name, model in fitted.items():
                            Wc, Fc = sub(Wte, Fte, cal, model.uses)
                            Ws, Fs = sub(Wtr, Ftr, src, model.uses)
                            am = model.adapted(Wc, Fc, yte[cal], Ws, Fs, ytr[src], cfg)
                            a, f = score(yte[ev], am.proba(*sub(Wte, Fte, ev, model.uses)))
                            cal_rows.append(dict(model=name, fold=fold, subject=int(s), k=k, rep=rep,
                                                 acc=a, macro_f1=f))
        log(f"[fold {fold}] done in {time.time() - t_fold:.0f}s")

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(os.path.join(out_dir, "cv_folds.csv"), index=False)
    pd.DataFrame(subj_rows).to_csv(os.path.join(out_dir, "cv_subjects.csv"), index=False)
    if cal_rows:
        pd.DataFrame(cal_rows).to_csv(os.path.join(out_dir, "calibration.csv"), index=False)
    with open(os.path.join(out_dir, "tuning.json"), "w") as fh:
        json.dump(tuning, fh, indent=1, default=str)
    for name in oof:
        np.savez_compressed(os.path.join(out_dir, f"oof_{name}.npz"), proba=oof[name], y=y, subj=subj,
                            series=win.series, rec=win.rec, run=win.run, start=win.start, fold=fold_id,
                            step_sec=win.step_sec, rest_index=win.rest_index)
    return oof


def bootstrap_ci(values, n=2000, seed=0):
    """95% bootstrap CI of the mean over SUBJECTS (the unit of generalisation)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(out_dir):
    folds = pd.read_csv(os.path.join(out_dir, "cv_folds.csv"))
    subs = pd.read_csv(os.path.join(out_dir, "cv_subjects.csv"))
    rows = []
    for m in folds.model.unique():
        f, s = folds[folds.model == m], subs[subs.model == m]
        lo, hi = bootstrap_ci(s.acc.values)
        rows.append(dict(model=m, acc_mean_over_folds=f.acc.mean(), acc_std_over_folds=f.acc.std(ddof=1),
                         macro_f1_mean=f.macro_f1.mean(), macro_f1_std=f.macro_f1.std(ddof=1),
                         acc_mean_over_subjects=s.acc.mean(), acc_subject_ci95_lo=lo, acc_subject_ci95_hi=hi,
                         worst_subject_acc=s.acc.min(), best_subject_acc=s.acc.max()))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "cv_summary.csv"), index=False)
    return out

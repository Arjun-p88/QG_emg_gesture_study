"""Figures for the report (all saved as PDF + PNG under <out>/figures)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {"classical": "Random forest (features)", "nn": "Neural net (raw windows)"}
COLORS = {"classical": "tab:blue", "nn": "tab:orange"}


def _save(fig, out_dir, name):
    d = os.path.join(out_dir, "figures")
    os.makedirs(d, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(d, name + ".png"), dpi=200)
    fig.savefig(os.path.join(d, name + ".pdf"))
    plt.close(fig)


def plot_cv(out_dir):
    subs = pd.read_csv(os.path.join(out_dir, "cv_subjects.csv"))
    folds = pd.read_csv(os.path.join(out_dir, "cv_folds.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, m in enumerate(["classical", "nn"]):
        f = folds[folds.model == m]
        ax[0].bar(i, f.acc.mean(), yerr=f.acc.std(ddof=1), color=COLORS[m], capsize=4, label=LABELS[m])
        ax[0].scatter(np.full(len(f), i), f.acc, color="k", s=12, zorder=3)
        ax[1].boxplot(subs[subs.model == m].acc, positions=[i], widths=0.5)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["RF", "NN"]); ax[0].set_ylabel("accuracy")
    ax[0].set_title("Leave-subjects-out: mean ± std over folds")
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["RF", "NN"]); ax[1].set_title("Per held-out subject")
    _save(fig, out_dir, "fig1_cross_subject")


def plot_calibration(out_dir):
    p = os.path.join(out_dir, "calibration.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    # average repetitions within subject first, then mean ± std across subjects
    per_subj = df.groupby(["model", "subject", "k"], as_index=False).acc.mean()
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for m in ["classical", "nn"]:
        g = per_subj[per_subj.model == m].groupby("k").acc
        mean, std = g.mean(), g.std(ddof=1)
        ax.errorbar(mean.index, mean.values, yerr=std.values, marker="o", capsize=3,
                    color=COLORS[m], label=LABELS[m])
    ax.set_xlabel("labelled windows per gesture (k)"); ax.set_ylabel("accuracy on series 2")
    ax.set_title("Personal calibration"); ax.legend(fontsize=7)
    _save(fig, out_dir, "fig2_calibration")


def plot_false_activation(out_dir):
    df = pd.read_csv(os.path.join(out_dir, "false_activation.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for a, m in zip(ax, ["classical", "nn"]):
        for s, g in df[df.model == m].groupby("smooth"):
            a.plot(g.fa_events_per_min, g.gesture_recall, marker="o", ms=3, label=f"smooth m={s}")
        a.set_title(LABELS[m]); a.set_xlabel("false-activation events per minute of rest")
    ax[0].set_ylabel("gesture recall"); ax[0].legend(fontsize=7)
    _save(fig, out_dir, "fig3_false_activation")


def make_all(out_dir):
    plot_cv(out_dir)
    plot_calibration(out_dir)
    plot_false_activation(out_dir)

"""Write a SYNTHETIC dataset in the same layout/format as the UCI EMG gesture files.

Only for smoke-testing the pipeline (it says nothing about real EMG). Usage:
    python scripts/make_synthetic.py data/synthetic --subjects 12
"""
import argparse
import os

import numpy as np


def make(out_dir, n_subjects=12, seconds_per_gesture=6, fs=200, seed=0):
    rng = np.random.default_rng(seed)
    pattern = rng.uniform(0.3, 1.5, size=(8, 8))          # class (0..7) x channel
    pattern[1] *= 0.15                                      # "rest": low amplitude
    for s in range(1, n_subjects + 1):
        gain = rng.lognormal(0, 0.4, size=8)                # subject-specific channel gains
        d = os.path.join(out_dir, f"{s:02d}")
        os.makedirs(d, exist_ok=True)
        for series in (1, 2):
            lab = [np.zeros(2 * fs, int)]
            for c in range(1, 7):
                lab += [np.full(seconds_per_gesture * fs, c), np.zeros(fs, int)]
            lab = np.concatenate(lab)
            sig = rng.normal(size=(len(lab), 8)) * pattern[lab] * gain * 1e-4
            t = np.arange(len(lab)) * (1000 // fs)
            with open(os.path.join(d, f"{series}_raw_data_00-00_01.01.16.txt"), "w") as fh:
                fh.write("time\tchannel1\tchannel2\tchannel3\tchannel4\tchannel5\tchannel6\tchannel7\tchannel8\tclass\n")
                for i in range(len(lab)):
                    fh.write(f"{t[i]}\t" + "\t".join(f"{v:.8f}" for v in sig[i]) + f"\t{lab[i]}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--subjects", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make(a.out_dir, a.subjects, seed=a.seed)
    print("wrote synthetic data to", a.out_dir)

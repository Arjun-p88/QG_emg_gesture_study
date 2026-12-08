# Cross-subject EMG gesture recognition: a small study

Dataset: UCI "EMG Data for Gestures" (Lobov et al., 2018), 8-channel Myo armband EMG, 36 subjects, two
recording series each. Question: **how well do gesture classifiers generalise to people they have never
seen, how much does a few labelled windows of personal calibration help, and how often does the system
fire when the user is at rest?**

## Reproduce everything (one command)

    ./reproduce.sh                       # install, download data, run the full study on the CNN
    # or, if the data is already in data/:
    python run_all.py --data_dir data/EMG_data_for_gestures-master --nn cnn --out results

Fast smoke test (no dataset needed, CPU only): `python scripts/make_synthetic.py /tmp/syn && python run_all.py --data_dir /tmp/syn --nn mlp --quick --n_folds 4`
Tests: `pytest tests`.
Outputs land in `results/`: `cv_summary.csv`, `cv_folds.csv`, `cv_subjects.csv`, `calibration.csv`,
`false_activation.csv`, `experiments.csv`, `tuning.json`, `run_meta.json`, `figures/*.png|pdf`.
All randomness is seeded (`--seed`). Pin PyTorch after the first run (see `requirements.txt`).

## Design (what each requirement maps to)

| Requirement | Where / how |
|---|---|
| 1. Cross-subject evaluation | `evaluate.run_cv`: 6 folds made of whole subjects (`data.subject_folds`); train/test subject sets are **asserted disjoint**. Report mean ± std over folds, per-subject accuracy, and a 95% bootstrap CI over subjects. |
| 2. Two fairly compared models | Random forest on RMS/MAV/waveform-length/zero-crossing/slope-sign-change features vs a small 1D CNN on raw windows. Both get the **same tuning budget**: `--n_trials 8` random-search configs, scored on one inner subject-grouped split of the *training* subjects only, then refit on all training subjects. Budget and wall time are in `tuning.json`. |
| 3. Calibration curve | For each held-out subject, k ∈ {0,1,5,10} labelled windows per gesture are drawn from **series 1**; accuracy is measured on **series 2**, so calibration and test windows never overlap in time. Same calibration windows for both models; 3 random draws per k. RF: refit on a source subset plus the k windows (weight 20). CNN: fine-tune the last layer only (BatchNorm frozen) on the k windows plus source windows. |
| 4. False activations | `activation.py` on out-of-fold probabilities. Rest = class 1. Rule: causal moving average over m windows, then fire only if max-prob ≥ τ. Reports rest windows/min, *events*/min (bursts), gesture recall and miss rate over a τ × m grid. |
| 5. Ablation + negative result | `experiments.py`: drop each feature family, RMS-only, window length 100/200/400 ms, and per-subject standardisation, all with the same folds and a fixed RF config (paired deltas per fold). |

## Decisions you should be able to defend on the call

- Windows are 200 ms with 100 ms step and never cross a label boundary. Overlapping windows are fine for
  training because train and test are different people, but they inflate *window* counts, so false
  activations are also reported as *events* per minute.
- Classes 1–6 are used (all 36 subjects performed them); class 7 and the unmarked class 0 are excluded.
- Scalers are fitted on training subjects only. Features are computed per window (no cross-window leakage).
- `subject_standardise` uses the test subject's own *unlabelled* windows, so it is a transductive
  assumption; say so if you report it.

## Known limitations (state them in the report)

- **The CNN code has not been executed by the author of this scaffold:** the sandbox it was written in
  could not install PyTorch. Everything else (data, features, folds, RF, calibration, false-activation,
  experiments, plots) was run end-to-end and unit-tested on *synthetic* data only. Expect to fix small
  issues the first time you run `--nn cnn`, and **no number in this repo comes from real data yet**.
- Synthetic-data results are meaningless scientifically; they only prove the pipeline runs.
- The tuning budget is small (8 configs); calibration for the CNN updates only the last layer, which may
  understate what full fine-tuning could do. Both are worth discussing.
- The ablation study fixes the RF config instead of re-tuning each variant; window-length variants also
  change the set of test windows slightly.
- UCI recordings are healthy subjects with static gestures; transfer to patients with paralysis is untested.

## Your checklist before submitting

1. Run on the real data; read the fold/subject printout; open every figure.
2. Decide what your **negative result** is from the actual `experiments.csv` (if every idea helped, try
   another and report honestly what did not work and why you think so).
3. Write the report in Springer LNCS format on Overleaf. The PDF says "4-page report" in the table but
   "at most 8 pages" in the deliverables: confirm with Manthan which limit applies.
4. Fill in `APPENDIX_AI_DISCLOSURE.md` truthfully, then paste the signed declaration in your email.

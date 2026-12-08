# Cross-Subject EMG Gesture Recognition: Calibration and False Activations

**Author:** Arjun Pawar (LTCOE)  
**Repository:** https://github.com/Arjun-p88/QG_emg_gesture_study

Dataset: UCI "EMG Data for Gestures" (Lobov et al., 2018), 8-channel Myo armband EMG, 36 subjects, two recording series each. Question: **how well do gesture classifiers generalise to people they have never seen, how much does a few labelled windows of personal calibration help, and how often does the system fire when the user is at rest?**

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
| 1. Cross-subject evaluation | `evaluate.run_cv`: 6 folds made of whole subjects (`data.subject_folds`, seed 0); train/test subject sets are **asserted disjoint**. Uses classes 1–6 (rest plus five gestures; class 0 unmarked and class 7 excluded) with 200 ms windows and 100 ms step that never cross a label boundary. Scalers are fitted on training subjects only. Reports mean ± std over folds, Macro-F1, per-subject accuracy, and a 95% bootstrap CI over subjects. |
| 2. Two fairly compared models | Random forest on per-window RMS, MAV, waveform length, zero crossings, and slope-sign changes vs. a small 1D CNN on raw windows. Both get the **same tuning budget**: 4 random-search configurations each, scored on one inner subject-grouped split of the *training* subjects only, then refit on all training subjects. Budget and wall time are in `tuning.json`. |
| 3. Calibration curve | For each held-out subject, $k \in \{0, 1, 5, 10\}$ labelled windows per gesture are drawn from **series 1**; accuracy is measured on **series 2**, so calibration and test windows never overlap in time. Same calibration windows for both models; 2 random draws per $k$. RF: refit on a source subset plus the $k$ windows (weight 20). CNN: fine-tune the last layer only (BatchNorm frozen) on the $k$ windows plus source windows. |
| 4. False activations | `activation.py` on out-of-fold probabilities. Rest = class 1. Rule: causal moving average over the last $m$ windows of a recording, then fire the arg-max class only if its probability is at least $\tau$ (otherwise rest). Reports rest windows wrongly fired per minute ($FA/\text{min}$), bursts (*events*/min), gesture recall, and miss rate over a $\tau \times m$ grid. |
| 5. Ablation + negative result | `experiments.py`: drop each feature family (RMS, MAV, waveform length, zero crossings, slope-sign changes), RMS-only, window length 100/200/400 ms, and per-subject standardisation, all with the same 6 folds and a fixed, untuned RF config (paired deltas per fold). |

## Results summary

* **Cross-subject generalisation (Table 1):** Random forest achieves $0.822 \pm 0.055$ accuracy ($0.823 \pm 0.056$ Macro-F1, 95% subject CI $[0.771, 0.864]$, worst/best subject $0.337 / 0.998$) and the 1D CNN achieves $0.809 \pm 0.056$ accuracy ($0.808 \pm 0.056$ Macro-F1, 95% subject CI $[0.753, 0.856]$, worst/best subject $0.244 / 0.993$). Confidence intervals overlap almost completely, while per-subject accuracy spans roughly 24% to 99%.
* **Personal calibration (Table 2):** Raising $k$ from $0$ to $10$ improves mean accuracy on series 2 by ~6–7 points for both models—from $0.817 \pm 0.151$ to $0.883 \pm 0.085$ for RF and from $0.803 \pm 0.167$ to $0.871 \pm 0.128$ for the 1D CNN (where gains flatten after $k=5$ with only the last layer updated).
* **False activations at rest (Table 3):** Without smoothing ($m=1$), raising $\tau$ from $0.0$ to $0.7$ reduces $FA/\text{min}$ from $25.5$ to $3.9$ (recall $0.792 \rightarrow 0.539$) for RF and from $7.9$ to $1.3$ (recall $0.770 \rightarrow 0.610$) for the 1D CNN; at $\tau=0.9$, $FA/\text{min}$ drops to $0.0$ (RF, recall $0.247$) and $0.3$ (CNN, recall $0.404$). Longer causal moving averages ($m > 1$) increased false activations (e.g., RF at $\tau=0$: $25.5/\text{min}$ for $m=1$ vs. $83.8/\text{min}$ for $m=9$).
* **Ablations & negative result (Table 4):** Against the fixed RF reference ($0.827$), removing any single feature family or using RMS alone ($0.825$, $-0.002$) changed accuracy by less than $0.007$ (within fold-to-fold noise), indicating strong redundancy across time-domain features. A $100\text{ ms}$ window hurt in all folds ($0.809$, $-0.018$, $0/6$ folds better), a $400\text{ ms}$ window gave $0.831$ ($+0.004$, $4/6$ better), and per-subject standardisation improved all six folds ($0.879$, $+0.053$, $6/6$ better; transductive using unlabelled windows of the held-out subject).

## Limitations

* The tuning budget is small (4 configurations per model), so both models are likely under-tuned.
* CNN calibration updates only the final layer; full fine-tuning was not tested.
* Total rest duration is only $3.8\text{ minutes}$ ($1$ wrong window $= 0.26/\text{min}$), making false-activation rate estimates coarse.
* Recordings come from healthy subjects performing static gestures; transfer to patients with paralysis is untested.
```[cite: 14, 15, 16, 17, 18]

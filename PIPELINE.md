# PIPELINE — Project 1 Sleep Staging from EEG

## Overview

Single-channel EEG (Fpz-Cz) → 30-sec epochs → 15 features → 45 context features → Random Forest → Staging + Architecture + Health Flags

## Step-by-step

### Step 0 — Setup
- Google Colab, mount Drive
- Install: `mne`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pandas`
- Data folders:
  - `PhD_Projects/Project1_Sleep/data_SC/`
  - `PhD_Projects/Project1_Sleep/data_ST/`

### Step 1 — Load one subject (SC example)
- `mne.io.read_raw_edf(SC40xxE0-PSG.edf)`
- `mne.read_annotations(SC40xxEC-Hypnogram.edf)`
- Print annotations, check first 5

### Step 2 — Crop to hypnogram period
- `start = annot.onset[0]`
- `end = annot.onset[-1] + annot.duration[-1]`
- `raw.crop(tmin=start, tmax=end)`

### Step 3 — Preprocess
- `raw.pick(['EEG Fpz-Cz'])`
- `raw.filter(0.5, 30, fir_design='firwin')`
- `raw.resample(50)`

### Step 4 — Epoch into 30-sec blocks
- `mne.make_fixed_length_epochs(raw, duration=30)`
- `data = epochs.get_data()` → shape (n_epochs, 1, 1500)

### Step 5 — Label by MIDPOINT TIME (CRITICAL FIX for ST)
- DO NOT expand labels by count. ST hypnogram blocks are longer than 30 sec and count expansion drifts.
- For each epoch:
  - `epoch_times = (epochs.events[:,0] - raw.first_samp) / sfreq`
  - `mid = t + 15.0`
  - Find annotation where `onset <= mid < end`
  - Map: W=0, 1=1, 2=2, 3=3, 4=3, R=4, M=-1
- Verify: N3 Delta power > Wake Delta power, N3 amplitude > Wake amplitude

### Step 6 — Clean + Crop to sleep
- Drop labels == -1 (Movement / Unknown)
- Find first non-Wake to last non-Wake, crop to that sleep period
- Print counts: Wake, N1, N2, N3, REM

### Step 7 — Feature extraction (15 base features per epoch)
For each epoch, compute:
1. Delta power (0.5–4 Hz)
2. Theta power (4–8 Hz)
3. Alpha power (8–13 Hz)
4. Sigma power (13–16 Hz)
5. Beta power (16–30 Hz)
6. Spectral Entropy
7. Zero-Crossing Rate
8. Activity (variance)
9. Mobility
10. Complexity
11. Delta / Theta
12. Theta / Alpha
13. Delta / Beta
14. Delta - Theta
15. Wake/Sleep ratio proxy

Use Welch PSD (`scipy.signal.welch`, fs=50, nperseg=256).

### Step 8 — Per-subject normalisation
- Percentile normalisation per night (per subject), not global
- This reduces inter-subject gain differences

### Step 9 — Context (45 features)
- For epoch i: `[features(i-1), features(i), features(i+1)]`
- First / last epoch: pad with current epoch
- Final shape: (n_epochs, 45)

### Step 10 — Train / Validate
- **Binary:** Filter to Wake (0) + N3 (3) only
- **5-class:** Keep all 0,1,2,3,4
- Model: `RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)`
- Validation: `GroupKFold(n_splits=5)` grouped by subject — test on unseen nights
- Metrics: Accuracy per fold, mean ± std, confusion matrix, classification report
- Save Out-of-Fold predictions for architecture: `y_pred_ST_only_OOF.npy`

### Step 11 — Cross-dataset test (Domain Shift)
- Train on SC (45 features), test on ST (45 features) WITHOUT re-training
- Expect low accuracy (9.8% Binary) if domain shift exists
- Verify labels are correct via Delta power check before concluding domain shift

### Step 12 — Architecture
- Input: `y_true` + `y_pred_OOF` + `groups`
- Per subject compute:
  - TIB = total epochs × 0.5 min
  - TST = non-Wake epochs × 0.5 min
  - Efficiency = TST / TIB × 100
  - SOL = first non-Wake index × 0.5 min
  - WASO = Wake epochs after first sleep × 0.5 min
  - N1%, N2%, N3%, REM% = stage count / TST × 100
- Output: `architecture_ST_OOF.csv`
- MAE: Mean |Expert − Pred| per metric
- Plots: `n3_comparison.png`, `rem_comparison.png`, `efficiency_comparison.png`

### Step 13 — Health Flags (Rule-based, not diagnosis)
- Low N3% (<10% of TST) → Possible deep-sleep deficit, flag for review
- Low REM% (<15%) → Possible REM deficit
- Low Efficiency (<85%) → Possible insomnia / fragmentation
- High WASO (>30 min) → Fragmented sleep
- These are screening flags, not diagnoses. Always need clinician review.

## Common pitfalls

1. **ST label drift:** Never expand ST labels by count. Use midpoint-time alignment.
2. **First-samp offset:** Use `(events - raw.first_samp) / sfreq`, not `events / sfreq`.
3. **Wrong predictions file:** Do NOT use SC-model predictions for ST architecture. Use ST-only OOF predictions.
4. **Binary vs 5-class:** Binary model (Wake+N3 only) and 5-class model are different models. Binary accuracy from 5-class predictions will be lower (48.6%) because 5-class confuses N3 with N2. Report them separately.
5. **Large files on GitHub:** Do NOT upload .edf, .npy, .pkl. Keep them in Drive only.

## Final numbers (for reference)

- SC Binary: 70.95%, SC 5-class: 30.7%
- ST Binary: 94.9% ± 7.9%, ST 5-class: 73.6% ± 6.3%
- SC → ST cross-dataset: 9.8% Binary, 8.2% 5-class — Domain shift
- Architecture MAE: Efficiency 2.78%, REM 2.08%, N1 3.90%, N3 14.02%, N2 17.60%

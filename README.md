# Project 1 — Sleep Staging and Sleep Architecture Analysis from EEG

## What this project does

Built an EEG-based sleep staging and architecture analysis pipeline on open Sleep-EDF data.
It takes single-channel EEG (Fpz-Cz), classifies every 30-second epoch into Wake / N1 / N2 / N3 / REM,
then computes full-night sleep architecture (sleep efficiency, WASO, stage percentages) and health flags.

This can help clinicians detect sleep disorders, track deep sleep and REM deficits linked to memory,
mood and dementia risk, and monitor treatment without manual scoring of full-night recordings.

## Data

Open data only. No proprietary data used.

- **Sleep-EDF SC (Cassette):** Short daytime naps, 18 subjects, 2463 epochs
  - Files: `SC40xxE0-PSG.edf` + `SC40xxEC-Hypnogram.edf`
- **Sleep-EDF ST (Telemetry):** Full nights, 5 subjects, 4577 epochs
  - Files: `ST7xxxJ0-PSG.edf` + `ST7xxxJC-Hypnogram.edf`
  - Subjects: ST7022J, ST7042J, ST7052J, ST7062J, ST7072J

Channel used: `EEG Fpz-Cz` only. Filter 0.5–30 Hz, resampled to 50 Hz.

## Method

1. Read PSG + Hypnogram with MNE
2. Crop to hypnogram period
3. Filter 0.5–30 Hz, resample to 50 Hz
4. Split into fixed 30-second epochs
5. **Label by midpoint time** — for each epoch, find the annotation covering its midpoint (t + 15 sec). Do NOT expand labels by count, ST annotations cause drift.
6. Drop Movement / Unknown, crop to sleep period (first non-Wake to last non-Wake)
7. Extract 15 base features per epoch: Delta, Theta, Alpha, Sigma, Beta power, Entropy, Zero-Crossing Rate, Activity, Mobility, Complexity, Delta/Theta, Theta/Alpha, Delta/Beta, Delta-Theta, Wake/Sleep ratio
8. Per-subject normalisation (percentile, per night)
9. Context: Previous + Current + Next epoch = 45 features
10. Random Forest (200 trees, max_depth=8)
11. Group Cross-Validation — test on unseen subjects / unseen nights, never seen epochs

See `PIPELINE.md` and `pipeline.txt` for exact step-by-step.

## Results

### Within-Dataset Evaluation (Group CV — Unseen Nights)

**Sleep-EDF SC (short nights, 2463 epochs)**
- Binary Wake vs N3: 70.95%
- 5-class (W, N1, N2, N3, REM): 30.7%
- Limitation: Short daytime naps, Wake-dominated, limited N2/N3/REM examples.

**Sleep-EDF ST (full nights, 4577 epochs)**
- Binary Wake vs N3: **94.9% ± 7.9%**
  - Folds: 79.5% (ST7022), 95.7% (ST7052), 100% (ST7072), 99.3% (ST7042), 100% (ST7062)
- 5-class: **73.6% ± 6.3%**
  - Folds: 85.8%, 67.1%, 72.6%, 71.3%, 69.0%
- Full nights provide balanced examples across all stages, enabling strong learning.

### Sleep Architecture — ST (Expert vs Predicted, Out-of-Fold 5-class model)

File: `architecture_ST_OOF.csv`

| Subject | Expert TST | Pred TST | Expert Eff% | Pred Eff% | Expert N3% | Pred N3% | Expert REM% | Pred REM% |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ST7022J | 435.0 | 447.0 | 96.3 | 99.0 | 32.6 | 13.9 | 18.3 | 20.7 |
| ST7042J | 510.0 | 517.0 | 97.4 | 98.8 | 12.0 | 17.6 | 21.2 | 24.8 |
| ST7052J | 461.5 | 483.5 | 92.2 | 96.6 | 19.5 | 9.5 | 24.5 | 21.4 |
| ST7062J | 450.0 | 445.5 | 98.8 | 97.8 | 2.9 | 21.1 | 27.3 | 26.2 |
| ST7072J | 337.0 | 353.0 | 94.3 | 98.7 | 23.7 | 6.1 | 16.6 | 16.4 |

Mean Absolute Error:
- Sleep Efficiency: **2.78%** — Excellent
- REM%: **2.08%** — Excellent
- N1%: **3.90%** — Good
- N3%: **14.02%** — Moderate, N2/N3 boundary
- N2%: **17.60%** — Moderate, N2/N3 boundary

### Cross-Dataset Evaluation — Domain Shift Finding (Key Result)

**Model trained on SC, tested on ST without re-training:**
- Binary Wake vs N3: 9.8%
- 5-class: 8.2%

Signal alignment was verified correct (N3 Delta power 0.762 > Wake Delta 0.469, N3 amplitude > Wake amplitude), so failure is not due to label error.

**Interpretation:** Severe domain shift between Cassette and Telemetry recording setups (different amplifiers, gains, sensor characteristics). Pipeline generalises within a recording setup (94.9%), but does not generalise across setups without domain adaptation (per-device calibration, amplitude normalisation, domain-invariant features).

**Implication for real deployment:** Sleep staging models must be calibrated per device / per hospital, or trained with domain-adversarial methods. This is a key direction for future PhD work.

### N2 / N3 Confusion — Honest Limitation

N2 vs N3 boundary is defined clinically by >20% Delta occupancy in a 30-sec epoch. Spectral features over/under-call near this threshold. Confusion matrix shows N3 splits between N3 (405) and N2 (367). This matches inter-rater disagreement reported in literature for N2/N3. Binary Wake vs N3 remains strong (94.9%) because it removes the N2/N3 boundary.

## Hypothesis

Deep sleep (N3) and REM have distinct EEG signatures (high Delta power + high amplitude for N3, low amplitude + eye movements for REM) that can be learned from single-channel EEG, and a model trained on one recording setup will show domain shift on a different setup.

## Research Gap

Most sleep staging work reports accuracy on one dataset. Few test cross-device generalisation or report architecture error. This project tests both, and documents domain shift as a deployment problem.

## Impact

- Reduces manual scoring burden for full-night recordings
- Tracks deep sleep and REM deficits linked to memory, mood, dementia risk
- Enables low-cost single-channel screening outside sleep labs
- Highlights calibration need before hospital deployment

## Limitations

- Single channel only (Fpz-Cz), no EOG / EMG, so REM and N1 are harder
- ST has only 5 full nights — small sample, high variance on ST7022
- N2/N3 boundary confusion (MAE 14-17%)
- No domain adaptation yet — cross-device failure remains
- No clinical validation on patient data

## Files in this repo

- `README.md` — This file
- `PIPELINE.md` — Detailed pipeline with code pointers
- `pipeline.txt` — Arrowed pipeline, one line per step
- `code/` — Colab notebooks / Python scripts
- `results/architecture_ST_OOF.csv` — Expert vs Predicted architecture, 5 ST nights
- `results/n3_comparison.png`, `rem_comparison.png`, `efficiency_comparison.png` — Architecture plots

## Reproduce

1. Download Sleep-EDF SC + ST from PhysioNet
2. Run notebooks in `code/` in order
3. Group CV must split by subject, never by epoch

## Tools

Python, MNE, NumPy, SciPy, scikit-learn, Matplotlib, Google Colab

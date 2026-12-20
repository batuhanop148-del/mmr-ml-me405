# Second independent pre-test audit (ME 405 MMR project)
Date: 2026-12-15. Scope: preregistration.md (line by line), scripts/, processed/, report draft, first audit.
Exp2 rule followed: only the HDF5 structure of Exp2 was read: `data` (250, 3, 18312) float32 and `sequence/{baseFrequency,decimation}`, with no attributes and no time or level metadata. No Exp2 signal values were used.
All audit scripts and outputs are in /home/claude/audit2/ (b1..b7 *.py, cv_preds.npz, s2_sim.csv, exp2like_sim.csv, importance_rerun.csv, rebuild.log). No existing file was modified.

Labels used below:
- **VERIFIED**: checked with code or numbers.
- **CONCERN**: based on reasoning only.

"Exp2-like simulation" means simulated windows or records only. Their parameters are φ 7.6–28.8° and a sensitivity gain of about 4× Exp1. The gain comes from the amplitude/φ ratio in report Table 1, which was already disclosed. The noise is the Exp1 realistic noise model.

---------------------------------------------------------------------
## CRITICAL

### K1. The simulator predicts a true Exp2 gain about 10× smaller than δ. The pre-registered prediction rests on the Exp1 SNR, which Exp2 does not have. [VERIFIED in simulation]
- Script: b4_exp2like.py, output exp2like_sim.csv. It uses the final models trained on ds_sim_foldfinal_*, exact labels and 16 ms windows (400 windows per condition).

  | condition | comparator | ML_real | ML_white | gain (comp − ML) |
  |---|---|---|---|---|
  | gain 1 (Exp1 SNR), Exp2 φ | 0.0377 | 0.0348 | 0.0391 | 0.003 |
  | **gain 4 (Exp2 SNR)** | **0.0111** | **0.0097** | 0.0112 | **0.0014** |
  | gain 4 + 800 Hz tone at 0.3 % of resonance | 0.0132 | 0.0125 | 0.0124 | 0.0007 |
  | gain 4 + 800 Hz tone at 1 % | 0.0249 | 0.0241 | 0.0245 | 0.0008 |
  | gain 4 + 800 Hz tone at 3 % | 0.0660 | 0.0648 | 0.0653 | 0.0012 |

- At Exp2 SNR the comparator's own median error (0.011 Hz) is already **below δ = 0.02 Hz**. So even a perfect estimator could not give d > δ. H1 and H2 are therefore not just "expected to be rejected" (section C). They are essentially **unrejectable by construction**.
- The power analysis (0.6 %) assumes the Exp1 effect of 0.019 Hz. The physics of the simulator predicts about 0.001–0.002 Hz. With realistic white versus real-noise training, the H2 effect is about 0.
- Mechanism: the CV gain comes almost entirely from `d_mains` (re-verified: permutation +0.0197 Hz; without the frequency-difference features only 26 % of the gain remains). `d_mains` models only the 650/750/850/950 Hz harmonics. Two things weaken it on Exp2:
  - At Exp2 SNR their pull is about 4× smaller.
  - The interferer known to be strong in Exp2 (800 Hz, only 3–14 Hz from the resonance) is not among the modelled harmonics.
  - In the table above, the ML gain does not grow with the 800 Hz tone.
- Consequence: run as locked, the one-shot test is a foregone "not supported". It also cannot tell "ML does not help" apart from "ML helps by less than the label resolution".
- Fix (decide **before** the run; all of these use simulation or Exp1 only):
  1. **Pre-register three outcomes instead of two.** Use a two-sided 95 % HL interval [L, U] for d:
     - *supported*: L > δ
     - *improvement smaller than δ shown*: U < δ
     - *inconclusive*: otherwise.
     The current protocol reports only the lower bound, so a non-rejection carries no information. Cost: 10 min.
  2. Add a pre-registered **secondary direction test at δ = 0**, made robust to the labels as in K2. This test is informative. Exp1 power at δ = 0 was 100 %, although at Exp2 SNR it will also be lower. Cost: 5 min.
  3. Update section C with this Exp2-SNR simulation as the a-priori prediction, and add the Exp2-matched simulated test as a pre-registered secondary outcome (see I5). Cost: about 15 min.

### K2. δ is in units of label shift, but d does not respond 1:1 to a label shift. The threshold logic is miscalibrated in both directions. [VERIFIED on Exp1 CV; reasoning for the general case]
- What a common label error ε does to d:
  - It changes each method's per-recording median |error| by at most |ε|. So d can change by anywhere from 0 up to **2|ε|**: 2|ε| when the two methods have opposite signed biases larger than ε.
  - When the errors are much larger than ε (Exp1), the change in d is much smaller than ε and mostly *reduces* d (attenuation).
- Exp1 CV (b2_delta.py), H1 at 16 ms:
  - A constant label shift of +0.02 Hz changes the level d by −0.004 to −0.011 Hz, and a shift of +0.04 by up to −0.016 Hz.
  - Applying the actual constrained−free shifts changes d by at most 0.007 Hz.
  - So on Exp1, δ = s₂ is over-conservative, by about 2–5×.
- At Exp2 SNR the errors (≈0.01 Hz) become *smaller* than the label shift, and the factor moves toward 1–2. The relative signed bias of the two methods then decides the outcome:
  - On Exp1 the ML has a signed median bias of +0.017 to +0.025 Hz at levels 1, 2 and 4, while the comparator's is +0.002 to +0.006 Hz.
  - A label error of the same sign as that bias favours the ML.
- s₂ also does not measure the label errors that matter most in Exp2. Both the free and the constrained fit share the constant-f_nat model and the 800 Hz contamination, so their common bias cancels in s₂. In b3_s2sim.py (simulated 0.3 s records at 10° and 29°), an 800 Hz tone at 1 / 3 / 10 % of the resonance biases the *free-fit labels* by −0.007 / −0.02 / −0.065 Hz (median) and up to 0.36 Hz in single windows. s₂ is blind to this.
- Fix: replace or augment the "δ = label shift" logic with a **direct label-robustness check**. Compute d with the free-fit labels *and* with the constrained-fit labels (already produced in step 2), and claim a result only if the decision is the same under both label sets. Keep δ as a declared practical-relevance threshold, not as "label resolution". Cost: about 20 min of code, no extra fits.

---------------------------------------------------------------------
## IMPORTANT

### I1. s₂ is likely to be large, and its definition has holes [VERIFIED in simulation / CONCERN]
- **Mean of f_nat over 250 fits** (B2): a single fit at the f_nat bound (th0/4 or 4·th0) or a degenerate fit would corrupt the mean. Use the median. Cost: 1 min.
- **Expected size.**
  - Simulated 0.3 s records give a median label shift of about **0.024 Hz per Hz of f_nat offset**, almost independent of φ (10–29°); see s2_sim.csv.
  - On real Exp1 the ratio was 0.092 (regression over 50 recordings).
  - Extrapolating the Exp1 f_nat–φ trend (−11.3 Hz/rad², or −0.065 Hz/deg) to Exp2's 7.6–28.8° gives a level spread of f_nat of 1.4–2.7 Hz. That is ±0.7–1.3 Hz around the mean.
  - Expected s₂ is therefore about **0.02–0.12 Hz**. The upper end is more than 10× the comparator error predicted at Exp2 SNR (K1).
- **Length dependence is undefined.** B2 says "δ computed separately for each window length (s₂ for that length)", but step 2 defines s₂ only for 16 ms windows. The Exp1 value 0.020 also used a 4 ms hop (label_sensitivity.py:27), not the 10 ms hop of B2, so "the same definition" is not literally true. Define the windows for 20–50 ms, or use the 16 ms s₂ for all lengths. Cost: 2 min.

### I2. The exclusion rule misses degenerate label fits, and the first review's bound criterion was dropped without a reason [VERIFIED in simulation]
- In b3 (simulated record, φ = 10°, 800 Hz tone at 10 %), `fit_record` returned `success=True`, φ_max = 0.0003° (the lower bound), and f_nat −1.1 Hz, with label errors up to 0.36 Hz. The ch0 residual criterion of step 8 would not necessarily catch this.
- The first audit (I5) recommended excluding fits at parameter bounds. B8 does not contain this, and A2 does not say why.
- Fix:
  - Add to the sensitivity rule: φ_max < 2°, any parameter at a bound, or f_nat outside 790–830 Hz.
  - Define what happens if a fit raises an exception (primary: the recording is missing; report it).
  - Pre-register a label-only sanity plot before any estimator runs: f_nat, φ_max and D against the recording index, with blocks of 10 expected to be monotone in φ. This also checks the `r // 10` level assignment, which the HDF5 metadata cannot confirm.
  - Cost: 15 min.

### I3. H2 compares a tuned model with an untuned one [VERIFIED]
- Hyperparameters were selected on cv_realistic, and the white model reuses them. On cv_white the best configuration is RF (min_leaf 20) with 0.0984 Hz. The configuration used scores 0.1010 Hz.
- On Exp1 this asymmetry adds about 0.0026 Hz (≈12 %) to the H2 effect: 0.0226 vs 0.0200 Hz.
- Fix: either
  - select the white model by the same rule on cv_white (RF leaf 20) and disclose it as a pre-test change, or
  - keep the current choice and state the asymmetry in the report.
- Also report both gains relative to the comparator. The white-trained model is *worse than the comparator itself* on Exp1 (0.101 vs 0.096), so part of the "H2 effect" is harm done by the white model, not help from realistic noise. Cost: 5–15 min.

### I4. "400 iterations" is wrong: early stopping was active [VERIFIED]
- `HistGradientBoostingRegressor` defaults to `early_stopping='auto'`, which switches on for n > 10 000. The training sets have 12 000 rows.
- The effect:
  - 10 % of the training windows are held out internally.
  - CV folds stopped at 124–400 iterations.
  - The final models stop at **145** (realistic) and **136** (white) iterations.
- It is deterministic (refit difference 0.0), but preregistration A2 ("400 iterations") and the report are inaccurate. A different sklearn version could change the default.
- Fix:
  - State "max 400 iterations, sklearn default early stopping (10 % internal validation split, random_state 0)".
  - Pin sklearn 1.9.1, scipy 1.18.1 and numpy 2.5.3 in the preregistration.
  - Cost: 5 min.

### I5. The final-run code is neither written nor locked [VERIFIED by inspection]
- Section D hashes the library modules but not the scripts that will produce the result:
  - Exp2 label fits
  - the s₂ computation
  - window cutting
  - running the estimators
  - the tests.
  build_datasets.py, label_sensitivity.py and power_analysis.py are not hashed either. So the analysis code will be written *after* locking, which leaves room for forking paths.
- The "simulated test set" secondary outcome does not specify its parameter ranges. If it uses the training RANGES it is an in-distribution check. It also has no defined statistic (with thousands of windows, any difference is "significant").
- Fix:
  - Write one `run_exp2.py`.
  - Dry-run it end to end on Exp1, pointed at the Exp1 file, and check that it reproduces the CV numbers.
  - Hash it in section D.
  - Specify the simulated test (ranges: training ranges and an Exp2-matched variant; statistic: descriptive medians).
  - Cost: about 1–2 h. This is the most valuable remaining safeguard.

### I6. The hypotheses in the Introduction do not match the decision rule [VERIFIED, tex:57–59]
- The text says H1 = "significantly lower" and H2 = "will decrease". The test is d > δ.
- Restate both hypotheses with δ, or the conclusion will contradict the stated hypothesis. Cost: 5 min.

### I7. The Wilcoxon estimand is the pseudo-median, not "d" [VERIFIED]
- With right-skewed level differences, as on Exp1 (0.0045, 0.0049, 0.0186, 0.023, 0.038), and the *median* exactly equal to δ, the test rejected in **19 %** of 4000 simulated cases, not 5 %.
- Write H0 in terms of the Hodges–Lehmann pseudo-median. Cost: 2 min.

---------------------------------------------------------------------
## MINOR

- **M1** [CONCERN] Exp2 levels are consecutive, with excitation set from the previous frame's estimate and a possible thermal drift. Adjacent levels are likely correlated and d likely trends with amplitude, so the effective n is below 25 and the inference is anti-conservative. Mention it as a limitation.
- **M2** [VERIFIED] Covariate shift, Exp1 real vs sim (16 ms):
  - every Exp1 window lies inside the sim 0.5–99.5 % range for all features
  - but a domain classifier separates them with AUC 0.997 (top single features: amp_ratio_1 0.93, f_nlls 0.86)
  - only about 0.5 % of the sim windows look Exp1-like
  - the real |correction| median is 0.084 Hz vs 0.052 Hz in sim.
  So the CV gain is learned from a sparse part of the simulated distribution. Exp2-like windows at gain 4: about 5 % have `rel_resid` outside the training 0.5–99.5 % range, and no other feature is out of range.
- **M3** [VERIFIED] At 50 ms, Exp2-like simulation gives a comparator signed bias of −0.019 Hz (window-average vs centre-frequency definition), which the ML removes (0.019 → 0.003 Hz). An Exp2 ML "win" at 33–50 ms is mostly this definitional correction. Discussion item (v) says "up to 0.05 Hz"; it is fine but should cite this number.
- **M4** Primary H1 and H2 are each tested at α = 0.05 with no correction across the two. This is acceptable if stated.
- **M5** Report tex:195 repeats a sentence ("…not independent. repetitions of a level are not independent.").
- **M6** Model search history: 24 configurations × 2 comparators (RF chosen first, GBM after the comparator change), plus features designed after looking at Exp1 residuals of all levels. The CV gain is mildly optimistic. A2 discloses most of this; add the configuration count.
- **M7** The white noise matches the *total* 600–2000 Hz variance, so its PSD near 810 Hz differs from the realistic broadband level. H2 therefore mixes "spectral shape" with "in-band SNR". One sentence is enough.
- **M8** `wilcoxon` p is not strictly monotone in the shift: one violation of 9e-6 at p ≈ 1 when a zero appears. Harmless for the bisection.

---------------------------------------------------------------------
## Checked and found OK
- SHA-256 of all 14 locked files match (including Exp2_MMRS.h5).
- **Determinism:** ds_sim_foldfinal_realistic.npz rebuilt from the locked code is **bit-identical** (features and labels: max diff 0). Repeated GBM fits are identical.
- **GBM CV reproduced exactly:** comparator 0.0963, ML 0.0784, white 0.1010 Hz at 16 ms; 50 ms: 0.0139 / 0.0127 / 0.0157.
- **Lower-bound bisection** = the 101st Walsh average, which is the exact one-sided 95 % bound for n = 25. "lower95 > δ ⇔ reject" held in all 4000 checks. scipy 1.18.1 uses the exact distribution for n = 25 without zeros. Size at d = δ (symmetric case) is 0.046–0.048.
- **fit_mmr on simulated 0.3 s records** (φ 10/20/29°, gain 4.5, real Exp1 residual noise):
  - all converged, nfev ≤ 29, n_fit = 8853
  - label error median ≤ 0.003 Hz, max 0.027 Hz
  - the φ grid (2–60°) is adequate
  - the alignment of labels to the trajectory is correct.
- **Comparator fallback:** 0 on Exp1 and 0.27 % on the final simulated set, as the report claims.
- **Report numbers re-verified:**
  - CV table, including the all-channel row 0.111/0.070/0.038/0.025/0.014
  - fold ranges 0.058–0.127 vs 0.066–0.165
  - the single exception at level 1, 33 ms (−0.0006)
  - gain 0.018 → 0.001
  - white worse in all folds
  - importance: 0.020 Hz; others ≤ 0.003; ablation 26/90/78 % (rerun); all-channel 0.035/0.009
  - power numbers (HL 0.019/0.016, ranges, 0.6/0.7 %).
- **Exp1 constrained-label shifts:** the level means −0.0196…+0.0097 match the report's "at most 0.020".

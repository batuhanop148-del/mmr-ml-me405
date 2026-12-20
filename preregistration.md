# Pre-registration of the Exp2 test — ME 405 project (R. B. Özcan)

Status: **version 2, LOCKED 2026-12-15 19:47 (Europe/Istanbul), approved by the author** (prepared 2026-12-15, before any Exp2 label, fit or estimator error was computed).
Version 2 incorporates the second independent review (`audit2_report.md`). Changes from version 1 are listed in section E.
After locking, any deviation is reported in the final report as a *post-hoc change*, with its reason.

---

## A. Decision log: what each design decision was based on

Decisions in this list were taken before the test. "Seen" names the information available at the time.

### A1. Decisions influenced by the initial Exp2 inspection (scripts `peek*.py`, 2026-12-11)
That inspection computed, for all 250 Exp2 recordings: FFT peak frequencies, amplitude envelopes, the frequency over time in 50 ms windows, early-window frequency versus amplitude, and the level of the 800 Hz mains harmonic. No Exp2 fit, label or estimator error was computed.

| Decision | How Exp2 information entered |
|---|---|
| Option (A): simulator parameter ranges wide enough to cover Exp2 | Motivated directly by seeing that Exp2 amplitudes are ~10× larger and its frequency shift ~5× larger than in Exp1. |
| φ_amp ~ U(1°, 90°) | The value is the physical bound of the reference code, but the choice to use a wide range was motivated by the Exp2 amplitudes. |
| f_nat ~ U(790, 830) Hz | Covers the Exp2 frequencies seen (≈803–814 Hz). Cannot be claimed independent of the inspection. |
| Sensitivity gain log-uniform(0.1, 10) | Physical justification (coil distance), but the ~10× larger Exp2 amplitude was known. |
| D ~ U(2, 15) 1/s | Based on the Exp1 fits; Exp2 envelopes had been seen. |
| Target = instantaneous frequency (not f_nat) | Motivated by the chirp seen in both experiments, larger in Exp2. |
| Noise model calibrated on Exp1 only (no harmonic randomization) | The strong 800 Hz harmonic in Exp2 was known. The choice was *not* to adapt the noise model to it. |

### A2. Decisions taken after seeing Exp1 cross-validation or baseline results (Exp1 = validation data)
| Decision | Seen before deciding |
|---|---|
| Label rule 0.1 Hz → 0.02 Hz (per-recording-median level) | Exp1 baseline errors (≈0.10 Hz at 16 ms). |
| Correction-model approach (A) and the feature set | Exp1 baseline and CRLB results. |
| Comparator: all-channel → channel-0 NLLS with FFT fallback | Independent review and the Exp1 bias of the all-channel fit (+0.060 Hz). The first CV with the all-channel comparator had been seen. |
| All-channel NLLS kept as secondary comparator | Reference convention verified in the paper and the code. |
| Model: gradient boosting (lr 0.05, depth 6, absolute loss, max_iter 400 with scikit-learn's automatic early stopping on 10 % of the training windows -> 145 iterations, seed 0) | Selected by the pre-set rule (lowest CV error at 16 ms) on the CV with the channel-0 comparator. |
| Test unit = level (n = 25) | Paper Methods (structure only) and the independent review. |
| Decision rule: one-sided Wilcoxon on (d − δ) | Power analysis based on the Exp1 CV differences. |
| Primary analysis without exclusions | Measurement that the comparator never fails on Exp1. |
| Three-outcome decision; delta as declared practical threshold; label-robustness check | Second review: Exp2-like simulation (comparator error 0.009 Hz < delta) and the finding that label shifts do not map 1:1 onto differences of absolute errors. |
| White-noise model re-selected with the same rule (RF, min leaf 20) | Second review: the realistic-noise hyperparameters handicapped the white model by 0.003 Hz. |

### A3. Decisions taken before any data-based result
Window lengths (16, 20, 25, 33, 50 ms), H1 at 16 ms as primary, recording/level-level medians, leave-one-level-out CV, fit window rule (from the reference code), band-pass (from the reference code).

---

## B. Locked protocol (version 2; executed by `scripts/run_exp2.py`, dry-run on Exp1 before locking)

1. **Label fits (free)** with `fit_mmr.fit_record` on all 250 recordings; diagnostics per recording (convergence, bounds, phi_max, f_nat, D, channel-0 relative residual); a fit that raises an error is recorded as failed (its recording then has no windows).
2. **Constrained label fits**: f_nat and D fixed to the **median** of the free fits.
3. **Windows** of 16, 20, 25, 33, 50 ms, hop 10 ms, inside each recording's fit window, labels from both fits at every window centre. No window is dropped.
4. **Estimators**: comparator (channel-0 damped-sinusoid NLLS with FFT fallback), ML_real (gradient boosting, final realistic-noise set), ML_white (random forest, min leaf 20, final white-noise set), all-channel NLLS, FFT; physical-model NLLS on every 10th 16-ms window.
5. **Statistic**: per recording, median |error| per window length; per level (r // 10), mean of [error(A) - error(B)] over its recordings. H1: A = comparator, B = ML_real. H2: A = ML_white, B = ML_real.
6. **Decision** (alpha = 0.05 per side): L, U = one-sided 95 % lower/upper bounds of the Hodges-Lehmann pseudo-median of d (Wilcoxon inversion; together a 90 % interval). delta = 0.02 Hz (declared practical-relevance threshold).
   - L > delta: **supported**; U < delta: **improvement smaller than delta shown**; otherwise **inconclusive**.
   - Primary: H1 and H2 at 16 ms with free labels. A result is claimed only if the constrained labels give the same outcome; otherwise it is reported as inconclusive (label-dependent).
7. **Secondary**: 20/25/33/50 ms with Holm correction within each hypothesis (p for L > delta, U < delta and direction); H1 against the all-channel NLLS at 16 ms; direction test (delta = 0); Spearman correlation of d with level index; simulated test set with exact labels (2400 windows per length, seed 999, noise from all Exp1 levels, default simulator ranges); FFT and physical-model NLLS as references; label shift s2 per window length (max over levels of |mean of per-recording median shifts|), reported, not used as delta. No correction across H1 and H2.
8. **Sensitivity analysis**: step 6-7 after removing recordings whose label fit failed, did not converge, ended at a bound, has phi_max < 2 deg, f_nat outside 790-830 Hz or channel-0 relative residual > 10 %; counts per level reported.

## C. Pre-test prediction
- From the Exp1 CV (Exp1 signal levels): typical level difference 0.019 Hz (H1), 0.016 Hz (H2); power to show d > 0.02 Hz below 1 %.
- From simulation at Exp2-like signal levels (phi 7.6-28.8 deg as reported in the paper, 4x Exp1 sensitivity, exact labels, 600 windows, 16 ms): median |error| comparator 0.0093, ML_real 0.0091, ML_white 0.0100 Hz (Exp1-like: 0.067 / 0.060 / 0.068 Hz).
- **Prediction:** H1 and H2 will not be "supported". Expected outcome: "improvement smaller than delta shown" or "inconclusive"; the direction test may show a small ML advantage, larger at the low-amplitude levels (negative Spearman correlation of d with level).

## E. Changes from version 1
Three-outcome decision with upper bound (v1 reported only the lower bound); delta declared as practical threshold, s2 only reported (v1: delta = max(0.02, s2)); label-robustness rule; constrained fit at the median (v1: mean); extended exclusion criteria for the sensitivity analysis; white model re-selected; iteration count corrected; Exp2-like simulation added to the prediction; complete final-run script (`run_exp2.py`) dry-run and hashed.

## D. Locked files (SHA-256)
Python package versions: scikit-learn 1.9.1, scipy 1.18.1, numpy 2.5.3
```
123e905872c48a09c37cd0d10e8c11cbc838994b020d356fcc2aca85fd0d9be6  scripts/run_exp2.py
b8da7ba23f9d5fb0aa9f0865918baad9572d55375cc28fa630504757177cc5cb  scripts/stats_tests.py
06f3a149276acfc1f479c068c506046f225890ca46dae903ca2c4f613a909811  scripts/mmr_model.py
6c50013a624742865b96b21af66b3580a5796f8760cd32d2343071103f39eac4  scripts/fit_mmr.py
70765e16593ca4c055629bb5407b4848111bbc50cb616e52df6242303597fc19  scripts/noise_model.py
0d1b49a62b78549b28a4cf9caac01d660adc8a9b802f2c23a146cf1e1a0c992e  scripts/mmr_sim.py
2bc18af9deec0dc499449fd27acf24a4330c2d0a62d2f6df6aa0f4d129412eaf  scripts/real_windows.py
f8892ae39b448a0a45b25ed7bd2a10f3d498bbf0c06a7689c43b47331e6144a8  scripts/baselines.py
73ce9c6ee4d8c1532890117bbbc15eb640009304a8f295388082e0c9498356d2  scripts/features.py
63ef5116ab22f77674bf9af0543082cc038fec92740043b28bea30acb42e3a00  scripts/build_datasets.py
b090d38645d65fa6acb0d11b620f729cc23e14defb7c1933b5dbcab7ae85e259  scripts/train_cv.py
9bb9ca04e11ee86fd4d163bdb1d12a14061000236b3e7bd3b340765f298deba1  scripts/power_analysis.py
6f99ae13d9692b39fd976ebf50398f288228221b5c0719967c9fa64ddf1bfa25  scripts/label_sensitivity.py
07c7e794ee30131c52cf2c5bc971f13767b081a1b66791745caec2ae66efaecf  processed/ds_sim_foldfinal_realistic.npz
79e380c78287b5b05cb46dedf3c5333d36c87934f9d448babb3c86477150e3be  processed/ds_sim_foldfinal_white.npz
e97ed9bf890d45248be76ff83a8b0f06b69523c0d4e2d03e7d18c1baa9d56962  processed/exp1_fits.csv
d2d55b908be35fe5e80c323d7f08adb579e4e8b8426924eb2d0269e566db7f97  processed/exp1_residuals.npz
5e957b405571f8dc0bbebb9c995dc09a4367dfece7704d6d5054b293b39273b3  Exp2_MMRS.h5
```
Dry run of `run_exp2.py` on Exp1: completed end to end in 691 s (output folder `dryrun_exp1/`; not a test).

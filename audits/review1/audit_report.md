# Independent pre-test audit: ME 405 MMR frequency-estimation project
Date: 2026-12-15. Scope: code in /home/claude/mmr-ml/scripts, data products in /home/claude/mmr-ml/processed, report draft /home/claude/report/Ozcan_ME405_Final_Report.tex.
Exp2 rule followed: only the HDF5 structure of Exp2 was read (data (250, 3, 18312) float32, fs = 125 MHz/2048, no attributes). No Exp2 signal, fit, label or error was computed.
Audit scripts (all Exp1 or simulation only): /home/claude/audit/a1_align.py ... a7_resid810.py; outputs cv_rf_windows.csv, comparator_variants.csv, trunc_labels.csv.

Labels: **[VERIFIED]** = I checked it with code or numbers. **[CONCERN]** = reasoning or literature only, not verified numerically.

---------------------------------------------------------------------
## CRITICAL

### C1. Most of the ML gain comes from undoing a channel-weighting bias in the H1 comparator [VERIFIED]
- `baselines.nlls_damped` / `features.window_features` fit one common f to all 3 channels after normalising by the *global* max (baselines.py:66-72, features.py:52-58). Channels 1 and 2 are noise-dominated: relative fit residuals are 70 % and 98 % (exp1_fits.csv). In channel 1 the mains harmonic at 850 Hz is about twice the one at 750 Hz (a7: 2.6e-6 vs 1.5e-6). Because of this, channels 1 and 2 pull the common frequency upward.
- On Exp1 windows, the signed median error of this NLLS is **+0.060 Hz at 16 ms**: +0.19 Hz mean for level 1 and +0.04 to +0.08 Hz for the other levels. The FFT (channel 0 only) has a signed error of +0.006 Hz (a3, a5).
- The same damped NLLS fitted to **channel 0 only**, or to **noise-weighted channels** (weights 1/σ_c taken from the residuals of the *other* levels), loses this bias (+0.005 Hz). Its CV error at 16 ms falls from **0.111 to 0.096–0.097 Hz** (a5; same windows, hop 10 ms).
- In every fold the RF's feature importance is dominated by `d_fft = f_fft − f_nlls` (0.51–0.94). In effect the RF learns to "move the biased NLLS toward the unbiased FFT". After the RF correction the residual signed error is +0.013 Hz.
- Against the noise-weighted or ch0-only NLLS, the RF advantage on Exp1 shrinks from 0.025 Hz to a **median paired difference of 0.0085–0.0096 Hz**. That is still significant (one-sided Wilcoxon p ≈ 1e-4), but it is **below the pre-registered 0.02 Hz interpretation threshold**.
- H2 has the same mechanism: the realistic noise reproduces the channel-1/2 mains pattern that causes the bias, and white noise does not. So "realistic noise helps" mostly means "the model learned to undo this specific comparator bias".
- Why this matters for Exp2: the bias comes from the *Exp1-specific* harmonic pattern in channels 1 and 2. Exp2 has a much stronger 800 Hz harmonic and about 10× larger signals. The learned correction may transfer, or it may not.
- Possible fixes (the student must decide):
  - (A) Switch the H1 comparator to the noise-weighted multichannel damped NLLS (or ch0-only). Rebuild the features on top of it and rerun the CV. Cost: about 25–30 min CPU for the 12 simulated datasets plus ds_exp1, plus about 20 min for the two CV runs. This must be disclosed as a change made after Exp1 CV but before any Exp2 use.
  - (B) Keep H1 as pre-registered, but pre-register the weighted NLLS as an additional comparator. Also state in the report that the primary comparator has a known +0.06 Hz bias on Exp1. Cost: about 10 min, plus Exp2 evaluation of one more estimator.
  - Without A or B, a "significant H1" mainly shows that the comparator was weak.

### C2. Exp2 recordings are not independent units, so the Wilcoxon test over 250 recordings has inflated n [CONCERN, from the paper; structure-only check consistent]
- In Reiss et al. (arXiv 2602.19965), Experiment 2 is the *controlled* experiment. The amplitude is raised every 10 frames in 5 µT steps (35–155 µT), which gives 25 levels × 10 = 250 frames and matches the HDF5 shape. The phase and frequency of each TX are forecast by the estimator from the previous frame. RX is shortened "to a time when the rotor still oscillates", so each frame's excitation depends on the previous frame, and the rotor state is probably carried over.
- Consecutive frames are therefore serially dependent and clustered by level, like Exp1, where the CV already splits by level for this reason.
- Fix: decide now, before Exp2. Suggested options:
  - Primary test: per-level aggregation. Take the mean of the per-recording medians within each of the 25 levels, then run a one-sided Wilcoxon with n = 25.
  - Or: keep the recording-level test, but add a pre-registered cluster (level-block) bootstrap of the mean paired difference.
  - Pre-register how a level is identified: consecutive blocks of 10 records, `record // 10`, as stated by the paper's protocol (no data needed).
  - Cost: minutes.

---------------------------------------------------------------------
## IMPORTANT

### I1. The "0.02 Hz" rule is not operationally defined, and the dry run shows the definition decides the outcome [VERIFIED]
- I dry-ran the planned test on Exp1 CV (a3), at 16 ms:
  - H1: median paired difference 0.0233 Hz, mean 0.0250 Hz. 52 % of recordings improve by more than 0.02 Hz.
  - H2: median paired difference 0.0163 Hz. The difference of the means of medians is 0.0195 Hz.
  - With "median paired difference ≥ 0.02", H1 passes and H2 fails. With "mean difference", H2 is right at the border.
- Fix: write one exact rule, for example: "H supported iff one-sided Wilcoxon p < 0.05 AND the Hodges–Lehmann estimate (or the median) of the paired per-unit differences (comparator − ML) ≥ 0.02 Hz".
- Also specify:
  - `zero_method` (e.g. 'wilcox')
  - the unit (see C2)
  - whether the 0.02 rule also applies to the Holm-corrected secondary lengths.
- The basis for 0.02 is itself marginal. Per-level means of the median label shift are ≤ 0.0196 Hz, but recording-level medians reach **0.0223 Hz** (exp1_label_sensitivity.csv). The shift is also level-dependent: −0.020 Hz at level 1 and +0.010 Hz at level 5, which looks like a systematic amplitude trend. The report text "at most 0.02 Hz" should say "per-level mean".

### I2. The pseudo-label uncertainty in Exp2 is probably larger than the Exp1-derived 0.02 Hz [CONCERN]
- The paper confirms that the estimated natural frequency "reveals a decreasing trend with increasing excitation amplitude". So the f_nat drift is an amplitude effect that the pendulum model lacks, not time drift. The report's "the data cannot separate the two" can be updated by citing this.
- In Exp1, f_nat changes by 0.32 Hz over 6.8–11.6° (about 88 deg² in φ²). Exp2 spans 7.6–28.8°. Inside one Exp2 recording the amplitude decays roughly 28.8° → 19° over the 145 ms fit window. If the dependence is roughly ∝ φ², the effective f_nat could move by about 1 Hz or more within a recording. The constant-f_nat fit then gives a wrong chirp shape, and the labels get a time-varying bias that is not equal for the two estimators' |error|.
- My near-resonance check (a7) supports this. The broadband residual PSD at 795–825 Hz grows about 4× from level 1 to level 5 (ratio to the 1000–1500 Hz floor goes from 1.4 to 4.6–5.8). So the residual near the resonance is signal-proportional model mismatch, not stationary noise.
- Fix (cheap): pre-register that the label-sensitivity analysis is repeated on Exp2 (constrained refit with f_nat and D fixed vs free fit). This uses the label pipeline only, with no estimator outputs. Also pre-register that the interpretation threshold becomes max(0.02 Hz, the Exp2 per-unit median label shift). Pre-register a report of the Exp2 fit residuals by level.

### I3. The noise model adds the model-mismatch component at an absolute Exp1 level [VERIFIED for Exp1 scaling; Exp2 effect = CONCERN]
- `NoiseModel` adds the residual (harmonics plus broadband) in absolute volts (noise_model.py:62-72). Part of the broadband residual near 810 Hz scales with signal level (I2).
- In simulation this part is random-phase and does not depend on the simulated gain or amplitude. In real data it is coherent with the signal and grows with it. Exp2 signals are about 10× Exp1 (report Table 1), so the simulated mismatch is too small by a large factor.
- Fix options:
  - Document it as a limitation (cost: zero).
  - Or scale the near-resonance broadband part with the simulated signal rms. This is a design change, needs a rebuild and new CV, and is not recommended this late.

### I4. Planned comparison at secondary lengths contains a deterministic definitional bias that the ML can learn [VERIFIED]
- On noise-free simulated windows (a2: f_nat 812, D 5.6), the damped-sinusoid NLLS estimates the window-average frequency, which differs from the centre label. The bias depends on amplitude and window length:

  | | 10° | 20° | 30° | 45° |
  |---|---|---|---|---|
  | 16 ms | −0.002 Hz | −0.004 Hz | −0.005 Hz | −0.011 Hz |
  | 50 ms | −0.006 Hz | −0.024 Hz | −0.051 Hz | −0.114 Hz |

- The cause is the curvature of the exponential chirp. At Exp2 amplitudes (up to 28.8°) and 33–50 ms, this bias exceeds the 0.02 Hz threshold. An ML win there would partly be a definitional correction, not better noise handling.
- At 16 ms it is ≤ 0.005 Hz at Exp2 amplitudes, so H1 is not affected.
- Fix: one sentence in Methods/Discussion, and possibly report the noise-free bias curve. Cost: about 15 min.

### I5. Pre-registration gaps for the Exp2 run [VERIFIED where stated]
Write these down before running:
- **Fit window.** Exp2 records are 0.3 s, and the 30 % point lies beyond the record end. `fit_window_end` therefore clips, and the fit window becomes "half of the record after the filter cut" ≈ **8853 samples = 145 ms**. That gives about 13 windows at 16 ms and about 10 at 50 ms with a 10 ms hop. I checked this by truncating 10 Exp1 records to 18312 samples and refitting (a6, trunc_labels.csv):
  - all fits converged
  - n_fit = 8853
  - label difference vs the full-record fit: median ≤ 0.003 Hz, max 0.030 Hz
  - So the pipeline itself is OK. State the effective rule in the report.
- **Hop and windows.** Fix the hop (10 ms, as in CV) and the set of lengths (16/20/25/33/50). Windows are taken only inside each recording's fit window.
- **Exclusion rule.** The proposed rule (not converged, or ch0 relative residual > 10 %) uses only the label fit, not the estimators, so it is fine. Additions:
  - also exclude fits at parameter bounds (φ_max ≥ 89°, f_nat at ¼ or 4× the start value)
  - always report the number excluded per level
  - run the primary test also without exclusions, as a sensitivity check
  - exclude no individual windows: NLLS failures stay in (the median is robust).
- **Frequency above f_nat.** Report Table 1 lists Exp2 early-window frequencies up to **813.9 Hz**. That is above Exp1 f_nat (≈ 810.6 Hz), and a pendulum's frequency cannot exceed its f_nat. Either f_nat differs in Exp2, or something else (TX transient, interference) dominates some early windows. The simulator range (790–830 Hz) and the fit bounds cover it. Pre-register a label-only report of the Exp2 fitted f_nat distribution [CONCERN].
- **Holm family.** Define it explicitly, for example "4 secondary lengths per hypothesis, Holm applied separately within H1 and within H2", or one family of 8. Say whether the 0.02 rule applies there too.
- **Final model.** The final model is RF(min_leaf=5, 200 trees, random_state=0) trained on ds_sim_foldfinal_{realistic,white}. Fix this now, and do not retune anything after Exp2.

### I6. Exp2 information seen during exploration should be disclosed fully [VERIFIED from /home/claude/scripts/peek*.py and the report]
- The exploration scripts computed on Exp2:
  - per-record FFT peak frequencies (printed for the first 10–20 records)
  - envelopes over time
  - 50 ms FFT frequencies at 8 time points for the first and last record
  - early-window frequency and amplitude for all 250 records, and their correlation
  - per-channel 800 Hz / 2f / background levels.
- These are not labels, but they are rough estimator outputs on the test set. The report mentions only "coarse amplitude and frequency ranges" and "strong 800 Hz".
- The choice f_nat ~ U(790, 830) covers the seen Exp2 range (803–814 Hz), which includes values above Exp1 f_nat. That should be stated as possibly informed by the inspection.
- Fix: a fuller disclosure sentence listing what was computed. Cost: 5 min.

---------------------------------------------------------------------
## MINOR

- **M1 [VERIFIED] Leakage checks passed.**
  - SENS is restricted to calibration recordings per fold (`Simulator(FS, nm, SENS[cal])`, build_datasets.py:38).
  - The noise model uses only `cal` residuals (build_datasets.py:31).
  - The StandardScaler is inside the pipeline and fitted on simulation only.
  - The D = 5.6 prior (mean over all 5 levels) is used only by the ODE baseline (`nlls_ode`), not by the features or the ML. It is a tiny leak into a reference baseline only.
  - The simulator ranges were set after seeing all Exp1 fits, but they are ±20 Hz and 2–15 s⁻¹ wide. Negligible.
  - Seeds differ per fold (100 + fold, +1000 for white).
- **M2 [VERIFIED] Time alignment is correct.**
  - The filtered data vs fitted model residual is minimal at lag 0 for 5 checked recordings. The relative residual at lag 0 is 0.0002–0.0009 and at lag ±1 about 0.007.
  - The label chirp rate in Exp1 is 2–7 Hz/s, so even a 100-sample offset would move labels by < 0.012 Hz.
  - In the simulator, window = S[PAD:PAD+n] and label at P[PAD+n//2]: consistent. The NLLS time origin (n//2) is consistent with both.
- **M3 [VERIFIED by inspection] The physics port matches the Julia code**:
  - initial state (φ0 = cos ψ·φmax, φ̇0 = −sin ψ·√2 ω0 √(1−cos φmax))
  - signal θv = φ̇ cos φ, θu = −φ̇ sin φ
  - ellipk parameter convention m = sin²(φ/2), same as Julia's SpecialFunctions
  - order-4 Butterworth band-pass applied with filtfilt
  - the 1 % settling cut, including the off-by-one between Julia's 1-based index and Python's 0-based slice
  - the tRX1 = 0.5 rule.
  - Differences, all harmless: Hilbert envelope instead of the STFT amplitude in `maxIdxWithSignal`; grid initial guess instead of STFT; variable projection for the sensitivities; ψ unbounded then wrapped.
  - Sv changes sign across recordings because of the (ψ+π, −Sv) symmetry. This is harmless, including for SENS sampling.
  - Fitted φ_max (6.6–11.7°) does not match the paper's 7.3–10.9° for Exp1. Most likely a different reference time or fit window. Worth one sentence, or a check against the paper's T_RX definition.
- **M4 [VERIFIED] fft_peak was changed (clip added) in the middle of the dataset build.**
  - Folds 0, 1, 3 and 4 were built before the change, folds 2, final and ds_exp1 after (logs, timestamps).
  - Only 1–2 simulated windows per dataset are at the clip edge. The CV numbers are effectively unaffected, but the skip-if-exists logic (build_datasets.py:34) can silently mix code versions.
  - Fix: rebuild everything from a clean directory before the final run, or remove the skip.
- **M5 [VERIFIED] Simulated vs real training distribution.**
  - The simulated target |Δf| has median 0.077 Hz, with 3 % of windows above 1 Hz and outliers up to 136 Hz. Real Exp1: median 0.036 Hz, max 0.9 Hz.
  - φ_amp ~ U(1°, 90°) puts only about 25 % of the mass inside Exp2's 7.6–28.8°.
  - Using the paper's *published* Exp2 range (metadata, not test data), e.g. U(1°, 45°), would be defensible if disclosed, but it means a rebuild. Optional.
- **M6 Model selection.**
  - RF (0.0856) vs GBM-absolute-loss (0.0882) vs RF leaf 20 (0.0880) at 16 ms are within the fold-to-fold scatter (fold errors range 0.063–0.154). Choosing among 24 configs makes the 0.086 slightly optimistic.
  - RF is not better than NLLS in fold 3 at 33 and 50 ms (cv_realistic.csv). The report's "and at every window length" is true only for fold averages; reword it.
  - Selecting at 16 ms only is consistent with H1.
- **M7 Pseudo-labels share data with the windows.** Each label comes from a fit that includes the window's own samples: 16 ms out of about 145 ms in Exp2, a larger share than in Exp1. This mildly favours estimators that respond to noise like the ODE fit. Leave-window-out label fits would fix it but are expensive. Mention as a limitation.
- **M8 Report numbers.**
  - "Channels 1 and 2 ... relative residuals of ≈50 % and ≈95 %" (tex line 134) should be **70 % and 98 %** (exp1_fits.csv means). The 51/98 % are the single-window values from check_simulator.
  - "Median difference per excitation level is at most 0.02 Hz" (line 136): per-level mean max 0.0196, recording-level max 0.0223.
  - The CV table values match cv_realistic.csv and cv_white.csv after rounding.
  - The CRLB, baseline and simulator numbers are consistent with the logs.
- **M9 Report and course requirements.**
  - The PDF is already **10 pages**, with the abstract, intro paragraphs, Exp2 results, discussion and conclusions still TODO, and 6 figures. The guideline is < 10 pages excluding references, so heavy cuts are needed. Candidates: merge the model-check and sim-vs-real figures, and move the noise PSD figure and CRLB paragraph to an appendix if allowed.
  - Missing: the second related study in the Intro, and the "notebooks run top to bottom" requirement. There are currently no .ipynb files anywhere.
- **M10 Reproducibility.**
  - Absolute path `/mnt/user-data/uploads/Exp1_MMRS.h5` in build_datasets.py:15, run_baselines.py:12, crlb_check.py:12, check_simulator.py:9, check_800_absorption.py:7.
  - Mixed working-directory conventions: `../processed` (cwd = scripts) vs `processed/`, `raw/` (cwd = repo root) in run_fits_exp1.py, extract_residuals.py, label_sensitivity.py, plot_exp1_fits.py. Figures are saved to `../` or to cwd inconsistently.
  - Fix: one `config.py` with `ROOT = Path(__file__).parents[1]`, a `DATA_DIR` env variable, and a numbered run order (fits → residuals → label sensitivity → baselines → datasets → CV → final). About 1 h.
- **M11 nlls_ode uses D = 5.6.** Exp2 D may differ. This only matters for the reference ODE baseline.

---------------------------------------------------------------------
## Decisions needed from the student before Exp2 (with my recommendation)
1. **Comparator (C1).** Recommended: (A) switch to noise-weighted NLLS and rebuild, or at minimum (B) add it as a pre-registered second comparator and disclose the bias. Keeping the current comparator alone is the weakest option.
2. **Test unit (C2).** Recommended: per-level (n = 25) as primary, recording-level as secondary; or a cluster bootstrap.
3. **Exact 0.02 Hz rule (I1)**, plus a possible Exp2-derived threshold from a label-only sensitivity rerun (I2).
4. **Exclusion rule (I5).** Approve it with the additions listed there.
5. **Holm family definition (I5).**
6. **Optional:** narrow the φ_amp range using the paper's published Exp2 range (M5). Not necessary.

Sources: Reiss et al., arXiv 2602.19965 (https://arxiv.org/abs/2602.19965), for the Exp2 protocol and the amplitude dependence of f_nat.

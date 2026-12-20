# Short-window frequency estimation of magneto-mechanical resonators (ME 405, Fall 2026)

Ramazan Batuhan Özcan, Bilkent University. Final report: `report/Ozcan_ME405_Final_Report.pdf`.

A gradient-boosting model, trained only on a physics-based simulator calibrated on real recordings,
learns a correction to a classical NLLS frequency estimate of a 16-50 ms MMR window. It is tested once
on an independent experiment (Exp2) with a pre-registered protocol.

## Start here

Open `ME405_Ozcan_MMR_notebook.ipynb` from the repository root, put the raw data in `data/` (see `data/README.md`)
and run Kernel > Restart & Run All (about 3 minutes). The notebook checks the locked files, reruns the quick steps on
real Exp1 data, retrains the final models on the saved datasets, and recomputes the Exp2 decisions from the saved
output of the single locked run. Set `RUN_FULL = True` to rebuild everything from the raw data (several hours).

## Layout

| Folder / file | Content |
|---|---|
| `ME405_Ozcan_MMR_notebook.ipynb` | Project notebook (runs with Restart & Run All) |
| `scripts/` | All code: physical model and fits, noise model, simulator, baselines, features, cross-validation, statistics, final test, post-hoc analyses, figures |
| `preregistration.md` | Locked protocol, prediction and decision log (locked before the Exp2 run) |
| `SHA256SUMS_locked.txt` | SHA-256 of the 17 locked repository files listed in `preregistration.md` (section D); the 18th locked file, `Exp2_MMRS.h5`, is not in the repository, its hash is in `data/README.md` |
| `processed/` | Exp1 fits, noise residuals, simulated feature datasets, CV results, power analysis |
| `results_exp2/` | Output of the single Exp2 run and the post-hoc (exploratory) analyses |
| `dryrun_exp1/` | Dry run of `run_exp2.py` on Exp1 (pipeline check, not a test) |
| `logs/` | Logs of the dry run and the Exp2 run |
| `audits/review1`, `audits/review2` | Two independent reviews of the method before the Exp2 run (reports and check scripts) |
| `figures/`, `report/` | Step figures; report source (LaTeX), PDF and its figures |
| `data/README.md` | Where to download the raw data, hashes, units and preprocessing |

## Check that the locked files are unchanged

```
sha256sum -c SHA256SUMS_locked.txt
```

## Main steps (in order)

| Step | Script(s) |
|---|---|
| 1a Physical model | `mmr_model.py`, `test_mmr_model.py` |
| 1b Fits of Exp1 (pseudo-labels) | `fit_mmr.py`, `run_fits_exp1.py`, `label_sensitivity.py` |
| 1c Noise model | `extract_residuals.py`, `noise_model.py`, `validate_noise_model.py` |
| 1e Simulator | `mmr_sim.py`, `real_windows.py`, `check_simulator.py` |
| 2 Classical baselines, CRLB | `baselines.py`, `run_baselines.py`, `crlb_check.py` |
| 3 Features, datasets, CV | `features.py`, `build_datasets.py`, `train_cv.py`, `importance_analysis.py` |
| 3b Statistics, power | `stats_tests.py`, `power_analysis.py` |
| 4 Final test (run once) | `run_exp2.py <Exp2_MMRS.h5> <output folder>` |
| Post hoc (exploratory) | `posthoc_*.py` |

Notes:
- Some scripts expect to be run from the repository root, others (`build_datasets.py`, `train_cv.py`,
  `plot_exp2.py`) from `scripts/`; see each script's header.
- `build_datasets.py`, `run_baselines.py`, `check_simulator.py`, `crlb_check.py` and `check_800_absorption.py`
  contain the absolute path of `Exp1_MMRS.h5` used during the project. These files are kept unchanged
  because several of them are hash-locked; edit the path locally to re-run them.

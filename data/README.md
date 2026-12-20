# Data

The raw recordings are not stored in this repository. They are the open dataset of Reiss et al.
(TUHH Open Research, DOI 10.15480/882.16742, licence CC0 1.0).

1. Download `Exp1_MMRS.h5` and `Exp2_MMRS.h5` from https://doi.org/10.15480/882.16742 and put them in this folder.
2. Check the files (SHA-256); the notebook does this automatically:

```
42d65a423d5f3e93380c620c7a5e7945ba530b7903d563f1da2883d1f01ce706  Exp1_MMRS.h5
5e957b405571f8dc0bbebb9c995dc09a4367dfece7704d6d5054b293b39273b3  Exp2_MMRS.h5
```

## Content
- Sensor MMR S (resonance about 811 Hz), three receive coil channels.
- `/data`: float32 array (recordings, channels, samples): Exp1 (50, 3, 122 064) = 2.0 s per recording,
  Exp2 (250, 3, 18 312) = 0.3 s per recording.
- Sampling rate: `/sequence/baseFrequency / /sequence/decimation` = 61 035.16 Hz.
- Units: induced coil voltage in volts. The HDF5 file stores no unit attribute; the unit is taken from the
  authors' code (github.com/IBIResearch/MMR-Parameter-Estimation, `example.jl` labels the signal `s(t) / V`).
- Exp1: 5 excitation levels x 10 recordings (50). Used for simulator calibration and cross-validation.
- Exp2: 25 excitation levels x 10 recordings (250). Single-use final test, run once with `scripts/run_exp2.py`.

## Preprocessing (done in code, the raw files are not changed)
1. Mean removed; 4th-order Butterworth band-pass 600-2000 Hz, applied forwards and backwards (zero phase).
2. The filter settling interval (303 samples) is removed at both ends.
3. Long-window fit of the physical model on the first half of the interval in which the amplitude exceeds
   30 % of its maximum; the fitted trajectory gives the pseudo-label (instantaneous frequency) of each window.
4. Short windows (16, 20, 25, 33, 50 ms) are cut every 10 ms inside the fit interval.
No recordings were removed (no NaN values; all fits converged).

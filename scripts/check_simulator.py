"""Step 1e checks: (1) speed, (2) a simulated window with the parameters of a
real Exp1 window vs the real window, (3) label distribution of the simulator."""
import time, h5py, numpy as np, pandas as pd, matplotlib.pyplot as plt
import fit_mmr as F, mmr_model as m
from noise_model import NoiseModel
from mmr_sim import Simulator, PAD
from real_windows import cut_windows, fit_from_row

H5 = "/mnt/user-data/uploads/Exp1_MMRS.h5"
with h5py.File(H5) as f:
    data = f["data"][()]; fs = f["sequence/baseFrequency"][()] / f["sequence/decimation"][()]
fits = pd.read_csv("../processed/exp1_fits.csv")
Z = np.load("../processed/exp1_residuals.npz")
cal = list(range(40))                                   # levels 1-4; level 5 held out
nm = NoiseModel(Z, cal, fs)
sens = np.stack([[[r.Sv0, r.Sv1, r.Sv2], [r.Su0, r.Su1, r.Su2]] for r in fits.itertuples()])[cal]
sim = Simulator(fs, nm, sens); rng = np.random.default_rng(0)

for ms in (16, 50):
    n = int(round(ms * 1e-3 * fs)); t0 = time.time()
    X, lab, S = sim.simulate(2000, n, rng)
    print(f"{ms} ms: 2000 windows in {time.time()-t0:.1f} s; f_inst range {lab['f_inst'].min():.1f}-{lab['f_inst'].max():.1f} Hz")

# matched window: real recording 45 (level 5), window starting 60 ms after the fit start
r, s0 = 45, int(0.06 * fs); n = int(round(0.016 * fs))
row = fits.iloc[r]; fit = fit_from_row(row)
y, _ = F.preprocess(data[r].astype(float), fs)
P, V = F.fitted_trajectory(fit, fs, s0 + n)
k = s0 - PAD                                            # state where the simulator starts
amp = m.amplitude_from_state(P[k], V[k], fit["f_nat"])
vmax = np.sqrt(2) * 2*np.pi*fit["f_nat"] * np.sqrt(1 - np.cos(amp))
psi = np.arctan2(-V[k] / vmax, P[k] / amp)
params = dict(phi_amp=np.array([amp]), psi=np.array([psi]), f_nat=np.array([fit["f_nat"]]),
              D=np.array([fit["D"]]), sens=np.array([[[row.Sv0, row.Sv1, row.Sv2], [row.Su0, row.Su1, row.Su2]]]))
Xs, labs, Ss = sim.simulate(1, n, rng, params=params)
real = y[:, s0:s0 + n]
f_real_label = m.instantaneous_frequency(P, V, fit["f_nat"])[s0 + n // 2]
print(f"matched window: sim label {labs['f_inst'][0]:.3f} Hz, real pseudo-label {f_real_label:.3f} Hz")
print("clean-sim vs real, relative rms difference per channel:",
      np.round(np.std(real - Ss[0], axis=1) / np.std(real, axis=1), 3))

tt = np.arange(n) / fs * 1e3
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
for c in range(2):
    ax[c].plot(tt, real[c] * 1e6, lw=1, label="real (Exp1, rec. 45)")
    ax[c].plot(tt, Xs[0, c] * 1e6, "--", lw=1, label="simulated, realistic noise")
    ax[c].set(xlabel="t / ms", ylabel=r"signal / $\mu$V", title=f"channel {c}, 16 ms window")
ax[0].legend(fontsize=7)
X, lab, _ = sim.simulate(4000, n, rng)
ax[2].hist(lab["f_inst"], bins=60, color="gray")
ax[2].set(xlabel="label: instantaneous frequency / Hz", ylabel="count", title="simulated labels (4000)")
fig.tight_layout(); fig.savefig("../fig_step1e_sim_vs_real.png", dpi=200)

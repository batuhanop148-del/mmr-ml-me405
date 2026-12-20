"""Exploratory analysis of Exp1 residuals (Step 1c)."""
import numpy as np
from scipy.signal import welch
Z = np.load("../processed/exp1_residuals.npz"); fs = float(Z["fs"])
R = [Z[f"r{i}"] for i in range(50)]
K = np.arange(12, 41)                       # mains harmonics inside 600-2000 Hz

def harm_fit(x, f0):
    t = np.arange(x.shape[-1]) / fs
    A = np.concatenate([np.cos(2*np.pi*np.outer(t, K*f0)), np.sin(2*np.pi*np.outer(t, K*f0))], 1)
    c, *_ = np.linalg.lstsq(A, x.T, rcond=None)          # (2K, C)
    return c, x - (A @ c).T

# 1) mains fundamental per record: grid search maximizing explained power
f0s = []
for r in range(0, 50, 7):
    grid = np.arange(49.90, 50.10, 0.005)
    expl = [np.sum(R[r]**2) - np.sum(harm_fit(R[r], g)[1]**2) for g in grid]
    f0s.append(grid[np.argmax(expl)])
print("mains fundamental per record (sample):", np.round(f0s, 3))
F0 = 50.0
# 2) harmonic amplitudes, variance explained
amps = []; frac = []; rest = []
for x in R:
    c, e = harm_fit(x, F0)
    amps.append(np.hypot(c[:len(K)], c[len(K):]))        # (K, C)
    frac.append(1 - (e**2).sum(1) / (x**2).sum(1)); rest.append(e)
amps = np.array(amps); frac = np.array(frac)
print("fraction of residual variance explained by mains harmonics, per channel:", frac.mean(0).round(3))
print("residual std per channel (mean over records):", np.mean([x.std(1) for x in R], 0))
print("after removing mains:", np.mean([e.std(1) for e in rest], 0))
top = np.argsort(-amps[:, :, 0].mean(0))[:6]
print("strongest harmonics ch0 (Hz: mean amp, CV across records):",
      [(int(K[i]*50), f"{amps[:, i, 0].mean():.2e}", round(amps[:, i, 0].std()/amps[:, i, 0].mean(), 2)) for i in top])
# phase stability across channels for 800 Hz
c800 = []
for x in R:
    c, _ = harm_fit(x, F0); i = list(K).index(16)
    c800.append(c[i] - 1j*c[len(K)+i])
c800 = np.array(c800)
rel = np.angle(c800[:, 1] / c800[:, 0], deg=True)
print("800 Hz: ch1/ch0 amp ratio mean %.2f std %.2f, rel phase std %.1f deg" %
      (np.mean(np.abs(c800[:,1]/c800[:,0])), np.std(np.abs(c800[:,1]/c800[:,0])), np.std(rel)))
# 3) broadband remainder: stationarity across records and levels, cross-channel corr
sd = np.array([e.std(1) for e in rest])
print("broadband std ch0 by level:", [f"{sd[l*10:(l+1)*10,0].mean():.2e}" for l in range(5)])
cc = np.mean([np.corrcoef(e) for e in rest], 0)
print("cross-channel correlation of broadband remainder:\n", cc.round(3))
# within-record stationarity: std of first vs second half
h = np.array([[e[:, :e.shape[1]//2].std(1), e[:, e.shape[1]//2:].std(1)] for e in rest])
print("first/second half std ratio ch0: mean %.3f" % (h[:,0,0]/h[:,1,0]).mean())
# PSD shape ch0: is remainder white within the band? leftover near 810/1620?
f, P = welch(np.concatenate([e[0] for e in rest]), fs, nperseg=4096)
band = (f > 650) & (f < 1950)
for lo, hi in [(650,780),(780,840),(840,1000),(1000,1500),(1500,1700),(1700,1950)]:
    s = (f>lo)&(f<hi); print(f"  ch0 PSD {lo}-{hi} Hz: {np.median(P[s]):.2e}")
print("strongest harmonic ch1, ch2:", [ (int(K[np.argmax(amps[:, :, c].mean(0))]*50)) for c in (1,2)])

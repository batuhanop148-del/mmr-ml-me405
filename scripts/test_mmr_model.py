"""
test_mmr_model.py -- sanity checks for mmr_model.py (Step 1a).

Run from the repo root:  python scripts/test_mmr_model.py
Each test prints PASS/FAIL and the number it checked.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
import mmr_model as m

FS = 125e6 / 2048          # sampling frequency of the dataset [Hz]
F_NAT = 811.5              # plausible natural frequency [Hz] (order of Exp1)


def zero_crossing_frequency(x, t):
    """Local frequency from upward zero crossings of x(t) (linear interpolation).
    Returns (crossing-midpoint times, frequency per period)."""
    i = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    tc = t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i])
    return 0.5 * (tc[1:] + tc[:-1]), 1.0 / np.diff(tc)


def report(name, ok, value):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {value}")
    return ok


results = []

# --- Test 1: fast RK4 solver agrees with the accurate adaptive solver ---------
# Why: the simulator uses RK4 (fast), fitting uses solve_ivp (accurate). Both
# must describe the same physics; their difference must be negligible.
# Horizon = 50 ms, the longest window the simulator generates. The error grows
# with simulated time (1.4e-4 over 0.3 s), so 50 ms is the relevant check.
# Threshold 1e-4 (0.01 % of the signal amplitude) is provisional: in Step 1c it
# is compared with the measured noise level, which must be much larger.
n = int(0.05 * FS)
t = np.arange(n) / FS
phi_max, D, psi = np.deg2rad(25.0), 4.0, 0.7
p_ref, v_ref = m.simulate_trajectory(phi_max, D, F_NAT, psi, t)
p0, v0 = m.initial_state(phi_max, F_NAT, psi)
t0 = time.time()
P, V = m.simulate_batch([p0], [v0], [F_NAT], [D], FS, n)
dt_rk4 = time.time() - t0
s_ref = m.signal_from_state(p_ref, v_ref, [1.0], [0.3])[0]
s_rk4 = m.signal_from_state(P[0], V[0], [1.0], [0.3])[0]
rel_err = np.max(np.abs(s_rk4 - s_ref)) / np.max(np.abs(s_ref))
results.append(report("RK4 vs DOP853, max relative signal error over 50 ms",
                      rel_err < 1e-4, f"{rel_err:.1e} (RK4 took {dt_rk4:.2f} s)"))

# --- Test 2: frequency-amplitude relation (undamped, D = 0) -------------------
# Why: the target label relies on Eq. (3); check it against the frequency
# measured directly from the simulated motion.
for amp_deg in [5, 15, 30, 60]:
    t2 = np.arange(int(0.2 * FS)) / FS
    p, v = m.simulate_trajectory(np.deg2rad(amp_deg), 0.0, F_NAT, np.pi / 2, t2)
    _, f_meas = zero_crossing_frequency(p, t2)
    f_theory = m.frequency_from_amplitude(np.deg2rad(amp_deg), F_NAT)
    err = abs(np.mean(f_meas) - f_theory)
    results.append(report(f"Eq.(3) at phi_max={amp_deg:2d} deg",
                          err < 0.01,
                          f"measured {np.mean(f_meas):.3f} Hz, theory {f_theory:.3f} Hz"))

# --- Test 3: energy-based amplitude is constant without damping ---------------
p, v = m.simulate_trajectory(np.deg2rad(30), 0.0, F_NAT, 0.3, t2)  # t2 = 0.2 s
a = m.amplitude_from_state(p, v, F_NAT)
spread = np.rad2deg(a.max() - a.min())
results.append(report("energy amplitude constant (D=0, 30 deg)",
                      spread < 1e-3, f"spread {spread:.1e} deg"))

# --- Test 4: label tracks the measured frequency in a damped ring-down --------
# Why: with damping the frequency drifts (chirp). The label is computed from
# the instantaneous amplitude assuming slow damping; check that this
# quasi-static assumption holds for realistic damping.
t4 = np.arange(int(0.3 * FS)) / FS
p, v = m.simulate_trajectory(np.deg2rad(28), 4.0, F_NAT, 0.0, t4)
tm, f_meas = zero_crossing_frequency(p, t4)
f_label = np.interp(tm, t4, m.instantaneous_frequency(p, v, F_NAT))
err4 = np.max(np.abs(f_meas - f_label))
results.append(report("label vs zero-crossing frequency, damped (D=4/s, 28 deg)",
                      err4 < 0.05, f"max |difference| {err4:.4f} Hz"))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(t4 * 1e3, m.signal_from_state(p, v, [1.0], [0.3])[0], lw=0.4)
ax[0].set(xlabel="t / ms", ylabel="s(t) / a.u.", title="Simulated ring-down (one channel)")
ax[1].plot(tm * 1e3, f_meas, ".", ms=3, label="zero crossings")
ax[1].plot(t4 * 1e3, m.instantaneous_frequency(p, v, F_NAT), lw=1.2, label="label, Eq. (3)")
ax[1].axhline(F_NAT, color="gray", ls="--", lw=0.8, label=r"$f_{nat}$")
ax[1].set(xlabel="t / ms", ylabel="frequency / Hz", title="Instantaneous frequency")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("fig_step1a_model_check.png", dpi=200)

print(f"\n{sum(results)}/{len(results)} tests passed; figure: fig_step1a_model_check.png")

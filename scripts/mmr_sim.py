"""
mmr_sim.py -- Simulator of labelled MMR windows (Step 1e).

One simulated window:
  1. Sample parameters (ranges chosen in Step 1e):
       amplitude phi_amp at the start   U(1 deg, 90 deg)   physical bound of the reference code
       phase psi                        U(0, 2 pi)
       natural frequency f_nat          U(790, 830) Hz     domain randomization around Exp1
       damping D                        U(2, 15) 1/s       domain randomization around Exp1
       sensitivities (Sv, Su)           those of a random calibration recording
                                        x gain, log-uniform(0.1, 10)   (coil distance)
  2. Simulate the rotor with the fast RK4 solver for the window plus PAD
     samples on both sides, turn it into the 3 coil signals (Eq. 2), and
     band-pass filter it exactly like the real data (600-2000 Hz). The padding
     absorbs the filter's edge transients and is cut off afterwards.
  3. Add noise from the noise model ("realistic" or "white").
  4. Labels at the window centre: instantaneous frequency (target),
     instantaneous amplitude, and the state (phi, phidot).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
import mmr_model as m

PAD = 600                                    # samples (> 303 filter settling samples)
RANGES = dict(phi_amp_deg=(1.0, 90.0), f_nat=(790.0, 830.0), D=(2.0, 15.0), gain=(0.1, 10.0))


class Simulator:
    def __init__(self, fs, noise_model, sens_table, ranges=RANGES, band=(600.0, 2000.0)):
        """sens_table: (R, 2, C) array of fitted (Sv, Su) of calibration recordings."""
        self.fs, self.nm, self.sens, self.rg = fs, noise_model, np.asarray(sens_table), ranges
        self.sos = butter(4, band, btype="band", fs=fs, output="sos")

    def sample_params(self, B, rng):
        lo, hi = np.log(self.rg["gain"][0]), np.log(self.rg["gain"][1])
        return dict(
            phi_amp=np.deg2rad(rng.uniform(*self.rg["phi_amp_deg"], B)),
            psi=rng.uniform(0, 2 * np.pi, B),
            f_nat=rng.uniform(*self.rg["f_nat"], B),
            D=rng.uniform(*self.rg["D"], B),
            sens=self.sens[rng.integers(0, len(self.sens), B)] * np.exp(rng.uniform(lo, hi, B))[:, None, None],
        )

    def simulate(self, B, n, rng, noise="realistic", params=None):
        """Returns X (B, C, n) noisy windows, labels dict, clean windows (B, C, n)."""
        p = params or self.sample_params(B, rng)
        N = n + 2 * PAD
        p0, v0 = m.initial_state(p["phi_amp"], p["f_nat"], p["psi"])
        P, V = m.simulate_batch(p0, v0, p["f_nat"], p["D"], self.fs, N)          # (B, N)
        S = m.signal_from_state(P, V, p["sens"][:, 0, :], p["sens"][:, 1, :])     # (B, C, N)
        S = sosfiltfilt(self.sos, S, axis=-1)[..., PAD:PAD + n]
        c = PAD + n // 2                                                          # window centre
        labels = dict(f_inst=m.instantaneous_frequency(P[:, c], V[:, c], p["f_nat"]),
                      phi_amp_c=m.amplitude_from_state(P[:, c], V[:, c], p["f_nat"]),
                      phi_c=P[:, c], phidot_c=V[:, c], f_nat=p["f_nat"], D=p["D"])
        X = S + self.nm.sample(B, n, rng, kind=noise)
        return X, labels, S

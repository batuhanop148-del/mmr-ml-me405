"""
baselines.py -- Classical short-window frequency estimators (Step 2).

All take one window X (C, n) (band-pass filtered, as produced by the simulator
or real_windows.py) and return the estimated instantaneous frequency at the
window centre [Hz].

1. fft_peak       : Hann-windowed, zero-padded FFT of channel 0; peak in the
                    search band, refined by parabolic interpolation of the
                    log-magnitude around the peak bin.
2. nlls_damped    : nonlinear least squares with a damped sinusoid
                    x_c(t) = e^{-lam t} (a_c cos 2 pi f t + b_c sin 2 pi f t)
                    in all channels with a common f and lam. a_c, b_c are linear
                    and solved exactly (variable projection), so only (f, lam)
                    are searched. Starts from the FFT estimate.
3. nlls_ode       : the physical model of Eqs. (1)-(2) fitted to the window;
                    free: phi_amp, psi, f_nat; D is fixed to a prior value
                    (16-50 ms are too short to identify damping reliably).
                    The estimate is the model's instantaneous frequency at the
                    window centre.
"""
import numpy as np
from scipy.optimize import least_squares
import mmr_model as m

BAND = (650.0, 850.0)        # search band; covers all simulated labels (681-830 Hz)


# ------------------------------------------------------------------ 1) FFT
def fft_peak(X, fs, nfft=1 << 16):
    x = X[0] * np.hanning(X.shape[1])
    S = np.abs(np.fft.rfft(x, nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    sel = np.where((f > BAND[0]) & (f < BAND[1]))[0]
    k = sel[np.argmax(S[sel])]
    a, b, c = np.log(S[k - 1:k + 2] + 1e-300)
    delta = 0.5 * (a - c) / (a - 2 * b + c)              # vertex of the parabola
    est = f[k] + delta * (f[1] - f[0])
    # the parabolic step can leave the band when the peak sits on its edge;
    # keep the estimate inside so it is a valid start value for the NLLS fits
    return float(np.clip(est, BAND[0] + 0.01, BAND[1] - 0.01))


# ------------------------------------------------- 2) damped-sinusoid NLLS
def _damped_resid(theta, X, t):
    f, lam = theta
    e = np.exp(-lam * t)
    A = np.stack([e * np.cos(2 * np.pi * f * t), e * np.sin(2 * np.pi * f * t)], 1)
    coef, *_ = np.linalg.lstsq(A, X.T, rcond=None)
    return (X - (A @ coef).T).ravel()


def nlls_damped(X, fs, f0=None):
    n = X.shape[1]
    t = (np.arange(n) - n // 2) / fs                     # t = 0 at the window centre
    Xn = X / np.abs(X).max()
    f0 = fft_peak(X, fs) if f0 is None else f0
    sol = least_squares(_damped_resid, [f0, 3.0], args=(Xn, t),
                        bounds=([BAND[0], -50.0], [BAND[1], 200.0]), x_scale=[1.0, 1.0])
    return sol.x[0]


# ------------------------- 2b) H1 comparator: channel-0 NLLS with FFT fallback
FALLBACK_HZ = 2.0      # |f_nlls - f_fft| above this counts as a failed fit


def nlls_comparator(X, fs, return_details=False):
    """H1 comparator (fixed before any Exp2 evaluation).
    Damped-sinusoid NLLS on channel 0 only (channels 1 and 2 are noise-dominated
    and bias a common-frequency fit). If the fit ends at a parameter bound or
    disagrees with the FFT peak by more than FALLBACK_HZ, the fit is treated as
    failed and the FFT estimate is returned instead. Returns f [Hz]
    (and, with return_details, lam and a fallback flag)."""
    x = X[:1]
    n = x.shape[1]
    t = (np.arange(n) - n // 2) / fs
    xn = x / np.abs(x).max()
    f_fft = fft_peak(x, fs)
    lo, hi = [BAND[0], -50.0], [BAND[1], 200.0]
    sol = least_squares(_damped_resid, [f_fft, 3.0], args=(xn, t), bounds=(lo, hi))
    f, lam = sol.x
    at_bound = bool(np.any(sol.active_mask != 0))   # least_squares marks parameters stuck at a bound
    failed = at_bound or abs(f - f_fft) > FALLBACK_HZ
    f_out = f_fft if failed else f
    return (f_out, lam, failed) if return_details else f_out


# ------------------------------------------------------------ 3) ODE NLLS
def _ode_resid_batch(TH, X, fs, D):
    """TH: (B, 3) rows (phi_amp, psi, f_nat) at the window start."""
    p0, v0 = m.initial_state(TH[:, 0], TH[:, 2], TH[:, 1])
    P, V = m.simulate_batch(p0, v0, TH[:, 2], np.full(len(TH), D), fs, X.shape[1])
    out = []
    for b in range(len(TH)):
        A = np.stack([V[b] * np.cos(P[b]), -V[b] * np.sin(P[b])], 1)
        coef, *_ = np.linalg.lstsq(A, X.T, rcond=None)
        out.append((X - (A @ coef).T).ravel())
    return np.stack(out), P, V


def nlls_ode(X, fs, D=5.6, f0=None):
    Xn = X / np.abs(X).max()
    f0 = fft_peak(X, fs) if f0 is None else f0
    # initial guess: small amplitude, f_nat from the FFT estimate, best psi of a grid
    amp0 = np.deg2rad(10.0)
    fn0 = f0 / m.frequency_from_amplitude(amp0, 1.0)
    grid = np.array([[amp0, ps, fn0] for ps in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
    R, _, _ = _ode_resid_batch(grid, Xn, fs, D)
    th0 = grid[np.argmin((R**2).sum(1))]
    steps = np.array([1e-4, 1e-4, 1e-3])

    def fun(x):
        return _ode_resid_batch(x[None, :], Xn, fs, D)[0][0]

    def jac(x):
        R, _, _ = _ode_resid_batch(np.vstack([x, x + np.diag(steps)]), Xn, fs, D)
        return ((R[1:] - R[0]) / steps[:, None]).T

    sol = least_squares(fun, th0, jac=jac, x_scale=steps, max_nfev=60,
                        bounds=([1e-3, -np.inf, BAND[0]], [np.pi / 2, np.inf, 1.2 * BAND[1]]))
    _, P, V = _ode_resid_batch(sol.x[None, :], Xn, fs, D)
    c = X.shape[1] // 2
    return float(m.instantaneous_frequency(P[0, c], V[0, c], sol.x[2]))

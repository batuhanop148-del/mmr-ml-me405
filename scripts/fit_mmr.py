"""
fit_mmr.py -- Fit the physical MMR model to one real recording (Step 1b).

Pipeline per recording (follows example.jl of Reiss et al. where noted):
  1. Band-pass 600-2000 Hz, 4th-order Butterworth, zero-phase (filtfilt), and
     cut the filter's settling time at both ends.             [as example.jl]
  2. Choose the fit window: extrapolate the time where the amplitude falls to
     30 % of its maximum and keep the first 50 % of that.      [as example.jl]
  3. Initial guess by a coarse grid search on the first 50 ms.
  4. Nonlinear least squares over the 4 nonlinear parameters
     (phi_max, D, f_nat, psi). The 6 channel sensitivities (Sv, Su) enter the
     signal linearly, so for every trial of the 4 parameters they are solved
     exactly by linear least squares ("variable projection").
Outputs the fitted parameters and the fitted trajectory, from which the
pseudo-label (instantaneous frequency) of any window can be computed.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfilt, hilbert
from scipy.optimize import least_squares
import mmr_model as m

BAND = (600.0, 2000.0)      # Hz, MMR S setting of example.jl
ORDER = 4
MIN_REL_AMP = 0.3           # example.jl: minRelAmplitude
T_RX1 = 0.5                 # example.jl: tRX1


# ---------------------------------------------------------------- 1) filtering
def settling_samples(fs, threshold_ratio=0.01):
    """Samples until the filter's impulse response stays below 1 % of its peak."""
    sos = butter(ORDER, BAND, btype="band", fs=fs, output="sos")
    imp = np.zeros(int(0.5 * fs)); imp[0] = 1.0
    h = np.abs(sosfilt(sos, imp))
    above = np.where(h > threshold_ratio * h.max())[0]
    return int(above[-1]) + 1


def preprocess(rec, fs):
    """rec: (C, N) raw record -> filtered (C, N'), time vector t (s)."""
    sos = butter(ORDER, BAND, btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, rec - rec.mean(axis=1, keepdims=True), axis=1)
    cut = settling_samples(fs)
    t = np.arange(rec.shape[1]) / fs
    return y[:, cut:-cut], t[cut:-cut]


# ------------------------------------------------------------ 2) fit window
def fit_window_end(y, fs):
    """Index where the fit window ends (example.jl: maxIdxWithSignal * tRX1).

    Envelope of the strongest channel -> log-linear fit of the decay over the
    part above 30 % -> extrapolated time of 30 % -> keep the first half.
    """
    c = np.argmax(np.sum(y**2, axis=1))
    env = np.abs(hilbert(y[c]))
    k = int(0.005 * fs)                                   # smooth over 5 ms
    env = np.convolve(env, np.ones(k) / k, mode="same")
    rel = env / env[k:-k].max()
    stop = np.argmax(rel[k:] < MIN_REL_AMP) + k if np.any(rel[k:] < MIN_REL_AMP) else len(rel) - k
    tt = np.arange(k, stop) / fs
    slope, icpt = np.polyfit(tt, np.log(rel[k:stop]), 1)
    t30 = (np.log(MIN_REL_AMP) - icpt) / slope
    t30 = np.clip(t30, 0, y.shape[1] / fs)
    return int(t30 * fs * T_RX1), -2.0 * slope          # end index, damping guess D0


# ---------------------------------------------- model + variable projection
def model_basis(theta_batch, fs, n):
    """theta_batch: (B, 4) rows of (phi_max, D, f_nat, psi).
    Returns theta_v, theta_u of shape (B, n) -- the two basis signals."""
    phi_max, D, f_nat, psi = theta_batch.T
    p0, v0 = m.initial_state(phi_max, f_nat, psi)
    P, V = m.simulate_batch(p0, v0, f_nat, D, fs, n)
    return V * np.cos(P), -V * np.sin(P), P, V


def project(tv, tu, y):
    """Best Sv, Su per channel by linear least squares; returns residual and S.
    tv, tu: (n,), y: (C, n). Model: y_c = Sv_c*tv + Su_c*tu."""
    A = np.stack([tv, tu], axis=1)                       # (n, 2)
    S, *_ = np.linalg.lstsq(A, y.T, rcond=None)          # (2, C)
    resid = y - (A @ S).T
    return resid, S[0], S[1]


def residual_batch(theta_batch, y, fs):
    tv, tu, _, _ = model_basis(theta_batch, fs, y.shape[1])
    return np.stack([project(tv[b], tu[b], y)[0].ravel() for b in range(len(theta_batch))])


# ------------------------------------------------------- 3) initial guess
def peak_frequency(x, fs, lo=760.0, hi=860.0):
    nfft = 1 << 18
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    sel = (f > lo) & (f < hi)
    return f[sel][np.argmax(X[sel])]


def initial_guess(y, fs, D0):
    """Coarse grid over (phi_max, psi) on the first 50 ms; f_nat follows from the
    early frequency via Eq. (3) for each phi_max candidate."""
    n = int(0.05 * fs)
    ys = y[:, :n]
    c = np.argmax(np.sum(ys**2, axis=1))
    f_early = peak_frequency(ys[c], fs)
    grid = []
    for pm in np.deg2rad(np.arange(2, 62, 2)):
        fn = f_early / (m.frequency_from_amplitude(pm, 1.0))
        for ps in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            grid.append((pm, D0, fn, ps))
    grid = np.array(grid)
    cost = (residual_batch(grid, ys, fs) ** 2).sum(axis=1)
    return grid[np.argmin(cost)]


# --------------------------------------------------------------- 4) fit
def fit_record(rec, fs, verbose=False, fix_D=None, fix_f_nat=None):
    """fix_D / fix_f_nat: if given, that parameter is held at this value and
    only the remaining ones are fitted (used for the label sensitivity check)."""
    y, t = preprocess(rec, fs)
    end, D0 = fit_window_end(y, fs)
    y, t = y[:, :end], t[:end]
    scale = np.abs(y).max()                 # as example.jl: weights = 1/max|data|
    y = y / scale
    th0 = initial_guess(y, fs, max(D0, 0.01))
    if fix_D is not None:
        th0[1] = fix_D
    if fix_f_nat is not None:
        th0[2] = fix_f_nat
    free = np.array([True, fix_D is None, fix_f_nat is None, True])

    # least_squares needs a Jacobian; finite differences in ONE batched
    # simulation (base point + perturbed points) keep it fast.
    steps_all = np.array([1e-4, 1e-3, 1e-4, 1e-4])      # rad, 1/s, Hz, rad
    steps = steps_all[free]
    def full(x):                                        # free params -> all 4
        th = th0.copy(); th[free] = x; return th
    def fun(x):
        return residual_batch(full(x)[None, :], y, fs)[0]
    def jac(x):
        batch = np.array([full(x)] + [full(x + dx) for dx in np.diag(steps)])
        R = residual_batch(batch, y, fs)
        return ((R[1:] - R[0]) / steps[:, None]).T
    lb = np.array([0.0, 1e-3, th0[2] / 4, -np.inf])[free]   # bounds as example.jl
    ub = np.array([np.pi / 2, np.inf, th0[2] * 4, np.inf])[free]
    sol = least_squares(fun, th0[free], jac=jac, bounds=(lb, ub), x_scale=steps,
                        max_nfev=100, verbose=2 if verbose else 0)

    th = full(sol.x)
    th[3] = np.mod(th[3], 2 * np.pi)
    tv, tu, P, V = model_basis(th[None, :], fs, y.shape[1])
    resid, Sv, Su = project(tv[0], tu[0], y)
    r2 = 1 - (resid**2).sum() / ((y - y.mean(axis=1, keepdims=True))**2).sum()
    return dict(phi_max=th[0], D=th[1], f_nat=th[2], psi=th[3],
                Sv=Sv * scale, Su=Su * scale, t0=t[0], n_fit=len(t),
                r2=r2, resid_rms=np.sqrt((resid**2).mean()) * scale,
                success=sol.success, nfev=sol.nfev, theta0=th0)


def fitted_trajectory(fit, fs, n):
    """phi, phidot from the fit start t0 for n samples (for pseudo-labels)."""
    th = np.array([[fit["phi_max"], fit["D"], fit["f_nat"], fit["psi"]]])
    _, _, P, V = model_basis(th, fs, n)
    return P[0], V[0]

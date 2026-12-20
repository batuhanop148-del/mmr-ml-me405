"""
mmr_model.py -- Physical signal model of a magneto-mechanical resonator (MMR).

Python port of the torsion model in Reiss et al. (2026), reference code:
github.com/IBIResearch/MMR-Parameter-Estimation (utils/method_T_T.jl, utils/utils.jl).

Model (Eqs. 1-3 in the report):
    phi'' = -w0^2 * sin(phi) - D * phi'            w0 = 2*pi*f_nat
    s_c(t) = Sv[c] * phi' * cos(phi) - Su[c] * phi' * sin(phi)
    f(phi_amp) = pi / (2*K(sin^2(phi_amp/2))) * f_nat   (undamped oscillation)

Parameters
    phi_max : maximum deflection angle at t0 [rad]
    D       : damping coefficient [1/s] (amplitude decays roughly like exp(-D t / 2))
    f_nat   : natural (small-amplitude) frequency [Hz]
    psi     : phase of the oscillation at t0 [rad]
    Sv, Su  : sensitivity of each receive channel to the v and u signal parts
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipk


# ---------------------------------------------------------------------------
# 1) Initial state from (phi_max, psi)  -- same convention as the Julia code
# ---------------------------------------------------------------------------
def initial_state(phi_max, f_nat, psi):
    """Angle and angular velocity at t0.

    Energy conservation for the undamped pendulum gives the maximum angular
    velocity reached at phi = 0:  phidot_max = sqrt(2) * w0 * sqrt(1 - cos(phi_max)).
    psi = 0 starts at maximum deflection, psi = pi/2 starts at phi = 0 moving
    with negative velocity.
    """
    w0 = 2 * np.pi * f_nat
    phidot_max = np.sqrt(2.0) * w0 * np.sqrt(1.0 - np.cos(phi_max))
    phi0 = np.cos(psi) * phi_max
    phidot0 = -np.sin(psi) * phidot_max
    return phi0, phidot0


# ---------------------------------------------------------------------------
# 2a) Accurate single-trajectory solver (used for fitting real recordings)
# ---------------------------------------------------------------------------
def simulate_trajectory(phi_max, D, f_nat, psi, t):
    """Solve the ODE with an adaptive solver; returns phi(t), phidot(t).

    t: 1-D array of equally spaced sample times; t[0] is the start time t0.
    DOP853 is a high-order Runge-Kutta method; the tight tolerances mirror the
    Julia code (Tsit5, abstol = reltol = 1e-8).
    """
    w0 = 2 * np.pi * f_nat

    def rhs(_, y):
        return [y[1], -w0**2 * np.sin(y[0]) - D * y[1]]

    y0 = initial_state(phi_max, f_nat, psi)
    sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t, method="DOP853",
                    rtol=1e-8, atol=1e-8)
    return sol.y[0], sol.y[1]


# ---------------------------------------------------------------------------
# 2b) Fast batched solver (used by the simulator for many short windows)
# ---------------------------------------------------------------------------
def simulate_batch(phi0, phidot0, f_nat, D, fs, n_samples):
    """Classical 4th-order Runge-Kutta with step 1/fs for a whole batch at once.

    All inputs except fs, n_samples are 1-D arrays of length B (one entry per
    trajectory). The loop runs over time; each step updates all B trajectories
    with vectorized numpy operations. Returns arrays of shape (B, n_samples).

    Step-size check: one oscillation at ~810 Hz spans fs/810 ~ 75 samples, i.e.
    w0*dt ~ 0.083 rad per step. RK4's local error scales with (w0*dt)^5 ~ 4e-6,
    which is far below the noise level (verified in test_mmr_model.py).
    """
    dt = 1.0 / fs
    w0sq = (2 * np.pi * np.asarray(f_nat, float)) ** 2
    D = np.asarray(D, float)

    def acc(p, v):                      # phi'' as a function of the state
        return -w0sq * np.sin(p) - D * v

    p = np.array(phi0, float)
    v = np.array(phidot0, float)
    P = np.empty((p.size, n_samples))
    V = np.empty((p.size, n_samples))
    for i in range(n_samples):
        P[:, i], V[:, i] = p, v
        k1p, k1v = v, acc(p, v)
        k2p, k2v = v + 0.5 * dt * k1v, acc(p + 0.5 * dt * k1p, v + 0.5 * dt * k1v)
        k3p, k3v = v + 0.5 * dt * k2v, acc(p + 0.5 * dt * k2p, v + 0.5 * dt * k2v)
        k4p, k4v = v + dt * k3v, acc(p + dt * k3p, v + dt * k3v)
        p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return P, V


# ---------------------------------------------------------------------------
# 3) From rotor motion to coil signals
# ---------------------------------------------------------------------------
def signal_from_state(phi, phidot, Sv, Su):
    """Receive-coil signals, Eq. (2).

    theta_v = phidot*cos(phi) contains mainly the fundamental frequency,
    theta_u = -phidot*sin(phi) contains mainly the second harmonic (2f).
    phi, phidot: arrays (..., N). Sv, Su: arrays (C,) or (..., C).
    Returns (..., C, N).
    """
    theta_v = phidot * np.cos(phi)
    theta_u = -phidot * np.sin(phi)
    Sv = np.asarray(Sv, float)[..., :, None]
    Su = np.asarray(Su, float)[..., :, None]
    return Sv * theta_v[..., None, :] + Su * theta_u[..., None, :]


# ---------------------------------------------------------------------------
# 4) Target: instantaneous amplitude and frequency
# ---------------------------------------------------------------------------
def amplitude_from_state(phi, phidot, f_nat):
    """Instantaneous oscillation amplitude from the mechanical energy.

    Per unit inertia, E = 0.5*phidot^2 + w0^2*(1 - cos(phi)). At the turning
    point (phidot = 0, phi = phi_amp) all energy is potential, so
    phi_amp = arccos(1 - E / w0^2). This gives a smooth amplitude at every
    sample, not only at the peaks.
    """
    w0sq = (2 * np.pi * np.asarray(f_nat, float)) ** 2
    E = 0.5 * phidot**2 + w0sq * (1.0 - np.cos(phi))
    return np.arccos(np.clip(1.0 - E / w0sq, -1.0, 1.0))


def frequency_from_amplitude(phi_amp, f_nat):
    """Oscillation frequency of the undamped pendulum, Eq. (3).

    scipy's ellipk(m) uses the parameter m = k^2, same as Julia's
    SpecialFunctions.ellipk, so m = sin^2(phi_amp/2).
    Assumption: damping is slow (D << w0), so at each instant the motion is
    close to an undamped oscillation with the current amplitude.
    """
    m = np.sin(np.asarray(phi_amp) / 2.0) ** 2
    return np.pi / (2.0 * ellipk(m)) * f_nat


def instantaneous_frequency(phi, phidot, f_nat):
    """Target label: instantaneous frequency [Hz] at every sample."""
    return frequency_from_amplitude(amplitude_from_state(phi, phidot, f_nat), f_nat)

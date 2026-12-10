"""Fit helpers shared by the pulsed (06c) and continuous (06d) dynamical decoupling nodes."""

import numpy as np
from scipy.optimize import least_squares

ALPHA_BOUNDS = (1.0, 3.0)  # stretch exponent: 1 = exponential, 2 = Gaussian
ALPHA_RELIABLE_MAX = 1.5  # above this, the first-order noise spectrum is unreliable
FLOOR_SHIFT_SIGMA = 3.0  # decay floor vs reference: flag if > 3 sigma ...
FLOOR_SHIFT_MIN_FRACTION = 0.05  # ... and > 5% of the amplitude
NOISE_FIT_F_REF_HZ = 1e6  # reference frequency of S_f(f) = A (f_ref / f)^beta + C


def fit_noise_power_law(f_hz, psd, psd_err, alpha=None, min_points: int = 4):
    """Fit S_f(f) = A * (F_REF / f)^beta + C in log space, weighted by the relative errors.

    Only points with positive PSD, finite relative error below 100% and alpha <= ALPHA_RELIABLE_MAX are used.
    Returns a dict with amplitude (A, Hz at F_REF), exponent (beta), floor (C, Hz) and their errors, or None if there
    are fewer than min_points usable points, the fit fails, or the power law is not constrained by the data (beta at
    its bounds or A not resolved from zero).
    """
    f_hz, psd, psd_err = (np.asarray(x, dtype=float) for x in (f_hz, psd, psd_err))
    use = np.isfinite(f_hz) & np.isfinite(psd) & (psd > 0) & np.isfinite(psd_err) & (psd_err > 0) & (psd_err < psd)
    if alpha is not None:
        use &= np.asarray(alpha) <= ALPHA_RELIABLE_MAX
    if np.count_nonzero(use) < min_points:
        return None
    x, y, sigma_log = NOISE_FIT_F_REF_HZ / f_hz[use], psd[use], psd_err[use] / psd[use]
    scale = float(np.max(y))

    def model(p):
        return p[0] * x ** p[1] + p[2]

    def residuals(p):
        return (np.log(model(p)) - np.log(y / scale)) / sigma_log

    p0 = [float(np.median(y / scale)), 1.0, float(np.min(y / scale)) / 2]
    lower, upper = [1e-9, 0.0, 0.0], [np.inf, 3.0, np.inf]
    try:
        fit = least_squares(residuals, p0, bounds=(lower, upper))
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not fit.success:
        return None
    dof = max(len(y) - 3, 1)
    try:
        cov = np.linalg.pinv(fit.jac.T @ fit.jac) * max(2 * fit.cost / dof, 1.0)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err = np.full(3, np.nan)
    A, beta, C = fit.x
    if not (lower[1] + 1e-3 < beta < upper[1] - 1e-3) or not (err[0] < A):
        return None
    return {
        "chi2": 2 * fit.cost / dof,
        "amplitude": A * scale,
        "amplitude_error": err[0] * scale,
        "exponent": beta,
        "exponent_error": err[1],
        "floor": C * scale,
        "floor_error": err[2] * scale,
    }


def fit_noise_lorentzian(f_hz, psd, psd_err, alpha=None, min_points: int = 4):
    """Fit S_f(f) = S0 / (1 + (f / f_c)^2) + C in log space, weighted by the relative errors.

    A Lorentzian is the spectrum of noise with a single correlation time 1 / (2 pi f_c), e.g. dephasing by residual
    thermal photons in the readout resonator (f_c ~ kappa / 2 pi). Same point selection as fit_noise_power_law.
    Returns a dict with level (S0, Hz), corner (f_c, Hz), floor (C, Hz), their errors and chi2 (log-space, per degree
    of freedom), or None if there are too few points, the fit fails, or the corner is not inside the measured band
    (f_c at its bounds or S0 not resolved from zero).
    """
    f_hz, psd, psd_err = (np.asarray(x, dtype=float) for x in (f_hz, psd, psd_err))
    use = np.isfinite(f_hz) & np.isfinite(psd) & (psd > 0) & np.isfinite(psd_err) & (psd_err > 0) & (psd_err < psd)
    if alpha is not None:
        use &= np.asarray(alpha) <= ALPHA_RELIABLE_MAX
    if np.count_nonzero(use) < min_points:
        return None
    f_mhz, y, sigma_log = f_hz[use] / 1e6, psd[use], psd_err[use] / psd[use]
    scale = float(np.max(y))
    lo, hi = 0.5 * float(np.min(f_mhz)), 2.0 * float(np.max(f_mhz))

    def model(p):
        return p[0] / (1 + (f_mhz / p[1]) ** 2) + p[2]

    def residuals(p):
        return (np.log(model(p)) - np.log(y / scale)) / sigma_log

    p0 = [float(np.max(y / scale)), float(np.sqrt(lo * hi)), float(np.min(y / scale)) / 4]
    lower, upper = [1e-9, lo, 0.0], [np.inf, hi, np.inf]
    try:
        fit = least_squares(residuals, p0, bounds=(lower, upper))
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not fit.success:
        return None
    dof = max(len(y) - 3, 1)
    try:
        cov = np.linalg.pinv(fit.jac.T @ fit.jac) * max(2 * fit.cost / dof, 1.0)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err = np.full(3, np.nan)
    S0, fc, C = fit.x
    if not (lo * 1.01 < fc < hi * 0.99) or not (err[0] < S0):
        return None
    return {
        "chi2": 2 * fit.cost / dof,
        "level": S0 * scale,
        "level_error": err[0] * scale,
        "corner": fc * 1e6,
        "corner_error": err[1] * 1e6,
        "floor": C * scale,
        "floor_error": err[2] * scale,
    }


def _floor_shifted(res: dict) -> np.ndarray:
    """Curves whose offset differs from the fewest-pulse curve by > FLOOR_SHIFT_SIGMA sigma and > a fraction of their
    amplitude."""
    shift, err = res["floor_shift"], res["floor_shift_error"]
    significant = np.abs(shift) > FLOOR_SHIFT_SIGMA * err
    return significant & (np.abs(shift) > FLOOR_SHIFT_MIN_FRACTION * np.abs(res["amplitude"]))


def _joint_stretched_exp_fit(t: np.ndarray, y: np.ndarray, window_ns: float, num_rounds: int = 1):
    """Fit y[n, :] = a_n * exp(-(t[n, :] / T2_n)^alpha_n) + offset_n for all curves (each with its own dephased level).

    Returns a dict with per-curve offset, its shift relative to the first (fewest pulses) curve, amplitude, T2, alpha
    (with errors), the average error per round over M windows p_n = (1 - exp(-(M window / T2_n)^alpha_n / M)) / 2 with
    its error (propagated with the T2-alpha correlation) and the residual standard deviation, or None if the fit fails.
    """
    n = y.shape[0]
    valid = np.isfinite(y) & np.isfinite(t)
    if not np.any(valid):
        return None
    off0 = np.array([np.mean(y[i, valid[i]][-3:]) for i in range(n)])
    a0 = y[:, 0] - off0
    k = y.shape[1] // 3
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma0 = -np.log(np.clip((y[:, k] - off0) / a0, 0.05, 0.95)) / (t[:, k] - t[:, 0])
    gamma0 = np.where(np.isfinite(gamma0) & (gamma0 > 0), gamma0, 1 / np.nanmax(t))
    # Rates scaled by the longest time so that all parameters are of order 1
    t_scale = float(np.nanmax(t))
    p0 = np.concatenate([off0, a0, gamma0 * t_scale, np.full(n, 1.2)])
    lower = np.concatenate([np.full(2 * n, -np.inf), np.zeros(n), np.full(n, ALPHA_BOUNDS[0])])
    upper = np.concatenate([np.full(3 * n, np.inf), np.full(n, ALPHA_BOUNDS[1])])
    io, ia, ig, ial = (slice(k_ * n, (k_ + 1) * n) for k_ in range(4))

    def residuals(p):
        a, g, al = p[ia, None], p[ig, None], p[ial, None]
        return (a * np.exp(-((g * t / t_scale) ** al)) + p[io, None] - y)[valid]

    try:
        fit = least_squares(residuals, p0, bounds=(lower, upper))
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not fit.success:
        return None

    p = fit.x
    dof = max(np.count_nonzero(valid) - len(p), 1)
    residual_var = 2 * fit.cost / dof
    try:
        cov = np.linalg.pinv(fit.jac.T @ fit.jac) * residual_var
    except np.linalg.LinAlgError:
        cov = np.full((len(p), len(p)), np.nan)
    var = np.clip(np.diag(cov), 0, None)

    offsets = p[io]
    shift = offsets - offsets[0]
    shift_var = np.array([var[i] + var[0] - 2 * cov[i, 0] for i in range(n)])

    g, al = p[ig], p[ial]
    g_var, al_var = var[ig], var[ial]
    g_al_cov = np.array([cov[2 * n + i, 3 * n + i] for i in range(n)])
    with np.errstate(divide="ignore", invalid="ignore"):
        T2 = np.where(g > 0, t_scale / g, np.nan)
        T2_err = T2 * np.sqrt(g_var) / g
        # p = (1 - exp(-x / M)) / 2 with x = (M window / T2)^alpha, error propagated with the T2-alpha correlation
        u = g * num_rounds * window_ns / t_scale
        x = u**al
        p_round = (1 - np.exp(-x / num_rounds)) / 2
        dp_dx = np.exp(-x / num_rounds) / (2 * num_rounds)
        dx_dg = al * x / g
        dx_dal = x * np.log(u)
        p_round_err = dp_dx * np.sqrt(
            np.clip(dx_dg**2 * g_var + dx_dal**2 * al_var + 2 * dx_dg * dx_dal * g_al_cov, 0, None)
        )
    return {
        "offset": offsets,
        "offset_error": np.sqrt(var[io]),
        "floor_shift": shift,
        "floor_shift_error": np.sqrt(np.clip(shift_var, 0, None)),
        "amplitude": p[ia],
        "T2": T2,
        "T2_error": T2_err,
        "alpha": al,
        "alpha_error": np.sqrt(al_var),
        "p_round": p_round,
        "p_round_error": p_round_err,
        "residual_std": float(np.sqrt(residual_var)),
    }

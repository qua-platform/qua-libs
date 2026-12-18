"""Fit and tau selection of the pulsed DD node (06c_pulsed_dynamical_decoupling)."""

import logging
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
from scipy.optimize import least_squares

from quam_builder.architecture.superconducting.custom_gates import EchoMacro
from qualibrate import QualibrationNode

from qualibration_libs.data import convert_IQ_to_V

from .fitting import (
    ALPHA_BOUNDS,
    FLOOR_SHIFT_MIN_FRACTION,
    FLOOR_SHIFT_SIGMA,
    _joint_stretched_exp_fit,
    fit_noise_lorentzian,
    fit_noise_power_law,
)

MAX_RELATIVE_T2_ERROR_FOR_BEST = 0.3  # noisier T2 values cannot set the reference
DECAYED_FRACTION = 0.1  # points where the fitted decay is below this fraction of the amplitude test the floor
MIN_DECAYED_POINTS = 3


@dataclass
class TauFitParameters:
    """Dynamical decoupling result for one qubit. tau_opt and the T2 values go to the state."""

    sequence: str
    """Name of the DD sequence (e.g. "CPMG", "XY4")."""
    states: List[str]
    """Initial states measured, relative to the sequence's reference axis ("parallel", "perpendicular")."""
    tau_opt: float
    """Selected pulse half-spacing tau, in s. Pi pulses are 2 tau apart (edge to edge)."""
    T2_avg: float
    """State-averaged T2 at tau_opt, in s: 1 / mean over states of 1 / T2 (the mean decay rate)."""
    T2_avg_error: float
    T2: Dict[str, float]
    """T2 per state at tau_opt, in s."""
    T2_error: Dict[str, float]
    alpha: Dict[str, float]
    """Stretch exponent per state at tau_opt."""
    tau_best: float
    """Tau with the longest state-averaged T2, in s."""
    T2_avg_best: float
    at_boundary: bool
    """True if the best or the selected tau lies at the edge of the scanned range."""
    noise_amplitude: float
    """Noise spectrum fit S_f(f) = A * (1 MHz / f)^beta + C (parallel state): A, one-sided PSD at 1 MHz in Hz (NaN if
    not fitted)."""
    noise_amplitude_error: float
    noise_exponent: float
    """Noise spectrum fit: beta (1 = 1/f noise, 0 = white)."""
    noise_exponent_error: float
    noise_floor: float
    """Noise spectrum fit: white floor C in Hz."""
    noise_floor_error: float
    noise_lorentzian_level: float
    """Lorentzian fit S_f(f) = S0 / (1 + (f / f_c)^2) + C (parallel state): S0, low-frequency PSD in Hz (NaN if not
    fitted)."""
    noise_lorentzian_level_error: float
    noise_lorentzian_corner: float
    """Lorentzian fit: corner frequency f_c in Hz (noise correlation time 1 / (2 pi f_c))."""
    noise_lorentzian_corner_error: float
    noise_lorentzian_floor: float
    noise_lorentzian_floor_error: float
    noise_model: str
    """Better-fitting noise model: "power_law", "lorentzian" or "none"."""
    floor_shifted_tau: Dict[str, List[float]]
    """Per state, the taus (s) whose decayed points settle away from the shared floor (leakage/heating suspected).
    A tau shifted in any state is excluded from the decision."""
    success: bool


def log_tau_fitted_results(fit_results: Dict, log_callable=None):
    """Logs the node-specific fitted results for all qubits."""
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, r in fit_results.items():
        s = f"Results for qubit {q} ({r['sequence']}): "
        if not r["success"]:
            log_callable(s + "FAIL!")
            continue
        per_state = ", ".join(
            f"{st} {1e6 * r['T2'][st]:.1f} +/- {1e6 * r['T2_error'][st]:.1f} us" for st in r["states"]
        )
        s += (
            f"tau_opt = {1e9 * r['tau_opt']:.0f} ns | T2 avg = {1e6 * r['T2_avg']:.1f} +/- "
            f"{1e6 * r['T2_avg_error']:.1f} us ({per_state}) | best avg: {1e6 * r['T2_avg_best']:.1f} us at "
            f"tau = {1e9 * r['tau_best']:.0f} ns"
        )
        if r["at_boundary"]:
            s += " | WARNING: optimum at the edge of the scanned tau range"
        if r.get("noise_model") == "lorentzian":
            s += (
                f" | noise (Lorentzian): S0 = {r['noise_lorentzian_level']:.3g} Hz, "
                f"f_c = {1e-6 * r['noise_lorentzian_corner']:.2f} MHz, C = {r['noise_lorentzian_floor']:.3g} Hz"
            )
        elif r.get("noise_model") == "power_law":
            s += (
                f" | noise (power law): S_f = {r['noise_amplitude']:.3g} Hz (1 MHz / f)^{r['noise_exponent']:.2f}"
                f" + {r['noise_floor']:.3g} Hz"
            )
        shifted = {st: v for st, v in r["floor_shifted_tau"].items() if v}
        if shifted:
            s += " | WARNING: decay level shifted for " + "; ".join(
                f"{st} at tau = {[round(1e9 * t) for t in v]} ns" for st, v in shifted.items()
            )
        log_callable(s + " SUCCESS!")


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode):
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    return ds


def fit_tau_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, Dict[str, TauFitParameters]]:
    """Fit the decay curves (one per tau) and select tau for each qubit."""
    signal = ds.state if node.parameters.use_state_discrimination else ds.I
    qubits = node.namespace["qubits"]
    return fit_dd_tau_data(
        signal,
        max_relative_T2_loss=node.parameters.decision.max_relative_T2_loss,
        uncertainty_margin_sigma=node.parameters.decision.uncertainty_margin_sigma,
        T1={q.name: q.T1 for q in qubits},
        pi_length_ns={q.name: float(q.xy.operations["x180"].length) for q in qubits},
        fit_noise_spectrum=node.parameters.visualization.show_noise_spectrum,
    )


def fit_dd_tau_data(
    signal: xr.DataArray,
    max_relative_T2_loss: float = 0.05,
    uncertainty_margin_sigma: float = 1.0,
    T1: Optional[Dict[str, Optional[float]]] = None,
    pi_length_ns: Optional[Dict[str, float]] = None,
    fit_noise_spectrum: bool = True,
) -> Tuple[xr.Dataset, Dict[str, TauFitParameters]]:
    """Fit a signal with dims (qubit, initial_state, tau, point) and a time coordinate (qubit, tau, point) in ns, then select
    tau on the state-averaged T2. A signal without a state dim is treated as a single "parallel" state.

    Each state is fitted with fit_shared_floor_curves. The states are combined as an average decay rate,
    T2_avg = 1 / mean(1 / T2), which is what an arbitrary equator state sees.

    With pi_length_ns (per qubit), the first-order dephasing noise spectrum is added (see add_tau_noise_spectrum)."""
    if "initial_state" not in signal.dims:
        signal = signal.expand_dims(initial_state=["parallel"])
    states = [str(x) for x in signal.initial_state.values]
    ds_fit = xr.concat(
        [fit_shared_floor_curves(signal.sel(initial_state=st), "tau") for st in states], dim="initial_state"
    )
    ds_fit = ds_fit.assign_coords(initial_state=states)
    rate = 1 / ds_fit.T2
    rate_err = ds_fit.T2_error / ds_fit.T2**2
    rate_avg = rate.mean("initial_state", skipna=False)
    rate_avg_err = np.sqrt((rate_err**2).sum("initial_state", skipna=False)) / len(states)
    ds_fit["T2_avg"] = 1 / rate_avg
    ds_fit["T2_avg_error"] = rate_avg_err / rate_avg**2
    ds_fit.T2_avg.attrs = {"long_name": "state-averaged T2, 1 / mean(1 / T2)", "units": "ns"}
    ds_fit = add_tau_noise_spectrum(ds_fit, T1 or {}, pi_length_ns, fit_noise_spectrum)
    return _select_tau(ds_fit, max_relative_T2_loss, uncertainty_margin_sigma)


def add_tau_noise_spectrum(
    ds_fit: xr.Dataset,
    T1: Dict[str, Optional[float]],
    pi_length_ns: Optional[Dict[str, float]],
    fit: bool = True,
) -> xr.Dataset:
    """First-order (Cywinski et al.) dephasing noise spectrum from T2(tau).

    Pi pulses are 2 tau + t_pi apart (centre to centre), so the filter function peaks at f0 = 1 / (2 (2 tau + t_pi)).
    Keeping only this fundamental, the one-sided frequency-noise PSD is S_f(f0) = 1 / (8 T_phi) with the pure dephasing
    rate 1 / T_phi = 1 / T2 - 1 / (2 T1). The parallel state's T2 is used: it is the least sensitive to pulse errors,
    which would otherwise read as noise. Floor-shifted points are left out. If fit is True, the reliable points
    (alpha <= ALPHA_RELIABLE_MAX) are fitted to two models with three parameters each: a power law
    S_f = A (1 MHz / f)^beta + C (many slow fluctuators, 1/f-like) and a Lorentzian S_f = S0 / (1 + (f / f_c)^2) + C
    (one correlation time, e.g. residual thermal photons with f_c ~ kappa / 2 pi). The model with the lower chi2 is
    reported in noise_model. Without pi_length_ns all noise variables are NaN.
    """
    qubits = ds_fit.qubit.values
    state = "parallel" if "parallel" in ds_fit.initial_state.values else ds_fit.initial_state.values[0]
    s = ds_fit.sel(initial_state=state)
    t_pi = xr.DataArray(
        [float(pi_length_ns[q]) if pi_length_ns and q in pi_length_ns else np.nan for q in qubits],
        coords={"qubit": qubits},
    )
    T1_ns = xr.DataArray([1e9 * T1[q] if T1.get(q) else np.inf for q in qubits], coords={"qubit": qubits})
    gamma_phi = 1e9 * (1 / s.T2 - 1 / (2 * T1_ns))  # 1/s
    gamma_phi_err = 1e9 * s.T2_error / s.T2**2
    ok = (gamma_phi > 0) & ~s.floor_shifted
    ds_fit["noise_frequency"] = 1e9 / (2 * (2 * ds_fit.tau + t_pi))
    ds_fit["noise_frequency"].attrs = {"long_name": "DD filter frequency f0 = 1 / (2 pulse spacing)", "units": "Hz"}
    ds_fit["noise_psd"] = (gamma_phi / 8).where(ok)
    ds_fit["noise_psd"].attrs = {"long_name": f"one-sided frequency-noise PSD S_f(f0), {state} state", "units": "Hz"}
    ds_fit["noise_psd_error"] = (gamma_phi_err / 8).where(ok)
    ds_fit["noise_alpha"] = s.alpha
    ds_fit["T1_subtracted"] = np.isfinite(T1_ns)
    n = len(qubits)
    power = {
        k: np.full(n, np.nan)
        for k in ("chi2", "amplitude", "exponent", "floor", "amplitude_error", "exponent_error", "floor_error")
    }
    lor = {
        k: np.full(n, np.nan)
        for k in ("chi2", "level", "corner", "floor", "level_error", "corner_error", "floor_error")
    }
    model = np.array(["none"] * n, dtype=object)
    if fit:
        for iq, q in enumerate(qubits):
            f = ds_fit.sel(qubit=q)
            args = (f.noise_frequency.values, f.noise_psd.values, f.noise_psd_error.values, f.noise_alpha.values)
            res_p, res_l = fit_noise_power_law(*args), fit_noise_lorentzian(*args)
            for res, out in ((res_p, power), (res_l, lor)):
                if res is not None:
                    for k, v in res.items():
                        out[k][iq] = v
            if res_p is not None or res_l is not None:
                chi_p = res_p["chi2"] if res_p is not None else np.inf
                chi_l = res_l["chi2"] if res_l is not None else np.inf
                model[iq] = "lorentzian" if chi_l < chi_p else "power_law"
    for k, v in power.items():
        ds_fit[f"noise_fit_{k}"] = (("qubit",), v)
    for k, v in lor.items():
        ds_fit[f"noise_lor_{k}"] = (("qubit",), v)
    ds_fit["noise_model"] = (("qubit",), model.astype(str))
    return ds_fit


def fit_shared_floor_curves(signal: xr.DataArray, curve_dim: str) -> xr.Dataset:
    """Fit a signal with dims (qubit, curve_dim, point) and a time coordinate (qubit, curve_dim, point) in ns.

    All curves of a qubit are fitted jointly to a_tau * exp(-(t / T2_tau)^alpha_tau) + floor, with ONE floor shared by
    all tau (the fully dephased level does not depend on the pulse spacing). Sharing it keeps slow decays, which do
    not reach the floor within the scan, from trading the floor against T2. Curves whose decayed points settle away
    from the shared floor are flagged (leakage/heating suspected).
    """
    signal = signal.transpose("qubit", curve_dim, "point")
    tau = signal[curve_dim].values
    n_q, n_tau = signal.sizes["qubit"], len(tau)
    keys = ("offset", "offset_error", "amplitude", "T2", "T2_error", "alpha", "alpha_error", "floor_shift")
    out = {k: np.full((n_q, n_tau), np.nan) for k in keys}
    floor_shifted = np.zeros((n_q, n_tau), dtype=bool)
    fit_curve = np.full(signal.shape, np.nan)
    for iq in range(n_q):
        t = signal.time.values[iq]
        y = signal.values[iq]
        free = _joint_stretched_exp_fit(t, y, window_ns=1.0)
        res = _joint_fit_shared_floor(t, y)
        if res is None:
            continue
        shifted = _floor_shifted_vs_shared(t, free, res) if free is not None else np.zeros(n_tau, dtype=bool)
        if np.any(shifted) and not np.all(shifted):
            # Refit the shared floor without the shifted curves; those keep their own-floor fit (for display only,
            # they are excluded from the decision)
            y_masked = np.where(shifted[:, None], np.nan, y)
            res = _joint_fit_shared_floor(t, y_masked)
            if res is None:
                continue
            for k in ("offset", "offset_error", "amplitude", "T2", "T2_error", "alpha", "alpha_error"):
                res[k] = np.where(shifted, free[k], res[k])
            own = free["amplitude"][:, None] * np.exp(-((t / free["T2"][:, None]) ** free["alpha"][:, None]))
            res["fit"] = np.where(shifted[:, None], own + free["offset"][:, None], res["fit"])
            res["floor_shift"] = free["offset"] - res["offset"][~shifted][0]
        for k in out:
            out[k][iq] = res[k]
        floor_shifted[iq] = shifted
        fit_curve[iq] = res["fit"]

    dims2 = ["qubit", curve_dim]
    units = {"T2": "ns", "T2_error": "ns"}
    ds_fit = xr.Dataset(
        {k: (dims2, v, {"units": units[k]} if k in units else {}) for k, v in out.items()},
        coords=signal.coords,
    )
    ds_fit["floor_shifted"] = (dims2, floor_shifted)
    ds_fit["signal"] = signal
    ds_fit["fit"] = (signal.dims, fit_curve)
    ds_fit["coherence"] = (signal - ds_fit.offset) / ds_fit.amplitude
    return ds_fit


def _joint_fit_shared_floor(t: np.ndarray, y: np.ndarray):
    """Fit y[n, :] = a_n * exp(-(t[n, :] / T2_n)^alpha_n) + floor for all curves n, with one shared floor.

    Curves that are all NaN are ignored. Returns per-curve amplitude, T2, alpha (with errors), the shared floor
    (broadcast per curve) and the fitted curves, or None if the fit fails.
    """
    n = y.shape[0]
    valid = np.isfinite(y) & np.isfinite(t)
    if not np.any(valid):
        return None
    # Initial floor: the lowest of the per-curve tail means (fast decays reach the floor)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        floor0 = float(np.nanmin([np.mean(y[i, valid[i]][-3:]) for i in range(n)]))
    a0 = np.nan_to_num(y[:, 0] - floor0, nan=1.0)  # masked (all-NaN) curves: any finite start
    k = y.shape[1] // 3
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma0 = -np.log(np.clip((y[:, k] - floor0) / a0, 0.05, 0.95)) / (t[:, k] - t[:, 0])
    gamma0 = np.where(np.isfinite(gamma0) & (gamma0 > 0), gamma0, 1 / np.nanmax(t))
    t_scale = float(np.nanmax(t))
    p0 = np.concatenate([[floor0], a0, gamma0 * t_scale, np.full(n, 1.2)])
    lower = np.concatenate([[-np.inf], np.full(n, -np.inf), np.zeros(n), np.full(n, ALPHA_BOUNDS[0])])
    upper = np.concatenate([[np.inf], np.full(2 * n, np.inf), np.full(n, ALPHA_BOUNDS[1])])
    ia, ig, ial = (slice(1 + k_ * n, 1 + (k_ + 1) * n) for k_ in range(3))

    def model(p):
        a, g, al = p[ia, None], p[ig, None], p[ial, None]
        return a * np.exp(-((g * t / t_scale) ** al)) + p[0]

    try:
        fit = least_squares(lambda p: (model(p) - y)[valid], p0, bounds=(lower, upper))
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
    g, a = p[ig], p[ia]
    with np.errstate(divide="ignore", invalid="ignore"):
        T2 = np.where(g > 0, t_scale / g, np.nan)
        T2_err = T2 * np.sqrt(var[ig]) / g

    curve = model(p)
    return {
        "offset": np.full(n, p[0]),
        "offset_error": np.full(n, np.sqrt(var[0])),
        "amplitude": a,
        "T2": T2,
        "T2_error": T2_err,
        "alpha": p[ial],
        "alpha_error": np.sqrt(var[ial]),
        "floor_shift": np.full(n, np.nan),
        "fit": curve,
    }


def _floor_shifted_vs_shared(t: np.ndarray, free: dict, shared: dict) -> np.ndarray:
    """Curves that reached their own floor (per-curve fit, >= MIN_DECAYED_POINTS points below DECAYED_FRACTION of the
    amplitude) and whose floor differs from the reference floor by > FLOOR_SHIFT_SIGMA sigma and > a fraction of the
    amplitude. Also stores the difference in shared["floor_shift"].

    The reference is the median own-floor of the curves that reached their floor (at least 3), not the shared-fit
    floor: one outlier curve can pull the shared fit and would then make every normal curve look shifted (qB3, #118).
    """
    a, T2, al, off, off_err = (free[k] for k in ("amplitude", "T2", "alpha", "offset", "offset_error"))
    with np.errstate(invalid="ignore", over="ignore"):
        decayed = np.exp(-((t / T2[:, None]) ** al[:, None])) < DECAYED_FRACTION
    reached = np.count_nonzero(decayed & np.isfinite(t), axis=1) >= MIN_DECAYED_POINTS
    if np.count_nonzero(reached) >= 3:
        ref = float(np.median(off[reached]))
        ref_err = 0.0
    else:
        ref, ref_err = shared["offset"], shared["offset_error"]
    shift = off - ref
    err = np.hypot(off_err, ref_err)
    shared["floor_shift"] = np.where(reached, shift, np.nan)
    return reached & (np.abs(shift) > FLOOR_SHIFT_SIGMA * err) & (np.abs(shift) > FLOOR_SHIFT_MIN_FRACTION * np.abs(a))


def _select_tau(ds_fit: xr.Dataset, max_loss: float, margin_sigma: float):
    """The best tau has the longest state-averaged T2 among the well-measured points (relative error <= 30%). The
    selection is the longest tau whose averaged T2 is within max_loss (relative) of the best, allowing margin_sigma
    standard errors of that tau's own value. A tau with a floor shift in any state is excluded."""
    T, T_err = ds_fit.T2_avg, ds_fit.T2_avg_error
    ds_fit["valid"] = np.isfinite(T) & np.isfinite(T_err) & (T_err < T) & ~ds_fit.floor_shifted.any("initial_state")
    sequence = str(ds_fit.sequence.values) if "sequence" in ds_fit.coords else "CPMG"
    states = [str(x) for x in ds_fit.initial_state.values]
    tau = ds_fit.tau.values
    coords = {"qubit": ds_fit.qubit.values}
    tau_sel, tau_best, success = [], [], []
    fit_results = {}
    for q in ds_fit.qubit.values:
        f = ds_fit.sel(qubit=q)
        Tq, Tq_err = f.T2_avg.where(f.valid).values, f.T2_avg_error.values
        precise = np.isfinite(Tq) & (Tq_err <= MAX_RELATIVE_T2_ERROR_FOR_BEST * Tq)
        ok = bool(np.any(precise))
        i_best = i_sel = 0
        if ok:
            i_best = int(np.nanargmax(np.where(precise, Tq, np.nan)))
            margin = margin_sigma * Tq_err
            margin[i_best] = 0.0
            accepted = np.isfinite(Tq) & (Tq >= (1 - max_loss) * Tq[i_best] - margin)
            i_sel = int(np.flatnonzero(accepted).max())
        sel = f.isel(tau=i_sel)
        success.append(ok)
        tau_sel.append(float(tau[i_sel]))
        tau_best.append(float(tau[i_best]))
        fit_results[str(q)] = TauFitParameters(
            sequence=sequence,
            states=states,
            tau_opt=1e-9 * float(tau[i_sel]),
            T2_avg=1e-9 * float(sel.T2_avg),
            T2_avg_error=1e-9 * float(sel.T2_avg_error),
            T2={st: 1e-9 * float(sel.T2.sel(initial_state=st)) for st in states},
            T2_error={st: 1e-9 * float(sel.T2_error.sel(initial_state=st)) for st in states},
            alpha={st: float(sel.alpha.sel(initial_state=st)) for st in states},
            tau_best=1e-9 * float(tau[i_best]),
            T2_avg_best=1e-9 * float(Tq[i_best]) if ok else np.nan,
            at_boundary=ok and _at_edge(i_best, i_sel, len(tau)),
            **{
                f"noise_{k}": float(f[f"noise_fit_{k}"]) if f"noise_fit_{k}" in f else np.nan
                for k in ("amplitude", "amplitude_error", "exponent", "exponent_error", "floor", "floor_error")
            },
            **{
                f"noise_lorentzian_{k}": float(f[f"noise_lor_{k}"]) if f"noise_lor_{k}" in f else np.nan
                for k in ("level", "level_error", "corner", "corner_error", "floor", "floor_error")
            },
            noise_model=str(f.noise_model.values) if "noise_model" in f else "none",
            floor_shifted_tau={
                st: [1e-9 * float(t) for t in tau[f.floor_shifted.sel(initial_state=st).values]] for st in states
            },
            success=ok,
        )
    ds_fit["tau_selected"] = xr.DataArray(tau_sel, coords=coords)
    ds_fit["tau_best"] = xr.DataArray(tau_best, coords=coords)
    ds_fit["max_relative_T2_loss"] = max_loss
    ds_fit["success"] = xr.DataArray(success, coords=coords)
    return ds_fit, fit_results


def _at_edge(i_best: int, i_sel: int, n: int) -> bool:
    """True if the best tau is the shortest scanned (shorter could be better) or the selection is the longest
    scanned (longer could still be within the budget)."""
    return n > 1 and (i_best == 0 or i_sel == n - 1)


#: Idle-protection variant -> qubit field holding its coherence time.
DD_VARIANTS = {"dd_echo": "T2echo", "dd_pulsed": "T2dd", "dd_cw": "T2dd_cw"}


def select_dd_reference(qubit, errors: Optional[Dict[str, float]] = None, margin_sigma: float = 1.0) -> str:
    """Point qubit.macros["dd"] at the variant with the longest T2 (the echo if none is known); return its name.

    Each T2 counts minus margin_sigma times its error (errors by variant name, 0 if not given), so a variant has to
    win by more than its error bar.
    """
    errors = errors or {}
    if "dd_echo" not in qubit.macros:
        qubit.macros["dd_echo"] = EchoMacro()
    T2 = {name: getattr(qubit, field, None) for name, field in DD_VARIANTS.items() if name in qubit.macros}
    score = {n: t - margin_sigma * errors.get(n, 0.0) for n, t in T2.items() if t is not None and np.isfinite(t)}
    choice = max(score, key=score.get) if score else "dd_echo"
    qubit.macros["dd"] = f"#./{choice}"
    return choice

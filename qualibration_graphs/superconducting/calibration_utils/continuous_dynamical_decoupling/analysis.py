"""Fit and Rabi-frequency selection of the spin-locking node (06d_continuous_dynamical_decoupling)."""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr

from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V

from calibration_utils.pulsed_dynamical_decoupling.fitting import _floor_shifted, _joint_stretched_exp_fit
from calibration_utils.pulsed_dynamical_decoupling.analysis import MAX_RELATIVE_T2_ERROR_FOR_BEST


@dataclass
class SpinLockFitParameters:
    """Spin-locking result for one qubit. The selected Omega, its amplitude scale and the T1rho values go to the
    state."""

    lock_axis: str
    """Equator axis of the lock drive ("x" or "y")."""
    rotary_echo: bool
    cases: List[str]
    """Initial states measured relative to the lock axis ("parallel", "perpendicular")."""
    rabi_frequency: float
    """Selected lock Rabi frequency Omega, in Hz (nominal, from the pi-pulse area)."""
    amplitude_scale: float
    """amp() scale of the lock operation giving the selected Omega."""
    T1rho_avg: float
    """State-averaged decay time at the selected Omega, in s: 1 / mean over cases of 1 / T1rho (average rate)."""
    T1rho_avg_error: float
    T1rho: Dict[str, float]
    """Decay time per case at the selected Omega, in s."""
    T1rho_error: Dict[str, float]
    alpha: Dict[str, float]
    """Stretch exponent per case at the selected Omega."""
    rabi_frequency_best: float
    """Omega with the longest state-averaged T1rho, in Hz."""
    T1rho_avg_best: float
    at_boundary: bool
    """True if the best Omega is the highest scanned (higher could be better) or the selection is the lowest scanned."""
    floor_shifted: Dict[str, List[float]]
    """Per case, the Omegas (Hz) whose decay settles at a different level than the lowest-Omega curve (heating or
    leakage suspected). Informational: each curve has its own floor, so they are not excluded."""
    success: bool


def log_fitted_results(fit_results: Dict, log_callable=None):
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, r in fit_results.items():
        echo = ", rotary echo" if r["rotary_echo"] else ""
        s = f"Results for qubit {q} (spin lock along {r['lock_axis']}{echo}): "
        if not r["success"]:
            log_callable(s + "FAIL!")
            continue
        per_case = ", ".join(
            f"{c} {1e6 * r['T1rho'][c]:.1f} +/- {1e6 * r['T1rho_error'][c]:.1f} us" for c in r["cases"]
        )
        s += (
            f"Omega = {1e-6 * r['rabi_frequency']:.2f} MHz (amp scale {r['amplitude_scale']:.3f}) | "
            f"T1rho avg = {1e6 * r['T1rho_avg']:.1f} +/- {1e6 * r['T1rho_avg_error']:.1f} us ({per_case}) | "
            f"best avg: {1e6 * r['T1rho_avg_best']:.1f} us at {1e-6 * r['rabi_frequency_best']:.2f} MHz"
        )
        if r["at_boundary"]:
            s += " | WARNING: optimum at the edge of the scanned Omega range"
        shifted = {c: v for c, v in r["floor_shifted"].items() if v}
        if shifted:
            s += " | NOTE: decay level shifts with Omega (heating/leakage?): " + "; ".join(
                f"{c} at {[round(1e-6 * f, 2) for f in v]} MHz" for c, v in shifted.items()
            )
        log_callable(s + " SUCCESS!")


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode):
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])
    return ds


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, Dict[str, SpinLockFitParameters]]:
    signal = ds.state if node.parameters.use_state_discrimination else ds.I
    return fit_spin_lock_data(
        signal,
        max_relative_T1rho_loss=node.parameters.decision.max_relative_T1rho_loss,
        uncertainty_margin_sigma=node.parameters.decision.uncertainty_margin_sigma,
    )


def fit_spin_lock_data(
    signal: xr.DataArray,
    max_relative_T1rho_loss: float = 0.05,
    uncertainty_margin_sigma: float = 1.0,
) -> Tuple[xr.Dataset, Dict[str, SpinLockFitParameters]]:
    """Fit a signal with dims (qubit, initial_state, rabi_frequency, point) (rabi_frequency in MHz) and a time coordinate with
    the same dims, in ns.

    Every curve is fitted to a * exp(-(t / T1rho)^alpha) + floor with its own floor: the settled level moves with the
    drive power (#103 on qC1), so a shared floor would bias the strong-drive curves. The cases are combined as an
    average decay rate, and Omega is selected on that average.
    """
    signal = signal.transpose("qubit", "initial_state", "rabi_frequency", "point")
    n_q, n_c, n_f, _ = signal.shape
    keys = ("offset", "offset_error", "amplitude", "T1rho", "T1rho_error", "alpha", "alpha_error")
    out = {k: np.full((n_q, n_c, n_f), np.nan) for k in keys}
    shifted = np.zeros((n_q, n_c, n_f), dtype=bool)
    fit_curve = np.full(signal.shape, np.nan)
    for iq in range(n_q):
        for ic in range(n_c):
            t = signal.time.values[iq, ic]
            res = _joint_stretched_exp_fit(t, signal.values[iq, ic], window_ns=1.0)
            if res is None:
                continue
            for k, src in zip(keys, ("offset", "offset_error", "amplitude", "T2", "T2_error", "alpha", "alpha_error")):
                out[k][iq, ic] = res[src]
            shifted[iq, ic] = _floor_shifted(res)
            a, T, al, off = (out[k][iq, ic][:, None] for k in ("amplitude", "T1rho", "alpha", "offset"))
            fit_curve[iq, ic] = a * np.exp(-((t / T) ** al)) + off

    dims3 = ["qubit", "initial_state", "rabi_frequency"]
    ds_fit = xr.Dataset(
        {k: (dims3, v, {"units": "ns"} if k.startswith("T1rho") else {}) for k, v in out.items()},
        coords=signal.coords,
    )
    ds_fit["floor_shifted"] = (dims3, shifted)
    ds_fit["signal"] = signal
    ds_fit["fit"] = (signal.dims, fit_curve)
    ds_fit["coherence"] = (signal - ds_fit.offset) / ds_fit.amplitude
    # Average over cases of the decay RATE (what an arbitrary state sees), with its propagated error
    rate = 1 / ds_fit.T1rho
    rate_err = ds_fit.T1rho_error / ds_fit.T1rho**2
    rate_avg = rate.mean("initial_state", skipna=False)
    rate_avg_err = np.sqrt((rate_err**2).sum("initial_state", skipna=False)) / n_c
    ds_fit["T1rho_avg"] = 1 / rate_avg
    ds_fit["T1rho_avg_error"] = rate_avg_err / rate_avg**2
    ds_fit.T1rho_avg.attrs = {"long_name": "state-averaged T1rho, 1 / mean(1 / T1rho)", "units": "ns"}
    return _select_rabi_frequency(ds_fit, max_relative_T1rho_loss, uncertainty_margin_sigma)


def _select_rabi_frequency(ds_fit: xr.Dataset, max_loss: float, margin_sigma: float):
    """The best Omega has the longest state-averaged T1rho among well-measured points (relative error <= 30%); the
    selection is the LOWEST Omega (least drive power) within max_loss of it, allowing margin_sigma of its own error."""
    T, T_err = ds_fit.T1rho_avg, ds_fit.T1rho_avg_error
    ds_fit["valid"] = np.isfinite(T) & np.isfinite(T_err) & (T_err < T)
    f_mhz = ds_fit.rabi_frequency.values
    cases = [str(c) for c in ds_fit.initial_state.values]
    lock_axis = str(ds_fit.lock_axis.values) if "lock_axis" in ds_fit.coords else "y"
    echo = bool(ds_fit.rotary_echo.values) if "rotary_echo" in ds_fit.coords else False
    coords = {"qubit": ds_fit.qubit.values}
    sel_list, best_list, success = [], [], []
    fit_results = {}
    for q in ds_fit.qubit.values:
        f = ds_fit.sel(qubit=q)
        Tq, Tq_err = f.T1rho_avg.where(f.valid).values, f.T1rho_avg_error.values
        precise = np.isfinite(Tq) & (Tq_err <= MAX_RELATIVE_T2_ERROR_FOR_BEST * Tq)
        ok = bool(np.any(precise))
        i_best = i_sel = 0
        if ok:
            i_best = int(np.nanargmax(np.where(precise, Tq, np.nan)))
            margin = margin_sigma * Tq_err
            margin[i_best] = 0.0
            accepted = np.isfinite(Tq) & (Tq >= (1 - max_loss) * Tq[i_best] - margin)
            i_sel = int(np.flatnonzero(accepted).min())
        sel = f.isel(rabi_frequency=i_sel)
        n = len(f_mhz)
        success.append(ok)
        sel_list.append(float(f_mhz[i_sel]))
        best_list.append(float(f_mhz[i_best]))
        fit_results[str(q)] = SpinLockFitParameters(
            lock_axis=lock_axis,
            rotary_echo=echo,
            cases=cases,
            rabi_frequency=1e6 * float(f_mhz[i_sel]),
            amplitude_scale=float(sel.amplitude_scale) if "amplitude_scale" in sel.coords else np.nan,
            T1rho_avg=1e-9 * float(sel.T1rho_avg),
            T1rho_avg_error=1e-9 * float(sel.T1rho_avg_error),
            T1rho={c: 1e-9 * float(sel.T1rho.sel(initial_state=c)) for c in cases},
            T1rho_error={c: 1e-9 * float(sel.T1rho_error.sel(initial_state=c)) for c in cases},
            alpha={c: float(sel.alpha.sel(initial_state=c)) for c in cases},
            rabi_frequency_best=1e6 * float(f_mhz[i_best]),
            T1rho_avg_best=1e-9 * float(Tq[i_best]) if ok else np.nan,
            at_boundary=ok and n > 1 and (i_best == n - 1 or i_sel == 0),
            floor_shifted={
                c: [1e6 * float(x) for x in f_mhz[f.floor_shifted.sel(initial_state=c).values]] for c in cases
            },
            success=ok,
        )
    ds_fit["rabi_frequency_selected"] = xr.DataArray(sel_list, coords=coords)
    ds_fit["rabi_frequency_best"] = xr.DataArray(best_list, coords=coords)
    ds_fit["max_relative_T1rho_loss"] = max_loss
    ds_fit["success"] = xr.DataArray(success, coords=coords)
    return ds_fit, fit_results

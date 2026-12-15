"""Hahn echo (spin echo) T₂ analysis — profiled differential evolution.

The Hahn echo sequence is  x90 – τ – y180 – τ – x90,  where τ is the idle delay
in each of the two gaps (total free evolution 2τ).  The echo amplitude decays as

    P(τ) = offset + A · exp(−2τ / T₂_echo)

Unlike T₂* from a Ramsey experiment, T₂_echo is insensitive to static (low-frequency) dephasing
along the refocused axis because the y180 pulse refocuses it.  T₂_echo therefore measures
irreversible decoherence from high-frequency noise sources.

**Fitting strategy — profiled differential evolution (DE)**

The model has three parameters: ``offset``, ``A`` (amplitude), and
``T2_echo``.  Only ``T2_echo`` enters non-linearly.  For each candidate
``T2_echo`` proposed by DE, the linear parameters ``[offset, A]`` are solved
analytically via ``np.linalg.lstsq``.  This reduces the search from 3-D to
1-D, dramatically improving convergence speed and robustness.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import differential_evolution

import xarray as xr
from qualibrate.core import QualibrationNode

logger = logging.getLogger(__name__)

# Fit-quality gates
_MIN_R_SQUARED = 0.5
_BOUND_TOL = 0.01  # relative distance from a fit bound treated as "pinned"
IDLE_FACTOR = 2.0  # total free evolution = 2τ


# ──────────────────────────────────────────────────────────────────────────────
# Fit result container
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class FitParameters:
    """Fitted parameters for a single qubit's Hahn echo decay."""

    T2_echo: float = 0.0
    """Hahn echo coherence time in nanoseconds."""
    amplitude: float = 0.0
    """Contrast (amplitude of the exponential decay)."""
    offset: float = 0.0
    """Baseline / background level."""
    decay_rate: float = 0.0
    """Effective decay rate γ = 2 / T₂_echo (1/ns)."""
    success: bool = False
    """Whether the fit converged to a physically sensible result."""


# ──────────────────────────────────────────────────────────────────────────────
# Internal fitting
# ──────────────────────────────────────────────────────────────────────────────


def _fit_single_qubit(
    tau_ns: np.ndarray,
    y_signal: np.ndarray,
) -> dict[str, Any]:
    """Fit P(τ) = offset + A·exp(−2τ / T₂_echo) using profiled DE.

    Parameters
    ----------
    tau_ns : 1-D array
        Hahn echo idle delays τ in nanoseconds (each x90–y180 segment).
    y_signal : 1-D array
        Conditional readout signal (same length as *tau_ns*).

    Returns
    -------
    dict
        Keys: ``T2_echo``, ``amplitude``, ``offset``, ``decay_rate``,
        ``fitted_curve``, ``signal``, ``success``.
    """
    tau_all = tau_ns.astype(np.float64)
    y_all = y_signal.astype(np.float64)

    mask = np.isfinite(y_all) & np.isfinite(tau_all)
    tau = tau_all[mask]
    y = y_all[mask]

    result: dict[str, Any] = {
        "T2_echo": np.nan,
        "amplitude": 0.0,
        "offset": np.nan,
        "decay_rate": np.nan,
        "fitted_curve": np.full_like(y_all, np.nan),
        "signal": y_all.copy(),
        "success": False,
    }

    t_span = float(tau.max() - tau.min()) if len(tau) > 1 else 0.0
    if t_span <= 0 or len(tau) < 4:
        return result

    t2_lo = max(float(np.min(np.diff(np.sort(tau)))), 1.0)
    t2_hi = 10.0 * t_span

    def _cost(params: np.ndarray) -> float:
        (t2,) = params
        exponent = np.clip(-2.0 * tau / t2, -700, 0)
        basis = np.column_stack([np.ones_like(tau), np.exp(exponent)])
        coeffs, *_ = np.linalg.lstsq(basis, y, rcond=None)
        ss = float(np.sum((y - basis @ coeffs) ** 2))
        return ss if np.isfinite(ss) else 1e30

    try:
        de_result = differential_evolution(
            _cost,
            bounds=[(t2_lo, t2_hi)],
            seed=42,
            tol=1e-10,
            atol=1e-10,
            maxiter=2000,
            polish=True,
        )
        t2_best = float(de_result.x[0])

        exponent = np.clip(-2.0 * tau / t2_best, -700, 0)
        basis = np.column_stack([np.ones_like(tau), np.exp(exponent)])
        coeffs, *_ = np.linalg.lstsq(basis, y, rcond=None)
        offset_best = float(coeffs[0])
        amp_best = float(coeffs[1])

        result["T2_echo"] = t2_best
        result["amplitude"] = amp_best
        result["offset"] = offset_best
        result["decay_rate"] = 2.0 / t2_best if t2_best > 0 else 0.0
        y_fit = basis @ coeffs
        # Scatter back onto the full tau axis so the curve lines up with the dataset (NaN where masked)
        result["fitted_curve"][mask] = y_fit

        # Quality gates: R², T2 off the DE bounds, T2 within the swept total-idle range
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - float(np.sum((y - y_fit) ** 2)) / ss_tot if ss_tot > 0 else np.nan
        result["r_squared"] = r2
        t_step = float(np.min(np.diff(np.sort(tau))))
        t2_pinned = t2_best <= t2_lo * (1 + _BOUND_TOL) or t2_best >= t2_hi * (1 - _BOUND_TOL)
        t2_in_range = IDLE_FACTOR * t_step <= t2_best <= 5.0 * IDLE_FACTOR * t_span
        result["success"] = bool(
            de_result.success
            and np.isfinite(t2_best)
            and np.isfinite(amp_best)
            and abs(amp_best) > 1e-6
            and np.isfinite(r2)
            and r2 > _MIN_R_SQUARED
            and not t2_pinned
            and t2_in_range
        )
        if not result["success"]:
            logger.warning(
                "Hahn echo fit rejected: T2_echo=%.1f ns (DE bounds %.1f–%.1f ns), A=%.4f, R²=%.3f",
                t2_best,
                t2_lo,
                t2_hi,
                amp_best,
                r2,
            )
    except Exception:
        logger.warning("Hahn echo T2 fit failed", exc_info=True)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode) -> xr.Dataset:
    """Return ``ds_raw`` unchanged (thresholded ``state`` needs no post-processing)."""
    return ds


def fit_raw_data(
    ds: xr.Dataset,
    node: QualibrationNode,
) -> Tuple[xr.Dataset, Dict[str, Dict[str, Any]]]:
    """Run the Hahn echo exponential-decay fit for every qubit.

    Expects ``state(qubit, tau)`` with coordinate ``tau`` (Hahn echo idle delay
    τ in ns, each x90–y180 segment).

    Parameters
    ----------
    ds : xr.Dataset
        Raw measurement data.
    node : QualibrationNode
        Calibration node.

    Returns
    -------
    (ds_fit, fit_results) : tuple
        *ds_fit* contains the raw state traces, per-qubit fitted curves
        (``state_fit``), and summary scalars on the ``qubit`` coordinate.
        *fit_results* maps qubit name → :class:`FitParameters` fields as plain dicts.
    """
    qubits = node.namespace["qubits"]
    tau_ns = np.asarray(ds.tau.values, dtype=float)
    qubit_names = [str(v) for v in ds.qubit.values]
    qubits_by_name = {getattr(q, "name", f"Q{i}"): q for i, q in enumerate(qubits)}

    fit_results: Dict[str, Dict[str, Any]] = {}
    fit_curves: Dict[str, np.ndarray] = {}

    for qname in qubit_names:
        if qname not in qubits_by_name:
            raise KeyError(f"Qubit {qname!r} present in dataset but missing from node.namespace['qubits'].")

        if "state" not in ds.data_vars:
            logger.warning("No state data for qubit %s — skipping.", qname)
            fp = FitParameters(
                T2_echo=float("nan"),
                amplitude=0.0,
                offset=float("nan"),
                decay_rate=float("nan"),
                success=False,
            )
            fit_results[qname] = asdict(fp)
            fit_curves[qname] = np.full_like(tau_ns, np.nan, dtype=float)
            continue

        signal_1d = ds.state.sel(qubit=qname, drop=True).transpose("tau").values.astype(float)
        if signal_1d.ndim != 1:
            logger.warning(
                "Expected 1-D state trace (n_tau,) for %s, got %s — skipping.",
                qname,
                getattr(signal_1d, "shape", None),
            )
            fp = FitParameters(
                T2_echo=float("nan"),
                amplitude=0.0,
                offset=float("nan"),
                decay_rate=float("nan"),
                success=False,
            )
            fit_results[qname] = asdict(fp)
            fit_curves[qname] = np.full_like(tau_ns, np.nan, dtype=float)
            continue

        result = _fit_single_qubit(tau_ns, signal_1d)
        fp = FitParameters(
            T2_echo=result["T2_echo"],
            amplitude=result["amplitude"],
            offset=result["offset"],
            decay_rate=result["decay_rate"],
            success=result["success"],
        )
        fit_results[qname] = asdict(fp)
        fit_curves[qname] = np.asarray(result["fitted_curve"], dtype=float)

    fit_stack = np.stack([fit_curves[q] for q in qubit_names], axis=0)
    ds_fit = ds.assign(
        state_fit=(
            ["qubit", "tau"],
            fit_stack,
            {"long_name": "fitted echo decay"},
        )
    )
    ds_fit = ds_fit.assign(
        T2_echo=("qubit", [fit_results[q]["T2_echo"] for q in qubit_names]),
        amplitude=("qubit", [fit_results[q]["amplitude"] for q in qubit_names]),
        offset=("qubit", [fit_results[q]["offset"] for q in qubit_names]),
        decay_rate=("qubit", [fit_results[q]["decay_rate"] for q in qubit_names]),
        success=("qubit", [fit_results[q]["success"] for q in qubit_names]),
    ).assign_coords(qubit=qubit_names)
    ds_fit["T2_echo"].attrs = {"long_name": "Hahn echo T2", "units": "ns"}
    ds_fit["amplitude"].attrs = {"long_name": "echo contrast"}
    ds_fit["offset"].attrs = {"long_name": "baseline"}
    ds_fit["decay_rate"].attrs = {"long_name": "decay rate", "units": "1/ns"}

    return ds_fit, fit_results


def _format_t2_ns(value: float) -> str:
    """Format T₂ for logging; use µs when value exceeds 5000 ns."""
    if np.isfinite(value) and value > 5000:
        return f"{value / 1000:.2f} µs"
    return f"{value:.1f} ns"


def log_fitted_results(
    fit_results: dict[str, dict[str, Any]],
    log_callable: Any | None = None,
) -> None:
    """Log fitted Hahn echo results for all qubits.

    Parameters
    ----------
    fit_results : dict
        Output of :func:`fit_raw_data`.
    log_callable : callable, optional
        Logging function (e.g. ``node.log``).  Falls back to module logger.
    """
    _log = log_callable or logger.info
    for qname, r in sorted(fit_results.items()):
        status = "OK" if r["success"] else "FAILED"
        msg = (
            f"  {qname}: [{status}] T2_echo={_format_t2_ns(r['T2_echo'])}, "
            f"A={r['amplitude']:.4f}, γ={r['decay_rate']:.6f} 1/ns"
        )
        _log(msg)

"""Analysis utilities for XY-Z delay calibration."""

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import xarray as xr
from qualibrate import QualibrationNode
from qualibration_libs.data import convert_IQ_to_V
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

__all__ = [
    "FitParameters",
    "process_raw_dataset",
    "fit_raw_data",
    "log_fitted_results",
]


@dataclass
class FitParameters:
    """Stores XY-Z delay fit parameters: success status and extracted flux delay."""

    success: bool
    flux_delay: float
    flux_delay_std: float


def log_fitted_results(fit_results: Dict, log_callable=None):
    """
    Logs the node-specific fitted results for all qubits from the fit results

    Parameters:
    -----------
    fit_results : dict
        Dictionary containing the fitted results for all qubits.
    logger : logging.Logger, optional
        Logger for logging the fitted results. If None, a default logger is used.

    """
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info
    for q, res in fit_results.items():
        success = res["success"] if isinstance(res, dict) else res.success
        flux_delay = res["flux_delay"] if isinstance(res, dict) else res.flux_delay
        status = "SUCCESS" if success else "FAIL"
        log_callable(f"Qubit {q}: {status} | flux_delay = {flux_delay} ns")


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode):
    if not node.parameters.use_state_discrimination:
        ds = convert_IQ_to_V(ds, node.namespace["qubits"])

    data = "state" if hasattr(ds, "state") else "I"
    difference = ds[data].sel(init_state="e") - ds[data].sel(init_state="g")
    if data == "I":
        difference -= difference.mean()

    ds["difference"] = difference
    return ds


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, dict[str, FitParameters]]:
    """
    Fit the XY-Z delay response for each qubit and extract flux-delay parameters.

    Parameters:
    -----------
    ds : xr.Dataset
        Dataset containing per-qubit `difference` traces versus `relative_time`.
    node : QualibrationNode
        Node context used by the fitter (e.g., measured qubit objects and config).

    Returns:
    --------
    Tuple[xr.Dataset, dict[str, FitParameters]]
        `dfit`: dataset with fitted curve (`fit`) and extracted values
        (`flux_delay`, `flux_delay_std`, `success`) per qubit.
        `fit_results`: summarized fit outcomes keyed by qubit name.
    """
    dfit = ds.groupby("qubit").map(fit_routine, node=node)
    fit_results = _extract_relevant_fit_parameters(dfit, node)
    return dfit, fit_results


def _extract_relevant_fit_parameters(fit: xr.Dataset, node: QualibrationNode):
    """Add metadata to the dataset and fit results."""
    fit_results = {}
    for q in fit.qubit.data:
        fit_results[q] = FitParameters(
            success=fit.success.sel(qubit=q).item(),
            flux_delay=fit.flux_delay.sel(qubit=q).item(),
            flux_delay_std=fit.flux_delay_std.sel(qubit=q).item(),
        )
    return fit_results


def trapezoid_peak(t, amp, offset, t0, ramp, plateau):
    """
    Symmetric trapezoidal profile, relevant values specified in ns.
    """
    return offset + amp * np.clip(1 - (np.abs(t - t0) - plateau / 2) / ramp, 0, 1)


def fit_delay_trace(da, xy_duration: float):
    """
    Fit XY-Z peak to results and attach fit metadata.
    Fits only when both edges are detected to constrain pulse center.
    """
    x, y = da.relative_time.data, da.difference.squeeze("qubit").data

    try:
        if (x.size < 6) or (not np.isfinite(y).all()):
            raise ValueError("Need >6 points in dataset, and results cannot be inf/NaN.")

        ### GUESS PARAMETERS ###
        # smooth data to mitigate transient behavior for param guessing
        y_smooth = median_filter(y, size=3)
        offset = np.percentile(y_smooth, 10)  # guess bottom 10% as signal floor
        idx_peak = y_smooth.argmax()
        amp = y_smooth[idx_peak] - offset

        # zero-center y_smooth for transition edge-finding
        y_smooth_center = y_smooth - (offset + amp / 2)
        if (amp <= 0) or (y_smooth_center[0] >= 0) or (y_smooth_center[-1] >= 0):
            raise ValueError("Unable to resolve peak and both transition edges.")

        # threshold zero-centered dataset then numdiff to find transition edges
        edges = np.flatnonzero(np.diff(y_smooth_center > 0))
        # get indices of edges closest to peak
        j = edges.searchsorted(idx_peak)
        idx_edges = edges[j - 1 : j + 1]
        # improve x-value guesses for edges by linear interpolation
        edge_left, edge_right = x[idx_edges] - y_smooth_center[idx_edges] * (x[idx_edges + 1] - x[idx_edges]) / (
            y_smooth_center[idx_edges + 1] - y_smooth_center[idx_edges]
        )

        # convert values into fit params
        center_ns, fwhm_ns = (edge_left + edge_right) / 2, edge_right - edge_left
        ramp_ns = min(0.4 * xy_duration, fwhm_ns)
        plateau_ns = fwhm_ns - ramp_ns

        ### FIT RESULTS ###
        p0 = (amp, offset, center_ns, ramp_ns, plateau_ns)
        bounds = ((0, -np.inf, x[0], 0.1 * xy_duration, 0), (np.inf, np.inf, x[-1], 2 * xy_duration, 2 * xy_duration))
        popt, pcov = curve_fit(trapezoid_peak, x, y, p0=p0, bounds=bounds)

        amp, offset, flux_delay, ramp, plateau = popt
        flux_delay_std = np.sqrt(pcov[2, 2])  # get stderr from covariance matrix
        y_fit = trapezoid_peak(x, *popt)  # get fitted y-vals for later plotting

        ### VERIFY RESULTS ###
        # ensure both edge transitions within margin ("half") from edge, otherwise pulse center is indeterminate
        half = (plateau + ramp) / 2
        if not x[0] < flux_delay - half < flux_delay + half < x[-1]:
            raise ValueError("Unable to detect BOTH edge transitions.")
        # ensure fit result is reasonably certain
        if not abs(flux_delay_std) < 5:
            raise ValueError(f"Fit uncertainty too large: {flux_delay_std:.2f} ns.")
        # ensure trapezoidal profile is not buried by noise
        noise_std = np.std(y - y_fit)
        if not amp > 5 * noise_std:
            raise ValueError(f"Insufficient contrast: amplitude={amp:.3g}, residual std={noise_std:.3g}.")

        # return updated dataset
        return da.assign(
            fit=("relative_time", y_fit), flux_delay=flux_delay, flux_delay_std=flux_delay_std, success=True
        )

    except Exception as e:
        print(f"{da.qubit.data}: fit failed ({e}).")
        return da.assign(
            fit=("relative_time", np.full_like(y, np.nan, dtype=float)),
            flux_delay=np.nan,
            flux_delay_std=np.nan,
            success=False,
        )


def fit_routine(da, node):
    qubit = next(q for q in node.namespace["qubits"] if q.id == da.qubit.item())
    xy_duration = qubit.xy.operations["x180"].length  # ns
    return fit_delay_trace(da, xy_duration)

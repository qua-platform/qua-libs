"""Analysis functions for JAZZ_ZZ calibration: fitting and extracting residual ZZ coupling.

Reference: arXiv:2402.18926 — Li et al., "Realization of High-Fidelity CZ Gate based on a
Double-Transmon Coupler", Sec. III.1.

JAZZ pulse sequence (as implemented in 19_zz_off_jazz.py)
---------------------------------------------------------
The ZZ Hamiltonian is H_ZZ = (ζ/4) σz¹σz², so the phase rate seen by Q1's superposition
depends on Q2's state:
    Q2 = |0⟩  →  phase rate = −ζ/2  (σz eigenvalue = +1 for |0⟩)
    Q2 = |1⟩  →  phase rate = +ζ/2  (σz eigenvalue = −1 for |1⟩)
ZZ is ALWAYS active; only its sign changes with Q2's state. The purpose of the echo
is NOT to switch ZZ on — it is to cancel single-qubit phase offsets while keeping
both ZZ contributions accumulating in the same direction.

Step 1 — x90 on Q1 (measured qubit):
    Q1 is prepared in superposition |+⟩ = (|0⟩ + |1⟩) / √2.
    Q2 is in |0⟩ after reset.

Step 2 — First coupler pulse for duration t_single:
    Q2 is in |0⟩. ZZ is active with rate −ζ/2.
    Phase accumulated on Q1:  φ₁ = −(ζ/2) · t_single.

Step 3 — x180 echo on both Q1 and Q2:
    Xπ on Q1: inverts the sign of the already-accumulated phase (φ₁ → +ζ/2 · t_single).
    Xπ on Q2: flips Q2 from |0⟩ → |1⟩, switching the ZZ rate from −ζ/2 to +ζ/2.
    Combined effect: single-qubit phase offsets (bare qubit frequencies etc.) cancel,
    while the ZZ phase from step 2 and step 5 accumulate additively.

Step 4 — Frame rotation on Q1 by ωb · t_single  (artificial detuning):
    An intentional phase ωb · t_single is added to Q1's rotating frame, where
    ωb = artificial_detuning_in_mhz [MHz].
    This shifts the oscillation away from DC so the fitting is more reliable.
    Necessary because ζ near the idle point is tiny (~kHz), giving a very slow
    oscillation that is hard to resolve within the qubit coherence time.

Step 5 — Second coupler pulse for duration t_single:
    Q2 is now in |1⟩. ZZ is active with rate +ζ/2.
    Phase accumulated on Q1:  φ₂ = +(ζ/2) · t_single.

Step 6 — x90 on Q1 → measure:
    Population oscillates as  P = (1 − cos φ) / 2.

Phase and frequency summary
---------------------------
Both intervals contribute ZZ phase in the same direction after the echo:
    φ_ZZ = (ζ/2)·t_single  +  (ζ/2)·t_single  =  ζ · t_single

Total phase including artificial detuning:
    φ = ζ · t_single + ωb · t_single = (ζ + ωb) · t_single

Fitting  cos(2π · ωm · t_single)  to the signal gives:
    ωm = ζ + ωb                          ← stored as ``jeff_raw`` [MHz]

True residual ZZ coupling:
    ζ = ωm − ωb = jeff_raw − artificial_detuning

The optimal coupler amplitude is where |ζ| is minimised (ζ → 0),
i.e. where  jeff_raw ≈ artificial_detuning.

Variable reference
------------------
``jeff_raw``   = ωm = ζ + ωb  [MHz]  (measured oscillation frequency, NOT ζ itself)
``jeff_smooth``                        (Savitzky–Golay smoothed version of jeff_raw)
``gamma_raw``  = γ  [1/µs]    (decay rate of the damped cosine envelope)
``tau_raw``    = τ = 1/γ [µs] (decay time constant)
residual       = |ζ| = |jeff_raw − artificial_detuning|  [MHz]
"""

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import xarray as xr
from qualibrate import QualibrationNode
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter


### MAGIC NUMBERS FOR DATA PROCESSING ###
MAX_FREQ_FRACTION = 0.45  # fraction of sample freq to mitigate antialiasing (set 0.5 for nyquist, 0.4 for extra margin)
MIN_SNR = 3.0  # rejects fits bsaed on amplitude / fit err (fit err = sqrt(sum_squared_resids) / (num_points - dof)))
MAX_FREQ_REL_ERROR = 0.1  # rejects fits based on fractional err of fitted freq (ie σ_f / f)
MAX_DECAY_OVER_WINDOW = 4.0  # rejects fits based on max decoherence observed (ie γ · (t_max − t_min))
MIN_VALID_FRACTION = 0.5  # fraction of the flux sweep required to report an optimum


@dataclass
class FitResults:
    """Stores the relevant JAZZ_ZZ experiment fit parameters for a single qubit pair"""

    optimal_amplitude: float
    optimal_amplitude_error: float
    residual_zz_at_optimum: float
    max_decay_time: float  # maximum decay time constant (1/gamma) in µs
    max_decay_time_amplitude: float  # amplitude where max decay time occurs
    success: bool


def damped_cosine(t, A, gamma, f, phi, C):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """Damped cosine fitting function for JAZZ_ZZ oscillations.
    Args:
        t     : t_single [µs]  — single coupler pulse duration (sweep axis)
        f     : ωm [MHz]       — total oscillation frequency; ωm = ζ + ωb  (stored as jeff_raw)
        gamma : γ [1/µs]       — decay rate of the oscillation envelope
        A, phi, C              — amplitude, phase offset, vertical offset
    """
    return A * np.exp(-gamma * t) * np.cos(2 * np.pi * f * t + phi) + C


def log_fitted_results(fit_results: Dict[str, FitResults], log_callable=None):
    """
    Logs JAZZ_ZZ fitted results for all qubit pairs.
    Parameters:
    -----------
    fit_results : Dict[str, FitResults]
        Dictionary containing FitResults for each qubit pair.
    log_callable : callable, optional
        Logger for logging the fitted results. If None, a default logger is used.
    """
    # print to log
    if log_callable is None:
        log_callable = logging.getLogger(__name__).info

    # create per-qubit fit status message
    for qp_name, fit_result in fit_results.items():
        fit_status = "SUCCESS!\n" if fit_result.success else "FAIL!"
        log_message = (
            f"Results for qubit pair {qp_name}: {fit_status}\n"
            f"\tOptimal JAZZ_ZZ amplitude for minimum coupling: {fit_result.optimal_amplitude:.6f} V (relative)\n"
            f"\tMax decay time constant: {fit_result.max_decay_time:.6f} µs at amplitude "
            f"{fit_result.max_decay_time_amplitude:.6f} V (relative)"
        )
        log_callable(log_message)


def process_raw_dataset(ds: xr.Dataset, node: QualibrationNode):
    """
    Process the raw dataset for JAZZ_ZZ analysis.

    Parameters:
    -----------
    ds : xr.Dataset
        Raw dataset from the experiment
    node : QualibrationNode
        The calibration node containing qubit pairs information

    Returns:
    --------
    xr.Dataset
        Processed dataset with additional coordinates
    """
    # Convert time from ns to µs for fitting
    time_us = ds.time.data * 1e-3
    return ds.assign_coords(time_us=("time", time_us))


def fit_raw_data(ds: xr.Dataset, node: QualibrationNode) -> Tuple[xr.Dataset, Dict[str, FitResults]]:
    """
    Fit the JAZZ_ZZ data by extracting effective coupling J_eff from oscillations.

    Parameters:
    -----------
    ds : xr.Dataset
        Dataset containing the processed data.
    node : QualibrationNode
        The calibration node containing parameters and qubit pairs.

    Returns:
    --------
    Tuple[xr.Dataset, Dict[str, FitResults]]
        Dataset with fit results and dictionary of fit results for each qubit pair.
    """
    ds_fit = ds.groupby("qubit_pair").map(lambda da: fit_jazz_zz_routine(da, node))

    # Extract the relevant fitted parameters
    ds_fit, fit_results = _extract_relevant_parameters(ds_fit, node)
    return ds_fit, fit_results


def fit_jazz_zz_routine(da, node):  # pylint: disable=too-many-statements
    """
    Extract effective coupling J_eff from JAZZ_ZZ oscillations for each amplitude.

    Parameters:
    -----------
    da : xr.DataArray
        Data array containing the oscillation data
    node : QualibrationNode
        The calibration node containing parameters

    Returns:
    --------
    xr.DataArray
        Data array with added fit results
    """
    if hasattr(da, "state_measured"):
        data = "state_measured"
    else:
        data = "I_measured"

    # extract data matrix w/time along axis 0, amplitude along axis 1
    signal_da = da[data].squeeze("qubit_pair", drop=True) if "qubit_pair" in da[data].dims else da[data]
    data_matrix = signal_da.transpose("time", "amp").values  # shape = (n_time, n_amp)
    flux_bias = da.amp.data  # amplitude values
    time_us = da.time_us.data  # t_single [µs]: single coupler pulse duration (sweep axis)

    # fit damped cosine to oscillations for each coupler amplitude to extract ωm=ζ+ωb for jeff_raw
    n_amp, fitted_matrix = data_matrix.shape[1], np.full(data_matrix.shape, np.nan)
    jeff_raw, gamma_raw, fit_mask = np.full(n_amp, np.nan), np.full(n_amp, np.nan), np.full(n_amp, False)
    jeff_error = np.full(n_amp, np.nan)
    for i in range(n_amp):
        fit = _fit_single_trace(time_us, data_matrix[:, i])
        if fit is None:
            continue
        jeff_raw[i], gamma_raw[i], fitted_matrix[:, i], jeff_error[i], fit_mask[i] = *fit, True
    tau_raw = 1.0 / gamma_raw  # convert decay time constants (τ = 1/γ, µs) to coefficients

    # smooth only the valid (nonzero) portion if there are enough valid points
    jeff_smooth = _smooth_along_amplitude(jeff_raw, fit_mask)
    gamma_smooth = _smooth_along_amplitude(gamma_raw, fit_mask)
    tau_smooth = _smooth_along_amplitude(tau_raw, fit_mask)

    # find coupler amplitude by minimizing |ζ|=|ωm−ωb|
    success, optimal_amplitude, max_decay_time, max_decay_time_amplitude = False, np.nan, np.nan, np.nan
    optimal_amplitude_error, residual_zz_at_optimum = np.nan, np.nan
    if fit_mask.mean() >= MIN_VALID_FRACTION:
        detuning = node.parameters.artificial_detuning_in_mhz
        weights = np.divide(1.0, jeff_error, out=np.zeros_like(jeff_error), where=jeff_error > 0)
        optimal_amplitude, optimal_amplitude_error, residual_zz_at_optimum = _locate_optimum(
            flux_bias, np.abs(jeff_raw - detuning), np.abs(jeff_smooth - detuning), weights, fit_mask
        )

        # find maximum decay time constant
        valid_tau_indices = np.where(fit_mask & (tau_smooth > 0))[0]
        if len(valid_tau_indices) > 0:
            max_tau_idx = valid_tau_indices[np.argmax(tau_smooth[valid_tau_indices])]
            max_decay_time = tau_smooth[max_tau_idx]
            max_decay_time_amplitude = flux_bias[max_tau_idx]
        success = True

    # match fitted_state dim order to measured signal (typically amp, time)
    fitted_state = xr.DataArray(fitted_matrix, dims=("time", "amp"), coords={"time": da.time, "amp": da.amp}).transpose(
        *signal_da.dims
    )
    return da.assign(
        fitted_state=fitted_state,
        jeff_raw=("amp", jeff_raw),
        jeff_error=("amp", jeff_error),
        jeff_smooth=("amp", jeff_smooth),
        gamma_raw=("amp", gamma_raw),
        gamma_smooth=("amp", gamma_smooth),
        tau_raw=("amp", tau_raw),
        tau_smooth=("amp", tau_smooth),
        fit_mask=("amp", fit_mask),
        optimal_amplitude=optimal_amplitude,
        optimal_amplitude_error=optimal_amplitude_error,
        residual_zz_at_optimum=residual_zz_at_optimum,
        max_decay_time=max_decay_time,
        max_decay_time_amplitude=max_decay_time_amplitude,
        success=success,
    )


def _locate_optimum(
    amplitudes: np.ndarray,
    residual_zz: np.ndarray,
    residual_zz_smooth: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> Tuple[float, float, float]:
    """Refine the smoothed minimum with a weighted quadratic fit to raw absolute ZZ.

    Args:
        amplitudes: Coupler biases in volts.
        residual_zz: Absolute residual ZZ in MHz.
        residual_zz_smooth: Absolute residual from smoothed frequencies in MHz.
        weights: Inverse frequency standard errors.
        mask: Accepted trace mask.

    Returns:
        Bias, bias uncertainty and absolute residual ZZ. The fallback uses the
        grid minimum, mean grid spacing and raw residual at that point.
    """
    valid_indices = np.where(mask)[0]
    coarse_index = valid_indices[np.argmin(residual_zz_smooth[valid_indices])]
    step = float(np.abs(np.diff(amplitudes)).mean()) if len(amplitudes) > 1 else np.nan
    fallback = (float(amplitudes[coarse_index]), step, float(residual_zz[coarse_index]))

    # window of valid points centered on the coarse minimum
    half_width = max(3, len(valid_indices) // 10)
    position = int(np.searchsorted(valid_indices, coarse_index))
    window_indices = valid_indices[max(position - half_width, 0) : position + half_width + 1]
    if len(window_indices) < 5:
        return fallback

    x = amplitudes[window_indices]
    y = residual_zz[window_indices]
    w = weights[window_indices]
    x_centre = float(np.mean(x))
    try:
        coefficients, covariance = np.polyfit(x - x_centre, y, 2, w=w, cov=True)
    except (np.linalg.LinAlgError, ValueError):
        return fallback

    a, b, _ = coefficients
    if a <= 0:  # opens downward: this is a maximum, not a minimum
        return fallback
    vertex = -b / (2 * a) + x_centre
    if not (amplitudes.min() <= vertex <= amplitudes.max()):
        return fallback

    # propagate the uncertainty on (a, b) through vertex = -b / 2a
    var_a, var_b, cov_ab = covariance[0, 0], covariance[1, 1], covariance[0, 1]
    gradient = np.array([b / (2 * a**2), -1 / (2 * a)])
    variance = gradient @ np.array([[var_a, cov_ab], [cov_ab, var_b]]) @ gradient
    vertex_error = float(np.sqrt(variance)) if variance > 0 else fallback[1]

    residual_at_vertex = float(np.polyval(coefficients, vertex - x_centre))
    return float(vertex), vertex_error, max(residual_at_vertex, 0.0)


def _fit_single_trace(time_us: np.ndarray, y_data: np.ndarray) -> tuple[float, float, np.ndarray, float] | None:
    """
    Fit oscillations at a given coupler amplitude.

    Parameters:
    -----------
    time_us : np.ndarray
    y_data : np.ndarray
        Measured population or IQ value.

    Returns:
    --------
    (ωm, γ, fitted_state, frequency_error) or None
        Measured frequency [MHz], decay rate [1/µs], fitted signal, and frequency standard error [MHz].
        Skip fit and return None if any FFT estimate is nonfinite.
    """
    if len(y_data) < 6 or not np.all(np.isfinite(y_data)):
        return None
    y_min, y_max = np.min(y_data), np.max(y_data)
    ampl_max = 2.0 * (y_max - y_min)
    if ampl_max == 0:
        return None

    # guess parameters from fft
    guess = _guess_params_fft(time_us, y_data)
    if not np.all(np.isfinite(guess)):
        return None
    peak_val, peak_freq, peak_phase, y_avg, max_fit_freq_mhz = guess
    duration = time_us[-1] - time_us[0]
    p0_guess = [peak_val, 1.0 / duration, peak_freq, peak_phase, y_avg]

    # prepare bounds for fitting
    # note: extend phase bounds so fitter can tune continuously
    bounds = (
        [0.0, 0.0, 0.0, -np.pi * 1.5, y_min - ampl_max],
        [ampl_max, 200.0, max_fit_freq_mhz, np.pi * 1.5, y_max + ampl_max],
    )

    # fit & extract results
    try:
        popt, pcov = curve_fit(damped_cosine, time_us, y_data, p0=p0_guess, bounds=bounds)
        amplitude, gamma, freq, _, _ = popt
    except (RuntimeError, ValueError):
        return None

    ### VERIFY RESULTS ###
    # ensure fitted frequency is far from bounds (otherwise likely invalid)
    edge_tol = 1e-3 * max_fit_freq_mhz
    if not all(
        (
            (edge_tol < freq < max_fit_freq_mhz - edge_tol),
            (0 < gamma * duration <= MAX_DECAY_OVER_WINDOW),
            (0 <= pcov[2, 2] <= (MAX_FREQ_REL_ERROR * freq) ** 2),
        )
    ):
        return None

    # confirm fit quality with fit resids
    fitted_state = damped_cosine(time_us, *popt)
    fit_resids = fitted_state - y_data
    fit_stderr = np.sqrt((fit_resids @ fit_resids) / (len(y_data) - 5))
    if amplitude / fit_stderr < MIN_SNR:
        return None

    return freq, gamma, fitted_state, np.sqrt(pcov[2, 2])


def _smooth_along_amplitude(values: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """
    Smooth a fitted quantity vs coupler amplitude without changing the sweep spacing.

    Masked amplitudes are interpolated before smoothing so that neighboring samples stay
    neighbors, then restored to NaN afterwards.
    """
    smoothed = np.full_like(values, np.nan, dtype=float)
    if np.count_nonzero(fit_mask) < 5:
        smoothed[fit_mask] = values[fit_mask]
        return smoothed

    # fill gaps linearly and extend nearest valid value at either end
    indices = np.arange(len(values))
    filled = np.interp(indices, indices[fit_mask], values[fit_mask])

    # use odd window spanning ~1/15 of sweep w/at least five points
    window_length = max(5, round(len(values) / 15))
    if window_length % 2 == 0:
        window_length += 1
    filtered = savgol_filter(filled, window_length=window_length, polyorder=2)
    smoothed[fit_mask] = filtered[fit_mask]
    return smoothed


def _guess_params_fft(time_us: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """
    Coarse estimate oscillation parameters via FFT for damped cosine fitting.
    Data is DC-subtracted and windowed prior to FFT to mitigate further spurs, and
        sub-bin interpolation is used to further refine frequency estimate.

    Returns:
    --------
    (A, ωm, φ, C, f_max)
        Peak amplitude, frequency [MHz], phase [rad], DC offset and upper fit bound [MHz].
        The last retained FFT bin can fall below f_max, esp. for short sweeps.
        If the trace is flat or has no nonzero peak in the retained band, A, ωm and φ are
        np.nan. Keep C and f_max whenever they can be determined independently.
        A nonfinite trace also gives C = np.nan.
    """
    # precalculate relevant values
    dt = time_us[1] - time_us[0]    # time step
    max_fit_freq_mhz = MAX_FREQ_FRACTION / dt
    y_avg = np.mean(y)
    invalid_peak = (np.nan, np.nan, np.nan, y_avg, max_fit_freq_mhz)
    if len(y) < 3 or np.ptp(y) == 0:
        return invalid_peak

    x_fft = np.fft.rfftfreq(len(time_us), dt)  # get corresponding x-axis for y_fft
    x_fft = x_fft[x_fft <= max_fit_freq_mhz]  # apply aa filter
    window = np.hanning(len(time_us))

    # DC-subtract time-series data, then apply hanning (sine-squared) window
    y_windowed = (y - y_avg) * window
    y_fft_raw = np.fft.rfft(y_windowed)[: len(x_fft)]
    y_fft = np.abs(y_fft_raw) * 2 / window.sum()

    # extract target peak
    peak_idx = 1 + np.argmax(y_fft[1:])  # skip DC bin
    peak_freq, peak_val = x_fft[peak_idx], y_fft[peak_idx]
    if peak_val == 0:
        return invalid_peak

    # 3-point parabolic interpolation around peak to refine freq guess
    if 0 < peak_idx < len(y_fft) - 1:
        # x_peak = x_2 + h/2 * (y1 - y3)/(y1 - 2*y2 + y3)
        y1, y2, y3 = y_fft[peak_idx - 1 : peak_idx + 2]
        denominator = y1 - 2 * y2 + y3
        if denominator < 0 and y2 >= y1:
            delta = 0.5 * (y1 - y3) / denominator
            peak_freq = x_fft[peak_idx] + delta * (x_fft[1] - x_fft[0])

    # evaluate phase at refined freq guess (vs phase at FFT bin)
    peak_phase = np.angle(y_windowed @ np.exp(-2j * np.pi * peak_freq * time_us))
    if not np.all(np.isfinite([peak_val, peak_freq, peak_phase])):
        return invalid_peak
    return peak_val, peak_freq, peak_phase, y_avg, max_fit_freq_mhz


def _extract_relevant_parameters(
    ds_fit: xr.Dataset, node: QualibrationNode
) -> Tuple[xr.Dataset, Dict[str, FitResults]]:
    """
    Extract relevant fit parameters and create FitResults for each qubit pair.

    Parameters:
    -----------
    ds_fit : xr.Dataset
        Dataset containing the fit results from fit_jazz_zz_routine.
    node : QualibrationNode
        The calibration node containing parameters and qubit pairs.

    Returns:
    --------
    Tuple[xr.Dataset, Dict[str, FitResults]]
        Dataset with additional metadata and dictionary of FitResults for each qubit pair.
    """
    # Add metadata attributes to the dataset
    ds_fit["artificial_detuning"] = node.parameters.artificial_detuning_in_mhz
    ds_fit.jeff_error.attrs = {"long_name": "frequency standard error", "units": "MHz"}
    ds_fit.optimal_amplitude_error.attrs = {"long_name": "optimal amplitude uncertainty", "units": "V"}
    ds_fit.residual_zz_at_optimum.attrs = {"long_name": "absolute residual ZZ at optimum", "units": "MHz"}

    ds_updates = {
        "optimal_amplitude": {"long_name": "optimal JAZZ_ZZ amplitude for minimum coupling", "units": "V"},
        "max_decay_time": {"long_name": "maximum decay time constant", "units": "µs"},
        "max_decay_time_amplitude": {"long_name": "amplitude at maximum decay time", "units": "V"},
        "fitted_state": {"long_name": "fitted oscillation y-values", "units": "a.u."},
        "jeff_raw": {"long_name": "measured oscillation frequency", "units": "MHz"},
        "jeff_smooth": {"long_name": "smoothed oscillation frequency", "units": "MHz"},
        "gamma_raw": {"long_name": "raw extracted decay rate", "units": "MHz"},
        "gamma_smooth": {"long_name": "smoothed decay rate", "units": "MHz"},
        "tau_raw": {"long_name": "raw decay time constant", "units": "µs"},
        "tau_smooth": {"long_name": "smoothed decay time constant", "units": "µs"},
        "fit_mask": {"long_name": "successful fit mask", "units": "bool"},
    }
    for key, entry in ds_updates.items():
        if key in ds_fit.data_vars:
            ds_fit.get(key).attrs = entry

    # create FitResults for each qubit pair
    fit_results, qubit_pairs = {}, node.namespace["qubit_pairs"]
    for qp in qubit_pairs:
        qp_data = ds_fit.sel(qubit_pair=qp.name)
        fit_results[qp.name] = FitResults(
            optimal_amplitude=float(qp_data.optimal_amplitude.values),
            optimal_amplitude_error=float(qp_data.optimal_amplitude_error.values),
            residual_zz_at_optimum=float(qp_data.residual_zz_at_optimum.values),
            max_decay_time=float(qp_data.max_decay_time.values),
            max_decay_time_amplitude=float(qp_data.max_decay_time_amplitude.values),
            success=bool(qp_data.success.values),
        )

    return ds_fit, fit_results

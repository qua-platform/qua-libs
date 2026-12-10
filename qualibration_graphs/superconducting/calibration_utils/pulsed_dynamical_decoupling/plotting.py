"""Figures of the pulsed DD node (06c_pulsed_dynamical_decoupling)."""

from typing import List

import numpy as np
import xarray as xr
from matplotlib import colormaps

from .fitting import ALPHA_RELIABLE_MAX, NOISE_FIT_F_REF_HZ

from qualibration_libs.plotting import QubitGrid, grid_iter
from quam_builder.architecture.superconducting.qubit import AnyTransmon

STATE_STYLE = {"parallel": dict(fmt="o-"), "perpendicular": dict(fmt="s--")}


def plot_tau_decay_curves(ds_fit: xr.Dataset, qubits: List[AnyTransmon], state: str):
    """Normalized coherence vs total evolution time for one state, one curve per tau, with the fits."""
    ds = ds_fit.sel(initial_state=state)
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    tau = ds.tau.values
    colors = colormaps["viridis"](np.linspace(0, 0.9, len(tau)))
    for ax, qubit in grid_iter(grid):
        fit = ds.sel(qubit=qubit["qubit"])
        for i, t in enumerate(tau):
            curve = fit.isel(tau=i)
            t_us = 1e-3 * curve.time.values
            a, off = float(curve.amplitude), float(curve.offset)
            ax.plot(t_us, curve.coherence, "o", ms=3, color=colors[i], label=rf"{t:.0f}")
            ax.plot(t_us, (curve.fit - off) / a, "-", lw=1, color=colors[i])
        ax.set_title(qubit["qubit"])
        ax.set_xlabel(r"Total evolution time ($\mu$s)")
        ax.set_ylabel("Normalized coherence")
        ax.legend(title=r"$\tau$ (ns)", fontsize=9, title_fontsize=9, ncol=2)
    grid.fig.suptitle(f"{_label(ds_fit)} decay vs pulse half-spacing, state {state}")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def plot_t2_vs_tau(ds_fit: xr.Dataset, qubits: List[AnyTransmon]):
    """T2 per state and state-averaged vs tau, with the selected tau, the accepted band and the 2T1 limit."""
    grid = QubitGrid(ds_fit, [q.grid_location for q in qubits])
    T1 = {q.name: q.T1 for q in qubits}
    loss = float(ds_fit.max_relative_T2_loss)
    for ax, qubit in grid_iter(grid):
        name = qubit["qubit"]
        fit = ds_fit.sel(qubit=name)
        tau = fit.tau.values
        for st in fit.initial_state.values:
            c = fit.sel(initial_state=st)
            ax.errorbar(
                tau,
                1e-3 * c.T2,
                yerr=1e-3 * c.T2_error,
                ms=4,
                capsize=2,
                color="gray",
                alpha=0.8,
                label=str(st),
                **STATE_STYLE.get(str(st), {}),
            )
            shifted = c.floor_shifted.values
            if np.any(shifted):
                ax.plot(tau[shifted], 1e-3 * c.T2.values[shifted], "o", ms=8, mfc="white", mec="tab:orange", mew=1.5)
        T_avg = 1e-3 * fit.T2_avg.values
        ax.errorbar(tau, T_avg, yerr=1e-3 * fit.T2_avg_error, fmt="ko-", ms=5, capsize=2, lw=2, label="average")
        if bool(fit.success):
            i_best = int(np.argmax(tau == float(fit.tau_best)))
            i_sel = int(np.argmax(tau == float(fit.tau_selected)))
            ax.axhspan((1 - loss) * T_avg[i_best], T_avg[i_best], color="tab:green", alpha=0.12, label="accepted")
            ax.plot(
                tau[i_sel], T_avg[i_sel], "*", ms=14, color="tab:red", label=rf"$\tau_{{opt}}$ = {tau[i_sel]:.0f} ns"
            )
        if T1.get(name):
            ax.axhline(2e6 * T1[name], color="gray", ls=":", lw=1, label=r"$2T_1$")
        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel(r"Pulse half-spacing $\tau$ (ns)")
        ax.set_ylabel(r"$T_2$ ($\mu$s)")
        ax.legend(fontsize=9)
    grid.fig.suptitle(rf"{_label(ds_fit)} $T_2$ vs $\tau$ (average = 1 / mean of rates; orange ring = floor shift)")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def plot_noise_spectrum(ds_fit: xr.Dataset, qubits: List[AnyTransmon]):
    """First-order dephasing noise spectrum S_f(f0) = 1 / (8 T_phi) vs DD filter frequency f0 = N / (2 window)."""
    grid = QubitGrid(ds_fit, [q.grid_location for q in qubits])
    sequence = str(ds_fit.sequence.values) if "sequence" in ds_fit.coords else "CPMG"
    for ax, qubit in grid_iter(grid):
        fit = ds_fit.sel(qubit=qubit["qubit"])
        f0, psd, err, alpha = (fit[k].values for k in ("noise_frequency", "noise_psd", "noise_psd_error", "alpha"))
        reliable = alpha <= ALPHA_RELIABLE_MAX
        groups = [(reliable, "k", "data"), (~reliable, "none", rf"unreliable ($\alpha > {ALPHA_RELIABLE_MAX}$)")]
        for mask, face, label in groups:
            if np.any(mask & np.isfinite(psd)):
                ax.errorbar(
                    f0[mask],
                    psd[mask],
                    yerr=err[mask],
                    fmt="o",
                    ms=5,
                    mfc=face,
                    mec="k",
                    ecolor="k",
                    capsize=2,
                    label=label,
                )
        best = str(fit.noise_model.values) if "noise_model" in fit else "power_law"
        f_line = np.geomspace(np.nanmin(f0), np.nanmax(f0), 200) if np.any(np.isfinite(f0)) else None
        lines = []
        A, beta, C = (float(fit[f"noise_fit_{k}"]) for k in ("amplitude", "exponent", "floor"))
        if np.isfinite(A) and f_line is not None:
            tag = " (best)" if best == "power_law" else ""
            ax.plot(
                f_line,
                A * (NOISE_FIT_F_REF_HZ / f_line) ** beta + C,
                "r--",
                lw=1.5 if tag else 1,
                label=f"power law{tag}",
            )
            dA, dbeta, dC = (float(fit[f"noise_fit_{k}_error"]) for k in ("amplitude", "exponent", "floor"))
            lines.append(
                rf"power law{tag}: $A$(1 MHz) = {A:.0f} $\pm$ {dA:.0f} Hz, $\beta$ = {beta:.2f} $\pm$ "
                rf"{dbeta:.2f}, $C$ = {C:.0f} Hz"
            )
        if "noise_lor_level" in fit:
            S0, fc, Cl = (float(fit[f"noise_lor_{k}"]) for k in ("level", "corner", "floor"))
            if np.isfinite(S0) and f_line is not None:
                tag = " (best)" if best == "lorentzian" else ""
                ax.plot(
                    f_line, S0 / (1 + (f_line / fc) ** 2) + Cl, "b-", lw=1.5 if tag else 1, label=f"Lorentzian{tag}"
                )
                dS0, dfc = (float(fit[f"noise_lor_{k}_error"]) for k in ("level", "corner"))
                lines.append(
                    rf"Lorentzian{tag}: $S_0$ = {S0:.0f} $\pm$ {dS0:.0f} Hz, $f_c$ = {1e-6 * fc:.2f} $\pm$ "
                    rf"{1e-6 * dfc:.2f} MHz, $C$ = {Cl:.0f} Hz"
                )
        if lines:
            ax.text(
                0.98,
                0.98,
                "\n".join(lines),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7,
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
            )
        elif np.count_nonzero(np.isfinite(psd)):
            ax.text(0.98, 0.98, "no reliable fit", transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if not bool(fit.T1_subtracted):
            ax.text(0.02, 0.02, r"$T_1$ unknown: not subtracted", transform=ax.transAxes, fontsize=7, color="r")
        ax.set_title(qubit["qubit"])
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(r"$S_f$ (Hz, one-sided)")
        ax.legend(fontsize=10, loc="lower left")
    grid.fig.suptitle(f"{sequence} dephasing noise spectrum")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def plot_tau_noise_spectrum(ds_fit: xr.Dataset, qubits: List[AnyTransmon]):
    """First-order dephasing noise spectrum S_f(f0) vs DD filter frequency f0 (parallel state), with the power-law fit."""
    keys = ["noise_frequency", "noise_psd", "noise_psd_error", "T1_subtracted"] + [
        k for k in ds_fit.data_vars if str(k).startswith(("noise_fit_", "noise_lor_", "noise_model"))
    ]
    ds = ds_fit[keys].assign(alpha=ds_fit.noise_alpha)
    return plot_noise_spectrum(ds, qubits)


def _label(ds_fit: xr.Dataset) -> str:
    name = str(ds_fit.sequence.values) if "sequence" in ds_fit.coords else "CPMG"
    ref = str(ds_fit.reference_axis.values) if "reference_axis" in ds_fit.coords else "y"
    return f"{name} (states relative to {ref})"

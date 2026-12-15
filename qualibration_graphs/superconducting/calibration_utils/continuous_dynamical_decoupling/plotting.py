"""Figures of the spin-locking node (06d_continuous_dynamical_decoupling)."""

from typing import List

import numpy as np
import xarray as xr
from matplotlib import colormaps
from matplotlib.ticker import FixedLocator, NullLocator

from qualibration_libs.plotting import QubitGrid, grid_iter
from quam_builder.architecture.superconducting.qubit import AnyTransmon

CASE_STYLE = {"parallel": dict(fmt="o-"), "perpendicular": dict(fmt="s--")}


def plot_decay_curves(ds_fit: xr.Dataset, qubits: List[AnyTransmon], case: str):
    """Normalized coherence vs lock duration for one case, one curve per Rabi frequency, with the fits."""
    ds = ds_fit.sel(initial_state=case)
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    f_mhz = ds.rabi_frequency.values
    colors = colormaps["viridis"](np.linspace(0, 0.9, len(f_mhz)))
    for ax, qubit in grid_iter(grid):
        fit = ds.sel(qubit=qubit["qubit"])
        for i, f in enumerate(f_mhz):
            c = fit.isel(rabi_frequency=i)
            t_us = 1e-3 * c.time.values
            a, off = float(c.amplitude), float(c.offset)
            ax.plot(t_us, c.coherence, "o", ms=3, color=colors[i], label=f"{f:g}")
            ax.plot(t_us, (c.fit - off) / a, "-", lw=1, color=colors[i])
        ax.set_title(qubit["qubit"])
        ax.set_xlabel(r"Lock duration ($\mu$s)")
        ax.set_ylabel("Normalized coherence")
        ax.legend(title=r"$\Omega$ (MHz)", fontsize=9, title_fontsize=9, ncol=2)
    grid.fig.suptitle(f"Spin-locking decay, state {case} to the lock ({_lock_label(ds_fit)})")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def plot_t1rho_vs_rabi(ds_fit: xr.Dataset, qubits: List[AnyTransmon]):
    """T1rho per case and state-averaged vs Omega, with the selected Omega, the accepted band and the 2T1 limit."""
    grid = QubitGrid(ds_fit, [q.grid_location for q in qubits])
    T1 = {q.name: q.T1 for q in qubits}
    loss = float(ds_fit.max_relative_T1rho_loss)
    for ax, qubit in grid_iter(grid):
        name = qubit["qubit"]
        fit = ds_fit.sel(qubit=name)
        f = fit.rabi_frequency.values
        for case in fit.initial_state.values:
            c = fit.sel(initial_state=case)
            ax.errorbar(
                f,
                1e-3 * c.T1rho,
                yerr=1e-3 * c.T1rho_error,
                ms=4,
                capsize=2,
                color="gray",
                alpha=0.8,
                label=str(case),
                **CASE_STYLE.get(str(case), {}),
            )
        T_avg = 1e-3 * fit.T1rho_avg.values
        ax.errorbar(f, T_avg, yerr=1e-3 * fit.T1rho_avg_error, fmt="ko-", ms=5, capsize=2, lw=2, label="average")
        if bool(fit.success):
            i_best = int(np.argmax(f == float(fit.rabi_frequency_best)))
            i_sel = int(np.argmax(f == float(fit.rabi_frequency_selected)))
            ax.axhspan((1 - loss) * T_avg[i_best], T_avg[i_best], color="tab:green", alpha=0.12, label="accepted")
            ax.plot(f[i_sel], T_avg[i_sel], "*", ms=14, color="tab:red", label=rf"$\Omega_{{opt}}$ = {f[i_sel]:g} MHz")
        if T1.get(name):
            ax.axhline(2e6 * T1[name], color="gray", ls=":", lw=1, label=r"$2T_1$")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(f))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{x:g}" for x in f])
        ax.set_title(name)
        ax.set_xlabel(r"Lock Rabi frequency $\Omega$ (MHz)")
        ax.set_ylabel(r"$T_{1\rho}$ ($\mu$s)")
        ax.legend(fontsize=9)
    grid.fig.suptitle(rf"$T_{{1\rho}}$ vs $\Omega$ ({_lock_label(ds_fit)}; average = 1 / mean of rates)")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def _lock_label(ds_fit: xr.Dataset) -> str:
    axis = str(ds_fit.lock_axis.values) if "lock_axis" in ds_fit.coords else "y"
    echo = bool(ds_fit.rotary_echo.values) if "rotary_echo" in ds_fit.coords else False
    return f"lock along {axis}" + (", rotary echo" if echo else "")

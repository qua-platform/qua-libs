from typing import List
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from qualang_tools.units import unit
from qualibration_libs.plotting import QubitGrid, grid_iter
from quam_builder.architecture.superconducting.qubit import AnyTransmon

u = unit(coerce_to_integer=True)


def plot_raw_data_with_fit(ds: xr.Dataset, qubits: List[AnyTransmon], fits: xr.Dataset):
    """
    Plots the resonator spectroscopy amplitude IQ_abs with fitted curves for the given qubits.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset containing the quadrature data.
    qubits : list of AnyTransmon
        A list of qubits to plot.
    fits : xr.Dataset
        The dataset containing the fit parameters.

    Returns
    -------
    Figure
        The matplotlib figure object containing the plots.

    Notes
    -----
    - The function creates a grid of subplots, one for each qubit.
    - Each subplot contains the raw data and the fitted curve.
    """
    grid = QubitGrid(ds, [q.grid_location for q in qubits])
    for ax, qubit in grid_iter(grid):
        plot_individual_data_with(ax, ds, qubit, fits.sel(qubit=qubit["qubit"]))

    grid.fig.suptitle("Rabi chevron")
    grid.fig.set_size_inches(15, 9)
    grid.fig.tight_layout()
    return grid.fig


def plot_individual_data_with(ax: Axes, ds: xr.Dataset, qubit: dict[str, str], fit: xr.Dataset = None):
    """
    Plots individual qubit data on a given axis with optional fit.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axis on which to plot the data.
    ds : xr.Dataset
        The dataset containing the quadrature data.
    qubit : dict[str, str]
        mapping to the qubit to plot.
    fit : xr.Dataset, optional
        The dataset containing the fit parameters (default is None).

    Notes
    -----
    - If the fit dataset is provided, the fitted curve is plotted along with the raw data.
    """
    if hasattr(ds, "I"):
        data, rescale = "I", u.mV
    elif hasattr(ds, "state"):
        data, rescale = "state", 1
    else:
        raise RuntimeError("The dataset must contain either 'I' or 'state' for the plotting function to work.")

    # Create a first x-axis for full_freq_GHz
    (fit.assign_coords(full_freq_GHz=fit.full_freq / u.GHz)[data] / rescale).plot(
        ax=ax, y="pulse_duration", x="full_freq_GHz", add_colorbar=True
    )
    ax.set_xlabel("RF frequency [GHz]")
    ax.set_ylabel("Pulse duration [ns]")

    # Create a second x-axis for detuning_MHz
    f0 = float((fit.full_freq - fit.detuning).mean()) / u.GHz
    ax2 = ax.secondary_xaxis(
        "top",
        functions=(
            lambda f: (f - f0) * 1e3,
            lambda df: df / 1e3 + f0,
        ),
    )
    ax2.set_xlabel("Detuning [MHz]")

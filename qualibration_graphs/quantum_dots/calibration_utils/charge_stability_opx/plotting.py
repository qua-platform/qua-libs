# calibration_utils/charge_stability/plotting_utils.py
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
from typing import Dict, List
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from quam_builder.architecture.quantum_dots.components import SensorDot
from .analysis import process_raw_dataset
from calibration_utils.common_utils.iq_utils.iq_blobs.readout_barthel import pca_project_1d


def _sort_for_plot(da: xr.DataArray) -> xr.DataArray:
    """Sort plotting axes when acquisition order is non-monotonic."""
    if "x_volts" in da.coords:
        x_vals = np.asarray(da.coords["x_volts"].values)
        if x_vals.ndim == 1 and x_vals.size > 1 and np.any(np.diff(x_vals) < 0):
            da = da.sortby("x_volts")
    if "y_volts" in da.coords:
        y_vals = np.asarray(da.coords["y_volts"].values)
        if y_vals.ndim == 1 and y_vals.size > 1 and np.any(np.diff(y_vals) < 0):
            da = da.sortby("y_volts")
    return da


def pca_plotter(ds: xr.Dataset) -> Figure:
    """Plot a PC1 projection map from raw I/Q data for each sensor.

    The PCA axis is fitted per sensor on the flattened IQ cloud, then each pixel
    is projected onto that 1D axis and shown as a 2D map over (x_volts, y_volts).
    """
    if "I" not in ds.data_vars or "Q" not in ds.data_vars:
        raise KeyError("Dataset must contain 'I' and 'Q' data variables.")
    if "sensor" not in ds.dims:
        raise KeyError("Dataset must include a 'sensor' dimension.")

    sensor_ids = ds.coords["sensor"].values
    num_sensors = len(sensor_ids)
    fig, axes = plt.subplots(1, num_sensors, figsize=(6 * num_sensors, 5), squeeze=False)
    axes = axes.flatten()

    for ax, sensor_id in zip(axes, sensor_ids):
        sensor_data = ds.sel(sensor=sensor_id)
        i_map = np.asarray(sensor_data["I"].values, dtype=float)
        q_map = np.asarray(sensor_data["Q"].values, dtype=float)

        valid_mask = np.isfinite(i_map) & np.isfinite(q_map)
        projected = np.full(i_map.shape, np.nan, dtype=float)

        if np.count_nonzero(valid_mask) >= 2:
            iq_points = np.column_stack([i_map[valid_mask], q_map[valid_mask]])
            y_proj, _ = pca_project_1d(iq_points, labels=None, orient="auto")
            projected[valid_mask] = np.asarray(y_proj, dtype=float)

        pca_da = xr.DataArray(
            projected,
            dims=sensor_data["I"].dims,
            coords=sensor_data["I"].coords,
            name="pca_projection",
        )
        pca_da = _sort_for_plot(pca_da)
        pca_da.plot(
            ax=ax,
            x="x_volts",
            y="y_volts",
            cmap="coolwarm",
            add_colorbar=True,
            cbar_kwargs={"label": "PC1 projection (a.u.)"},
        )
        ax.set_title(f"{sensor_id}")
        ax.set_xlabel("X Voltage (V)")
        ax.set_ylabel("Y Voltage (V)")

    fig.suptitle("Charge Stability Map - PCA Projection")
    fig.tight_layout()
    return fig


def plot_raw_amplitude(
    ds: xr.Dataset,
    sensors: List[SensorDot],
    voltage_points=None,
    x_axis_name: str = None,
    y_axis_name: str = None,
    pair_prefix: str = None,
) -> Figure:
    """
    Plots the raw amplitude for charge stability measurements.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset containing the I and Q quadrature data.
    sensors : List[SensorDot]
        A list of sensors to plot.
    voltage_points : dict, optional
        Voltage tuning points from ``VirtualGateSet.get_macros()``.
    x_axis_name : str, optional
        Name of the x-axis quantum-dot component (for point overlay).
    y_axis_name : str, optional
        Name of the y-axis quantum-dot component (for point overlay).
    pair_prefix : str, optional
        Only show points whose id starts with this prefix.

    Returns
    -------
    Figure
        The matplotlib figure object containing the plots.

    Notes
    -----
    - The function creates a grid of subplots, one for each sensor.
    - Each subplot contains the amplitude heatmap.
    """
    num_sensors = len(sensors)
    fig, axes = plt.subplots(1, num_sensors, figsize=(6 * num_sensors, 5), squeeze=False)
    axes = axes.flatten()

    for ax, sensor in zip(axes, sensors):
        sensor_data = ds.sel(sensor=sensor.id)
        plot_individual_raw_amplitude(ax, sensor_data, sensor.id, x_axis_name=x_axis_name, y_axis_name=y_axis_name)
        if voltage_points is not None:
            overlay_voltage_points(ax, voltage_points, x_axis_name, y_axis_name, pair_prefix)

    fig.suptitle("Charge Stability Map - Amplitude")
    fig.tight_layout()

    return fig


def plot_raw_phase(
    ds: xr.Dataset,
    sensors: List[SensorDot],
    voltage_points=None,
    x_axis_name: str = None,
    y_axis_name: str = None,
    pair_prefix: str = None,
) -> Figure:
    """
    Plots the raw phase for charge stability measurements.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset containing the I and Q quadrature data.
    sensors : List[SensorDot]
        A list of sensors to plot.
    voltage_points : dict, optional
        Voltage tuning points from ``VirtualGateSet.get_macros()``.
    x_axis_name : str, optional
        Name of the x-axis quantum-dot component (for point overlay).
    y_axis_name : str, optional
        Name of the y-axis quantum-dot component (for point overlay).
    pair_prefix : str, optional
        Only show points whose id starts with this prefix.

    Returns
    -------
    Figure
        The matplotlib figure object containing the plots.

    Notes
    -----
    - The function creates a grid of subplots, one for each sensor.
    - Each subplot contains the phase heatmap.
    """
    num_sensors = len(sensors)
    fig, axes = plt.subplots(1, num_sensors, figsize=(6 * num_sensors, 5), squeeze=False)
    axes = axes.flatten()

    for ax, sensor in zip(axes, sensors):
        sensor_data = ds.sel(sensor=sensor.id)
        plot_individual_raw_phase(ax, sensor_data, sensor.id, x_axis_name=x_axis_name, y_axis_name=y_axis_name)
        if voltage_points is not None:
            overlay_voltage_points(ax, voltage_points, x_axis_name, y_axis_name, pair_prefix)

    fig.suptitle("Charge Stability Map - Phase")
    fig.tight_layout()

    return fig


def plot_individual_raw_amplitude(
    ax: Axes,
    sensor_data: xr.Dataset,
    sensor_id: str,
    x_axis_name: str = None,
    y_axis_name: str = None,
):
    """
    Plots individual sensor amplitude data on a given axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axis on which to plot the data.
    sensor_data : xr.Dataset
        The dataset containing the sensor's quadrature data.
    sensor_id : str
        The sensor ID for the title.
    """
    # Compute amplitude from I and Q
    amplitude = np.sqrt(sensor_data.I**2 + sensor_data.Q**2)

    amplitude = _sort_for_plot(amplitude)

    # Plot using xarray's plot method
    amplitude.plot(
        ax=ax,
        x="x_volts",
        y="y_volts",
        cmap="viridis",
        add_colorbar=True,
        cbar_kwargs={"label": "Amplitude (a.u.)"},
    )
    ax.set_xlabel(f"{x_axis_name} (V)" if x_axis_name else "X Voltage (V)")
    ax.set_ylabel(f"{y_axis_name} (V)" if y_axis_name else "Y Voltage (V)")
    ax.set_title(f"{sensor_id}")


def plot_individual_raw_phase(
    ax: Axes,
    sensor_data: xr.Dataset,
    sensor_id: str,
    x_axis_name: str = None,
    y_axis_name: str = None,
):
    """
    Plots individual sensor phase data on a given axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axis on which to plot the data.
    sensor_data : xr.Dataset
        The dataset containing the sensor's quadrature data.
    sensor_id : str
        The sensor ID for the title.
    """
    # Compute phase from I and Q
    phase = np.arctan2(sensor_data.Q, sensor_data.I)

    phase = _sort_for_plot(phase)

    # Plot using xarray's plot method
    phase.plot(
        ax=ax,
        x="x_volts",
        y="y_volts",
        cmap="twilight",
        add_colorbar=True,
        cbar_kwargs={"label": "Phase (rad)"},
    )

    ax.set_xlabel(f"{x_axis_name} (V)" if x_axis_name else "X Voltage (V)")
    ax.set_ylabel(f"{y_axis_name} (V)" if y_axis_name else "Y Voltage (V)")
    ax.set_title(f"{sensor_id}")


def overlay_voltage_points(
    ax: Axes,
    voltage_points: Dict,
    x_axis_name: str,
    y_axis_name: str,
    pair_prefix: str = None,
):
    """Overlay labeled voltage tuning points on a 2D charge-stability axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axis to draw on (must already contain a 2D map).
    voltage_points : dict
        Mapping of ``{id: VoltageTuningPoint}`` as returned by
        ``VirtualGateSet.get_macros()``.
    x_axis_name, y_axis_name : str
        Component names used on the x / y sweep axes.
    pair_prefix : str, optional
        If given, only points whose id starts with this prefix are shown.
    """
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    for point_id, point in voltage_points.items():
        if pair_prefix is not None and not point_id.startswith(pair_prefix):
            continue

        voltages = point.voltages if hasattr(point, "voltages") else point.get("voltages", {})
        if x_axis_name not in voltages or y_axis_name not in voltages:
            continue

        x_val = voltages[x_axis_name]
        y_val = voltages[y_axis_name]

        if not (x_min <= x_val <= x_max and y_min <= y_val <= y_max):
            continue

        label = point_id
        if pair_prefix and point_id.startswith(pair_prefix + "_"):
            label = point_id[len(pair_prefix) + 1 :]

        ax.plot(
            x_val,
            y_val,
            "o",
            color="red",
            markersize=7,
            markeredgecolor="red",
            markeredgewidth=0,
            zorder=10,
        )
        ax.annotate(
            label,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7,
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.5),
        )


def plot_all(
    ds_raw: xr.Dataset,
    sensors: List[SensorDot],
    *,
    voltage_points=None,
    x_axis_name: str = None,
    y_axis_name: str = None,
    pair_prefix: str = None,
    show: bool = True,
) -> dict[str, Figure]:
    """Build and return all 05a charge-stability figures."""
    ds_plot = process_raw_dataset(ds_raw.copy(deep=True))

    figures = {
        "amplitude": plot_raw_amplitude(
            ds_plot,
            sensors,
            voltage_points=voltage_points,
            x_axis_name=x_axis_name,
            y_axis_name=y_axis_name,
            pair_prefix=pair_prefix,
        ),
        "phase": plot_raw_phase(
            ds_plot,
            sensors,
            voltage_points=voltage_points,
            x_axis_name=x_axis_name,
            y_axis_name=y_axis_name,
            pair_prefix=pair_prefix,
        ),
    }

    if show:
        plt.show()
    return figures

import numpy as np
from typing import Dict

from qualibrate.core import QualibrationNode
import xarray as xr

__all__ = [
    "get_voltage_arrays",
    "set_dac_offsets",
    "build_sweep_axes",
    "refresh_sweep_axes",
    "add_qdac_trigger_element",
    "QDAC_TRIGGER_ELEMENT",
    "QDAC_TRIGGER_OPERATION",
]

QDAC_TRIGGER_ELEMENT = "qdac_trigger"
QDAC_TRIGGER_OPERATION = "trigger"


def axis_source_bools(node: QualibrationNode):
    return node.parameters.x_from_qdac, node.parameters.y_from_qdac


def get_voltage_arrays(node: QualibrationNode):
    """
    Get the voltage arrays that are to be outputted via the OPX.

    This depends on if whether X or Y axis is sourced from the QDAC. If not, then the offset (if not None) will be applied to the sweep axis from the OPX.
    """

    x_ext, y_ext = axis_source_bools(node)

    # First construct the non-offset arrays
    x_span = node.parameters.x_span
    x_points = node.parameters.x_points
    y_span = node.parameters.y_span
    y_points = node.parameters.y_points

    x_offset = node.parameters.x_offset
    y_offset = node.parameters.y_offset

    x_volts = np.linspace(-x_span / 2, x_span / 2, x_points)
    y_volts = np.linspace(-y_span / 2, y_span / 2, y_points)

    if not x_ext:  # X offset to come from the OPX
        if x_offset is not None:
            if abs(x_offset) > 2.5:
                raise ValueError(f"X offset greater than OPX output limit of 2.5. Requested {x_offset}")
            x_volts = x_volts + x_offset
    if not y_ext:  # Y offset to come from the OPX
        if y_offset is not None:
            if abs(y_offset) > 2.5:
                raise ValueError(f"Y offset greater than OPX output limit of 2.5. Requested {y_offset}")
            y_volts = y_volts + y_offset

    return x_volts, y_volts


def set_dac_offsets(node: QualibrationNode, dc_set_id: str, voltages: Dict[str, float | None]) -> None:
    """Sequentially apply the DC offsets to the DAC. This function should be run after running qmm.connect(skip_dacs = False)"""
    dc_set = node.machine.virtual_dc_sets[dc_set_id]

    # If the supplied offset value is None, then default to the already applying value
    for gate_name, voltage in voltages.items():
        if voltage is None:
            current_value = dc_set.get_voltage(gate_name, requery=True)
            voltages[gate_name] = current_value

        node.log(f"Setting DC Voltages via VirtualDCSet. {gate_name} : {voltages[gate_name]}V")

    dc_set.set_voltages(voltages)


def _voltage_data_array(values) -> xr.DataArray:
    return xr.DataArray(np.asarray(values), attrs={"long_name": "voltage", "units": "V"})


def build_sweep_axes(
    node: QualibrationNode,
    x_volts,
    y_volts,
    *,
    slow_axis_name: str,
    fast_axis_name: str,
    scan_mode=None,
) -> None:
    """
    Register canonical sweep axes for XarrayDataFetcher while preserving insertion order.

    The fetcher uses the order of the supplied sweep-axis keys when reconstructing the
    buffered stream shape, so mixed OPX/QDAC programs still need to decide whether the
    canonical axes should be ordered as (x, y) or (y, x). This helper keeps that logic
    out of the node while always exposing the public dataset coordinates as
    ``x_volts`` / ``y_volts``.
    """
    if scan_mode is None:
        scan_mode = node.namespace["scan_mode"]

    x_axis_name = node.namespace["axes_names"]["x_axis"]
    y_axis_name = node.namespace["axes_names"]["y_axis"]
    if (slow_axis_name, fast_axis_name) == (x_axis_name, y_axis_name):
        axis_order = ["x_volts", "y_volts"]
    elif (slow_axis_name, fast_axis_name) == (y_axis_name, x_axis_name):
        axis_order = ["y_volts", "x_volts"]
    else:
        raise ValueError("Slow/fast axis names must match the node x/y axes when building sweep axes.")

    node.namespace["sweep_axes"] = _ordered_sweep_axes(
        xr.DataArray(node.namespace["sensors"].get_names()),
        {"x_volts": x_volts, "y_volts": y_volts},
        axis_order,
        scan_mode,
    )


def _ordered_sweep_axes(sensor_axis, axis_values: Dict, axis_order, scan_mode) -> Dict[str, xr.DataArray]:
    """
    Order each axis's coordinates by its ROLE in the scan, not by its x/y name.

    ``axis_order`` is ``[slow, fast]``: the slow (outer) axis is stepped in the scan
    mode's row order (``get_y_axis_order``, e.g. interleaved for ``switch_raster``),
    and the fast (inner) axis in its column order (``get_x_axis_order``).
    """
    slow_key, fast_key = axis_order
    return {
        "sensor": sensor_axis,
        slow_key: _voltage_data_array(scan_mode.get_y_axis_order(axis_values[slow_key])),
        fast_key: _voltage_data_array(scan_mode.get_x_axis_order(axis_values[fast_key])),
    }


def refresh_sweep_axes(node: QualibrationNode) -> None:
    """
    Refresh the canonical sweep axes after any QDAC offsets have been resolved.

    This keeps the existing XarrayDataFetcher axis-key order exactly as originally
    registered while updating the coordinate values to the absolute voltages used for
    the acquisition.
    """
    if "sweep_axes" not in node.namespace:
        raise KeyError("node.namespace['sweep_axes'] must be initialized before refresh.")

    x_volts, y_volts = get_voltage_arrays(node)
    resolved_offsets = node.namespace.get("resolved_offsets", {})
    x_axis_name = node.namespace["axes_names"]["x_axis"]
    y_axis_name = node.namespace["axes_names"]["y_axis"]

    if node.parameters.x_from_qdac:
        x_volts = x_volts + resolved_offsets.get(x_axis_name, 0.0)
    if node.parameters.y_from_qdac:
        y_volts = y_volts + resolved_offsets.get(y_axis_name, 0.0)

    # build_sweep_axes registered the keys as [sensor, slow, fast]
    axis_order = [key for key in node.namespace["sweep_axes"] if key != "sensor"]
    node.namespace["sweep_axes"] = _ordered_sweep_axes(
        node.namespace["sweep_axes"]["sensor"],
        {"x_volts": x_volts, "y_volts": y_volts},
        axis_order,
        node.namespace["scan_mode"],
    )


def add_qdac_trigger_element(config, parameters):
    """
    Add a dedicated digital-only QDAC trigger element to the QUA configuration.

    The trigger element is independent of the physical voltage gates and can
    drive one or multiple OPX digital output ports simultaneously. This allows
    multiple QDAC instruments to receive the same trigger signal for synchronized
    voltage list stepping.

    Both OPX+ and OPX1000 are supported by specifying the controller, optional
    FEM slot, and digital output ports through the node parameters.

    This is a temporary node-level implementation until dedicated QDAC trigger
    channels are supported by the wiring and quam-builder workflow.

    Args:
        config (dict): QUA configuration generated from the QuAM instance.
        parameters: Node parameters containing the trigger port configuration
            and pulse duration.

    Returns:
        dict: The updated QUA configuration containing the dedicated QDAC
            trigger element, digital output ports, pulse, and digital waveform.

    Raises:
        ValueError: If the trigger ports are empty, duplicated, or already
            assigned to another element.

    Note:
        The input configuration is modified in place. The QuAM state and
        physical voltage gate configuration are not modified.
    """
    controller = parameters.qdac_trigger_controller
    fem = parameters.qdac_trigger_fem
    ports = parameters.qdac_trigger_output_ports

    if not ports or len(ports) != len(set(ports)):
        raise ValueError("QDAC trigger ports must be non-empty and unique.")

    # Validate the controller and FEM configuration
    controllers = config["controllers"]

    if controller not in controllers:
        raise ValueError(f"Controller '{controller}' does not exist. " f"Available controllers: {list(controllers)}.")

    controller_config = controllers[controller]

    if "fems" in controller_config:
        # OPX1000
        if fem is None:
            raise ValueError(
                f"qdac_trigger_fem must be specified for controller '{controller}'. "
                f"Available FEM slots: {list(controller_config['fems'])}."
            )

        if fem not in controller_config["fems"]:
            raise ValueError(
                f"FEM slot {fem} does not exist on controller '{controller}'. "
                f"Available FEM slots: {list(controller_config['fems'])}."
            )

        port_config = controller_config["fems"][fem]

    else:
        # OPX+
        if fem is not None:
            raise ValueError(f"Controller '{controller}' does not use FEM slots. " "qdac_trigger_fem must be None.")

        port_config = controller_config

    digital_outputs = port_config.setdefault("digital_outputs", {})
    digital_inputs = {}

    for port in ports:
        port_address = (controller, port) if fem is None else (controller, fem, port)

        # Check whether the digital output is already used
        for element_name, element in config["elements"].items():
            for digital_input in element.get("digitalInputs", {}).values():
                if tuple(digital_input["port"]) == port_address:
                    raise ValueError(f"Digital output {port_address} is already used by {element_name}.")

        digital_outputs.setdefault(port, {})

        digital_inputs[f"trigger_{port}"] = {
            "port": port_address,
            "delay": 0,
            "buffer": 0,
        }

    config["elements"][QDAC_TRIGGER_ELEMENT] = {
        "digitalInputs": digital_inputs,
        "operations": {
            QDAC_TRIGGER_OPERATION: QDAC_TRIGGER_ELEMENT,
        },
    }

    config["pulses"][QDAC_TRIGGER_ELEMENT] = {
        "operation": "control",
        "length": parameters.qdac_trigger_pulse_length_ns,
        "digital_marker": "qdac_trigger_marker",
    }

    config.setdefault("digital_waveforms", {})["qdac_trigger_marker"] = {
        "samples": [(1, 0)],
    }

    return config

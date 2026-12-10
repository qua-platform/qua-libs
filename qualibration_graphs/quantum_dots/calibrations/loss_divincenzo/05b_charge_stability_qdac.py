# %% {Imports}
import matplotlib.pyplot as plt

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate.core import QualibrationNode
from quam_config import Quam
from calibration_utils.charge_stability_opx import (
    ScanMode,
    get_axis_names_and_validate,
    plot_all,
)

from calibration_utils.charge_stability_qdac import (
    Parameters,
    get_voltage_arrays,
    set_dac_offsets,
    axis_source_bools,
    build_sweep_axes,
    refresh_sweep_axes,
    prepare_dc_lists,
    cleanup_dc_lists,
    build_qua_program_with_mixed_axes,
    add_qdac_trigger_element,
    QDAC_TRIGGER_ELEMENT,
    QDAC_TRIGGER_OPERATION,
)

from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher

from calibration_utils.common_utils.experiment import (
    get_sensors,
)

# %% {Node initialization}
description = """
2D CHARGE STABILITY MAP (OPX + QDAC)

This sequence measures a 2D charge-stability diagram by stepping two virtual-gate axes
(X and Y) and performing readout on one or more sensor dots at each (Vx, Vy) point.
Charge transitions appear as edges in the demodulated I/Q response.

Each axis can be swept by either the OPX (fast ramps/steps on bias tees) or the QDAC
(slow DC via preloaded dc_lists, triggered by the OPX). Mixed configurations are supported:
for example, a wide QDAC raster on one plunger with a fast OPX sweep on the other.

Offsets are applied according to the source of each axis. OPX-driven axes include their
offset directly in the OPX sweep values, while QDAC-driven axes resolve their center from
the requested offset or from the currently applied external DAC value at execution time.

For mixed scans (one axis on the QDAC and one on the OPX), only the ``raster`` scan
pattern is supported for now.

Prerequisites:
    - IQ mixer/Octave calibrated on the readout line (01a_mixer_calibration).
    - Time of flight, offsets, and gains calibrated (01a_time_of_flight).
    - Sensor resonators calibrated (02a_resonator_spectroscopy, 02b_resonator_spectroscopy_vs_power).
    - QUAM initialized with readout amplitude/duration, QuantumDot and SensorDot elements.
    - QdacSpec configured on each VoltageGate; VirtualDCSet configured in the machine.

Datasets:
    - ``ds_raw``: untouched I/Q fetched from the OPX (never modified after acquisition).

Figures (``node.results["figures"]``):
    - ``"amplitude"``: |I + iQ| heatmap vs (x_volts, y_volts) for each sensor.
    - ``"phase"``: IQ phase heatmap vs (x_volts, y_volts) for each sensor.

State update:
    - None (diagnostic map; use VirtualGateSet voltage points or downstream nodes to set bias).
"""


node = QualibrationNode[Parameters, Quam](
    name="05b_charge_stability_qdac", description=description, parameters=Parameters()
)


# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Allow the user to locally set the node parameters for debugging purposes, or execution in the Python IDE."""
    # You can get type hinting in your IDE by typing node.parameters.
    pass


# Instantiate the QUAM class from the state file
node.machine = Quam.load()


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Build the 2D voltage sweep and the QUA pulse sequence.

    The QUA program depends on ``x_from_qdac`` / ``y_from_qdac``:
        - Mixed: QDAC slow axis via dc_list + OPX fast axis via ramps; OPX triggers the QDAC.
          Only ``raster`` is supported for this path at present.
        - QDAC-only: OPX only triggers and reads out; both axes step via dc_lists.
    """

    # ── Experiment parameters (Python side) ──────────────────────────────

    # Gets the axis names and validates that the axis exists in the GateSet, and that the elements are in the same GateSet
    # Additionally adds keys 'x_axis', 'y_axis', 'gate_set_id' in the node.namespace['axes_names']
    x_axis_name, y_axis_name, vgs_id = get_axis_names_and_validate(node)

    # Ensure that the machine is set up to track the integrated voltage
    node.machine.reset_voltage_sequence(vgs_id, track_integrated_voltage=True)

    # Relative sweep coordinates centered at zero; absolute values are set below
    x_volts, y_volts = get_voltage_arrays(node)

    # Extract the sensors relevant for this measurement
    node.namespace["sensors"] = sensors = get_sensors(node)
    num_sensors = len(sensors)

    # Number of averages
    n_avg = node.parameters.num_shots  # repetitions averaged at each (Vx, Vy) point

    # The scan mode is used both by the QUA program and by the dataset coordinate order.
    node.namespace["scan_mode"] = scan_mode = ScanMode.from_name(node.parameters.scan_pattern)

    # Extract the existing voltage points in the gate set, and add to the namespace.
    node.namespace["voltage_points"] = node.machine.virtual_gate_sets[vgs_id].get_macros()

    # Determine which axis is on the QDAC (external)
    x_ext, y_ext = axis_source_bools(node)
    if not x_ext and not y_ext:
        raise ValueError(
            "Neither X nor Y axis is via the QDAC. If you would like an OPX vs OPX sweep, please run node 05a"
        )

    # ── QUA program (runs on the OPX in real time) ───────────────────────
    # Two variants depending on which axes are QDAC-swept (x_external / y_external).
    # Case 1: We have one slow axis and one fast axis
    if x_ext and not y_ext:
        build_qua_program_with_mixed_axes(
            node,
            x_axis_name,
            y_axis_name,
            x_volts,  # Values here don't matter - just the length, since we will just be sending triggers
            y_volts,  # OPX values for Y axis
            scan_mode=scan_mode,
        )
    elif y_ext and not x_ext:
        build_qua_program_with_mixed_axes(
            node,
            y_axis_name,
            x_axis_name,
            y_volts,  # Values here don't matter - just the length, since we will just be sending triggers
            x_volts,  # OPX values for Y axis
            scan_mode=scan_mode,
        )

    # Case 2: both axes on the QDAC
    elif x_ext and y_ext:
        build_sweep_axes(
            node,
            x_volts=x_volts,
            y_volts=y_volts,
            slow_axis_name=y_axis_name,
            fast_axis_name=x_axis_name,
            scan_mode=scan_mode,
        )

        with program() as node.namespace["qua_program"]:

            # Allocate real-time variables on the OPX:
            #   I[i], Q[i]       : demodulated quadratures for sensor i
            #   I_st[i], Q_st[i] : stream buffers before transfer to PC
            #   n, n_st          : shot counter exposed for the progress bar
            I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables(num_IQ_pairs=num_sensors)
            trig_counter = declare(int)

            for multiplexed_sensors in sensors.batch():
                align()
                # ── OUTER LOOP: average over shots ───────────────────────
                with for_(n, 0, n < n_avg, n + 1):
                    save(n, n_st)  # update the progress bar

                    # ── INNER LOOP: trigger counter ──────────────────────
                    # One trigger pair per pixel; dc_lists advance both X and Y
                    with for_(
                        trig_counter,
                        0,
                        trig_counter < int(len(x_volts) * len(y_volts)),
                        trig_counter + 1,
                    ):
                        # Trigger all QDACs participating in the scan
                        play(QDAC_TRIGGER_OPERATION, QDAC_TRIGGER_ELEMENT)

                        # Wait for the QDAC outputs to settle
                        wait(node.parameters.post_trigger_wait_ns // 4)

                        # Perform multiplexed measurements on the sensors
                        # A python for loop is used so that the measurements are performed in parallel.
                        for i, sensor in multiplexed_sensors.items():
                            # Select the resonator tied to the sensor
                            rr = sensor.readout_resonator
                            # Measure using said resonator
                            rr.measure("readout", qua_vars=(I[i], Q[i]))
                            # Post-measurement wait (Optional)
                            rr.wait(500)

                            # Save the I/Q data to the streams
                            save(I[i], I_st[i])
                            save(Q[i], Q_st[i])

            # ── Post-processing on the OPX before data reaches the PC ─────────
            with stream_processing():
                n_st.save("n")  # save the shot counter for the progress bar
                for i in range(num_sensors):
                    # The averaged data for each (x, y) pixel is saved to the streams
                    # Individual shots are not retained.
                    # .buffer(len(x)).buffer(len(y)) : group into a (y, x) grid. The dc_lists step x fastest
                    #   (see ScanMode.get_idxs), matching the (sensor, y_volts, x_volts) sweep axes.
                    # .average() : average over all shots (n_avg repetitions)
                    I_st[i].buffer(len(x_volts)).buffer(len(y_volts)).average().save(f"I{i}")
                    Q_st[i].buffer(len(x_volts)).buffer(len(y_volts)).average().save(f"Q{i}")


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the OPX and simulate the QUA program."""
    qmm = node.machine.connect()
    config = add_qdac_trigger_element(
        node.machine.generate_config(),
        node.parameters,
    )
    # Simulate the QUA program, generate the waveform report and plot the simulated samples
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    # Store the figure, waveform report and simulated samples
    node.results["simulation"] = {
        "figure": fig,
        "wf_report": wf_report,
        # "samples": samples,
    }


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the OPX, execute the QUA program, and fetch raw I/Q into ``ds_raw``."""

    # Generate the config and validate the trigger configuration before connecting to hardware.
    config = add_qdac_trigger_element(
        node.machine.generate_config(),
        node.parameters,
    )

    # Connect to the OPX and external DACs.
    qmm = node.machine.connect(skip_dacs=False)

    vgs_id = node.namespace["axes_names"]["gate_set_id"]
    virtual_dc_set = node.machine.virtual_dc_sets[vgs_id]

    # Store the initial physical DC voltages before applying scan offsets.
    # These voltages will be restored after the measurement, regardless of
    # whether explicit scan offsets are provided.
    initial_dc_voltages = {name: virtual_dc_set.get_voltage(name, requery=True) for name in virtual_dc_set.channels}

    # Keep track of the active DC lists and any execution error for cleanup.
    active_dc_lists = []
    execution_error = None

    try:
        # Set the voltages based on whether
        # a) a desired offset is supplied
        # b) the axis is swept by an external DAC
        # If both conditions are satisfied, the offset is applied.
        voltages_to_set = {
            node.namespace["axes_names"]["x_axis"]: node.parameters.x_offset if node.parameters.x_from_qdac else None,
            node.namespace["axes_names"]["y_axis"]: node.parameters.y_offset if node.parameters.y_from_qdac else None,
        }

        set_dac_offsets(
            node,
            dc_set_id=vgs_id,
            voltages=voltages_to_set,
        )

        # Prepare the DC lists after connecting to the hardware,
        # ensuring that the virtual DC set and DAC connections are available.

        # ── QDAC dc_lists (Python side, before QUA runs) ───────────────────────
        #
        # Resolve virtual sweep voltages into physical gate voltages and preload
        # the corresponding DC lists on all participating QDAC channels.
        #
        # A dedicated OPX trigger element drives all participating QDACs.
        # For mixed QDAC/OPX scans, one trigger is sent per slow-axis step.
        # For QDAC/QDAC scans, one trigger is sent per pixel.

        prepare_dc_lists(node, active_dc_lists)

        # Refresh the sweep coordinates using the applied DC offsets.
        refresh_sweep_axes(node)

        # Execute the QUA program only if the quantum machine is available
        # (this is to avoid interrupting running jobs).
        with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:

            # Store the job in the node namespace.
            node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])

            # Fetch the measurement results and display the progress bar.
            data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])

            for dataset in data_fetcher:
                progress_counter(
                    data_fetcher.get("n", 0),
                    node.parameters.num_shots,
                    start_time=data_fetcher.t_start,
                )

            # Display the execution report to expose possible runtime errors.
            node.log(job.execution_report())

        # Canonicalize to (sensor, x_volts, y_volts) for downstream processing.
        dataset = dataset.transpose("sensor", "x_volts", "y_volts")

        # Register the raw dataset, reordering if the scan mode requires it (e.g. spiral).
        node.results["ds_raw"] = node.namespace["scan_mode"].reorder_dataset(dataset)

    except BaseException as exc:
        # Preserve the original execution error for subsequent cleanup.
        execution_error = exc
        raise

    finally:
        # ── QDAC cleanup and DC voltage restoration ───────────────────────
        #
        # Stop the DC list generators before restoring the original DC voltages.
        # Each cleanup and restoration operation is attempted independently,
        # so a failure on one channel does not prevent cleanup of other channels.

        # Stop all QDAC voltage lists and collect cleanup errors.
        cleanup_errors = cleanup_dc_lists(node, active_dc_lists)

        node.log("Re-applying initial DC offsets.")

        # Restore the initial physical DC voltages and return to fixed DC mode.
        for name, voltage in initial_dc_voltages.items():
            try:
                channel = virtual_dc_set.channels[name]
                channel.offset_parameter(voltage)
            except Exception as exc:
                node.log(f"Failed to restore {name} to {voltage:.6f} V: {exc}")
                cleanup_errors.append(exc)

        # Refresh the virtual DC levels to reflect the restored physical voltages.
        try:
            virtual_dc_set.all_current_voltages
        except Exception as exc:
            node.log(f"Failed to refresh virtual DC levels: {exc}")
            cleanup_errors.append(exc)

        # Report cleanup errors without masking the original execution error.
        if cleanup_errors:
            if execution_error is None:
                raise ExceptionGroup("QDAC cleanup or voltage restoration failed", cleanup_errors)

            for exc in cleanup_errors:
                execution_error.add_note(f"QDAC cleanup error: {exc}")


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset by QUAlibrate run ID."""
    load_data_id = node.parameters.load_data_id
    # Load the specified dataset
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    # Get the sensors from the loaded node parameters
    node.namespace["sensors"] = get_sensors(node)


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot raw or fitted charge-stability data; store figures in ``node.results["figures"]``."""
    point_kwargs = {}
    if node.parameters.plot_points and "voltage_points" in node.namespace:
        pair_prefix = node.machine.find_quantum_dot_pair(node.parameters.x_axis_name, node.parameters.y_axis_name)
        point_kwargs = dict(
            voltage_points=node.namespace["voltage_points"],
            x_axis_name=node.parameters.x_axis_name,
            y_axis_name=node.parameters.y_axis_name,
            pair_prefix=pair_prefix,
        )

    node.results["figures"] = plot_all(
        node.results["ds_raw"],
        node.namespace["sensors"],
        **point_kwargs,
    )
    if not node.modes.external:
        plt.show()


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """No QuAM state is updated for this diagnostic node."""
    pass


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    """Persist the node results and any recorded state updates."""
    node.save()


# %% {Close DAC connections}
@node.run_action()
def close_all_dacs(node: QualibrationNode[Parameters, Quam]):
    """Close all the dac connections, so that you can re-run DAC related nodes straight away."""
    node.machine.disconnect_from_external_source()

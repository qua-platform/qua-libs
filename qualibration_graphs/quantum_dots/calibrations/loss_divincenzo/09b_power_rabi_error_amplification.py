# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from qm.qua import *

from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate.core import QualibrationNode
from quam_config import Quam

from calibration_utils.power_rabi_error_amplification import (
    Parameters,
    get_number_of_pulses,
    fit_raw_data,
    generate_simulated_dataset,
    log_fitted_results,
    plot_all,
    process_raw_dataset,
)
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters.experiment import get_qubits
from calibration_utils.common_utils.macro_updates import change_macro_tracked, revert_all_tracked_changes
from qualibration_libs.runtime import simulate_and_plot

# %% {Node initialization}
description = """
        POWER RABI WITH ERROR AMPLIFICATION
This sequence performs a 2D power-Rabi measurement with error amplification: for each amplitude prefactor, an even
number of π pulses is played and the spin state is measured with thresholded PSB readout. Averaged state
probabilities versus amplitude and pulse number are fitted to refine the π-pulse amplitude. Small amplitude errors
accumulate over many pulses, enabling a precise refinement of the π-pulse amplitude prefactor in a narrow window
around the value from node 09a.

When the calibrated operation is x180, then the x90 prefactor is also calibrated together. However, when the calibrated
operation is x90, the x180 is NOT updated. The intended workflow is to first calibrate the x180 prefactor, and then 
fine-tune the x90 prefactor independently. 

Prerequisites:
    - Having calibrated the relevant voltage points.
    - Having calibrated the qubit frequency and gate duration.
    - Having run node 09a_power_rabi to obtain a coarse π-pulse amplitude prefactor.

Datasets:
    - ``ds_raw``: untouched ``state`` stream fetched from the OPX (never modified after acquisition).
    - ``ds_fit``: processed 2D sweeps plus analysis outputs (mean-signal diagnostics and fit overlays). Used by
      ``plot_data``.
    - ``fit_results``: compact per-qubit calibration dict (``FitParameters`` serialized with ``asdict``). Used by
      logging, ``node.outcomes``, and ``update_state``.

Results (``node.results["fit_results"][qubit]``):
    - ``success``: whether the fit passed sanity checks and the state update is applied.
    - ``opt_amp``: refined amplitude prefactor for a π rotation.
    - ``rabi_frequency`` [rad / (unit amplitude · pulse)]: fitted Rabi frequency from the mean-signal model.
    - ``decay_rate`` [1 / pulse]: exponential decay rate per pulse in the error-amplification sequence.
    - ``gauss_decay_rate`` [1 / pulse]: Gaussian decay contribution per pulse.
    - ``n_eff``: effective number of pulses before the contrast envelope decays to 1/e.

Figures (``node.results["figures"]``):
    - ``"heatmap"``: 2D map of state vs amplitude prefactor and number of pulses.
    - ``"resonance"``: n_pulses-averaged state vs amplitude with analytic fit overlay.

State update:
    - The amplitude prefactor of the selected operation (``node.parameters.operation``).
    - When calibrating x180, the x90 amplitude is ALSO scaled by the same prefactor, keeping the x90/x180 ratio.
    - When calibrating x90, x180 is NOT updated.
"""

# Be sure to include [Parameters, Quam] so the node has proper type hinting
node = QualibrationNode[Parameters, Quam](
    name="09b_power_rabi_error_amplification",
    description=description,
    parameters=Parameters(),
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


# %% {Apply_tracked_changes}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.use_simulated_data)
def apply_tracked_changes(node: QualibrationNode[Parameters, Quam]):
    """Apply temporary state overrides for this run (reverted in ``revert_tracked_changes``)."""
    node.namespace["qubits"] = qubits = get_qubits(node)
    change_macro_tracked(node, qubits)  # Applies any node parameter updates to custom macros


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.use_simulated_data)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Build the 2D n_pulses × amplitude sweep and the QUA pulse sequence."""
    # ── Experiment parameters (Python side) ──────────────────────────────

    qubits = node.namespace["qubits"]
    num_qubits = len(qubits)

    n_avg = node.parameters.num_shots  # repetitions averaged at each (n_pulses, amplitude) point
    operation = node.parameters.operation  # qubit gate repeated during manipulation (x180 or x90)

    # Error-amplification axis: even number of π pulses so the sequence returns to |↑⟩ at perfect amplitude
    n_pulses = get_number_of_pulses(node.parameters)

    # Amplitude axis: narrow prefactor window around the π amplitude from node 09a
    amps = np.arange(
        node.parameters.min_amp_factor,
        node.parameters.max_amp_factor,
        node.parameters.amp_factor_step,
    )

    # Metadata for data fetching: labels the saved state arrays when results come back from the OPX
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "n_pulses": xr.DataArray(n_pulses, attrs={"long_name": "number of pi pulses"}),
        "amp_prefactor": xr.DataArray(amps, attrs={"long_name": "pulse amplitude prefactor"}),
    }

    # ── QUA program (runs on the OPX in real time) ───────────────────────
    with program() as node.namespace["qua_program"]:

        # Real-time variables:
        # a         : current amplitude prefactor for the manipulation gate
        # n         : shot counter
        # n_rabi    : number of gate repetitions in this error-amplification sequence
        # m         : loop counter inside the n_rabi burst
        # state[i]  : thresholded post-manipulation measurement (0/1) for qubit i
        a = declare(fixed)
        n = declare(int)
        m = declare(int)
        n_rabi = declare(int)
        state = [declare(int) for _ in range(num_qubits)]
        state_st = [declare_output_stream() for _ in range(num_qubits)]
        n_st = declare_output_stream()

        for i, qubit in enumerate(qubits):

            # ── OUTERMOST LOOP: average over shots ───────────────────────
            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)

                # ── MIDDLE LOOP: sweep number of gate repetitions ──────────
                with for_(*from_array(n_rabi, n_pulses)):

                    # ── INNER LOOP: sweep amplitude prefactor ──────────────
                    with for_(*from_array(a, amps)):

                        # Perform the initialize macro
                        qubit.initialize()
                        align()

                        # Repeat the gate n_rabi times; small amplitude errors accumulate
                        with for_(m, 0, m < n_rabi, m + 1):
                            qubit.macros[operation].apply(amplitude_scale=a)
                        align()

                        # Thresholded PSB readout → averaged state probability
                        s = qubit.measure()
                        assign(state[i], Cast.to_int(s))
                        save(state[i], state_st[i])

                        # Return gate voltages to zero before the next shot to avoid accumulation of fixed point errors
                        align()
                        qubit.voltage_sequence.ramp_to_zero()

        # ── Post-processing on the OPX before data reaches the PC ─────────
        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                # Save order: for each n_pulses, sweep all amplitude values.
                # .buffer(len(amps))      → inner axis = amp_prefactor
                # .buffer(len(n_pulses))  → outer axis = n_pulses
                # .average()              → average over shots
                # Result: 2D state vs (n_pulses, amp_prefactor) per qubit
                state_st[i].buffer(len(amps)).buffer(len(n_pulses)).average().save(f"state{i + 1}")


# %% {Simulate}
@node.run_action(
    skip_if=node.parameters.load_data_id is not None
    or not node.parameters.simulate
    or node.parameters.use_simulated_data
)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program"""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {
        "figure": fig,
        "wf_report": wf_report,
        # "samples": samples,
    }


# %% {Execute}
@node.run_action(
    skip_if=node.parameters.load_data_id is not None or node.parameters.simulate or node.parameters.use_simulated_data
)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP, execute the QUA program and fetch the raw data and store it in a xarray dataset called "ds_raw"."""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher.get("n", 0),
                node.parameters.num_shots,
                start_time=data_fetcher.t_start,
            )
        node.log(job.execution_report())
    node.results["ds_raw"] = dataset


# %% {Generate_simulated_data}
@node.run_action(skip_if=not node.parameters.use_simulated_data)
def generate_simulated_data(node: QualibrationNode[Parameters, Quam]):
    """Generate simulated error-amplified power-Rabi data so the full analysis pipeline can run without hardware."""
    node.results["ds_raw"] = generate_simulated_dataset(node)
    node.log("[sim] Simulated dataset generated successfully.")


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset."""
    load_data_id = node.parameters.load_data_id
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Process state streams, fit error-amplified power-Rabi data, and store results."""
    ds_processed = process_raw_dataset(node.results["ds_raw"].copy(deep=True), node)
    node.results["ds_fit"], fit_results = fit_raw_data(ds_processed, node)
    node.results["fit_results"] = fit_results
    log_fitted_results(fit_results, log_callable=node.log)
    node.outcomes = {qname: ("successful" if r["success"] else "failed") for qname, r in fit_results.items()}


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot processed data and fit overlays; store figures in ``node.results["figures"]``."""
    node.results["figures"] = plot_all(
        node.results["ds_fit"],
        node.namespace["qubits"],
        node.results.get("fit_results", {}),
    )
    if not node.modes.external:
        plt.show()


# %% {Revert_tracked_changes}
@node.run_action()
def revert_tracked_changes(node: QualibrationNode[Parameters, Quam]):
    """Revert all temporary state overrides (runs also when simulating)."""
    revert_all_tracked_changes(node)


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate or node.parameters.use_simulated_data)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Update the relevant parameters if the qubit data analysis was successful."""
    with node.record_state_updates():
        for q in node.namespace["qubits"]:
            if node.outcomes[q.name] == "failed":
                continue

            opt_prefactor = node.results["fit_results"][q.name]["opt_amp"]
            q.macros[node.parameters.operation].update(amplitude_scale=opt_prefactor)
            if node.parameters.operation == "x180":
                # update() multiplies the stored amplitude, so the same prefactor keeps x90 at half x180.
                q.macros["x90"].update(amplitude_scale=opt_prefactor)


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    """Persist the node results and any recorded state updates."""
    node.save()

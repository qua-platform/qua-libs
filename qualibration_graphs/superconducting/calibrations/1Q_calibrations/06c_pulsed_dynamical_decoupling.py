# %% {Imports}
import matplotlib.pyplot as plt
from contextlib import nullcontext
import xarray as xr
from dataclasses import asdict

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate import QualibrationNode
from quam_config import Quam
from quam_builder.architecture.superconducting.custom_gates import DDMacro
from quam_builder.architecture.superconducting.custom_gates.dynamical_decoupling import get_dd_sequence, play_dd_blocks
from calibration_utils.pulsed_dynamical_decoupling import (
    select_dd_reference,
    restore_parameter_groups,
    Parameters,
    get_tau_sweep_schedule,
    assign_tau_schedule_coords,
    process_raw_dataset,
    fit_tau_raw_data,
    log_tau_fitted_results,
    plot_tau_decay_curves,
    plot_t2_vs_tau,
    plot_tau_noise_spectrum,
)
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher

# %% {Description}
description = """
        PULSED DYNAMICAL DECOUPLING VS PULSE SPACING (CPMG, XY4, XY8, XY16)
Measures T2 of an idle qubit under a dynamical decoupling sequence as a function of the pulse half-spacing tau
(pi pulses 2 tau apart). For each tau, one block of the sequence (tau - P - 2tau - ... - P - tau) is repeated a growing
number of times to record a decay. No fixed idle window is involved, so the result applies to any idle period.

The initial superposition is prepared parallel or perpendicular to the sequence's reference axis (CPMG: its pulse
axis y; XY4/8/16: x, the first pulse), both in the same job. Protecting an arbitrary state needs both: CPMG is only
robust to pulse errors for the parallel state. The states are combined as an average decay rate,
T2_avg = 2 / (1 / T2_parallel + 1 / T2_perpendicular).

The selected tau is the longest one whose T2_avg is within max_relative_T2_loss of the best tau (fewest pulses for the
same protection). An idle period of length W then holds N = W / (2 tau_opt + t_pi) pulses (rounded to whole blocks) and
has a dephasing error of about (1 - exp(-W / T2_avg)) / 2. For example, during an ancilla readout in a QEC round the
data qubits can idle under this sequence, with W the readout window.

Optionally (visualization.show_noise_spectrum), the first-order dephasing noise spectrum is estimated from the parallel
state: each tau probes the noise at f0 = 1 / (2 (2 tau + t_pi)), with S_f(f0) = 1 / (8 T_phi) and
1 / T_phi = 1 / T2 - 1 / (2 T1). Two models are fitted and the better one (lower chi2) is reported: a power law
S_f = A (1 MHz / f)^beta + C (many slow fluctuators, 1/f-like) and a Lorentzian S_f = S0 / (1 + (f / f_c)^2) + C (noise
with one correlation time, e.g. residual thermal photons in the readout resonator, f_c ~ kappa / 2 pi).

Prerequisites:
    - Calibrated qubit frequency (06a_ramsey) and x90, y90, x180, y180 pulses (04b_power_rabi, 10b_drag_calibration).
    - T1 (05_T1): sets the default scan length (3 x 2T1) and the 2T1 reference line.
    - T2echo (06b_echo), optional: without it the echo is not compared when choosing macros["dd"].
    - Flux point set if relevant (qubit.z.flux_point).

State update:
    - qubit.macros["dd_pulsed"] (sequence, tau = tau_opt) and qubit.T2dd (T2_avg there).
    - qubit.macros["dd"]: a reference to the idle protection with the longest T2 among dd_echo (T2echo), dd_pulsed
      (T2dd) and dd_cw (T2dd_cw), used for example on QEC data qubits during ancilla readout. The new T2dd counts minus
      uncertainty_margin_sigma times its error. Adds the default dd_echo if missing.
    - qubit.extras["dd_<SEQ>_tau_opt"], ["dd_<SEQ>_T2_avg"], ["dd_<SEQ>_T2_parallel"], ["dd_<SEQ>_T2_perpendicular"]
      (diagnostics, one set per sequence)
"""


node = QualibrationNode[Parameters, Quam](
    name="06c_pulsed_dynamical_decoupling", description=description, parameters=Parameters(), machine=Quam.load()
)


# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # You can get type hinting in your IDE by typing node.parameters.
    # node.parameters.qubits = ["q1", "q2"]
    # node.parameters.sequence.sequence = "XY4"
    # node.parameters.sequence.tau_ns = [16, 32, 64, 128, 256, 512]
    # node.parameters.sequence.initial_states = ["parallel"]
    pass


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create the sweep axes and generate the QUA program from the pulse sequence and the node parameters."""
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)

    n_avg = node.parameters.sweep.num_shots
    node.namespace["schedule"] = schedule = get_tau_sweep_schedule(node.parameters, qubits)
    sequence = get_dd_sequence(schedule["sequence"])
    states = schedule["states"]
    tau_values = schedule["tau_ns"]
    block_counts = schedule["block_counts"]
    num_points = block_counts.shape[1]
    node.log(
        f"{sequence.name}, states {states} relative to {schedule['reference_axis']} ({schedule['prep_operations']}): "
        f"tau = {tau_values.tolist()} ns, {num_points} points up to "
        f"{1e-3 * schedule['max_time_ns']:.0f} us (up to {sequence.pulses_per_block * block_counts.max()} pulses)."
    )
    # Register the sweep axes to be added to the dataset when fetching data
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "initial_state": xr.DataArray(states, attrs={"long_name": "initial state relative to the reference axis"}),
        "tau": xr.DataArray(tau_values, attrs={"long_name": "pulse half-spacing", "units": "ns"}),
        "point": xr.DataArray(range(num_points), attrs={"long_name": "decay curve point"}),
    }

    with program() as node.namespace["qua_program"]:
        I, I_st, Q, Q_st, n, n_st = node.machine.declare_qua_variables()
        if node.parameters.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
            state_st = [declare_stream() for _ in range(num_qubits)]
        n_blocks = declare(int)
        j = [declare(int) for _ in range(num_qubits)]

        for multiplexed_qubits in qubits.batch():
            # Initialize the QPU in terms of flux points (flux tunable transmons and/or tunable couplers)
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()

            with for_(n, 0, n < n_avg, n + 1):
                save(n, n_st)
                # One block is unrolled per state and tau; only the number of blocks is swept in real time
                for st in states:
                    for i_tau in range(len(tau_values)):
                        with for_each_(n_blocks, block_counts[i_tau].tolist()):
                            # Qubit initialization
                            for i, qubit in multiplexed_qubits.items():
                                reset_frame(qubit.xy.name)
                                qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                            align()
                            # Qubit manipulation: prep - [block] x n_blocks - prep, the blocks being exactly the
                            # pulse train of the idle macro qubit.macros["dd"] (quam-builder play_dd_blocks)
                            prep = schedule["prep_operations"][st]
                            strict = node.parameters.sequence.use_strict_timing
                            for i, qubit in multiplexed_qubits.items():
                                with strict_timing_() if strict else nullcontext():
                                    qubit.xy.play(prep)
                                    play_dd_blocks(
                                        qubit,
                                        n_blocks,
                                        sequence.name,
                                        tau=1e-9 * float(tau_values[i_tau]),
                                        loop_var=j[i],
                                        strict=False,
                                    )
                                    qubit.xy.play(prep)
                            align()
                            # Qubit readout
                            for i, qubit in multiplexed_qubits.items():
                                if node.parameters.use_state_discrimination:
                                    qubit.readout_state(state[i])
                                    save(state[i], state_st[i])
                                else:
                                    qubit.resonator.measure("readout", qua_vars=(I[i], Q[i]))
                                    save(I[i], I_st[i])
                                    save(Q[i], Q_st[i])
                            align()

        with stream_processing():
            n_st.save("n")
            for i in range(num_qubits):
                if node.parameters.use_state_discrimination:
                    state_st[i].buffer(num_points).buffer(len(tau_values)).buffer(len(states)).average().save(
                        f"state{i + 1}"
                    )
                else:
                    I_st[i].buffer(num_points).buffer(len(tau_values)).buffer(len(states)).average().save(f"I{i + 1}")
                    Q_st[i].buffer(num_points).buffer(len(tau_values)).buffer(len(states)).average().save(f"Q{i + 1}")


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program"""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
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
                node.parameters.sweep.num_shots,
                start_time=data_fetcher.t_start,
            )
        node.log(job.execution_report())
    node.results["ds_raw"] = assign_tau_schedule_coords(dataset, node.namespace["schedule"])


# %% {Load_historical_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset."""
    load_data_id = node.parameters.load_data_id
    node.load_from_id(node.parameters.load_data_id)
    restore_parameter_groups(node.parameters)  # nested groups are loaded as dicts
    node.parameters.load_data_id = load_data_id
    node.namespace["qubits"] = get_qubits(node)


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Fit the decay for each tau and select tau_opt."""
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_tau_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}

    log_tau_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        qubit_name: ("successful" if fit_result["success"] else "failed")
        for qubit_name, fit_result in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the decay curves and T2 vs tau, in figures shaped by qubit.grid_location."""
    qubits = node.namespace["qubits"]
    ds_fit = node.results["ds_fit"]
    figures = {f"decay_{st}": plot_tau_decay_curves(ds_fit, qubits, str(st)) for st in ds_fit.initial_state.values}
    figures["t2_vs_tau"] = plot_t2_vs_tau(ds_fit, qubits)
    if node.parameters.visualization.show_noise_spectrum:
        figures["noise_spectrum"] = plot_tau_noise_spectrum(ds_fit, qubits)
    node.results["figures"] = figures
    plt.show()


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Set the pulsed DD variant qubit.macros["dd_pulsed"] (sequence, tau_opt) and qubit.T2dd, point qubit.macros["dd"]
    at the best idle protection, and store the per-sequence diagnostics in extras, if the fit was successful."""
    with node.record_state_updates():
        for q in node.namespace["qubits"]:
            if node.outcomes[q.name] == "failed":
                continue
            r = node.results["fit_results"][q.name]
            # Pulsed DD variant: this sequence at tau_opt, and the state-averaged T2 there
            if not isinstance(q.macros.get("dd_pulsed"), DDMacro):
                q.macros["dd_pulsed"] = DDMacro()
            q.macros["dd_pulsed"].sequence = r["sequence"]
            q.macros["dd_pulsed"].tau = r["tau_opt"]
            q.T2dd = r["T2_avg"]
            # Idle protection: macros["dd"] -> the variant with the longest T2 (echo, pulsed or continuous DD)
            margin = node.parameters.decision.uncertainty_margin_sigma
            choice = select_dd_reference(q, {"dd_pulsed": r["T2_avg_error"]}, margin)
            node.log(f"{q.name}: dd -> {choice}")
            # Diagnostics, one set per sequence
            prefix = f"dd_{r['sequence']}"
            q.extras[f"{prefix}_tau_opt"] = r["tau_opt"]
            q.extras[f"{prefix}_T2_avg"] = r["T2_avg"]
            for st, T2 in r["T2"].items():
                q.extras[f"{prefix}_T2_{st}"] = T2


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

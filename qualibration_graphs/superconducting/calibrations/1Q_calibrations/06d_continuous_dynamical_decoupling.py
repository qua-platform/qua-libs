# %% {Imports}
import matplotlib.pyplot as plt
import xarray as xr
from dataclasses import asdict

from qm.qua import *

from qualang_tools.multi_user import qm_session
import numpy as np
from qualang_tools.results import progress_counter

from qualibrate import QualibrationNode
from quam_config import Quam
from quam.components.pulses import SquarePulse
from quam_builder.architecture.superconducting.custom_gates import DDCwMacro
from quam_builder.architecture.superconducting.custom_gates.dynamical_decoupling import play_dd_cw_drive
from calibration_utils.pulsed_dynamical_decoupling import (
    restore_parameter_groups,
    select_dd_reference,
)
from calibration_utils.continuous_dynamical_decoupling import (
    Parameters,
    get_spin_lock_schedule,
    assign_spin_lock_coords,
    mean_square_drive,
    estimate_run_time_s,
    process_raw_dataset,
    fit_raw_data,
    log_fitted_results,
    plot_decay_curves,
    plot_t1rho_vs_rabi,
)
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot

# %% {Description}
description = """
        CONTINUOUS DYNAMICAL DECOUPLING: SPIN LOCKING (T1rho vs RABI FREQUENCY, PARALLEL AND PERPENDICULAR STATES)
A constant resonant drive is applied along an equator axis (the lock axis) for a variable time, with the superposition
prepared along that axis ("parallel") or along the other equator axis ("perpendicular"), then mapped back for readout.

The drive strength is given as its Rabi frequency Omega (lock.rabi_frequencies_mhz, in MHz): the rate at which the
drive alone would rotate the qubit around the lock axis (Omega = 1 MHz is one full turn per microsecond). It is set by
the drive amplitude, Omega = V / (2 A_pi), with A_pi the envelope area of the calibrated pi pulse, so Omega is the
same physical quantity on every qubit even though the amplitudes differ. Omega is the only knob of the experiment.
    - parallel: the state is locked to the drive; frequency noise slower than Omega is suppressed (continuous limit
      of CPMG) and the decay time T1rho probes the noise at Omega.
    - perpendicular: the state rotates at Omega around the lock axis. It is sampled at whole Rabi periods (or
      refocused with the rotary echo, on by default), so its decay shows drive-amplitude noise and the Omega accuracy.
An arbitrary state is a mix of both, so the figure of merit is the average decay rate,
T1rho_avg = 2 / (1 / T_parallel + 1 / T_perpendicular). The selection is the lowest Omega whose T1rho_avg is within
max_relative_T1rho_loss of the best, since the drive power grows as Omega^2 and is on for the whole lock.

Everything runs as one QUA program (one job): the Omega values are consecutive blocks from the weakest to the strongest
drive, each finishing all its shots (both cases) before the next, so strong drives do not heat the weak-drive curves.
Every curve is fitted with its own floor (the settled level moves with the drive power). The lock length is set per
case (10 T1 parallel, 4 T1 perpendicular) and the expected machine time is logged before the run.

Omega is nominal (computed, not measured): the square lock_operation is only used as a constant envelope and rescaled
with amp() (at most 2x), so the highest Omega is 2 x its amplitude / (2 A_pi), about 7-12 MHz on typical qubits at
0.1 V. Raise the lock_operation amplitude to go higher.

Prerequisites:
    - Calibrated qubit frequency (06a_ramsey) and x90/y90/x180 pulses (04b_power_rabi, 10b_drag_calibration).
    - A constant-envelope operation (default x180_Square); its amplitude is rescaled, so it need not be calibrated.
    - T1 (05_T1): sets the default lock lengths and the 2T1 line.

State update:
    - qubit.xy.operations["dd_cw"] (flat drive with the amplitude of the selected Omega), qubit.macros["dd_cw"] (Omega,
      lock axis, rotary echo) and qubit.T2dd_cw (T1rho_avg there): the continuous idle DD.
    - qubit.macros["dd"]: a reference to the idle protection with the longest T2 (dd_echo, dd_pulsed or dd_cw; see
      node 06c). Adds the default dd_echo if missing.
    - qubit.extras["dd_cw_<axis>_rabi_frequency"], ["dd_cw_<axis>_amplitude_scale"], ["dd_cw_<axis>_T2_avg"],
      ["dd_cw_<axis>_T2_parallel"], ["dd_cw_<axis>_T2_perpendicular"] (diagnostics)
"""


node = QualibrationNode[Parameters, Quam](
    name="06d_continuous_dynamical_decoupling", description=description, parameters=Parameters(), machine=Quam.load()
)


# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # You can get type hinting in your IDE by typing node.parameters.
    # node.parameters.qubits = ["q1", "q2"]
    # node.parameters.lock.rabi_frequencies_mhz = [0.5, 1, 2, 4]
    # node.parameters.lock.rotary_echo = False
    pass


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create one QUA program: Omega blocks (weakest first), each with all shots of every case."""
    node.namespace["qubits"] = qubits = get_qubits(node)
    num_qubits = len(qubits)
    n_avg = node.parameters.sweep.num_shots
    node.namespace["schedule"] = schedule = get_spin_lock_schedule(node.parameters, qubits)
    f_mhz, cases = schedule["rabi_frequencies_mhz"], schedule["cases"]
    n_pts = next(iter(schedule["durations_cc"].values())).shape[1]
    lock_op, echo = schedule["lock_operation"], schedule["rotary_echo"]
    # Per-shot overhead besides the lock: reset wait + pulses + readout
    overhead_ns = max(
        float(getattr(q, "thermalization_time", 0) or 0) + float(q.resonator.operations["readout"].length) + 200
        for q in qubits
    )
    run_time_s = estimate_run_time_s(schedule, n_avg, overhead_ns)
    node.log(
        f"Spin lock along {schedule['lock_axis']}{' with rotary echo' if echo else ''}: cases {cases} "
        f"({schedule['prep_operations']}), Omega = {f_mhz.tolist()} MHz (weakest first), {n_pts} points, lock up to "
        + ", ".join(f"{1e-3 * schedule['max_time_ns'][c]:.0f} us ({c})" for c in cases)
        + f". Estimated machine time ~{run_time_s:.0f} s (one job)."
    )
    if schedule["dropped_rabi_frequencies_mhz"]:
        node.log(
            f"Omega {schedule['dropped_rabi_frequencies_mhz']} MHz dropped: above the highest Omega reachable on all "
            f"selected qubits ({schedule['max_rabi_frequency_mhz']:.2f} MHz with '{lock_op}'); raise its amplitude "
            f"to go higher."
        )
    for name, p in mean_square_drive(schedule, qubits).items():
        node.log(
            f"{name}: lock drive at the highest Omega has <V^2> = {p['lock']:.2e} V^2, "
            f"{p['lock'] / p['pi_train']:.2f}x a back-to-back pi-pulse train."
        )

    with program() as node.namespace["qua_program"]:
        I, _, Q, _, n, _ = node.machine.declare_qua_variables()
        shots = declare(int)  # shots done over all Omega blocks, for the progress bar
        shots_st = declare_stream()
        if node.parameters.use_state_discrimination:
            state = [declare(int) for _ in range(num_qubits)]
        # One stream per qubit and Omega block, buffered as (case, point)
        if node.parameters.use_state_discrimination:
            state_st = [[declare_stream() for _ in f_mhz] for _ in range(num_qubits)]
        else:
            I_st = [[declare_stream() for _ in f_mhz] for _ in range(num_qubits)]
            Q_st = [[declare_stream() for _ in f_mhz] for _ in range(num_qubits)]
        duration = declare(int)
        half = declare(int)
        assign(shots, 0)

        for multiplexed_qubits in qubits.batch():
            for qubit in multiplexed_qubits.values():
                node.machine.initialize_qpu(target=qubit)
            align()

            # Omega blocks from the weakest to the strongest drive
            for i_f in range(len(f_mhz)):
                with for_(n, 0, n < n_avg, n + 1):
                    assign(shots, shots + 1)
                    save(shots, shots_st)
                    for case in cases:
                        prep_op = schedule["prep_operations"][case]
                        with for_each_(duration, schedule["durations_cc"][case][i_f].tolist()):
                            # Qubit initialization
                            for i, qubit in multiplexed_qubits.items():
                                reset_frame(qubit.xy.name)
                                qubit.reset(node.parameters.reset_type, node.parameters.simulate)
                            align()
                            # Qubit manipulation: prep - lock along the lock axis - prep, the lock being exactly the
                            # drive of the idle macro qubit.macros["dd_cw"] (quam-builder play_dd_cw_drive)
                            for i, qubit in multiplexed_qubits.items():
                                scale = float(schedule["amplitude_scales"][qubit.name][i_f])
                                qubit.xy.play(prep_op)
                                with if_(duration > 0):
                                    play_dd_cw_drive(
                                        qubit,
                                        duration,
                                        lock_op,
                                        lock_axis=schedule["lock_axis"],
                                        rotary_echo=echo,
                                        amplitude_scale=scale,
                                        half_var=half,
                                    )
                                qubit.xy.play(prep_op)
                            align()
                            # Qubit readout
                            for i, qubit in multiplexed_qubits.items():
                                if node.parameters.use_state_discrimination:
                                    qubit.readout_state(state[i])
                                    save(state[i], state_st[i][i_f])
                                else:
                                    qubit.resonator.measure("readout", qua_vars=(I[i], Q[i]))
                                    save(I[i], I_st[i][i_f])
                                    save(Q[i], Q_st[i][i_f])
                            align()

        with stream_processing():
            shots_st.save("shots")
            for i in range(num_qubits):
                for i_f in range(len(f_mhz)):
                    if node.parameters.use_state_discrimination:
                        state_st[i][i_f].buffer(n_pts).buffer(len(cases)).average().save(f"state{i + 1}_f{i_f}")
                    else:
                        I_st[i][i_f].buffer(n_pts).buffer(len(cases)).average().save(f"I{i + 1}_f{i_f}")
                        Q_st[i][i_f].buffer(n_pts).buffer(len(cases)).average().save(f"Q{i + 1}_f{i_f}")


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program"""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report, "samples": samples}


# %% {Execute}
def _fetch(job, name: str) -> np.ndarray:
    data = job.result_handles.get(name).fetch_all()
    if isinstance(data, np.ndarray) and data.dtype.names and "value" in data.dtype.names:
        data = data["value"]
    return np.asarray(data, dtype=float)


@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Run the program and stack the data into "ds_raw" with dims (qubit, initial_state, rabi_frequency, point)."""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    schedule = node.namespace["schedule"]
    qubits = node.namespace["qubits"]
    f_mhz, cases = schedule["rabi_frequencies_mhz"], schedule["cases"]
    total_shots = node.parameters.sweep.num_shots * len(f_mhz)
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        handles = job.result_handles
        while handles.is_processing():
            try:
                done = int(np.max(_fetch(job, "shots")))
            except Exception:
                done = 0
            progress_counter(done, total_shots)
        handles.wait_for_all_values()
        node.log(job.execution_report())
        names = ["state"] if node.parameters.use_state_discrimination else ["I", "Q"]
        data = {
            v: np.array(
                [[_fetch(job, f"{v}{i + 1}_f{i_f}") for i_f in range(len(f_mhz))] for i in range(len(qubits))]
            ).transpose(
                0, 2, 1, 3
            )  # (qubit, initial_state, rabi_frequency, point)
            for v in names
        }
    n_pts = next(iter(data.values())).shape[-1]
    ds = xr.Dataset(
        {v: (("qubit", "initial_state", "rabi_frequency", "point"), d) for v, d in data.items()},
        coords={
            "qubit": qubits.get_names(),
            "initial_state": cases,
            "rabi_frequency": ("rabi_frequency", f_mhz, {"long_name": "lock Rabi frequency", "units": "MHz"}),
            "point": range(n_pts),
        },
    )
    node.results["ds_raw"] = assign_spin_lock_coords(ds, schedule)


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
    """Fit T1rho for each case and Omega, average the rates over the cases and select Omega."""
    node.results["ds_raw"] = process_raw_dataset(node.results["ds_raw"], node)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_raw"], node)
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}
    log_fitted_results(node.results["fit_results"], log_callable=node.log)
    node.outcomes = {
        qubit_name: ("successful" if fit_result["success"] else "failed")
        for qubit_name, fit_result in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the decay curves of each case and T1rho vs Omega, in figures shaped by qubit.grid_location."""
    qubits = node.namespace["qubits"]
    ds_fit = node.results["ds_fit"]
    figures = {f"decay_{case}": plot_decay_curves(ds_fit, qubits, str(case)) for case in ds_fit.initial_state.values}
    figures["t1rho_vs_rabi"] = plot_t1rho_vs_rabi(ds_fit, qubits)
    node.results["figures"] = figures
    plt.show()


# %% {Update_state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    """Set the continuous idle DD (qubit.xy.operations["dd_cw"], qubit.macros["dd_cw"], qubit.T2dd_cw), point
    qubit.macros["dd"] at the best idle protection, and store the diagnostics in extras, if the fit was successful."""
    with node.record_state_updates():
        for q in node.namespace["qubits"]:
            if node.outcomes[q.name] == "failed":
                continue
            r = node.results["fit_results"][q.name]
            # Idle continuous DD: flat drive at the selected Omega, the macro, and the state-averaged decay time
            lock = q.xy.operations[node.parameters.lock.lock_operation]
            amplitude = float(lock.amplitude) * float(r["amplitude_scale"])
            if isinstance(q.xy.operations.get("dd_cw"), SquarePulse):
                q.xy.operations["dd_cw"].amplitude = amplitude
            else:
                q.xy.operations["dd_cw"] = SquarePulse(length=int(lock.length), amplitude=amplitude)
            if not isinstance(q.macros.get("dd_cw"), DDCwMacro):
                q.macros["dd_cw"] = DDCwMacro()
            q.macros["dd_cw"].rabi_frequency = r["rabi_frequency"]
            q.macros["dd_cw"].lock_axis = r["lock_axis"]
            q.macros["dd_cw"].rotary_echo = bool(r["rotary_echo"])
            q.T2dd_cw = r["T1rho_avg"]
            # Idle protection: macros["dd"] -> the variant with the longest T2 (echo, pulsed or continuous DD)
            margin = node.parameters.decision.uncertainty_margin_sigma
            choice = select_dd_reference(q, {"dd_cw": r["T1rho_avg_error"]}, margin)
            node.log(f"{q.name}: dd -> {choice}")
            # Diagnostics
            prefix = f"dd_cw_{r['lock_axis']}"
            q.extras[f"{prefix}_rabi_frequency"] = r["rabi_frequency"]
            q.extras[f"{prefix}_amplitude_scale"] = r["amplitude_scale"]
            q.extras[f"{prefix}_T2_avg"] = r["T1rho_avg"]
            for case, T in r["T1rho"].items():
                q.extras[f"{prefix}_T2_{case}"] = T


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()

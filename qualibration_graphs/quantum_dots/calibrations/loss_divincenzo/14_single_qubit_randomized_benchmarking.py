# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from qm.qua import *

from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter

from qualibrate.core import QualibrationNode
from quam_config import Quam
from calibration_utils.single_qubit_randomized_benchmarking import (
    Parameters,
    build_single_qubit_clifford_tables,
    avg_physical_gates_per_clifford,
    decomposition_type,
    generate_simulated_dataset,
    play_rb_gate,
    process_raw_dataset,
    analyse_raw_data,
    log_fitted_results,
    plot_all,
)
from qualibration_libs.runtime import simulate_and_plot
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters.experiment import get_qubits
from calibration_utils.common_utils.macro_updates import change_macro_tracked, revert_all_tracked_changes


# %% {Node initialization}
description = """
SINGLE QUBIT RANDOMIZED BENCHMARKING (PPU-optimized)

This node estimates the average single-qubit Clifford fidelity by playing random
Clifford sequences and measuring the survival probability after the recovery
operation. The 24 single-qubit Cliffords are decomposed into the native gate set
``{x90, x180, -x90, y90, y180, -y90}`` plus virtual Z rotations.

The PPU generates random Clifford circuits on-chip:
  1. PPU PHASE: For each circuit, random Cliffords are generated incrementally
     across depth checkpoints using preloaded composition and inverse tables.
  2. EXPERIMENT PHASE: For each (depth, shot), the pre-computed gate sequences
     are played back from arrays — no RNG or composition in the hot path.

Depth convention: depth d = d-1 random Cliffords + 1 recovery (inverse) = d total.
A single random circuit of max length is generated per circuit_idx; shorter depths
are truncations of the same circuit (standard RB truncation approach).

The survival probability vs circuit depth is fit to F(m) = A·α^m + B. The average
error per Clifford is epc = (1 − α)·(d − 1)/d with d = 2, giving the average
Clifford gate fidelity F_avg = 1 − epc.

Prerequisites:
    - Having calibrated the sensor dots and resonators (nodes 2a, b, 3).
    - Having calibrated initialization, operation and PSB measurement points (nodes 4, 5).
    - Having calibrated π and π/2 pulse parameters (nodes 09a, 09b, 11a).
    - Native gate operations (x90, x180, -x90, y90, y180, -y90) defined on the qubit XY channel.

Datasets:
    - ``ds_raw``: untouched ``state`` stream fetched from the OPX, indexed by qubit, circuit, and depth.
    - ``ds_fit``: fitted RB decay traces and derived analysis variables used for plotting.
    - ``fit_results``: per-qubit scalar fit summary, including fit success and native gate fidelity.

Results:
    - Per-qubit fitted RB decay parameters and the extracted average native gate fidelity.

Figures:
    - Raw RB survival data with fitted decay curves for each selected qubit.
    - Simulated waveform report and sample plot when ``simulate=True``.

State update:
    - The averaged single qubit gate fidelity: qubit.gate_fidelity["averaged"].
"""


node = QualibrationNode[Parameters, Quam](
    name="14_single_qubit_randomized_benchmarking",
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
    """Build Clifford lookup tables and generate the PPU-optimized QUA program.

    The program has a 3-phase structure per random circuit:

    Phases 1+2 (PPU computation — no real-time constraints):
        Generate random Cliffords incrementally across depth checkpoints.
        Store them in ````circuit_array[]```` and pre-compute the inverse at
        each checkpoint in ````inverses[]````.

    Phase 3 (Experiment — gate playback only):
        For each (depth, shot) pair, play pre-computed gates from arrays.
        Only array reads occur in the hot path.
    """
    # Select which qubits participate in this calibration
    qubits = node.namespace["qubits"]
    num_qubits = len(qubits)

    # Build the Clifford lookup tables once on the host, before any QUA is generated.
    node.log("Building single-qubit Clifford tables...")
    clifford_tables = build_single_qubit_clifford_tables()
    num_cliffords = clifford_tables["num_cliffords"]

    # Sweep configuration for the experiment phase
    depths = node.parameters.get_depths()
    num_depths = len(depths)
    num_circuits = node.parameters.num_circuits_per_length
    num_shots = node.parameters.num_shots
    max_depth = int(max(depths))
    max_random = max_depth - 1  # d-1 random Cliffords for depth d

    node.log(
        f"RB config: {num_depths} depths (max {max_depth}), " f"{num_circuits} circuits, {num_shots} shots/circuit"
    )

    # Register the sweep axes to be added to the dataset when fetching data.
    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray(qubits.get_names()),
        "circuit": xr.DataArray(
            np.arange(num_circuits),
            attrs={"long_name": "circuit index"},
        ),
        "depth": xr.DataArray(
            depths,
            attrs={"long_name": "number of Cliffords"},
        ),
    }

    # ── QUA program (runs on the OPX in real time) ───────────────────────
    with program() as node.namespace["qua_program"]:

        # Real-time variables:
        # n            : shot counter within a fixed (depth, circuit) point
        # depth_idx    : index into the requested RB depths
        # circuit_idx  : random-circuit index
        # gate_idx     : index into a given Clifford decomposition
        # cliff_idx    : index into the list of random Cliffords for one circuit
        n = declare(int)
        n_st = declare_output_stream()
        depth_idx = declare(int)
        circuit_idx = declare(int)
        gate_idx = declare(int)
        cliff_idx = declare(int)

        # Read-only lookup tables precomputed in Python and loaded into the PPU.
        depths_qua = declare(int, value=depths.tolist())
        clifford_compose_qua = declare(int, value=clifford_tables["compose"])
        clifford_inverse_qua = declare(int, value=clifford_tables["inverse"])
        clifford_decomp_qua = declare(int, value=clifford_tables["decomp_flat"])
        clifford_decomp_offsets_qua = declare(int, value=clifford_tables["decomp_offsets"])
        clifford_decomp_lengths_qua = declare(int, value=clifford_tables["decomp_lengths"])

        # Mutable arrays holding the random circuit and checkpoint inverses for the current circuit.
        circuit_array = declare(int, size=max(max_random, 1))
        inverses = declare(int, size=num_depths)

        # PPU phase variables
        prev_random_count = declare(int)
        num_random = declare(int)
        i = declare(int)
        total_clifford = declare(int)
        rand_clifford = declare(int)
        inverse_clifford = declare(int)

        # Experiment phase variables
        current_gate = declare(int)
        decomp_offset = declare(int)
        decomp_length = declare(int)

        # Single-shot survival outcome stored per qubit, then averaged in stream processing.
        state = [declare(int) for _ in range(num_qubits)]
        state_st = [declare_output_stream() for _ in range(num_qubits)]
        # i_meas = [declare(fixed) for _ in range(num_qubits)]
        # q_meas = [declare(fixed) for _ in range(num_qubits)]
        # i_st = [declare_output_stream() for _ in range(num_qubits)]
        # q_st = [declare_output_stream() for _ in range(num_qubits)]

        # RNG for on-PPU Clifford generation
        rng = Random(seed=node.parameters.seed)

        # Python loop over the relevant qubits
        for j, qubit in enumerate(qubits):
            # ═════════════════════════════════════════════════════════════
            # Outermost loop: circuits
            # ═════════════════════════════════════════════════════════════
            with for_(circuit_idx, 0, circuit_idx < num_circuits, circuit_idx + 1):
                save(circuit_idx, n_st)  # Tell the PC which shot we are on

                # ─────────────────────────────────────────────────────────
                # PHASES 1+2: PPU Computation (no real-time constraints)
                #
                # Build one random circuit of max length incrementally.
                # Depths are sorted, so each checkpoint extends the
                # previous one.  For depth d we need d-1 random Cliffords.
                #
                # total_clifford tracks the running composition C_0∘C_1∘…
                # At each checkpoint we snapshot its inverse.
                # ─────────────────────────────────────────────────────────
                assign(total_clifford, 0)  # identity
                assign(prev_random_count, 0)

                with for_(depth_idx, 0, depth_idx < num_depths, depth_idx + 1):
                    assign(num_random, depths_qua[depth_idx] - 1)

                    # Generate only the NEW Cliffords since last checkpoint
                    with for_(i, prev_random_count, i < num_random, i + 1):
                        assign(rand_clifford, rng.rand_int(num_cliffords))
                        assign(circuit_array[i], rand_clifford)
                        assign(
                            total_clifford,
                            clifford_compose_qua[rand_clifford * num_cliffords + total_clifford],
                        )

                    # Snapshot inverse at this depth checkpoint
                    assign(
                        inverses[depth_idx],
                        clifford_inverse_qua[total_clifford],
                    )
                    assign(prev_random_count, num_random)

                # ─────────────────────────────────────────────────────────
                # PHASE 3: Experiment (gate playback only)
                # ─────────────────────────────────────────────────────────
                with for_(depth_idx, 0, depth_idx < num_depths, depth_idx + 1):
                    assign(num_random, depths_qua[depth_idx] - 1)

                    with for_(n, 0, n < num_shots, n + 1):
                        # --- Reset frame ---
                        # All virtual-Z gates are frame updates, so reset the frame before each shot.
                        reset_frame(qubit.xy.name)
                        align()

                        # --- Initialize ---
                        # Perform the initialize macro
                        qubit.initialize()
                        align()

                        # --- Gate sequence: d-1 random Cliffords ---
                        # Each random Clifford is decomposed into native gates stored in flat lookup tables.
                        with for_(
                            cliff_idx,
                            0,
                            cliff_idx < num_random,
                            cliff_idx + 1,
                        ):
                            assign(rand_clifford, circuit_array[cliff_idx])
                            assign(
                                decomp_offset,
                                clifford_decomp_offsets_qua[rand_clifford],
                            )
                            assign(
                                decomp_length,
                                clifford_decomp_lengths_qua[rand_clifford],
                            )
                            with for_(
                                gate_idx,
                                0,
                                gate_idx < decomp_length,
                                gate_idx + 1,
                            ):
                                assign(
                                    current_gate,
                                    clifford_decomp_qua[decomp_offset + gate_idx],
                                )
                                play_rb_gate(qubit, current_gate)
                                # align()

                        # --- Inverse: play recovery Clifford ---
                        # The inverse was precomputed in the PPU phase so the ideal net operation is identity.
                        assign(inverse_clifford, inverses[depth_idx])
                        assign(
                            decomp_offset,
                            clifford_decomp_offsets_qua[inverse_clifford],
                        )
                        assign(
                            decomp_length,
                            clifford_decomp_lengths_qua[inverse_clifford],
                        )
                        with for_(
                            gate_idx,
                            0,
                            gate_idx < decomp_length,
                            gate_idx + 1,
                        ):
                            assign(
                                current_gate,
                                clifford_decomp_qua[decomp_offset + gate_idx],
                            )
                            play_rb_gate(qubit, current_gate)
                        align()

                        # --- Measure ---
                        # Measure the survival probability after the full RB sequence.
                        s = qubit.measure(return_iq=False)
                        assign(state[j], Cast.to_int(s))
                        save(state[j], state_st[j])
                        # save(i_meas, i_st[j])
                        # save(q_meas, q_st[j])

                        align()
                        qubit.voltage_sequence.ramp_to_zero()

        # ── Post-processing on the OPX before data reaches the PC ─────────
        # Buffer order matches loop nesting: circuit → depth → shot
        with stream_processing():
            n_st.save("n")
            for j in range(num_qubits):
                state_st[j].buffer(num_shots).map(FUNCTIONS.average()).buffer(num_depths).buffer(num_circuits).save(
                    f"state{j + 1}"
                )
                # i_st[j].buffer(num_shots).map(FUNCTIONS.average()).buffer(num_depths).buffer(num_circuits).save(f"i{j + 1}")
                # q_st[j].buffer(num_shots).map(FUNCTIONS.average()).buffer(num_depths).buffer(num_circuits).save(f"q{j + 1}")


# %% {Simulate}
@node.run_action(
    skip_if=node.parameters.load_data_id is not None
    or not node.parameters.simulate
    or node.parameters.use_simulated_data
)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program."""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Simulate the QUA program, generate the waveform report and plot the simulated samples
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
    """Connect to the QOP, execute the QUA program and fetch raw data."""
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()
    # Execute the QUA program only if the quantum machine is available (this is to avoid interrupting running jobs).
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        # The job is stored in the node namespace to be reused in the fetching_data run_action
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            # Display the progress bar
            progress_counter(
                data_fetcher.get("n", 0),
                node.parameters.num_circuits_per_length,
                start_time=data_fetcher.t_start,
            )
        node.log(job.execution_report())
    node.results["ds_raw"] = dataset


# %% {Generate_simulated_data}
@node.run_action(skip_if=not node.parameters.use_simulated_data)
def generate_simulated_data(node: QualibrationNode[Parameters, Quam]):
    """Generate simulated RB data so the full analysis pipeline can run without hardware."""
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
    """Fit the RB exponential decay for each qubit."""
    ds_processed = process_raw_dataset(node.results["ds_raw"].copy(deep=True))
    node.results["ds_fit"], fit_results = analyse_raw_data(
        ds_processed,
        node.namespace["qubits"],
        avg_physical_gates_per_clifford(decomposition_type),
    )
    node.results["fit_results"] = fit_results
    log_fitted_results(node.results["fit_results"], node.log)
    node.outcomes = {
        qname: ("successful" if r["success"] else "failed") for qname, r in node.results["fit_results"].items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the raw and fitted RB data."""
    node.results["figures"] = plot_all(
        node.results["ds_raw"],
        node.namespace["qubits"],
        ds_fit=node.results.get("ds_fit"),
        fit_results=node.results["fit_results"],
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
            q.gate_fidelity["averaged"] = float(node.results["fit_results"][q.name]["native_gate_fidelity"])


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    """Persist the node results and any recorded state updates."""
    node.save()

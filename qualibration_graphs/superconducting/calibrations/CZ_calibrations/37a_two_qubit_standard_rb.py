# pylint: disable=duplicate-code

# %% {Imports}
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm
from qm.qua import *
from qualang_tools.multi_user import qm_session
from qualang_tools.results import progress_counter
from qualibrate import QualibrationNode
from qualibration_libs.data import XarrayDataFetcher
from qualibration_libs.parameters import get_qubit_pairs
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam

from calibration_utils.two_qubit_rb import (
    merge_leakage,
    Parameters,
    QuaProgramHandler,
    StandardRB,
    build_sweep_axes,
    cache_key,
    fit_raw_data,
    log_depth_summary,
    log_leakage_results,
    log_srb_results,
    plot_leakage,
    plot_raw_data_with_fit,
    process_raw_dataset,
    rb_progress_total,
    RBMode,
    save,
    stamp_execution_format,
    try_load,
    try_load_legacy_statistics,
    try_load_statistics,
    validate_leakage_run,
)
from calibration_utils.two_qubit_rb.analysis import carry_execution_format, leakage_reference_for_state
from calibration_utils.two_qubit_rb.packing import HISTORICAL_ENCODING_VERSIONS, RB_COMPILER, RB_ENCODING_VERSION
from calibration_utils.two_qubit_rb.parameters import reject_obsolete_single_qubit_basis
from calibration_utils.two_qubit_rb.rb_utils import lower_transpiled_depth

# %% {Initialisation}
description = """
        TWO-QUBIT STANDARD RANDOMIZED BENCHMARKING
The program plays random sequences of Clifford gates on the qubit pair and measures the resulting
state of the resonators. Each random sequence is generated for the maximum depth (specified as an
input) and played for every depth requested by the user (the sequence is truncated to the desired
depth). Each truncated sequence ends with the recovery gate that brings the qubits back to their
ground state. The random circuits are generated offline as Clifford sequences and transpiled to
{cz, rz, sx, x} (virtual Z). Each transpiled circuit is lowered by the host to phase-folded opcodes: every
single-qubit frame is folded into calibrated x90 / y90 / -x90 / -y90 / x180 / y180 pulses, and CZ is opcode 49.
The opcodes are played per two-qubit layer by one gate-only switch_case (opcodes 0-49). Readout, state saving,
reset, and frame cleanup run once per circuit outside that switch. Each sequence is played multiple times for
averaging, and multiple random sequences are generated per depth for statistical significance.

Standard RB measures the average two-qubit Clifford fidelity by fitting the survival probability to
an exponential decay as a function of circuit depth. Error per Clifford (EPC) is the RB observable.
Error per gate (EPG) divides by the physical gate count of the emitted opcodes (nonidentity local pulses plus CZs).
EPG is only comparable between runs of the same encoding.

Key Features:
    - use_input_stream: When enabled, the circuit sequences are streamed to the OPX by using the
      input stream feature. This allows for dynamic circuit execution and reduces memory usage on the OPX.
    - measure_leakage: When enabled, both qubits are read as g, e or f and the node fits the
      population leaked out of the computational subspace against depth, as well as the survival
      probability (leakage RB, Wood & Gambetta 2018). This gives the leakage per 2Q Clifford, the
      reference 37b subtracts to get the leakage per CZ. Needs a calibrated g/e/f readout
      (15_iq_blobs_gef) and reset_type="thermal" or "active_gef".

Prerequisites:
    - Having calibrated both qubits' single-qubit gates: x90, x180, y90, y180, -x90 and -y90 on the qubit xy channels.
    - Having calibrated the two-qubit gate (cz) that will be used in the Clifford sequences.
    - Having calibrated the readout for both qubits (readout_frequency, amplitude, duration_optimization IQ_blobs).
    - Having set the appropriate flux bias points for the qubit pair.
    - Having calibrated the qubit frequencies and coupling strength.
    - For measure_leakage: a calibrated g/e/f readout; a gef_confusion_matrix to correct with is optional.

State update:
    - qp.macros[operation].fidelity["StandardRB"] (fitted average Clifford fidelity).
    - qp.macros[operation].fidelity["StandardRB_alpha"] (fitted RB decay parameter).
    - qp.macros[operation].fidelity["StandardRB_load_id"] (snapshot index of this run).
    - qp.macros[operation].fidelity["StandardRB_encoding_version"] and ["StandardRB_compiler"] (the encoding identity;
      37b uses the run only if both match).
    - With measure_leakage, also qp.macros[operation].extras["leakage_per_2q_clifford"] (leakage L1 and
      seepage L2 per 2Q Clifford, for the pair and for each qubit, with the same identity), when the leakage fit
      succeeds.
"""

# Be sure to include [Parameters, Quam] so the node has proper type hinting
node = QualibrationNode[Parameters, Quam](
    name="37a_two_qubit_standard_rb",  # Name should be unique
    description=description,  # Describe what the node is doing, which is also reflected in the QUAlibrate GUI
    parameters=Parameters(),  # Node parameters defined under calibration_utils/cz_conditional_phase/parameters.py
    machine=Quam.load(),  # Instantiate the QUAM class from the state file
)


# Any parameters that should change for debugging purposes only should go in here
# These parameters are ignored when run through the GUI or as part of a graph
@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    """Set custom parameters for debugging purposes."""
    pass


# %% {Create_QUA_program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Create the sweep axes and generate the QUA program from the pulse sequence and the node parameters."""
    reject_obsolete_single_qubit_basis(node.parameters)

    if node.parameters.interval_spacing == "linear":
        circuit_depths = np.unique(
            np.linspace(0, node.parameters.max_circuit_depth, node.parameters.num_intervals, dtype=int)
        ).tolist()
    else:
        circuit_depths = np.unique(
            np.geomspace(1, node.parameters.max_circuit_depth + 1, node.parameters.num_intervals, dtype=int) - 1
        ).tolist()
    node.namespace["circuit_depths"] = circuit_depths
    node.log(f"Circuit depths: {circuit_depths}")

    node.namespace["qubit_pairs"] = qubit_pairs = get_qubit_pairs(node)
    if node.parameters.measure_leakage:
        validate_leakage_run(node, qubit_pairs)

    node.namespace["sweep_axes"] = build_sweep_axes(
        qubit_pairs,
        node.parameters.num_shots,
        circuit_depths,
        node.parameters.num_circuits_per_depth,
        use_input_stream=node.parameters.use_input_stream,
    )

    key = cache_key(node.parameters.seed, circuit_depths, node.parameters.num_circuits_per_depth)
    cache_dir = Path(__file__).resolve().parents[2] / ".rb_cache"
    cached = try_load(cache_dir, key)  # try to load the cached phase-folded RB circuits

    if cached is not None:
        circuits_as_ints = cached["circuits_as_ints"]
        node.namespace["average_gates_per_clifford"] = cached["average_gates_per_clifford"]
        node.namespace["avg_1q_per_clifford"] = cached["avg_1q_per_clifford"]
        node.namespace["avg_cz_per_clifford"] = cached["avg_cz_per_clifford"]
        node.log(f"Loaded {len(circuits_as_ints)} cached RB circuits")
        for summary in cached.get("depth_summaries", []):
            log_depth_summary(summary, log_callable=node.log)
    else:
        standard_RB = StandardRB(  # generate the circuits, transpiled to {cz, rz, sx, x}
            amplification_lengths=circuit_depths,
            num_circuits_per_length=node.parameters.num_circuits_per_depth,
            num_qubits=2,
            seed=node.parameters.seed,
        )

        circuits_as_ints = []  # gate-only phase-folded opcode lists, depth-major
        depth_summaries = []
        for depth, circuits in tqdm(standard_RB.transpiled_circuits.items(), desc="Lowering RB circuits", unit="depth"):
            lowered, summary = lower_transpiled_depth(depth, circuits, log_callable=node.log)
            circuits_as_ints.extend(lowered)
            depth_summaries.append(summary)

        total_cliffords = sum(s["total_cliffords"] for s in depth_summaries)
        node.namespace["average_gates_per_clifford"] = (
            sum(s["n_total_transpiled_physical_gates"] for s in depth_summaries) / total_cliffords
            if total_cliffords
            else 0.0
        )
        node.namespace["avg_1q_per_clifford"] = (
            sum(s["total_1q_gates"] for s in depth_summaries) / total_cliffords if total_cliffords else 0.0
        )
        node.namespace["avg_cz_per_clifford"] = (
            sum(s["total_cz_gates"] for s in depth_summaries) / total_cliffords if total_cliffords else 0.0
        )

        save(
            cache_dir,  # save the cached dictionary to the cache directory
            key,  # save the key to the cache directory
            {
                "circuits_as_ints": circuits_as_ints,  # the phase-folded opcode lists
                "average_gates_per_clifford": float(node.namespace["average_gates_per_clifford"]),
                "avg_1q_per_clifford": float(node.namespace["avg_1q_per_clifford"]),
                "avg_cz_per_clifford": float(node.namespace["avg_cz_per_clifford"]),
                "depth_summaries": depth_summaries,
            },
        )
        node.log(f"Computed and cached {len(circuits_as_ints)} RB circuits")

    num_pairs = len(qubit_pairs)  # count the number of qubit pairs

    qua_program_handler = QuaProgramHandler(
        node, num_pairs, circuits_as_ints, node.machine, qubit_pairs
    )  # create the QUA program handler

    node.namespace["qua_program_handler"] = qua_program_handler  # save the QUA program handler to the node namespace
    node.namespace["qua_program"] = qua_program_handler.get_qua_program()  # save the QUA program to the node namespace


# %% {Simulate}
@node.run_action(skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    """Connect to the QOP and simulate the QUA program."""
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(qmm, config, node.namespace["qua_program"], node.parameters)
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report.to_dict()}


# %% {Execute}
@node.run_action(skip_if=node.parameters.load_data_id is not None or node.parameters.simulate)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    """
    Connect to the QOP, execute the QUA program and fetch the raw data
    and store it in a xarray dataset called "ds_raw".
    """
    # Connect to the QOP
    qmm = node.machine.connect()
    # Get the config from the machine
    config = node.machine.generate_config()

    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        # The job is stored in the node namespace to be reused in the fetching_data run_action
        node.namespace["job"] = job = qm.execute(node.namespace["qua_program"])  # execute the QUA program
        # Feed the input-stream queue upfront: pair-major, then sub-chunk
        # (one host push per advance; shots replay each chunk on the OPX).
        if node.parameters.use_input_stream:
            node.namespace["qua_program_handler"].push_all_chunks(job)  # push the chunks to the input-stream queue
        # Display the progress bar
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])  # create the data fetcher
        progress_total = rb_progress_total(
            node.parameters.num_shots,
            node.parameters.num_circuits_per_depth,
            len(node.namespace["circuit_depths"]),
            use_input_stream=node.parameters.use_input_stream,
        )
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher["n"],
                progress_total,
                start_time=data_fetcher.t_start,
            )
        # Display the execution report to expose possible runtime errors
        node.log(job.execution_report())
    # Register the raw dataset
    node.results["ds_raw"] = stamp_execution_format(dataset, node)


# %% {Load_data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    """Load a previously acquired dataset."""
    load_data_id = node.parameters.load_data_id
    # Load the specified dataset
    node.load_from_id(node.parameters.load_data_id)
    node.parameters.load_data_id = load_data_id
    # Get the active qubit pairs from the loaded node parameters
    node.namespace["qubit_pairs"] = get_qubit_pairs(node)
    node.namespace["circuit_depths"] = node.results["ds_raw"].circuit_depth.values.tolist()

    ds_fit = node.results.get("ds_fit")
    if ds_fit is not None:
        for stat_key in ("average_gates_per_clifford", "avg_1q_per_clifford", "avg_cz_per_clifford"):
            if stat_key in ds_fit.attrs:
                node.namespace[stat_key] = float(ds_fit.attrs[stat_key])
        if "average_gates_per_clifford" in ds_fit and "average_gates_per_clifford" not in node.namespace:
            node.namespace["average_gates_per_clifford"] = float(ds_fit["average_gates_per_clifford"].values.mean())

    for fit_result in (node.results.get("fit_results") or {}).values():
        if not isinstance(fit_result, dict):
            continue
        avg = fit_result.get("average_gates_per_clifford")
        if avg is not None and "average_gates_per_clifford" not in node.namespace:
            node.namespace["average_gates_per_clifford"] = float(avg)

    # Fall back to the cached statistics: the v5 key first, then the key of a pre-v5 record (its own physical count).
    cache_dir = Path(__file__).resolve().parents[2] / ".rb_cache"
    seed = node.parameters.seed
    depths = node.namespace["circuit_depths"]
    n_per_depth = node.parameters.num_circuits_per_depth
    cached = try_load_statistics(cache_dir, cache_key(seed, depths, n_per_depth))
    historical_basis = node.results["ds_raw"].attrs.get("rb_single_qubit_basis")
    if cached is None and historical_basis in HISTORICAL_ENCODING_VERSIONS:
        cached = try_load_legacy_statistics(cache_dir, seed, depths, n_per_depth, single_qubit_basis=historical_basis)
    if cached is not None:
        for stat_key in ("average_gates_per_clifford", "avg_1q_per_clifford", "avg_cz_per_clifford"):
            if stat_key not in node.namespace and stat_key in cached:
                node.namespace[stat_key] = float(cached[stat_key])


# %% {Analyse_data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Analyse raw data, fit, log results, set outcomes and store structured fit results."""
    node.results["ds_proc"] = carry_execution_format(
        node.results["ds_raw"], process_raw_dataset(node.results["ds_raw"], node)
    )
    if node.parameters.measure_leakage:
        ds_leakage, leakage_results = fit_raw_data(node.results["ds_proc"], node, mode=RBMode.STANDARD, leakage=True)
        node.results["leakage_results"] = {k: asdict(v) for k, v in leakage_results.items()}
        log_leakage_results(leakage_results, interleaved=False, log_callable=node.log)
    node.results["ds_fit"], fit_results = fit_raw_data(node.results["ds_proc"], node, mode=RBMode.STANDARD)
    if node.parameters.measure_leakage:
        node.results["ds_fit"] = merge_leakage(node.results["ds_fit"], ds_leakage)
    carry_execution_format(node.results["ds_raw"], node.results["ds_fit"])
    node.results["fit_results"] = {k: asdict(v) for k, v in fit_results.items()}
    log_srb_results(fit_results, log_callable=node.log)
    node.outcomes = {
        qp_name: ("successful" if fit_result.success else "failed") for qp_name, fit_result in fit_results.items()
    }


# %% {Plot_data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot the raw and fitted data in a specific figure whose shape is given by qubit pair grid locations."""
    suffix = " (g/e/f readout)" if node.parameters.measure_leakage else ""
    figures = plot_raw_data_with_fit(node, title_prefix="2Q Standard Randomized Benchmarking" + suffix)
    if node.parameters.measure_leakage:
        figures.update(
            plot_leakage(
                node,
                node.results["ds_fit"],
                node.results["leakage_results"],
                title="2Q Standard Leakage Randomized Benchmarking",
            )
        )
    for fig in figures.values():
        plt.show()
    node.results["figures"] = figures


# %% {Update_state}
with node.record_state_updates():
    for qp in node.namespace["qubit_pairs"]:
        if node.outcomes[qp.name] == "failed":
            continue
        node.machine.qubit_pairs[qp.name].macros[node.parameters.operation].fidelity["StandardRB"] = node.results[
            "fit_results"
        ][qp.name]["fidelity"]
        node.machine.qubit_pairs[qp.name].macros[node.parameters.operation].fidelity["StandardRB_alpha"] = node.results[
            "fit_results"
        ][qp.name]["alpha"]
        node.machine.qubit_pairs[qp.name].macros[node.parameters.operation].fidelity[
            "StandardRB_load_id"
        ] = node.snapshot_idx
        node.machine.qubit_pairs[qp.name].macros[node.parameters.operation].fidelity[
            "StandardRB_encoding_version"
        ] = RB_ENCODING_VERSION
        node.machine.qubit_pairs[qp.name].macros[node.parameters.operation].fidelity[
            "StandardRB_compiler"
        ] = RB_COMPILER
        if node.parameters.measure_leakage and node.results["leakage_results"][qp.name]["success"]:
            node.machine.qubit_pairs[qp.name].macros[node.parameters.operation].extras["leakage_per_2q_clifford"] = (
                leakage_reference_for_state(node.results["leakage_results"][qp.name])
            )


# %% {Save_results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    """Save the calibration results to the node."""
    node.save()


# %%

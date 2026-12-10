"""Parameters and sweep schedule of the pulsed DD node (06c_pulsed_dynamical_decoupling).

The pulse half-spacing tau is swept directly. For each tau one block of the sequence (tau - P - 2tau - ... - P - tau)
is repeated n_blocks times, so the result depends only on tau and not on any idle window (e.g. a QEC round).
"""

from typing import List, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field
from qualibrate import NodeParameters
from qualibrate.core.parameters import GroupParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters

from quam_builder.architecture.superconducting.custom_gates.dynamical_decoupling import (
    MIN_WAIT_CC,
    DDSequence,
    get_dd_sequence,
)

MIN_TAU_NS = 4 * MIN_WAIT_CC  # pulses at least 2 * 16 = 32 ns apart
DEFAULT_MAX_TIME_NS = 100e3  # when no qubit has a T1
# Preparation pulse for each equator axis of the initial superposition (played again at the end to map back to z):
# x90 rotates |0> onto the y axis, y90 onto the x axis
PREP_OPERATIONS = {"y": "x90", "x": "y90"}
OTHER_AXIS = {"x": "y", "y": "x"}
STATES = ("parallel", "perpendicular")


class DDTauSequenceParameters(GroupParameters):
    """DD sequence and pulse spacings."""

    sequence: Literal["CPMG", "XY4", "XY8", "XY16"] = "CPMG"
    """DD sequence; block sizes 2, 4, 8, 16 pulses. Default is "CPMG"."""
    tau_ns: Optional[List[int]] = None
    """Pulse half-spacings tau to scan, in ns (multiples of 4, >= 16). If None, num_taus values spaced
    logarithmically between 16 ns and max_tau_ns. Default is None."""
    max_tau_ns: int = 2000
    """Longest tau when tau_ns is None. Default is 2000."""
    num_taus: int = 10
    """Number of tau values when tau_ns is None. Default is 10."""
    initial_states: List[Literal["parallel", "perpendicular"]] = ["parallel", "perpendicular"]
    """Initial states, relative to the sequence's reference axis (CPMG: its pulse axis y; XY4/8/16: x, the axis of
    the first pulse): "parallel" = superposition along that axis, "perpendicular" = along the other equator axis.
    Both run in the same job and tau is selected on their average decay rate. Default is both."""
    use_strict_timing: bool = True
    """Raise an error instead of silently adding gaps between pulses. Default is True."""


class DDTauSweepParameters(GroupParameters):
    """Sampling of the decay curves."""

    num_shots: int = 400
    """Number of averages. Default is 400."""
    max_time_us: Optional[float] = None
    """Longest total evolution time of every decay curve, in us. Every curve, including the slowest, should decay
    well into the floor. If None, 3 x 2T1 of the longest-T1 qubit (T2 cannot exceed 2T1), or 100 us when no qubit has
    a T1. Default is None."""
    num_time_points: int = 40
    """Points per decay curve between 0 and max_time_us. Default is 40."""


class DDTauVisualizationParameters(GroupParameters):
    """Optional figures."""

    show_noise_spectrum: bool = True
    """Fit and plot the first-order dephasing noise spectrum (parallel state). Default is True."""


class DDTauDecisionParameters(GroupParameters):
    """Choice of the optimal tau."""

    max_relative_T2_loss: float = 0.05
    """Accepted T2 loss relative to the best tau; the optimum is the longest tau within it. Default is 0.05."""
    uncertainty_margin_sigma: float = 1.0
    """Noise allowance in standard errors before a tau is rejected. Default is 1.0."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    QubitsExperimentNodeParameters,
):

    sequence: DDTauSequenceParameters = Field(default_factory=DDTauSequenceParameters)
    sweep: DDTauSweepParameters = Field(default_factory=DDTauSweepParameters)
    decision: DDTauDecisionParameters = Field(default_factory=DDTauDecisionParameters)
    visualization: DDTauVisualizationParameters = Field(default_factory=DDTauVisualizationParameters)


def get_pi_length_ns(qubit, sequence: DDSequence) -> int:
    """Longest pi pulse used by the sequence for this qubit (they are normally all the same length)."""
    missing = [op for op in sequence.operations if op not in qubit.xy.operations]
    if missing:
        raise ValueError(f"{qubit.name}: operations {missing} needed by the {sequence.name} sequence are not defined.")
    return max(int(qubit.xy.operations[op].length) for op in sequence.operations)


def restore_parameter_groups(parameters) -> None:
    """Turn nested parameter groups back into their classes after ``node.load_from_id``.

    Loaded parameters are rebuilt without validation, so groups (sequence, sweep, decision, ...) come back as plain
    dicts and attribute access such as ``parameters.decision.max_relative_T2_loss`` fails. Validates each such dict
    against the group class of its field, in place.
    """
    for name, field in type(parameters).model_fields.items():
        value = getattr(parameters, name, None)
        group = field.annotation
        if isinstance(value, dict) and isinstance(group, type) and issubclass(group, BaseModel):
            value = dict(value)
            for old in LEGACY_INITIAL_STATE_NAMES:  # runs saved before the rename to initial_states
                if f"{old}s" in value and "initial_states" not in value:
                    value["initial_states"] = value.pop(f"{old}s")
            setattr(parameters, name, group.model_validate(value))


#: Names the initial-state axis had before it became "initial_state" (06c: "state", 06d: "case").
LEGACY_INITIAL_STATE_NAMES = ("state", "case")


def rename_legacy_initial_state(ds):
    """Rename a loaded dataset's old initial-state axis ("state" or "case") to "initial_state"; other data unchanged.

    A measured qubit state saved as the data variable "state" is not a dimension, so it is left alone.
    """
    if ds is None:
        return ds
    if "initial_state" not in ds.dims:
        for old in LEGACY_INITIAL_STATE_NAMES:
            if old in ds.dims:
                ds = ds.rename({old: "initial_state"})
                break
    if "qubit_state" in ds.data_vars and "state" not in ds.data_vars:  # one 06c version saved the measured state so
        ds = ds.rename({"qubit_state": "state"})
    return ds


def get_tau_values(node_parameters: Parameters) -> np.ndarray:
    """Return the sorted tau values in ns (multiples of 4, >= 16 ns)."""
    seq = node_parameters.sequence
    if seq.tau_ns is None:
        if seq.max_tau_ns < MIN_TAU_NS:
            raise ValueError(f"max_tau_ns must be >= {MIN_TAU_NS} ns, got {seq.max_tau_ns}.")
        raw = np.geomspace(MIN_TAU_NS, seq.max_tau_ns, seq.num_taus)
        return np.unique((np.round(raw / 4) * 4).astype(int))
    tau = np.array(sorted(set(seq.tau_ns)), dtype=int)
    if np.any(tau % 4) or np.any(tau < MIN_TAU_NS):
        raise ValueError(f"tau_ns must be multiples of 4 ns and >= {MIN_TAU_NS} ns, got {list(tau)}.")
    return tau


def block_length_ns(tau_ns, pi_length_ns: int, pulses_per_block: int):
    """Duration of one block: pulses_per_block cells of (2 tau + t_pi)."""
    return pulses_per_block * (2 * np.asarray(tau_ns) + pi_length_ns)


def get_block_counts(tau_ns: np.ndarray, block_ns_max: np.ndarray, max_time_ns: float, num_points: int) -> np.ndarray:
    """Number of blocks for each (tau, point), so that every decay curve spans ~0..max_time_ns.

    block_ns_max is the block length per tau for the longest pi pulse among the qubits (the counts are shared by all
    qubits). Rows always start at 0 and are non-decreasing; duplicates at short times are allowed for long blocks.
    """
    if max_time_ns < np.max(block_ns_max):
        raise ValueError(
            f"max_time ({max_time_ns:.0f} ns) is shorter than one block at the longest tau ({np.max(block_ns_max)} ns)."
        )
    targets = np.linspace(0, max_time_ns, num_points)
    return np.round(targets[None, :] / np.asarray(block_ns_max)[:, None]).astype(int)


def get_max_time_ns(node_parameters: Parameters, qubits) -> float:
    """Longest evolution time in ns: max_time_us if set, else 3 x 2T1 of the longest-T1 qubit, else 100 us."""
    if node_parameters.sweep.max_time_us is not None:
        return 1e3 * node_parameters.sweep.max_time_us
    T1 = [q.T1 for q in qubits if getattr(q, "T1", None) is not None and np.isfinite(q.T1) and q.T1 > 0]
    return 3 * 2 * 1e9 * max(T1) if T1 else DEFAULT_MAX_TIME_NS


def reference_axis(sequence: DDSequence) -> str:
    """Equator axis the states are defined against: the axis of the first pi pulse (y for CPMG, x for XY4/8/16)."""
    op = sequence.pulse_train(sequence.pulses_per_block)[0][0]
    axis = op[0].lower()
    if axis not in PREP_OPERATIONS:
        raise ValueError(f"{sequence.name}: cannot tell the axis of the first pulse {op!r}.")
    return axis


def state_axis(sequence: DDSequence, state: str) -> str:
    """Equator axis of the initial superposition for a state ("parallel"/"perpendicular" to the reference axis)."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}, got {state!r}.")
    ref = reference_axis(sequence)
    return ref if state == "parallel" else OTHER_AXIS[ref]


def prep_operation(name: str, state: str) -> str:
    """Pulse preparing (and, played again at the end, mapping back) the initial state of sequence ``name``: x90 puts
    the superposition along y, y90 along x."""
    return PREP_OPERATIONS[state_axis(get_dd_sequence(name), state)]


def get_tau_sweep_schedule(node_parameters: Parameters, qubits) -> dict:
    """Compute the sweep: tau values, blocks per point, prep pulse per state and pi-pulse lengths."""
    if not node_parameters.sequence.initial_states:
        raise ValueError("At least one state is needed.")
    states = [st for st in STATES if st in node_parameters.sequence.initial_states]
    sequence = get_dd_sequence(node_parameters.sequence.sequence)
    prep_ops = {st: prep_operation(sequence.name, st) for st in states}
    p = sequence.pulses_per_block
    tau = get_tau_values(node_parameters)
    pi_lengths = {q.name: get_pi_length_ns(q, sequence) for q in qubits}
    for st, op in prep_ops.items():
        missing = [q.name for q in qubits if op not in q.xy.operations]
        if missing:
            raise ValueError(f"Qubits {missing} have no '{op}' operation needed for the {st} state.")
    block_ns_max = block_length_ns(tau, max(pi_lengths.values()), p)
    return {
        "sequence": sequence.name,
        "states": states,
        "reference_axis": reference_axis(sequence),
        "prep_operations": prep_ops,
        "tau_ns": tau,
        "max_time_ns": (max_time_ns := get_max_time_ns(node_parameters, qubits)),
        "block_counts": get_block_counts(tau, block_ns_max, max_time_ns, node_parameters.sweep.num_time_points),
        "pi_lengths": pi_lengths,
    }


def assign_tau_schedule_coords(ds, schedule: dict):
    """Attach the timing coordinates (times in ns) to a dataset with dims (qubit, tau, point)."""
    names = [str(q) for q in ds.qubit.values]
    p = get_dd_sequence(schedule["sequence"]).pulses_per_block
    tau = np.asarray(schedule["tau_ns"])
    counts = np.asarray(schedule["block_counts"])
    block_ns = np.array([block_length_ns(tau, schedule["pi_lengths"][q], p) for q in names])  # (qubit, tau)
    return ds.assign_coords(
        blocks=(("tau", "point"), counts, {"long_name": "number of blocks"}),
        total_pulses=(("tau", "point"), p * counts),
        time=(
            ("qubit", "tau", "point"),
            block_ns[:, :, None] * counts[None, :, :],
            {"long_name": "total evolution time", "units": "ns"},
        ),
        pulse_spacing=(("tau",), 2 * tau, {"long_name": "free time between pi pulses", "units": "ns"}),
        sequence=schedule["sequence"],
        reference_axis=schedule["reference_axis"],
    )

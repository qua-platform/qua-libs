"""Circuit processing utilities for two-qubit randomized benchmarking.

This module provides functions for converting quantum circuits to integer
representations and processing circuit layers for RB experiments. The single-qubit
slot table depends on the single-qubit basis: ``XY`` (analog Y) or ``XZ`` (virtual Z).
"""

from collections import Counter
from typing import Callable, List, Union

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXGate, RYGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit

from calibration_utils.two_qubit_rb.packing import SingleQubitBasis

# Gate name to single-qubit slot per basis (6 slots; do not add aliases). Slot 5 is idle.
# XY slot 3 is physical Y: both Qiskit ``y`` and ``ry(π)`` normalize to ``"y"``.
# XZ slots 2-4 are virtual Z rotations (``rz`` is a frame change, not a pulse).
SINGLE_QUBIT_GATE_MAPS: dict[str, dict[str, int]] = {
    "XY": {"sx": 0, "x": 1, "ry(pi/2)": 2, "y": 3, "ry(3pi/2)": 4, "idle": 5},
    "XZ": {"sx": 0, "x": 1, "rz(pi/2)": 2, "rz(pi)": 3, "rz(3pi/2)": 4, "idle": 5},
}
N_SINGLE_QUBIT_SLOTS = 6

# Two-qubit gate mapping
TWO_QUBIT_GATE_MAP = {"cz": 36, "idle_2q": 37}

# Gates that are frame changes in QUA (no pulse), excluded from physical-gate counts.
VIRTUAL_1Q_GATE_NAMES: dict[str, frozenset[str]] = {
    "XY": frozenset(),
    "XZ": frozenset({"rz"}),
}

IDLE_QUBIT_GATE = SINGLE_QUBIT_GATE_MAPS["XY"]["idle"]
EMPTY_LAYER = [[IDLE_QUBIT_GATE, IDLE_QUBIT_GATE]]


def _quarter_turn_name(axis: str, angle: float) -> str:
    wrapped = float(np.mod(angle, 2.0 * np.pi))
    if np.isclose(wrapped, np.pi / 2):
        return f"{axis}(pi/2)"
    if np.isclose(wrapped, np.pi):
        return f"{axis}(pi)"
    if np.isclose(wrapped, 3.0 * np.pi / 2):
        return f"{axis}(3pi/2)"
    raise ValueError(f"Unsupported angle: {angle}")


def get_gate_name(gate, single_qubit_basis: SingleQubitBasis) -> str:
    """Extract the gate name in the slot form of *single_qubit_basis*.

    XY: ``sx``, ``x``, ``y``, and ``ry`` at Clifford angles; ``rz`` is rejected.
    XZ: ``sx``, ``x``, and ``rz`` at Clifford angles (π/2, π, 3π/2 mod 2π); ``y`` and ``ry`` are rejected.
    Leftover fractional angles (e.g. from ``optimization_level>1``) are rejected in both bases.
    """
    name = gate.name.lower()
    if single_qubit_basis == "XZ":
        if name == "rz":
            return _quarter_turn_name("rz", float(gate.params[0]))
        if name in ("y", "ry"):
            raise ValueError(f"{name} is not in the XZ RB basis; use {{cz, rz, sx, x}}")
        return name
    if name == "rz":
        raise ValueError("rz is not in the analog-XY RB basis; use {cz, sx, x, ry, y}")
    if name == "y":
        return "y"
    if name == "ry":
        angle = _quarter_turn_name("ry", float(gate.params[0]))
        return "y" if angle == "ry(pi)" else angle
    return name


def get_layer_integer(layer: Union[list[int, int], str]) -> int:
    """
    Convert a layer configuration to an integer.

    Args:
        layer: Either a tuple of two single-qubit gate integers or a two-qubit gate name

    Returns:
        Integer representing the layer configuration
    """
    if isinstance(layer[0], list):
        # For single-qubit gate pairs: g0 * N_SINGLE_QUBIT_SLOTS + g1 → [0, 35]
        return layer[0][0] * N_SINGLE_QUBIT_SLOTS + layer[0][1]
    if isinstance(layer[0], str):
        return TWO_QUBIT_GATE_MAP[layer[0]]
    raise ValueError(f"Unsupported layer : {layer[0]}")


def _instructions_to_layer_int(instructions: QuantumCircuit, single_qubit_basis: SingleQubitBasis) -> int:
    """Encode one parallel gate layer as a single ``play_gate`` integer.

    Each DAG layer represents gates that can execute simultaneously on the
    two-qubit pair. This function collects the gate on each qubit (or the
    single two-qubit gate) and packs them into one opcode consumed by
    :func:`~calibration_utils.two_qubit_rb.qua_utils.play_gate`.

    Single-qubit layers are encoded as ``g0 * N_SINGLE_QUBIT_SLOTS + g1``
    where ``g0``/``g1`` index into ``SINGLE_QUBIT_GATE_MAPS[single_qubit_basis]``
    (5 = idle). Two-qubit layers map to :data:`TWO_QUBIT_GATE_MAP` (36 = ``cz``,
    37 = ``idle_2q``).

    Args:
        instructions: One layer of the circuit, typically a small
            :class:`~qiskit.circuit.QuantumCircuit` from
            :func:`~qiskit.converters.dag_to_circuit` on a single
            :meth:`~qiskit.dagcircuit.DAGCircuit.layers` entry.
        single_qubit_basis: ``XY`` or ``XZ`` gate set for the single-qubit slots.

    Returns:
        Integer opcode in ``[0, 35]`` for parallel single-qubit layers, or
        ``36``/``37`` for two-qubit layers.

    Raises:
        ValueError: If a gate is unsupported in *single_qubit_basis*, or if a
            two-qubit gate appears in the same layer as single-qubit gates.
    """
    slots = SINGLE_QUBIT_GATE_MAPS[single_qubit_basis]
    current_layer = [row[:] for row in EMPTY_LAYER]
    for instruction in instructions:
        gate_name = get_gate_name(instruction.operation, single_qubit_basis)

        if gate_name in ("cz", "idle_2q"):
            if current_layer != EMPTY_LAYER:
                raise ValueError(f"{gate_name} gate found with single qubit gates in the layer")
            current_layer = [gate_name]
        elif gate_name in slots:
            qubit_index = instruction.qubits[0]._index
            current_layer[0][qubit_index] = slots[gate_name]
        else:
            raise ValueError(f"Unsupported gate: {gate_name}")

    return get_layer_integer(current_layer)


def circuit_to_layer_ints(qc: QuantumCircuit, single_qubit_basis: SingleQubitBasis) -> List[int]:
    """Convert a transpiled 2-qubit circuit to ``play_gate`` integer opcodes.

    Uses :func:`~qiskit.converters.circuit_to_dag` and
    :meth:`~qiskit.dagcircuit.DAGCircuit.layers` to walk parallel time steps
    in order, encoding each layer via :func:`_instructions_to_layer_int`.
    Empty DAG layers and barrier-only layers are skipped, so this works
    directly on circuits produced by
    :meth:`~calibration_utils.two_qubit_rb.rb_utils.RBBase.transpile_per_clifford_barriered`
    (which leaves barriers in place to preserve per-Clifford isolation
    during transpilation).

    Args:
        qc: Transpiled two-qubit circuit in the basis of *single_qubit_basis*
            (possibly containing barriers).
        single_qubit_basis: ``XY`` or ``XZ``.

    Returns:
        Ordered list of layer opcodes in ``[0, 37]``, one per parallel
        timestep. Gate-only: does not append a readout marker. The executor
        reads out once per circuit after the last gate (empty lists included).

    Raises:
        ValueError: Propagated from :func:`_instructions_to_layer_int` if any
            layer contains unsupported (non-barrier) gates or invalid gate
            combinations.
    """
    dag = circuit_to_dag(qc)
    result = []
    for layer in dag.layers():
        layer_circ = dag_to_circuit(layer["graph"])
        # Drop barrier-only layers (and any leftover empty layers).
        non_barrier_instructions = [instr for instr in layer_circ if instr.operation.name != "barrier"]
        if not non_barrier_instructions:
            continue
        result.append(_instructions_to_layer_int(non_barrier_instructions, single_qubit_basis))
    return result


def _count_transpiled_circuit_stats(qc: QuantumCircuit, single_qubit_basis: SingleQubitBasis) -> dict:
    """Return Clifford, 1Q, and CZ gate counts for one barriered transpiled circuit.

    Returns both full transpiled gate totals and physical gate totals. Virtual
    1Q gates (``rz`` in XZ) are excluded from the physical totals.
    """
    gate_counts = Counter(instr.operation.name for instr in qc)
    n_cliffords = gate_counts.pop("barrier", 0)
    two_qubit_names = {"cz", "idle_2q"}
    virtual_names = VIRTUAL_1Q_GATE_NAMES[single_qubit_basis]
    n_transpiled_gates = sum(gate_counts.values())
    n_transpiled_physical_gates = sum(count for name, count in gate_counts.items() if name not in virtual_names)
    n_1q_gates = sum(
        count for name, count in gate_counts.items() if name not in two_qubit_names and name not in virtual_names
    )
    n_cz_gates = gate_counts.get("cz", 0)
    return {
        "n_cliffords": n_cliffords,
        "n_transpiled_gates": n_transpiled_gates,
        "n_transpiled_physical_gates": n_transpiled_physical_gates,
        "n_1q_gates": n_1q_gates,
        "n_cz_gates": n_cz_gates,
    }


def log_depth_summary(summary: dict, *, log_callable: Callable[[str], None] = print) -> None:
    """Log a one-line per-depth transpile summary (e.g. from cache)."""
    log_callable(
        f"depth={summary['depth']}: {summary['num_circuits']} circuits, "
        f"{summary['total_cliffords']} cliffords, "
        f"n_total_transpiled_gates={summary['n_total_transpiled_gates']}, "
        f"n_total_transpiled_physical_gates={summary['n_total_transpiled_physical_gates']}, "
        f"avg physical gates/Clifford={summary['avg_physical_gates_per_clifford']:.2f}, "
        f"avg 1Q/Clifford={summary['avg_1q_per_clifford']:.2f}, "
        f"avg CZ/Clifford={summary['avg_cz_per_clifford']:.2f}"
    )


def summarize_transpiled_depth(
    depth: int,
    circuits: list[QuantumCircuit],
    *,
    single_qubit_basis: SingleQubitBasis,
    log_callable: Callable[[str], None] = print,
) -> dict:
    """Compute, log, and return per-depth transpile stats for caching.

    Args:
        depth: RB depth (number of random Cliffords).
        circuits: Transpiled circuits at this depth.
        single_qubit_basis: ``XY`` or ``XZ``; decides which 1Q gates count as virtual.
        log_callable: Callable used for log output (e.g. ``node.log``).

    Returns:
        Summary dict suitable for ``log_depth_summary`` or ``depth_summaries`` cache.
    """
    total_cliffords = 0
    n_total_transpiled_gates = 0
    n_total_transpiled_physical_gates = 0
    total_1q_gates = 0
    total_cz_gates = 0

    for qc in circuits:
        stats = _count_transpiled_circuit_stats(qc, single_qubit_basis)
        total_cliffords += stats["n_cliffords"]
        n_total_transpiled_gates += stats["n_transpiled_gates"]
        n_total_transpiled_physical_gates += stats["n_transpiled_physical_gates"]
        total_1q_gates += stats["n_1q_gates"]
        total_cz_gates += stats["n_cz_gates"]

    avg_1q_per_clifford = total_1q_gates / total_cliffords if total_cliffords else 0.0
    avg_cz_per_clifford = total_cz_gates / total_cliffords if total_cliffords else 0.0
    avg_transpiled_gates_per_clifford = n_total_transpiled_gates / total_cliffords if total_cliffords else 0.0
    avg_physical_gates_per_clifford = n_total_transpiled_physical_gates / total_cliffords if total_cliffords else 0.0

    summary = {
        "depth": depth,
        "num_circuits": len(circuits),
        "total_cliffords": total_cliffords,
        "n_total_transpiled_gates": n_total_transpiled_gates,
        "n_total_transpiled_physical_gates": n_total_transpiled_physical_gates,
        "total_1q_gates": total_1q_gates,
        "total_cz_gates": total_cz_gates,
        "avg_transpiled_gates_per_clifford": avg_transpiled_gates_per_clifford,
        "avg_physical_gates_per_clifford": avg_physical_gates_per_clifford,
        "avg_1q_per_clifford": avg_1q_per_clifford,
        "avg_cz_per_clifford": avg_cz_per_clifford,
    }
    log_depth_summary(summary, log_callable=log_callable)
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# Host-side XZ-to-XY phase folding. Frozen B<->C interface: slot order, pair opcode 7 * control + target, CZ = 49.
# ----------------------------------------------------------------------------------------------------------------------

PHASE_FOLDED_SLOTS = ("I", "X90", "Y90", "-X90", "-Y90", "X180", "Y180")
CZ_OPCODE = len(PHASE_FOLDED_SLOTS) ** 2

_FRAME_MATRICES = [RZGate(k * np.pi / 2).to_matrix() for k in range(4)]
_PULSE_MATRICES = {
    "I": np.eye(2, dtype=complex),
    "X90": RXGate(np.pi / 2).to_matrix(),
    "Y90": RYGate(np.pi / 2).to_matrix(),
    "-X90": RXGate(-np.pi / 2).to_matrix(),
    "-Y90": RYGate(-np.pi / 2).to_matrix(),
    "X180": RXGate(np.pi).to_matrix(),
    "Y180": RYGate(np.pi).to_matrix(),
}


def _same_up_to_phase(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(abs(abs(np.trace(a.conj().T @ b)) - a.shape[0]) < 1e-9)


def _build_phase_folding_table() -> list[tuple[np.ndarray, int, str]]:
    """Return 24 entries ``(C, frame, pulse)`` with ``C = Z(frame) @ P`` up to phase.

    Candidates are scanned frame-major (frame 0 first, then slot order), so a Clifford with several
    representations resolves to the lowest outgoing frame and then the earliest slot.
    """
    table: list[tuple[np.ndarray, int, str]] = []
    for frame in range(4):
        for pulse in PHASE_FOLDED_SLOTS:
            clifford = _FRAME_MATRICES[frame] @ _PULSE_MATRICES[pulse]
            if not any(_same_up_to_phase(clifford, known) for known, _, _ in table):
                table.append((clifford, frame, pulse))
    assert len(table) == 24, f"expected 24 single-qubit Cliffords in the folding table, got {len(table)}"
    return table


PHASE_FOLDING_TABLE = _build_phase_folding_table()


def _fold_local_block(block: np.ndarray, frame: int, wire: int, circuit_name: str) -> tuple[int, str]:
    """Solve ``L @ Z(frame) = Z(frame_out) @ P`` for one local block; return ``(frame_out, P)``."""
    product = block @ _FRAME_MATRICES[frame]
    for clifford, frame_out, pulse in PHASE_FOLDING_TABLE:
        if _same_up_to_phase(clifford, product):
            return frame_out, pulse
    raise ValueError(
        f"circuit '{circuit_name}' wire {wire}: local rz/sx/x product is outside the 24-element single-qubit "
        "Clifford folding table"
    )


def _flush_local_blocks(blocks: list[np.ndarray], frames: list[int], circuit_name: str) -> tuple[str, str]:
    """Fold both wire blocks at a CZ or barrier boundary, advance the frames in place, and reset blocks to identity."""
    pulses = []
    for wire in range(2):
        frames[wire], pulse = _fold_local_block(blocks[wire], frames[wire], wire, circuit_name)
        blocks[wire] = np.eye(2, dtype=complex)
        pulses.append(pulse)
    return tuple(pulses)


def fold_xz_circuit(circuit: QuantumCircuit) -> tuple[list[tuple[str, str] | str], tuple[int, int]]:
    """Fold a ``{cz, barrier, rz, sx, x}`` circuit into calibrated XY pulse pairs and CZ events.

    Wire 0 is the control and wire 1 is the target. Quarter-turn Z frames are carried through diagonal CZ and across
    barriers. ``("I", "I")`` boundaries are omitted from the events.

    Returns:
        ``(events, (frame_q0, frame_q1))`` where each event is ``"CZ"`` or ``(pulse_q0, pulse_q1)``, and the frames are
        the terminal quarter-turn Z frames to be removed at computational-basis readout.
    """
    if circuit.num_qubits != 2:
        raise ValueError(f"circuit '{circuit.name}': expected 2 qubits, found {circuit.num_qubits}")
    blocks = [np.eye(2, dtype=complex), np.eye(2, dtype=complex)]
    frames = [0, 0]
    events: list[tuple[str, str] | str] = []
    for instruction in circuit.data:
        name = instruction.operation.name
        wires = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        if name in ("cz", "barrier"):
            pulses = _flush_local_blocks(blocks, frames, circuit.name)
            if pulses != ("I", "I"):
                events.append(pulses)
            if name == "cz":
                events.append("CZ")
        elif name in ("rz", "sx", "x"):
            blocks[wires[0]] = instruction.operation.to_matrix() @ blocks[wires[0]]
        else:
            where = ", ".join(f"wire {wire}" for wire in wires)
            raise ValueError(
                f"circuit '{circuit.name}': unsupported gate '{name}' on {where}; "
                "allowed gates are cz, barrier, rz, sx, x"
            )
    pulses = _flush_local_blocks(blocks, frames, circuit.name)
    if pulses != ("I", "I"):
        events.append(pulses)
    return events, (frames[0], frames[1])


def events_to_opcodes(events: list[tuple[str, str] | str]) -> list[int]:
    """Encode events as ``7 * control_slot + target_slot`` in [0, 48], or ``CZ_OPCODE`` for CZ."""
    opcodes = []
    for event in events:
        if event == "CZ":
            opcodes.append(CZ_OPCODE)
            continue
        control, target = event
        if control not in PHASE_FOLDED_SLOTS or target not in PHASE_FOLDED_SLOTS:
            raise ValueError(f"unknown pulse pair {event}; slots are {PHASE_FOLDED_SLOTS}")
        opcodes.append(7 * PHASE_FOLDED_SLOTS.index(control) + PHASE_FOLDED_SLOTS.index(target))
    return opcodes


def opcodes_to_events(opcodes: list[int]) -> list[tuple[str, str] | str]:
    """Decode opcodes produced by :func:`events_to_opcodes` back into events."""
    events: list[tuple[str, str] | str] = []
    for opcode in opcodes:
        if opcode == CZ_OPCODE:
            events.append("CZ")
        elif 0 <= opcode < CZ_OPCODE:
            events.append((PHASE_FOLDED_SLOTS[opcode // 7], PHASE_FOLDED_SLOTS[opcode % 7]))
        else:
            raise ValueError(f"opcode {opcode} is outside [0, {CZ_OPCODE}]")
    return events


def lower_xz_circuit_to_opcodes(circuit: QuantumCircuit) -> tuple[list[int], tuple[int, int]]:
    """Fold an XZ circuit and encode it as phase-folded opcodes; return ``(opcodes, (frame_q0, frame_q1))``."""
    events, frames = fold_xz_circuit(circuit)
    return events_to_opcodes(events), frames

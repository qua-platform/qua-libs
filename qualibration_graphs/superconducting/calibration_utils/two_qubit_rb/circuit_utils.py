"""Host-side XZ-to-XY phase folding for two-qubit randomized benchmarking.

Folds a transpiled ``{cz, rz, sx, x}`` circuit into calibrated XY pulse pairs and CZ events, then encodes them as the
phase-folded opcodes of :mod:`~calibration_utils.two_qubit_rb.gate_mapping` (0-49). The per-depth transpile summary is
logged here as well.
"""

from typing import Callable

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXGate, RYGate, RZGate

from calibration_utils.two_qubit_rb.gate_mapping import CZ_OPCODE, N_PHASE_FOLDED_SLOTS, PHASE_FOLDED_SLOTS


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


# ----------------------------------------------------------------------------------------------------------------------
# Host-side XZ-to-XY phase folding. Frozen B<->C interface: slot order, pair opcode 7 * control + target, CZ = 49.
# ----------------------------------------------------------------------------------------------------------------------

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
        opcodes.append(N_PHASE_FOLDED_SLOTS * PHASE_FOLDED_SLOTS.index(control) + PHASE_FOLDED_SLOTS.index(target))
    return opcodes


def opcodes_to_events(opcodes: list[int]) -> list[tuple[str, str] | str]:
    """Decode opcodes produced by :func:`events_to_opcodes` back into events."""
    events: list[tuple[str, str] | str] = []
    for opcode in opcodes:
        if opcode == CZ_OPCODE:
            events.append("CZ")
        elif 0 <= opcode < CZ_OPCODE:
            control_slot, target_slot = divmod(opcode, N_PHASE_FOLDED_SLOTS)
            events.append((PHASE_FOLDED_SLOTS[control_slot], PHASE_FOLDED_SLOTS[target_slot]))
        else:
            raise ValueError(f"opcode {opcode} is outside [0, {CZ_OPCODE}]")
    return events


def lower_xz_circuit_to_opcodes(circuit: QuantumCircuit) -> tuple[list[int], tuple[int, int]]:
    """Fold an XZ circuit and encode it as phase-folded opcodes; return ``(opcodes, (frame_q0, frame_q1))``."""
    events, frames = fold_xz_circuit(circuit)
    return events_to_opcodes(events), frames

"""Integer gate identifiers to human-readable labels for RB circuit debugging.

Opcodes match :func:`~calibration_utils.two_qubit_rb.circuit_utils.get_layer_integer`
and :func:`~calibration_utils.two_qubit_rb.qua_utils.play_gate` (0–37 encoding).
Opcode 38 is not a gate in this legacy table; readout is not part of it. The phase-folded
0-49 alphabet is defined at the bottom of this module.

Single-qubit layers use ``g_control * 6 + g_target``. Slot names depend on the basis:
``XY`` is analog Y (0 X90, 1 X180, 2 Y90, 3 Y180, 4 -Y90) and ``XZ`` is virtual Z
(0 X90, 1 X180, 2 Z90, 3 Z180, 4 Z270, applied as ``frame_rotation``). Slot 5 is idle.
CZ flux phase compensation stays inside CZ.
"""

from __future__ import annotations

from typing import Callable

from calibration_utils.two_qubit_rb.packing import SingleQubitBasis, validate_phase_folded_opcode

IDLE_SLOT = 5
N_SLOTS = 6

SLOT_NAMES: dict[str, tuple[str, ...]] = {
    "XY": ("X90", "X180", "Y90", "Y180", "-Y90"),
    "XZ": ("X90", "X180", "Z90", "Z180", "Z270"),
}
TWO_QUBIT_LABELS: dict[int, str] = {36: "CZ gate", 37: "Idle_2q (Wait(4) both qubits)"}


def _layer_label(control_slot: int, target_slot: int, names: tuple[str, ...]) -> str:
    parts = []
    if control_slot != IDLE_SLOT:
        parts.append(f"{names[control_slot]}(control)")
    if target_slot != IDLE_SLOT:
        parts.append(f"{names[target_slot]}(target)")
    return " + ".join(parts) or "Idle (both qubits)"


def gate_mapping(single_qubit_basis: SingleQubitBasis) -> dict[int, str]:
    """Return the opcode-to-label table (0–37) for one single-qubit basis."""
    names = SLOT_NAMES[single_qubit_basis]
    table = {
        control_slot * N_SLOTS + target_slot: _layer_label(control_slot, target_slot, names)
        for control_slot in range(N_SLOTS)
        for target_slot in range(N_SLOTS)
    }
    table.update(TWO_QUBIT_LABELS)
    return table


def layer_label(opcode: int, single_qubit_basis: SingleQubitBasis) -> str:
    """Return the human-readable label for one layer opcode."""
    return gate_mapping(single_qubit_basis).get(opcode, f"Unknown opcode {opcode}")


def format_circuit(
    circuit_as_ints: list[int],
    single_qubit_basis: SingleQubitBasis,
    *,
    include_index: bool = True,
) -> str:
    """Format an encoded RB circuit as an explicit layer-by-layer string."""
    table = gate_mapping(single_qubit_basis)
    lines = []
    for idx, opcode in enumerate(circuit_as_ints):
        prefix = f"{idx:4d}: " if include_index else ""
        label = table.get(opcode, f"Unknown opcode {opcode}")
        lines.append(f"{prefix}[{opcode:2d}] {label}")
    return "\n".join(lines)


def print_circuit(
    circuit_as_ints: list[int],
    single_qubit_basis: SingleQubitBasis,
    *,
    header: str | None = None,
    log_callable: Callable[[str], None] = print,
) -> None:
    """Print an encoded RB circuit with explicit per-layer opcode labels."""
    if header:
        log_callable(header)
    log_callable(format_circuit(circuit_as_ints, single_qubit_basis))


# Phase-folded alphabet: opcode = 7 * control_slot + target_slot over PHASE_FOLDED_SLOTS, and 49 = CZ.
# Slot 0 (I) plays nothing on its qubit. Opcode 0 = (I, I) is a deliberate timed idle, not a mathematical identity.
PHASE_FOLDED_SLOTS = ("I", "X90", "Y90", "-X90", "-Y90", "X180", "Y180")
N_PHASE_FOLDED_SLOTS = 7
CZ_OPCODE = 49
PHASE_FOLDED_CZ_EVENT = "CZ"
PHASE_FOLDED_QUA_PULSES: dict[str, str] = {
    "X90": "x90",
    "Y90": "y90",
    "-X90": "-x90",
    "-Y90": "-y90",
    "X180": "x180",
    "Y180": "y180",
}
_PHASE_FOLDED_IDLE_LABEL = "Timed idle_2q (wait(4) both qubits)"
_PHASE_FOLDED_CZ_LABEL = "CZ gate"


def _phase_folded_pair_label(control_slot: int, target_slot: int) -> str:
    if control_slot == 0 and target_slot == 0:
        return _PHASE_FOLDED_IDLE_LABEL
    parts = []
    if control_slot:
        parts.append(f"{PHASE_FOLDED_SLOTS[control_slot]}(control)")
    if target_slot:
        parts.append(f"{PHASE_FOLDED_SLOTS[target_slot]}(target)")
    return " + ".join(parts)


def phase_folded_gate_mapping() -> dict[int, str]:
    """Return the opcode-to-label table (0-49) for the phase-folded pair alphabet and CZ."""
    table = {opcode: _phase_folded_pair_label(*divmod(opcode, N_PHASE_FOLDED_SLOTS)) for opcode in range(CZ_OPCODE)}
    table[CZ_OPCODE] = _PHASE_FOLDED_CZ_LABEL
    return table


def phase_folded_layer_label(opcode: int) -> str:
    """Return the human-readable label for one phase-folded opcode (0-49)."""
    return phase_folded_gate_mapping()[validate_phase_folded_opcode(opcode)]


def _phase_folded_slot_index(label: str) -> int:
    if label not in PHASE_FOLDED_SLOTS:
        raise ValueError(f"Unknown phase-folded slot {label!r}; expected one of {PHASE_FOLDED_SLOTS}.")
    return PHASE_FOLDED_SLOTS.index(label)


def encode_phase_folded_event(event: str | tuple[str, str]) -> int:
    """Return the opcode for ``"CZ"`` or a ``(control_slot, target_slot)`` pair of slot labels."""
    if event == PHASE_FOLDED_CZ_EVENT:
        return CZ_OPCODE
    if not isinstance(event, tuple) or len(event) != 2:
        raise ValueError(f"Phase-folded event must be 'CZ' or a (control, target) tuple, got {event!r}.")
    control, target = event
    return N_PHASE_FOLDED_SLOTS * _phase_folded_slot_index(control) + _phase_folded_slot_index(target)


def decode_phase_folded_opcode(opcode: int) -> str | tuple[str, str]:
    """Return ``"CZ"`` for opcode 49, otherwise the ``(control_slot, target_slot)`` slot labels."""
    value = validate_phase_folded_opcode(opcode)
    if value == CZ_OPCODE:
        return PHASE_FOLDED_CZ_EVENT
    control_slot, target_slot = divmod(value, N_PHASE_FOLDED_SLOTS)
    return PHASE_FOLDED_SLOTS[control_slot], PHASE_FOLDED_SLOTS[target_slot]

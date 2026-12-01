"""Phase-folded opcode table for two-qubit RB: the single gate alphabet of the 37a / 37b QUA dispatch and its labels.

Opcodes are ``7 * control_slot + target_slot`` over :data:`PHASE_FOLDED_SLOTS` for 0-48, and 49 is CZ. Opcode 0 is the
deliberate timed idle (``wait(4)`` on both qubits), not a mathematical identity. Readout is not part of this table.
"""

from __future__ import annotations

from typing import Callable

from calibration_utils.two_qubit_rb.packing import validate_phase_folded_opcode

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


def format_circuit(circuit_as_ints: list[int], *, include_index: bool = True) -> str:
    """Format an encoded RB circuit as an explicit layer-by-layer string."""
    table = phase_folded_gate_mapping()
    lines = []
    for idx, opcode in enumerate(circuit_as_ints):
        prefix = f"{idx:4d}: " if include_index else ""
        label = table.get(opcode, f"Unknown opcode {opcode}")
        lines.append(f"{prefix}[{opcode:2d}] {label}")
    return "\n".join(lines)


def print_circuit(
    circuit_as_ints: list[int],
    *,
    header: str | None = None,
    log_callable: Callable[[str], None] = print,
) -> None:
    """Print an encoded RB circuit with explicit per-layer opcode labels."""
    if header:
        log_callable(header)
    log_callable(format_circuit(circuit_as_ints))

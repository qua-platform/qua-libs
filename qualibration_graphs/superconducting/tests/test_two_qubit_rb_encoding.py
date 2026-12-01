"""Encoding checks for the phase-folded two-qubit RB alphabet (7x7 slot pairs plus CZ, opcodes 0-49).

Covers the shared opcode table and the deleted 0-37 surface, length-delimited packing and split-depth chunks, the XY
preflight, the packet-to-unitary check (declared and forced multi-chunk streams), and the QUA that
``play_phase_folded_gate`` traces for all 50 cases. Readout is never generated inside the switch, and the declared and streamed programs
share one initial reset.
"""

from __future__ import annotations

import re
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qm import generate_qua_script
from qm.qua import align, assign, declare, play, program, wait

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration_utils.two_qubit_rb as two_qubit_rb  # noqa: E402
import calibration_utils.two_qubit_rb.circuit_utils as circuit_utils  # noqa: E402
import calibration_utils.two_qubit_rb.gate_mapping as gate_mapping  # noqa: E402
import calibration_utils.two_qubit_rb.qua_utils as qua_utils  # noqa: E402
import calibration_utils.two_qubit_rb.reporting as reporting  # noqa: E402
from calibration_utils.two_qubit_rb.circuit_utils import lower_xz_circuit_to_opcodes  # noqa: E402
from calibration_utils.two_qubit_rb.gate_mapping import (  # noqa: E402
    CZ_OPCODE,
    N_PHASE_FOLDED_SLOTS,
    PHASE_FOLDED_QUA_PULSES,
    PHASE_FOLDED_SLOTS,
    decode_phase_folded_opcode,
    encode_phase_folded_event,
    format_circuit,
    phase_folded_gate_mapping,
    phase_folded_layer_label,
    print_circuit,
)
from calibration_utils.two_qubit_rb.rb_utils import InterleavedRB, StandardRB  # noqa: E402
from calibration_utils.two_qubit_rb.packing import (  # noqa: E402
    PHASE_FOLDED_MAX_OPCODE,
    PHASE_FOLDED_MIN_OPCODE,
    PHASE_FOLDED_PAD_VALUE,
    CircuitPackingError,
    build_phase_folded_depth_chunks,
    circuit_gate_ranges,
    flatten_phase_folded_chunks,
    pack_phase_folded_circuits,
    packed_packet_words,
    science_readout_count,
    unpack_phase_folded_packet,
    validate_chunk_capacity,
    validate_phase_folded_circuit,
    validate_phase_folded_circuit_list,
    validate_phase_folded_opcode,
)

FROZEN_SLOTS = ("I", "X90", "Y90", "-X90", "-Y90", "X180", "Y180")
FROZEN_PULSES = {"X90": "x90", "Y90": "y90", "-X90": "-x90", "-Y90": "-y90", "X180": "x180", "Y180": "y180"}
XY_OPERATIONS = ("x90", "y90", "-x90", "-y90", "x180", "y180")
TIMED_IDLE_LABEL = "Timed idle_2q (wait(4) both qubits)"


# ----------------------------------------------------------------------------- opcode table


def test_frozen_interface_constants():
    assert PHASE_FOLDED_SLOTS == FROZEN_SLOTS
    assert N_PHASE_FOLDED_SLOTS == 7
    assert CZ_OPCODE == 49
    assert PHASE_FOLDED_QUA_PULSES == FROZEN_PULSES
    assert (PHASE_FOLDED_MIN_OPCODE, PHASE_FOLDED_MAX_OPCODE, PHASE_FOLDED_PAD_VALUE) == (0, 49, 0)
    assert CZ_OPCODE == PHASE_FOLDED_MAX_OPCODE == N_PHASE_FOLDED_SLOTS**2
    assert qua_utils.PHASE_FOLDED_INPUT_STREAM_PAD_VALUE == PHASE_FOLDED_PAD_VALUE
    assert qua_utils.PHASE_FOLDED_XY_OPERATIONS == XY_OPERATIONS


@pytest.mark.parametrize("opcode", range(50))
def test_every_opcode_round_trips_through_its_event(opcode):
    event = decode_phase_folded_opcode(opcode)
    assert encode_phase_folded_event(event) == opcode


def test_pair_events_follow_seven_times_control_plus_target():
    for control, target in product(FROZEN_SLOTS, FROZEN_SLOTS):
        opcode = encode_phase_folded_event((control, target))
        assert opcode == 7 * FROZEN_SLOTS.index(control) + FROZEN_SLOTS.index(target)
        assert decode_phase_folded_opcode(opcode) == (control, target)
    assert encode_phase_folded_event("CZ") == 49
    assert decode_phase_folded_opcode(49) == "CZ"


@pytest.mark.parametrize(
    "opcode, event, label",
    [
        (0, ("I", "I"), TIMED_IDLE_LABEL),
        (1, ("I", "X90"), "X90(target)"),
        (3, ("I", "-X90"), "-X90(target)"),
        (7, ("X90", "I"), "X90(control)"),
        (21, ("-X90", "I"), "-X90(control)"),
        (38, ("X180", "-X90"), "X180(control) + -X90(target)"),
        (48, ("Y180", "Y180"), "Y180(control) + Y180(target)"),
        (49, "CZ", "CZ gate"),
    ],
)
def test_named_opcodes_round_trip_and_label(opcode, event, label):
    assert encode_phase_folded_event(event) == opcode
    assert decode_phase_folded_opcode(opcode) == event
    assert phase_folded_layer_label(opcode) == label


def test_minus_x90_maps_to_qua_pulse_and_packs_to_its_opcodes():
    assert PHASE_FOLDED_QUA_PULSES["-X90"] == "-x90"
    assert PHASE_FOLDED_QUA_PULSES["-Y90"] == "-y90"
    assert encode_phase_folded_event(("I", "-X90")) == 3
    assert encode_phase_folded_event(("-X90", "I")) == 21
    assert encode_phase_folded_event(("-X90", "-X90")) == 24


def test_label_table_covers_each_opcode_once():
    table = phase_folded_gate_mapping()
    assert sorted(table) == list(range(50))
    assert len(set(table.values())) == 50
    assert table[0] == TIMED_IDLE_LABEL


def test_one_sided_layers_are_not_timed_idles():
    for slot in FROZEN_SLOTS[1:]:
        assert encode_phase_folded_event(("I", slot)) != 0
        assert encode_phase_folded_event((slot, "I")) != 0
        assert "Idle" not in phase_folded_layer_label(encode_phase_folded_event(("I", slot)))
    assert encode_phase_folded_event(("I", "I")) == 0


@pytest.mark.parametrize(
    "event",
    [("X45", "I"), ("I", "cz"), ("X90", None), ("X90",), "cz", 5, ["X90", "I"]],
)
def test_encode_rejects_unknown_or_malformed_events(event):
    with pytest.raises(ValueError):
        encode_phase_folded_event(event)


# ----------------------------------------------------------------------------- opcode validation


@pytest.mark.parametrize("opcode", [0, 38, 48, 49])
def test_valid_opcodes_are_accepted_including_38(opcode):
    assert validate_phase_folded_opcode(opcode) == opcode


@pytest.mark.parametrize("opcode", [-1, 50, 3.0, True, False, "5", None])
def test_illegal_opcodes_are_rejected_everywhere(opcode):
    with pytest.raises(CircuitPackingError):
        validate_phase_folded_opcode(opcode)
    with pytest.raises(CircuitPackingError):
        decode_phase_folded_opcode(opcode)
    with pytest.raises(CircuitPackingError):
        pack_phase_folded_circuits([[opcode]])


# ----------------------------------------------------------------------------- packing


def test_all_fifty_opcodes_pack_and_unpack_in_one_packet():
    circuits = [[opcode] for opcode in range(50)]
    packet = pack_phase_folded_circuits(circuits)
    assert packet == [50] + [word for opcode in range(50) for word in (1, opcode)]
    assert unpack_phase_folded_packet(packet) == circuits
    assert science_readout_count(circuits) == 50


def test_opcode_38_is_a_gate_and_a_length_header():
    assert pack_phase_folded_circuits([[38]]) == [1, 1, 38]
    assert unpack_phase_folded_packet([1, 1, 38]) == [[38]]
    circuit = [k % 50 for k in range(38)]
    packet = pack_phase_folded_circuits([circuit])
    assert packet[:2] == [1, 38]
    assert unpack_phase_folded_packet(packet) == [circuit]


def test_empty_and_consecutive_empty_circuits_round_trip():
    assert pack_phase_folded_circuits([]) == [0]
    assert unpack_phase_folded_packet([0]) == []
    circuits = [[], [], [49], [], []]
    packet = pack_phase_folded_circuits(circuits)
    assert packet == [5, 0, 0, 1, 49, 0, 0]
    assert circuit_gate_ranges(packet) == [(2, 2), (3, 3), (4, 5), (6, 6), (7, 7)]
    assert unpack_phase_folded_packet(packet) == circuits
    assert science_readout_count(circuits) == 5


def test_depth_major_count_and_circuit_type_are_checked():
    with pytest.raises(CircuitPackingError, match="expected 2 x 2 = 4"):
        validate_phase_folded_circuit_list([[1], [2], [3]], circuit_depths=[0, 4], num_circuits_per_depth=2)
    with pytest.raises(CircuitPackingError, match="Provide both"):
        validate_phase_folded_circuit_list([[1]], circuit_depths=[0])
    with pytest.raises(CircuitPackingError, match="must be a list"):
        validate_phase_folded_circuit(7)


def test_gate_error_carries_depth_and_sequence_context():
    with pytest.raises(CircuitPackingError, match="depth=3, sequence_index=1") as exc:
        validate_phase_folded_circuit_list([[1], [50]], circuit_depths=[3], num_circuits_per_depth=2)
    assert "gate_index=0" in str(exc.value)


@pytest.mark.parametrize(
    "packet, match",
    [
        ([], "missing circuit-count"),
        ([1, 3, 0], "overrun"),
        ([2, 0], "overrun"),
        ([1, -1], ">= 0"),
        ([1, 0, 7], "unused word"),
        ([1, 0, 50], "unused word"),
    ],
)
def test_malformed_or_holed_packets_are_rejected(packet, match):
    with pytest.raises(CircuitPackingError, match=match):
        unpack_phase_folded_packet(packet)


def test_trailing_words_must_all_be_the_pad_value():
    assert unpack_phase_folded_packet([1, 0, 0, 0], allow_padding=True) == [[]]
    with pytest.raises(CircuitPackingError, match="expected pad_value"):
        unpack_phase_folded_packet([1, 0, 7], allow_padding=True)


def test_validate_chunk_capacity_rejects_too_small_budget():
    with pytest.raises(CircuitPackingError, match="cannot hold"):
        validate_chunk_capacity(1)


def test_oversized_circuit_is_rejected_with_depth_and_sequence_context():
    with pytest.raises(CircuitPackingError, match="sequence_index=1") as exc:
        build_phase_folded_depth_chunks([[1], [2] * 20], [7], 2, max_chunk_ints=6)
    assert "depth=7" in str(exc.value)


# ----------------------------------------------------------------------------- chunks and split depths


def test_split_chunks_are_padded_with_zero_after_the_last_circuit():
    circuits = [[38, 49, 0, 1, 2], [3], [4]]
    capacity = packed_packet_words(circuits[:1])
    chunks, declared = build_phase_folded_depth_chunks(circuits, [0], 3, max_chunk_ints=capacity)
    assert [len(packet) for packet in chunks[0]] == [7, 5]
    assert declared == 7
    padded = flatten_phase_folded_chunks(chunks, declared)
    assert padded[1] == [2, 1, 3, 1, 4, 0, 0]
    for packet in padded:
        last_stop = circuit_gate_ranges(packet)[-1][1]
        assert all(word == PHASE_FOLDED_PAD_VALUE for word in packet[last_stop:])
    assert [c for packet in padded for c in unpack_phase_folded_packet(packet, allow_padding=True)] == circuits


def test_uneven_chunks_round_trip_across_split_depths():
    depths = [0, 4, 8]
    n_per = 4
    circuits = [
        [],
        [38],
        list(range(10)),
        [49],
        [13] * 7,
        [],
        [38, 49],
        [1],
        [2, 3, 4],
        [5],
        [],
        [6, 7, 8, 9, 10, 11],
    ]
    capacity = 12
    chunks, declared = build_phase_folded_depth_chunks(circuits, depths, n_per, max_chunk_ints=capacity)

    # packed words = 1 + sum(1 + len(circuit)); greedy fill never crosses a depth or splits a circuit.
    sizes = [[len(packet) for packet in depth_chunks] for depth_chunks in chunks]
    assert sizes == [[4, 12, 3], [10, 6], [8, 8]]
    assert declared == 12
    assert all(size <= capacity for depth_sizes in sizes for size in depth_sizes)

    for depth_idx, depth_chunks in enumerate(chunks):
        recovered = [c for packet in depth_chunks for c in unpack_phase_folded_packet(packet)]
        assert recovered == circuits[depth_idx * n_per : (depth_idx + 1) * n_per]

    padded = flatten_phase_folded_chunks(chunks, declared)
    assert len(padded) == sum(len(depth_chunks) for depth_chunks in chunks)
    assert all(len(packet) == declared for packet in padded)
    recovered_all = [c for packet in padded for c in unpack_phase_folded_packet(packet, allow_padding=True)]
    assert recovered_all == circuits
    assert science_readout_count(recovered_all) == len(circuits)


def test_chunks_never_split_a_circuit_or_cross_a_depth():
    circuits = [[1, 2, 3], [4, 5, 6], [7], [8, 9]]
    chunks, _ = build_phase_folded_depth_chunks(circuits, [1, 2], 2, max_chunk_ints=packed_packet_words(circuits[:1]))
    assert [unpack_phase_folded_packet(p) for p in chunks[0]] == [[circuits[0]], [circuits[1]]]
    assert [unpack_phase_folded_packet(p) for p in chunks[1]] == [[circuits[2]], [circuits[3]]]


# ----------------------------------------------------------------------------- XY preflight


def _calibrated_qubit(name, missing=()):
    operations = {op: SimpleNamespace(length=48) for op in XY_OPERATIONS if op not in missing}
    return SimpleNamespace(name=name, xy=SimpleNamespace(name=f"{name}.xy", operations=operations))


def _xy_pair(control_missing=(), target_missing=()):
    return SimpleNamespace(
        name="qA2-qA1",
        qubit_control=_calibrated_qubit("qA2", control_missing),
        qubit_target=_calibrated_qubit("qA1", target_missing),
    )


def test_preflight_accepts_all_six_operations_on_both_qubits():
    qua_utils.preflight_xy_operations({"qA2-qA1": _xy_pair()})
    qua_utils.preflight_xy_operations([_xy_pair()])


def test_preflight_catches_missing_minus_x90_on_either_qubit():
    with pytest.raises(qua_utils.XYOperationsUnavailable, match="'-x90'") as exc:
        qua_utils.preflight_xy_operations({"qA2-qA1": _xy_pair(control_missing=("-x90",))})
    assert "control xy" in str(exc.value)
    with pytest.raises(qua_utils.XYOperationsUnavailable, match="'-x90'") as exc:
        qua_utils.preflight_xy_operations([_xy_pair(target_missing=("-x90",))])
    assert "target xy" in str(exc.value)


@pytest.mark.parametrize("missing", XY_OPERATIONS)
@pytest.mark.parametrize("role", ["control", "target"])
def test_preflight_names_each_missing_operation_and_role(missing, role):
    kwargs = {f"{role}_missing": (missing,)}
    with pytest.raises(qua_utils.XYOperationsUnavailable, match=re.escape(f"'{missing}'")) as exc:
        qua_utils.preflight_xy_operations({"qA2-qA1": _xy_pair(**kwargs)})
    assert f"{role} xy" in str(exc.value)


# ----------------------------------------------------------------------------- generated QUA


class _Xy:
    def __init__(self, name):
        self.name = name

    def play(self, pulse):
        play(pulse, self.name)

    def wait(self, duration):
        wait(duration, self.name)


class _Qubit:
    def __init__(self, name):
        self.name = name
        self.z_name = f"{name}.z"
        self.xy = _Xy(f"{name}.xy")

    def wait(self, duration):  # mirrors Transmon.wait: every channel of the qubit
        wait(duration, self.xy.name, self.z_name)


class _CZMacro:
    def apply(self, align_elements=True):
        if align_elements:
            align("qA2.xy", "qA1.xy")
        play("cz_unipolar", "qA2-qA1.zz")


class _LegacyCZMacro:
    def apply(self, **kwargs):
        play("cz_unipolar", "qA2-qA1.zz")


def _traced_pair(macro=None):
    return {
        "qA2-qA1": SimpleNamespace(
            name="qA2-qA1",
            qubit_control=_Qubit("qA2"),
            qubit_target=_Qubit("qA1"),
            macros={"cz_unipolar": macro or _CZMacro()},
        )
    }


def _trace_script() -> str:
    with program() as prog:
        gate = declare(int)
        qua_utils.play_phase_folded_gate(gate, _traced_pair())
    return generate_qua_script(prog)


def _parse_cases(script: str) -> dict[int, list[str]]:
    body = script.split("with program() as prog:", 1)[1].split("####", 1)[0]
    case_header = re.compile(r"^\s*with (?:if_|elif_)\(\(v\d+==(\d+)\)")
    cases: dict[int, list[str]] = {}
    current = None
    for line in body.splitlines():
        header = case_header.match(line)
        if header:
            current = int(header.group(1))
            cases[current] = []
        elif current is not None and line.strip():
            cases[current].append(line.strip())
    return cases


def _expected_case(opcode: int) -> list[str]:
    if opcode == 0:
        return ["wait(4, 'qA2.xy', 'qA2.z')", "wait(4, 'qA1.xy', 'qA1.z')"]
    if opcode == CZ_OPCODE:
        return ["play('cz_unipolar', 'qA2-qA1.zz')", "wait(4, 'qA2.xy')", "wait(4, 'qA1.xy')"]
    control, target = (PHASE_FOLDED_SLOTS[slot] for slot in divmod(opcode, N_PHASE_FOLDED_SLOTS))
    lines = []
    if control != "I":
        lines.append(f"play('{FROZEN_PULSES[control]}', 'qA2.xy')")
    if target != "I":
        lines.append(f"play('{FROZEN_PULSES[target]}', 'qA1.xy')")
    return lines


@pytest.fixture(scope="module")
def traced_script():
    return _trace_script()


@pytest.fixture(scope="module")
def traced_cases(traced_script):
    return _parse_cases(traced_script)


def test_switch_is_unsafe_and_has_exactly_fifty_ordered_cases(traced_script, traced_cases):
    assert "unsafe=True" in traced_script
    assert list(traced_cases) == list(range(50))


@pytest.mark.parametrize("opcode", range(50))
def test_each_case_traces_the_expected_qua(traced_cases, opcode):
    assert traced_cases[opcode] == _expected_case(opcode)


def test_named_cases_play_the_expected_calibrated_pulses(traced_cases):
    assert traced_cases[1] == ["play('x90', 'qA1.xy')"]
    assert traced_cases[7] == ["play('x90', 'qA2.xy')"]
    assert traced_cases[3] == ["play('-x90', 'qA1.xy')"]
    assert traced_cases[21] == ["play('-x90', 'qA2.xy')"]
    assert traced_cases[38] == ["play('x180', 'qA2.xy')", "play('-x90', 'qA1.xy')"]


def test_timed_idle_waits_on_both_qubits_and_plays_nothing(traced_cases):
    assert traced_cases[0] == ["wait(4, 'qA2.xy', 'qA2.z')", "wait(4, 'qA1.xy', 'qA1.z')"]


def test_cz_case_has_no_explicit_align_and_occupies_both_xy(traced_cases):
    assert traced_cases[CZ_OPCODE] == [
        "play('cz_unipolar', 'qA2-qA1.zz')",
        "wait(4, 'qA2.xy')",
        "wait(4, 'qA1.xy')",
    ]


def test_no_readout_reset_or_align_inside_the_switch(traced_cases):
    for opcode, lines in traced_cases.items():
        for line in lines:
            assert line.startswith(("play(", "wait(")), (opcode, line)


def test_play_phase_folded_gate_refuses_cz_macro_that_swallows_align_kwarg():
    with program():
        gate = declare(int)
        with pytest.raises(qua_utils.CzAlignElementsUnavailable):
            qua_utils.play_phase_folded_gate(gate, _traced_pair(macro=_LegacyCZMacro()))


# ----------------------------------------------------------------------------- legacy 0-37 surface and printing


@pytest.mark.parametrize(
    "module, name",
    [
        (gate_mapping, "IDLE_SLOT"),
        (gate_mapping, "N_SLOTS"),
        (gate_mapping, "SLOT_NAMES"),
        (gate_mapping, "TWO_QUBIT_LABELS"),
        (gate_mapping, "_layer_label"),
        (gate_mapping, "gate_mapping"),
        (gate_mapping, "layer_label"),
        (circuit_utils, "SINGLE_QUBIT_GATE_MAPS"),
        (circuit_utils, "TWO_QUBIT_GATE_MAP"),
        (circuit_utils, "VIRTUAL_1Q_GATE_NAMES"),
        (circuit_utils, "IDLE_QUBIT_GATE"),
        (circuit_utils, "EMPTY_LAYER"),
        (circuit_utils, "get_gate_name"),
        (circuit_utils, "get_layer_integer"),
        (circuit_utils, "circuit_to_layer_ints"),
        (circuit_utils, "summarize_transpiled_depth"),
        (reporting, "leakage_reference_entry"),
    ],
)
def test_legacy_zero_to_37_surface_is_deleted(module, name):
    assert not hasattr(module, name)


def test_package_exports_drop_the_legacy_names():
    assert {"fold_xz_circuit", "lower_xz_circuit_to_opcodes"} <= set(two_qubit_rb.__all__)
    legacy = {"circuit_to_layer_ints", "summarize_transpiled_depth", "leakage_reference_entry"}
    assert not legacy & set(two_qubit_rb.__all__)


def test_format_and_print_label_opcodes_from_the_phase_folded_table():
    assert format_circuit([0, 7, 49], include_index=False) == (
        "[ 0] Timed idle_2q (wait(4) both qubits)\n[ 7] X90(control)\n[49] CZ gate"
    )
    assert format_circuit([38]) == "   0: [38] X180(control) + -X90(target)"
    lines: list[str] = []
    print_circuit([49], header="circuit", log_callable=lines.append)
    assert lines == ["circuit", "   0: [49] CZ gate"]


# ----------------------------------------------------------------------------- packet-to-unitary, end to end


def _rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def _ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(theta: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])


PULSE_UNITARY = {
    "I": np.eye(2, dtype=complex),
    "X90": _rx(np.pi / 2),
    "Y90": _ry(np.pi / 2),
    "-X90": _rx(-np.pi / 2),
    "-Y90": _ry(-np.pi / 2),
    "X180": _rx(np.pi),
    "Y180": _ry(np.pi),
}
FRAME_UNITARY = [_rz(k * np.pi / 2) for k in range(4)]
CZ_UNITARY = np.diag([1, 1, 1, -1]).astype(complex)


def _same_up_to_phase(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(abs(abs(np.trace(a.conj().T @ b)) - a.shape[0]) < 1e-9)


def _emitted_unitary(opcodes: list[int]) -> np.ndarray:
    """Multiply the emitted pulses and CZs in time order. Wire 0 (control) is the least significant Kronecker factor."""
    unitary = np.eye(4, dtype=complex)
    for opcode in opcodes:
        if opcode == CZ_OPCODE:
            step = CZ_UNITARY
        else:
            control, target = divmod(opcode, N_PHASE_FOLDED_SLOTS)
            step = np.kron(PULSE_UNITARY[PHASE_FOLDED_SLOTS[target]], PULSE_UNITARY[PHASE_FOLDED_SLOTS[control]])
        unitary = step @ unitary
    return unitary


def _qua_dispatch_circuits(packet: list[int]) -> list[list[int]]:
    """Walk one packet as the QUA dispatch does: ``n_in_chunk``, then length and gate range per circuit. Pads are unread."""
    circuits = []
    cursor = 1
    for _ in range(packet[0]):
        length = packet[cursor]
        circuit_start = cursor + 1
        circuit_stop = circuit_start + length
        circuits.append(list(packet[circuit_start:circuit_stop]))
        cursor = circuit_stop
    return circuits


@pytest.mark.parametrize("family", ["standard", "interleaved"])
@pytest.mark.parametrize("pad_value", [PHASE_FOLDED_PAD_VALUE, CZ_OPCODE], ids=["zero-pad", "cz-pad"])
def test_declared_and_forced_multichunk_packets_reconstruct_identity_recovery(family, pad_value):
    depths, n_per = [0, 1, 3, 8], 4
    if family == "standard":
        rb = StandardRB(depths, n_per, seed=596, show_progress=False)
    else:
        rb = InterleavedRB("cz", depths, n_per, seed=596, show_progress=False)
    lowered = [lower_xz_circuit_to_opcodes(qc) for depth in depths for qc in rb.transpiled_circuits[depth]]
    opcodes = [ops for ops, _ in lowered]
    frames = [frame for _, frame in lowered]

    declared = pack_phase_folded_circuits(opcodes)
    capacity = max(packed_packet_words([circuit]) for circuit in opcodes)  # smallest legal chunk: forces many chunks
    chunks, declared_size = build_phase_folded_depth_chunks(opcodes, depths, n_per, max_chunk_ints=capacity)
    assert sum(len(depth_chunks) for depth_chunks in chunks) > len(depths)
    assert any(len(packet) < declared_size for depth_chunks in chunks for packet in depth_chunks)  # pads exercised

    streamed = []
    for packet in flatten_phase_folded_chunks(chunks, declared_size, pad_value=pad_value):
        assert len(packet) == declared_size
        streamed.extend(_qua_dispatch_circuits(packet))

    assert _qua_dispatch_circuits(declared) == opcodes == streamed
    assert science_readout_count(streamed) == len(depths) * n_per
    for circuit, (frame_q0, frame_q1) in zip(streamed, frames, strict=True):
        unitary = _emitted_unitary(circuit)
        assert abs(unitary[0, 0]) ** 2 == pytest.approx(1.0)  # terminal Z frames leave |00> outcomes unchanged
        assert _same_up_to_phase(np.kron(FRAME_UNITARY[frame_q1], FRAME_UNITARY[frame_q0]) @ unitary, np.eye(4))


# ----------------------------------------------------------------------------- generated program: one initial reset

RESET_MARKER = 777


class _RBQubit(_Qubit):
    def __init__(self, name):
        super().__init__(name)
        self.xy.operations = {op: SimpleNamespace(length=48) for op in XY_OPERATIONS}

    def reset(self, reset_type, simulate):
        wait(RESET_MARKER, self.xy.name)

    def readout_state(self, state):
        assign(state, 0)


class _Batches(list):
    def batch(self):
        yield dict(enumerate(self))


def _rb_program_handler(*, use_input_stream: bool) -> qua_utils.QuaProgramHandler:
    pair = SimpleNamespace(
        name="qA2-qA1",
        qubit_control=_RBQubit("qA2"),
        qubit_target=_RBQubit("qA1"),
        macros={"cz_unipolar": _CZMacro()},
    )
    node = SimpleNamespace(
        parameters=SimpleNamespace(
            operation="cz_unipolar",
            num_circuits_per_depth=2,
            max_chunk_ints=15000,
            use_input_stream=use_input_stream,
            verbose_memory_log=False,
            reset_type="active",
            simulate=True,
            measure_leakage=False,
            num_shots=2,
        ),
        namespace={"circuit_depths": [0, 4]},
        machine=SimpleNamespace(initialize_qpu=lambda target: None),
        log=lambda message: None,
    )
    circuits = [[], [7, CZ_OPCODE], [5], [CZ_OPCODE, CZ_OPCODE, 0]]
    return qua_utils.QuaProgramHandler(node, 1, circuits, None, _Batches([pair]))


def _reset_markers(script: str) -> tuple[int, int]:
    """Reset markers ahead of the first loop, and in total."""
    lines = [line.strip() for line in script.splitlines()]
    first_loop = next(i for i, line in enumerate(lines) if line.startswith("with for_("))
    markers = [i for i, line in enumerate(lines) if line.startswith(f"wait({RESET_MARKER},")]
    return sum(i < first_loop for i in markers), len(markers)


@pytest.mark.parametrize("use_input_stream", [False, True], ids=["declared", "streamed"])
def test_declared_and_streamed_programs_reset_once_ahead_of_every_loop(use_input_stream):
    script = generate_qua_script(_rb_program_handler(use_input_stream=use_input_stream).get_qua_program())
    before_loops, total = _reset_markers(script)
    assert before_loops == 2  # one initial reset per qubit, ahead of the first loop, on both paths
    assert total == 4  # plus the reset in readout_save_and_reset, once per qubit per circuit body

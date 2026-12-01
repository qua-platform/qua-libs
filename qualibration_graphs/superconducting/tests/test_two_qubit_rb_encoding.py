"""Encoding checks for the phase-folded two-qubit RB alphabet (7x7 slot pairs plus CZ, opcodes 0-49).

Covers the shared opcode table, length-delimited packing and split-depth chunks, the XY preflight, and the QUA that
``play_phase_folded_gate`` traces for all 50 cases. Readout is never generated inside the switch.
"""

from __future__ import annotations

import re
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
from qm import generate_qua_script
from qm.qua import align, declare, play, program, wait

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration_utils.two_qubit_rb.qua_utils as qua_utils  # noqa: E402
from calibration_utils.two_qubit_rb.gate_mapping import (  # noqa: E402
    CZ_OPCODE,
    N_PHASE_FOLDED_SLOTS,
    PHASE_FOLDED_QUA_PULSES,
    PHASE_FOLDED_SLOTS,
    decode_phase_folded_opcode,
    encode_phase_folded_event,
    phase_folded_gate_mapping,
    phase_folded_layer_label,
)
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

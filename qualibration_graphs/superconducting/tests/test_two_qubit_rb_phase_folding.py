"""Phase-folding compiler checks. Emitted opcodes are decoded with matrices written out in this file. Also covers
seeded randomization (identical Clifford draws, one seed per Clifford) and the calibrated XY pulse and CZ budget."""

from __future__ import annotations

import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RZGate, SXGate, XGate
from qiskit.quantum_info import Clifford, Operator, random_clifford
from qiskit_experiments.library.randomized_benchmarking.clifford_utils import CliffordUtils

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration_utils.two_qubit_rb.rb_utils as rb_utils  # noqa: E402
from calibration_utils.two_qubit_rb.circuit_utils import (  # noqa: E402
    CZ_OPCODE,
    PHASE_FOLDED_SLOTS,
    events_to_opcodes,
    fold_xz_circuit,
    lower_xz_circuit_to_opcodes,
    opcodes_to_events,
)
from calibration_utils.two_qubit_rb.gate_mapping import N_PHASE_FOLDED_SLOTS  # noqa: E402
from calibration_utils.two_qubit_rb.rb_utils import InterleavedRB, StandardRB, lower_transpiled_depth  # noqa: E402

BASIS = ["cz", "rz", "sx", "x"]
SLOTS = ("I", "X90", "Y90", "-X90", "-Y90", "X180", "Y180")
DEPTHS = [0, 1, 2, 3, 5, 8, 16]
N_PER_DEPTH = 6
EXHAUSTIVE_COUNT = 11520


def _rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def _ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(theta: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])


PULSE = {
    "I": np.eye(2, dtype=complex),
    "X90": _rx(np.pi / 2),
    "Y90": _ry(np.pi / 2),
    "-X90": _rx(-np.pi / 2),
    "-Y90": _ry(-np.pi / 2),
    "X180": _rx(np.pi),
    "Y180": _ry(np.pi),
}
FRAME = [_rz(k * np.pi / 2) for k in range(4)]
CZ = np.diag([1, 1, 1, -1]).astype(complex)
# Qiskit puts wire 0 in the right Kronecker factor.
OPCODE_MATRICES = [np.kron(PULSE[target], PULSE[control]) for control, target in product(SLOTS, repeat=2)] + [CZ]
FRAME_PAIRS = list(product(range(4), repeat=2))
FRAME_MATRICES = np.array([np.kron(FRAME[q1], FRAME[q0]) for q0, q1 in FRAME_PAIRS])
FRAME_DIAGONALS = np.diagonal(FRAME_MATRICES, axis1=1, axis2=2).conj()


def _same_up_to_phase(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(abs(abs(np.trace(a.conj().T @ b)) - a.shape[0]) < 1e-9)


def _decode(opcodes: list[int]) -> np.ndarray:
    """Multiply emitted opcodes into a 4x4 unitary. Kron order is (wire 1, wire 0) for Qiskit little-endian."""
    unitary = np.eye(4, dtype=complex)
    for opcode in opcodes:
        unitary = OPCODE_MATRICES[opcode] @ unitary
    return unitary


def _restore(opcodes: list[int], frames: tuple[int, int]) -> np.ndarray:
    return np.kron(FRAME[frames[1]], FRAME[frames[0]]) @ _decode(opcodes)


def _assert_segments(circuit: QuantumCircuit, opcodes: list[int], frames: tuple[int, int]) -> None:
    """Verify the frame and pulse budget at every CZ boundary, including the terminal segment."""
    groups: list[list[int]] = [[]]
    for opcode in opcodes:
        if opcode == CZ_OPCODE:
            groups.append([])
        else:
            groups[-1].append(opcode)

    # Between CZs every source gate acts on only one wire. Qiskit supplies its matrix.
    local = [np.eye(2), np.eye(2)]
    source_segments = []
    blocks = 1
    for instruction in circuit.data:
        gate = instruction.operation
        if gate.name == "cz":
            source_segments.append((np.kron(local[1], local[0]), blocks))
            local = [np.eye(2), np.eye(2)]
            blocks = 1
        elif gate.name == "barrier":
            blocks += 1
        else:
            (qubit,) = instruction.qubits
            wire = circuit.find_bit(qubit).index
            local[wire] = gate.to_matrix() @ local[wire]
    source_segments.append((np.kron(local[1], local[0]), blocks))
    assert len(groups) == len(source_segments), circuit.name

    frame_index = 0
    for segment_index, ((unitary, blocks), group) in enumerate(zip(source_segments, groups, strict=True)):
        residual = unitary @ FRAME_MATRICES[frame_index] @ _decode(group).conj().T
        # A frame F is diagonal: trace(F† R) needs only the diagonal of R.
        overlaps = np.abs(FRAME_DIAGONALS @ np.diag(residual))
        matches = np.flatnonzero(np.abs(overlaps - 4) < 1e-9)
        assert len(matches) == 1, (circuit.name, segment_index)
        frame_index = matches[0]
        assert sum(opcode // 7 != 0 for opcode in group) <= blocks, (circuit.name, segment_index, 0)
        assert sum(opcode % 7 != 0 for opcode in group) <= blocks, (circuit.name, segment_index, 1)
    assert FRAME_PAIRS[frame_index] == frames, circuit.name


def _assert_folds(circuit: QuantumCircuit, source: QuantumCircuit | None = None) -> tuple[list[int], tuple[int, int]]:
    opcodes, frames = lower_xz_circuit_to_opcodes(circuit)
    assert all(0 < opcode <= CZ_OPCODE for opcode in opcodes), circuit.name  # double identity emits no timed idle
    assert opcodes.count(CZ_OPCODE) == circuit.count_ops().get("cz", 0), circuit.name
    expected = circuit if source is None else source
    assert Operator(_restore(opcodes, frames)).equiv(Operator(expected)), circuit.name
    _assert_segments(circuit, opcodes, frames)
    return opcodes, frames


def _clifford_words() -> list[tuple]:
    """Breadth-first search over {sx, x, rz(pi/2)} words; keeps one word per single-qubit Clifford up to phase."""
    generators = [SXGate(), XGate(), RZGate(np.pi / 2)]
    found = [((), np.eye(2, dtype=complex))]
    frontier = list(found)
    while frontier:
        grown = []
        for word, matrix in frontier:
            for gate in generators:
                candidate = gate.to_matrix() @ matrix
                if not any(_same_up_to_phase(candidate, known) for _, known in found):
                    entry = (word + (gate,), candidate)
                    found.append(entry)
                    grown.append(entry)
        frontier = grown
    assert len(found) == 24
    return [word for word, _ in found]


CLIFFORD_WORDS = _clifford_words()


# ------------------------------------------------------------------ frozen interface


def test_frozen_interface_constants():
    assert PHASE_FOLDED_SLOTS == SLOTS
    assert CZ_OPCODE == 49


def test_pair_opcode_table_round_trips_all_events():
    events = [(control, target) for control in SLOTS for target in SLOTS] + ["CZ"]
    opcodes = events_to_opcodes(events)
    assert opcodes == list(range(49)) + [49]
    assert opcodes_to_events(opcodes) == events


def test_pinned_single_pulse_opcodes():
    on_control = QuantumCircuit(2, name="sx_control")
    on_control.sx(0)
    assert fold_xz_circuit(on_control) == ([("X90", "I")], (0, 0))
    assert lower_xz_circuit_to_opcodes(on_control) == ([7], (0, 0))

    on_target = QuantumCircuit(2, name="x_target")
    on_target.x(1)
    assert fold_xz_circuit(on_target) == ([("I", "X180")], (0, 0))
    assert lower_xz_circuit_to_opcodes(on_target) == ([5], (0, 0))


def test_opcode_encoding_rejects_unknown_pulses_and_out_of_range_opcodes():
    with pytest.raises(ValueError, match="unknown pulse pair"):
        events_to_opcodes([("X90", "T")])
    with pytest.raises(ValueError, match="outside"):
        opcodes_to_events([50])


# ------------------------------------------------------------------ local algebra


@pytest.mark.parametrize("wire", [0, 1])
def test_all_local_clifford_frame_combinations(wire):
    for word_index, word in enumerate(CLIFFORD_WORDS):
        for frame in range(4):
            qc = QuantumCircuit(2, name=f"local_{word_index}_{frame}_wire{wire}")
            qc.rz(frame * np.pi / 2, wire)
            qc.barrier()
            for gate in word:
                qc.append(gate, [wire])
            qc.barrier()
            opcodes, frames = _assert_folds(qc)
            assert fold_xz_circuit(qc) == (opcodes_to_events(opcodes), frames), qc.name


def test_isolated_z90_followed_by_phase_sensitive_pulse():
    qc = QuantumCircuit(2, name="z90_then_sx")
    qc.rz(np.pi / 2, 0)
    qc.sx(0)
    _assert_folds(qc)


def test_pure_z90_is_absorbed_into_frame_without_pulse():
    qc = QuantumCircuit(2, name="z90_only")
    qc.rz(np.pi / 2, 0)
    assert fold_xz_circuit(qc) == ([], (1, 0))


def test_opposite_input_frames_on_both_wires():
    qc = QuantumCircuit(2, name="opposite_frames")
    qc.rz(np.pi / 2, 0)
    qc.rz(3 * np.pi / 2, 1)
    qc.barrier()
    qc.sx(0)
    qc.x(1)
    qc.barrier()
    qc.cz(0, 1)
    qc.sx(0)
    qc.sx(1)
    _assert_folds(qc)


@pytest.mark.parametrize("control, target", [(0, 1), (1, 0)])
def test_cz_on_asymmetric_wires(control, target):
    qc = QuantumCircuit(2, name=f"asym_cz_{control}{target}")
    qc.sx(0)
    qc.x(1)
    qc.cz(control, target)
    qc.rz(np.pi / 2, 0)
    qc.sx(1)
    _assert_folds(qc)


def test_consecutive_cz_with_local_gates_between():
    qc = QuantumCircuit(2, name="consecutive_cz")
    qc.cz(0, 1)
    qc.cz(0, 1)
    qc.sx(0)
    qc.cz(0, 1)
    opcodes, _ = _assert_folds(qc)
    assert opcodes.count(CZ_OPCODE) == 3


@pytest.mark.parametrize("seed", [3, 11])
def test_interleaved_cz_next_to_recovery(seed):
    body = QuantumCircuit(2, name=f"interleaved_recovery_{seed}")
    body.compose(random_clifford(2, seed=seed).to_circuit(), inplace=True)
    body.cz(0, 1)
    body.barrier()
    full = body.compose(Clifford(body).adjoint().to_circuit())
    transpiled = transpile(full, basis_gates=BASIS, optimization_level=1, seed_transpiler=596)
    _assert_folds(transpiled)
    assert Operator(transpiled).equiv(Operator(QuantumCircuit(2)))


@pytest.mark.parametrize("seed", range(16))
def test_nonidentity_prefix_sampled_before_inversion(seed):
    prefix = QuantumCircuit(2, name=f"prefix_{seed}")
    for index in range(1 + seed % 3):
        prefix.compose(random_clifford(2, seed=1000 * seed + index).to_circuit(), inplace=True)
    assert not Operator(prefix).equiv(Operator(QuantumCircuit(2)))
    transpiled = transpile(prefix, basis_gates=BASIS, optimization_level=1, seed_transpiler=596)
    _assert_folds(transpiled)


def test_depth_zero_and_empty_circuits_emit_no_pulses():
    rb = StandardRB([0], N_PER_DEPTH, seed=596, show_progress=False)
    for transpiled in rb.transpiled_circuits[0]:
        opcodes, frames = _assert_folds(transpiled)
        assert opcodes == [] and frames == (0, 0)
    empty = QuantumCircuit(2, name="empty")
    assert _assert_folds(empty) == ([], (0, 0))
    barriers_only = QuantumCircuit(2, name="barriers_only")
    barriers_only.barrier()
    assert _assert_folds(barriers_only) == ([], (0, 0))


# ------------------------------------------------------------------ rejection


@pytest.mark.parametrize(
    "build, wire_text",
    [
        (lambda qc: qc.h(1), "wire 1"),
        (lambda qc: qc.ry(np.pi / 2, 0), "wire 0"),
        (lambda qc: qc.y(0), "wire 0"),
        (lambda qc: qc.t(0), "wire 0"),
        (lambda qc: qc.sxdg(1), "wire 1"),
        (lambda qc: qc.cx(0, 1), "wire 0, wire 1"),
    ],
)
def test_rejects_gates_outside_xz_set_with_circuit_and_wire(build, wire_text):
    qc = QuantumCircuit(2, name="reject_gate")
    build(qc)
    with pytest.raises(ValueError, match="unsupported gate") as exc:
        fold_xz_circuit(qc)
    assert "reject_gate" in str(exc.value) and wire_text in str(exc.value)


@pytest.mark.parametrize("wire", [0, 1])
def test_rejects_non_clifford_local_product_with_circuit_and_wire(wire):
    qc = QuantumCircuit(2, name="reject_angle")
    qc.rz(0.3, wire)
    qc.cz(0, 1)
    with pytest.raises(ValueError, match=f"circuit 'reject_angle' wire {wire}: local"):
        fold_xz_circuit(qc)


def test_rejects_non_two_qubit_circuit():
    with pytest.raises(ValueError, match="expected 2 qubits"):
        fold_xz_circuit(QuantumCircuit(3, name="three_wire"))


# ------------------------------------------------------------------ RB sequences


@pytest.mark.parametrize("seed", [596, 17])
def test_seeded_standard_rb_sequences(seed):
    rb = StandardRB(DEPTHS, N_PER_DEPTH, seed=seed, show_progress=False)
    for depth in DEPTHS:
        for source, transpiled in zip(rb.circuits[depth], rb.transpiled_circuits[depth], strict=True):
            _assert_folds(transpiled, source)


@pytest.mark.parametrize("seed", [596, 17])
def test_seeded_interleaved_cz_rb_sequences(seed):
    rb = InterleavedRB("cz", DEPTHS, N_PER_DEPTH, seed=seed, show_progress=False)
    for depth in DEPTHS:
        for source, transpiled in zip(rb.circuits[depth], rb.transpiled_circuits[depth], strict=True):
            _assert_folds(transpiled, source)


def test_exhaustive_two_qubit_cliffords():
    chunk = 512
    for start in range(0, EXHAUSTIVE_COUNT, chunk):
        stop = min(start + chunk, EXHAUSTIVE_COUNT)
        sources = [CliffordUtils.clifford_2_qubit_circuit(index) for index in range(start, stop)]
        transpiled = transpile(
            sources,
            basis_gates=BASIS,
            optimization_level=1,
            seed_transpiler=596,
            num_processes=1,
        )
        for index, (source, circuit) in enumerate(zip(sources, transpiled, strict=True)):
            circuit.name = f"Clifford {start + index}"
            _assert_folds(circuit, source)


# ------------------------------------------------------------------ randomization and pulse budget

BUDGET_DEPTHS = [0, 1, 2, 4, 8, 16]
BUDGET_N_PER_DEPTH = 40
BUDGET_SEED = 596
CALIBRATED_XY_PULSES = {"X90", "Y90", "-X90", "-Y90", "X180", "Y180"}
REAL_RANDOM_CLIFFORD = rb_utils.random_clifford


def _record_random_cliffords(monkeypatch, build):
    """Build one RB object while recording every ``(seed, Clifford)`` that ``rb_utils`` draws, in draw order."""
    drawn = []

    def recording_random_clifford(num_qubits, seed=None):
        clifford = REAL_RANDOM_CLIFFORD(num_qubits, seed)
        drawn.append((seed, clifford))
        return clifford

    monkeypatch.setattr(rb_utils, "random_clifford", recording_random_clifford)
    return build(), drawn


def test_seeded_standard_and_interleaved_draws_and_pulse_budgets(monkeypatch):
    n_random = sum(BUDGET_DEPTHS) * BUDGET_N_PER_DEPTH
    srb, srb_draws = _record_random_cliffords(
        monkeypatch,
        lambda: StandardRB(BUDGET_DEPTHS, BUDGET_N_PER_DEPTH, seed=BUDGET_SEED, show_progress=False),
    )
    irb, irb_draws = _record_random_cliffords(
        monkeypatch,
        lambda: InterleavedRB("cz", BUDGET_DEPTHS, BUDGET_N_PER_DEPTH, seed=BUDGET_SEED, show_progress=False),
    )
    seeds = [seed for seed, _ in srb_draws]
    assert seeds == list(range(BUDGET_SEED, BUDGET_SEED + n_random))  # one consecutive seed per random Clifford
    assert len(set(seeds)) == len(seeds)  # no rolling seed reused across depths or circuits
    assert [seed for seed, _ in irb_draws] == seeds
    assert all(a == b for (_, a), (_, b) in zip(srb_draws, irb_draws, strict=True))
    assert srb.rolling_seed == irb.rolling_seed == BUDGET_SEED + n_random

    n_blocks = (sum(BUDGET_DEPTHS) + len(BUDGET_DEPTHS)) * BUDGET_N_PER_DEPTH  # each circuit: its Cliffords + inverse
    n_interleaved = sum(qc.count_ops().get("cz", 0) for depth in BUDGET_DEPTHS for qc in irb.circuits[depth])
    assert n_interleaved == n_random  # exactly one interleaved CZ per random Clifford

    cz_totals = {}
    for label, rb in (("srb", srb), ("irb", irb)):
        pulses, cz_totals[label] = Counter(), 0
        for depth in BUDGET_DEPTHS:
            lowered, summary = lower_transpiled_depth(depth, rb.transpiled_circuits[depth], log_callable=lambda _: None)
            cz_totals[label] += summary["total_cz_gates"]
            for opcodes in lowered:
                for opcode in opcodes:
                    if opcode != CZ_OPCODE:
                        slots = divmod(opcode, N_PHASE_FOLDED_SLOTS)
                        pulses.update(PHASE_FOLDED_SLOTS[slot] for slot in slots if slot)
        assert CALIBRATED_XY_PULSES <= set(pulses), label  # every calibrated XY pulse is emitted

    assert 1.4 <= cz_totals["srb"] / n_blocks <= 1.6  # ~1.5 CZ per 2Q Clifford, the uniform-Clifford average
    assert 1.4 <= (cz_totals["irb"] - n_interleaved) / n_blocks <= 1.6  # interleaving leaves the decomposition alone
    assert 0.9 <= (cz_totals["irb"] - cz_totals["srb"]) / n_random <= 1.1  # and adds one CZ per random Clifford

"""Offline matrix oracle for PR 596. Run directly, optionally with --exhaustive."""

import argparse
import hashlib
import json
from itertools import permutations, product

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import RXGate, RYGate, RZGate
from qiskit.quantum_info import Operator, Pauli, random_clifford
from qiskit_experiments.library.randomized_benchmarking.clifford_utils import CliffordUtils
from scipy.spatial.transform import Rotation

IDENTITY = np.eye(2)
CZ = np.diag([1, 1, 1, -1])
FRAMES = [RZGate(k * np.pi / 2).to_matrix() for k in range(4)]
PULSES = {"I": IDENTITY}
for axis, rotation in [("X", RXGate), ("Y", RYGate)]:
    for degrees in [90, -90, 180]:
        name = f"{'-' if degrees < 0 else ''}{axis}{abs(degrees)}"
        PULSES[name] = rotation(np.deg2rad(degrees)).to_matrix()


def phase_key(matrix):
    """Flatten real and imaginary parts after removing the first nonzero entry's phase."""
    first = matrix.flat[np.flatnonzero(abs(matrix.ravel()) > 1e-8)[0]]
    normalized = matrix * first.conjugate() / abs(first)
    return tuple(np.rint(np.stack([normalized.real, normalized.imag]) * 1e7).astype(int).ravel())


def folding_table():
    table = {}
    for pulse, rotation in PULSES.items():
        for frame, z in enumerate(FRAMES):
            table.setdefault(phase_key(z @ rotation), (frame, pulse))
    assert len(table) == 24
    return table


def check_local_cliffords(table):
    """Enumerate the 24 proper signed axis permutations independently of the pulse table."""
    paulis = [Pauli(axis).to_matrix() for axis in "XYZ"]
    count = 0
    for axes, signs in product(permutations(range(3)), product((-1, 1), repeat=3)):
        axes_matrix = np.eye(3)[:, axes] * signs
        if np.linalg.det(axes_matrix) < 0:
            continue
        x, y, z, w = Rotation.from_matrix(axes_matrix).as_quat()
        local = w * IDENTITY - 1j * sum(a * p for a, p in zip((x, y, z), paulis))
        for incoming in FRAMES:
            outgoing, pulse = table[phase_key(local @ incoming)]
            assert Operator(FRAMES[outgoing] @ PULSES[pulse]).equiv(Operator(local @ incoming))
            count += 1
    assert count == 96
    return count


def reference_events(circuit, table):
    """Return chronological (q0, q1) pulse pairs or CZ, plus both terminal frames."""
    blocks = [IDENTITY, IDENTITY]
    frames = [0, 0]
    events = []

    def flush():
        pair = []
        for wire in range(2):
            frame, pulse = table[phase_key(blocks[wire] @ FRAMES[frames[wire]])]
            pair.append(pulse)
            frames[wire] = frame
            blocks[wire] = IDENTITY
        if pair != ["I", "I"]:
            events.append(tuple(pair))

    for item in circuit.data:
        gate = item.operation
        if gate.name in ("cz", "barrier"):
            flush()
            if gate.name == "cz":
                events.append("CZ")
        else:
            if gate.name not in ("rz", "sx", "x") or len(item.qubits) != 1:
                raise ValueError(f"Unexpected XZ instruction {gate.name}")
            wire = circuit.find_bit(item.qubits[0]).index
            blocks[wire] = gate.to_matrix() @ blocks[wire]
    flush()
    return events, tuple(frames)


def check_circuit(source, transpiled, table):
    events, frames = reference_events(transpiled, table)
    emitted = np.eye(4)
    for event in events:
        if event == "CZ":
            emitted = CZ @ emitted
        else:
            emitted = np.kron(PULSES[event[1]], PULSES[event[0]]) @ emitted
    restored = np.kron(FRAMES[frames[1]], FRAMES[frames[0]]) @ emitted
    assert Operator(restored).equiv(Operator(source)), source.name
    assert events.count("CZ") == transpiled.count_ops().get("cz", 0), source.name
    return events, frames


def check_batch(sources, table, digest):
    circuits = transpile(
        sources,
        basis_gates=["cz", "rz", "sx", "x"],
        optimization_level=1,
        seed_transpiler=596,
        num_processes=1,
    )
    for source, circuit in zip(sources, circuits, strict=True):
        events, frames = check_circuit(source, circuit, table)
        digest.update(json.dumps([events, frames], separators=(",", ":")).encode() + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive", action="store_true", help="also check every two-qubit Clifford")
    args = parser.parse_args()
    table = folding_table()
    print(f"{check_local_cliffords(table)} local Clifford/frame combinations passed")
    digest = hashlib.sha256()
    check_batch([random_clifford(2, seed=i).to_circuit() for i in range(256)], table, digest)
    print(f"256 seeded two-qubit Cliffords passed, event digest {digest.hexdigest()}")
    if args.exhaustive:
        digest = hashlib.sha256()
        for start in range(0, 11520, 256):
            check_batch([CliffordUtils.clifford_2_qubit_circuit(i) for i in range(start, start + 256)], table, digest)
        print(f"11520 two-qubit Cliffords passed, event digest {digest.hexdigest()}")


if __name__ == "__main__":
    main()

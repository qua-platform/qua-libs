"""Randomized benchmarking circuit generation utilities.

This module provides classes for generating standard and interleaved
randomized benchmarking circuits, transpiled to the single production gate set
``{cz, rz, sx, x}``, and the lowering of each transpiled depth to phase-folded opcodes.
"""

# pylint: disable=duplicate-code,use-implicit-booleaness-not-comparison-to-zero

import copy
from typing import Callable

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.instruction import Instruction
from qiskit.circuit.library import *
from qiskit.quantum_info import Clifford, Operator, random_clifford
from tqdm.auto import tqdm

from calibration_utils.two_qubit_rb.circuit_utils import (
    CZ_OPCODE,
    PHASE_FOLDED_SLOTS,
    log_depth_summary,
    lower_xz_circuit_to_opcodes,
)
from calibration_utils.two_qubit_rb.packing import RB_BASIS_GATES

N_PHASE_FOLDED_SLOTS = len(PHASE_FOLDED_SLOTS)


class RBBase:  # pylint: disable=too-many-instance-attributes
    """Base class for randomized benchmarking circuit generation."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        circuit_lengths: list[int],
        num_circuits_per_length: int,
        num_qubits: int = 2,
        reduce_to_1q_cliffords: bool = False,
        seed: int | None = None,
        show_progress: bool = True,
    ):
        """
        Initialize the RB base class.

        Args:
            circuit_lengths: List of circuit depths (number of Cliffords) to generate.
            num_circuits_per_length: Number of random circuits to generate per depth.
            num_qubits: Number of qubits in the circuits.
            reduce_to_1q_cliffords: Whether to use single-qubit Cliffords for 2-qubit RB.
            seed: Random seed for circuit generation.
            show_progress: Whether to display tqdm progress bars during circuit
                generation and transpilation. Default True.
        """

        self.num_qubits = num_qubits
        self.circuit_lengths = circuit_lengths
        self.num_circuits_per_length = num_circuits_per_length

        self.basis_gates = list(RB_BASIS_GATES)
        self.seed = seed if seed is not None else np.random.randint(0, 1000000)
        self.rolling_seed = copy.deepcopy(self.seed)
        self.reduce_to_1q_cliffords = reduce_to_1q_cliffords
        self.show_progress = show_progress

    def generate_circuits_and_transpile(self, interleaved: bool = False):
        """Generate circuits and transpile them to the production gate set."""
        self.circuits = self.generate_circuits(interleaved)
        items = self.circuits.items()
        if self.show_progress:
            items = tqdm(items, total=len(self.circuits), desc="Transpiling RB circuits", unit="depth")
        self.transpiled_circuits = {l: self.transpile_per_clifford_barriered(circuits) for l, circuits in items}

    def generate_circuits_per_length(
        self,
        length: int,
        interleaved: bool = False,
        progress: "tqdm | None" = None,
    ) -> list[QuantumCircuit]:
        """
        Generate random Clifford circuits for a given length.

        Args:
            length: Number of Cliffords in the circuit.
            interleaved: Whether to interleave a target gate between Cliffords.
            progress: Optional tqdm progress bar. If provided, advances by 1
                per Clifford appended.

        Returns:
            List of generated quantum circuits.
        """

        circuits = []

        for _ in range(self.num_circuits_per_length):
            qc = QuantumCircuit(self.num_qubits)
            clifford_product = Clifford(qc)  # Identity Clifford

            # Apply random Clifford gates
            for _ in range(length):
                if self.reduce_to_1q_cliffords and self.num_qubits == 2:
                    qc_temp = QuantumCircuit(2)
                    cliff = random_clifford(1, self.rolling_seed)
                    self.rolling_seed += 1
                    qc_temp.append(cliff, (0,))
                    cliff = random_clifford(1, self.rolling_seed)
                    self.rolling_seed += 1
                    qc_temp.append(cliff, (1,))
                    cliff = Clifford(qc_temp)
                else:
                    cliff = random_clifford(self.num_qubits, self.rolling_seed)
                    self.rolling_seed += 1

                qc.append(cliff, range(self.num_qubits))

                if interleaved:
                    if not hasattr(self, "target_gate_instruction"):
                        raise AttributeError("The attribute 'target_gate_instruction' is not defined in the class.")

                    qc.append(self.target_gate_instruction, range(self.num_qubits))  # pylint: disable=no-member
                    cliff = Clifford(self.target_gate_instruction) @ cliff  # pylint: disable=no-member

                clifford_product = cliff @ clifford_product  # Update the total Clifford
                if progress is not None:
                    progress.update(1)

            # Append the inverse Clifford
            inverse_clifford = clifford_product.adjoint()
            qc.append(inverse_clifford, range(self.num_qubits))

            circuits.append(qc)

        return circuits

    def generate_circuits(self, interleaved: bool = False) -> dict[int, list[QuantumCircuit]]:
        """
        Generate circuits for all specified lengths.

        Args:
            interleaved: Whether to interleave a target gate.

        Returns:
            Dictionary mapping circuit lengths to lists of circuits.
        """
        # Use total Cliffords across all (depth, circuit_index) pairs as the
        # progress unit so the bar advances smoothly even when individual
        # depths take very different amounts of time.
        total_cliffords = self.num_circuits_per_length * sum(self.circuit_lengths)
        pbar = tqdm(total=total_cliffords, desc="Generating RB Cliffords", unit="cliff") if self.show_progress else None
        try:
            circuits = {}
            for length in self.circuit_lengths:
                circuits_per_len = self.generate_circuits_per_length(length, interleaved, progress=pbar)
                circuits[length] = circuits_per_len
            return circuits
        finally:
            if pbar is not None:
                pbar.close()

    def transpile_per_clifford_barriered(self, circuits: list[QuantumCircuit]) -> list[QuantumCircuit]:
        """Transpile all circuits at one RB depth in a single batched call.

        Inserts a barrier after every original instruction before transpiling,
        so passes like ``Optimize1qGatesDecomposition`` cannot merge 1Q
        rotations across Clifford boundaries. One ``transpile`` call handles all
        ``num_circuits_per_length`` circuits at that depth.

        Barriers remain in the returned circuits. They delimit the logical Cliffords counted in
        :func:`lower_transpiled_depth` and are flush points of the phase-folding lowerer.

        Args:
            circuits: List of circuits at a single depth to transpile.

        Returns:
            List of transpiled circuits, still containing barriers.
        """
        barriered_circuits = []
        for qc in circuits:
            barriered = QuantumCircuit(qc.num_qubits, qc.num_clbits)
            for instruction in qc:
                barriered.append(instruction)
                barriered.barrier()
            barriered_circuits.append(barriered)

        # optimization_level=1: level > 1 can introduce leftover fractional ry
        return list(transpile(barriered_circuits, basis_gates=self.basis_gates, optimization_level=1))


class StandardRB(RBBase):
    """Class for generating standard randomized benchmarking circuits."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        amplification_lengths: list[int],
        num_circuits_per_length: int,
        num_qubits: int = 2,
        reduce_to_1q_cliffords: bool = False,
        seed: int | None = None,
        show_progress: bool = True,
    ):
        """
        Initialize standard RB circuit generator.

        Args:
            amplification_lengths: List of circuit depths to generate.
            num_circuits_per_length: Number of random circuits per depth.
            num_qubits: Number of qubits in the circuits.
            reduce_to_1q_cliffords: Whether to use single-qubit Cliffords.
            seed: Random seed for circuit generation.
            show_progress: Whether to display tqdm progress bars. Default True.
        """

        super().__init__(
            amplification_lengths,
            num_circuits_per_length,
            num_qubits,
            reduce_to_1q_cliffords,
            seed,
            show_progress,
        )

        self.generate_circuits_and_transpile()


class InterleavedRB(RBBase):
    """Class for generating interleaved CZ randomized benchmarking circuits."""

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        target_gate: str,
        amplification_lengths: list[int],
        num_circuits_per_length: int,
        num_qubits: int = 2,
        reduce_to_1q_cliffords: bool = False,
        seed: int | None = None,
        show_progress: bool = True,
    ):
        """
        Initialize interleaved RB circuit generator.

        Args:
            target_gate: The gate to interleave between Cliffords. Only ``"cz"`` is lowered by the phase-folded path.
            amplification_lengths: List of circuit depths to generate.
            num_circuits_per_length: Number of random circuits per depth.
            num_qubits: Number of qubits in the circuits.
            reduce_to_1q_cliffords: Whether to use single-qubit Cliffords.
            seed: Random seed for circuit generation.
            show_progress: Whether to display tqdm progress bars. Default True.
        """

        self.target_gate = target_gate
        self.target_gate_instruction = self.target_gate_to_instruction()

        super().__init__(
            amplification_lengths,
            num_circuits_per_length,
            num_qubits,
            reduce_to_1q_cliffords,
            seed,
            show_progress,
        )

        self.generate_circuits_and_transpile(interleaved=True)

    def target_gate_to_instruction(self) -> Instruction:
        """
        Convert the target gate name to a Qiskit instruction.

        Returns:
            A Qiskit instruction representing the target gate.
        """
        if self.target_gate != "cz":
            raise ValueError(
                f"Target gate {self.target_gate!r} is not lowered by the phase-folded RB path; interleave 'cz'."
            )
        qc = QuantumCircuit(2)
        qc.cz(0, 1)

        instruction = qc.to_instruction()
        instruction.name = self.target_gate
        return instruction


def lower_transpiled_depth(
    depth: int,
    circuits: list[QuantumCircuit],
    *,
    log_callable: Callable[[str], None] = print,
) -> tuple[list[list[int]], dict]:
    """Lower one depth's transpiled circuits to phase-folded opcodes and summarize what the controller emits.

    Logical Clifford counts (for EPC) are the barriers of each transpiled circuit. Physical gate counts come from the
    emitted opcodes: every nonidentity local pulse on each qubit, plus every CZ. Virtual frame changes and timed idles
    (opcode 0) are not counted.

    Returns:
        ``(lowered, summary)`` where ``lowered`` is one opcode list per circuit (depth-major order preserved) and
        ``summary`` holds the keys read by :func:`~calibration_utils.two_qubit_rb.circuit_utils.log_depth_summary`.
    """
    lowered: list[list[int]] = []
    n_cliffords = 0
    n_logical_gates = 0
    n_pulses = 0
    n_cz = 0
    for qc in circuits:
        opcodes, _ = lower_xz_circuit_to_opcodes(qc)
        lowered.append(opcodes)
        n_cliffords += qc.count_ops().get("barrier", 0)
        n_logical_gates += sum(1 for instruction in qc.data if instruction.operation.name != "barrier")
        for opcode in opcodes:
            if opcode == CZ_OPCODE:
                n_cz += 1
            else:
                control_slot, target_slot = divmod(opcode, N_PHASE_FOLDED_SLOTS)
                n_pulses += (control_slot != 0) + (target_slot != 0)

    n_physical = n_pulses + n_cz
    divisor = n_cliffords or 1
    summary = {
        "depth": depth,
        "num_circuits": len(circuits),
        "total_cliffords": n_cliffords,
        "n_total_transpiled_gates": n_logical_gates,
        "n_total_transpiled_physical_gates": n_physical,
        "total_1q_gates": n_pulses,
        "total_cz_gates": n_cz,
        "avg_transpiled_gates_per_clifford": n_logical_gates / divisor if n_cliffords else 0.0,
        "avg_physical_gates_per_clifford": n_physical / divisor if n_cliffords else 0.0,
        "avg_1q_per_clifford": n_pulses / divisor if n_cliffords else 0.0,
        "avg_cz_per_clifford": n_cz / divisor if n_cliffords else 0.0,
    }
    log_depth_summary(summary, log_callable=log_callable)
    return lowered, summary

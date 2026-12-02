"""Host-side tests for two-qubit RB: packing, streams, cache and reference identity, lowering counts, and data identity, including historical v3 / v4 NetCDF records reloaded through the analysis.

No QUA compile here beyond the host preflight and the packed-array sizing. Encoding and traced switch checks live in
``test_two_qubit_rb_encoding.py``; the XZ-to-XY fold itself is covered by ``test_two_qubit_rb_phase_folding.py``.
"""

from __future__ import annotations

import json
import runpy
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import xarray as xr
from qiskit import QuantumCircuit
from qiskit.circuit.library import RZGate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration_utils.two_qubit_rb.qua_utils as qua_utils  # noqa: E402
import calibration_utils.two_qubit_rb.rb_utils as rb_utils  # noqa: E402
from calibration_utils.two_qubit_rb import fit_utils, rb_cache  # noqa: E402
from calibration_utils.two_qubit_rb.analysis import (  # noqa: E402
    RB_EXECUTION_FORMAT_VERSION,
    RBMode,
    carry_execution_format,
    dataset_identity,
    fit_raw_data,
    identity_fields,
    process_raw_dataset,
    stamp_execution_format,
)
from calibration_utils.two_qubit_rb.fit_utils import (  # noqa: E402
    REFERENCE_IDENTITY_SKIPPED_ISSUE,
    fit_irb_pair,
    require_standard_rb_compatible,
)
from calibration_utils.two_qubit_rb.packing import (  # noqa: E402
    CURRENT_IDENTITY,
    HISTORICAL_COMPILERS,
    HISTORICAL_ENCODING_VERSIONS,
    PHASE_FOLDED_PAD_VALUE,
    RB_BASIS_GATES,
    RB_COMPILER,
    RB_ENCODING_VERSION,
    CircuitPackingError,
    build_phase_folded_depth_chunks,
    circuit_gate_ranges,
    describe_identity,
    flatten_phase_folded_chunks,
    pack_phase_folded_circuits,
    packed_packet_words,
    pad_packet,
    science_readout_count,
    stamped_identity,
    unpack_phase_folded_packet,
    validate_chunk_capacity,
    validate_phase_folded_opcode,
)
from calibration_utils.two_qubit_rb.parameters import (  # noqa: E402
    CANONICAL_ANALYSIS_DIMS,
    DECLARED_RAW_DIMS,
    STREAMED_RAW_DIMS,
    NodeSpecificParameters,
    build_sweep_axes,
    reject_obsolete_single_qubit_basis,
    rb_progress_total,
)
from calibration_utils.two_qubit_rb.rb_cache import (  # noqa: E402
    cache_key,
    historical_cache_key,
    save,
    try_load,
    try_load_legacy_statistics,
    try_load_statistics,
)
from calibration_utils.two_qubit_rb.rb_utils import (  # noqa: E402
    InterleavedRB,
    StandardRB,
    lower_transpiled_depth,
)

CZ = 49
XY_OPERATIONS = ("x90", "y90", "-x90", "-y90", "x180", "y180")
STATS = {"average_gates_per_clifford": 1.5, "avg_1q_per_clifford": 1.0, "avg_cz_per_clifford": 0.5}
V5_REFERENCE = {
    "StandardRB_alpha": 0.97,
    "StandardRB": 0.977,
    "StandardRB_encoding_version": RB_ENCODING_VERSION,
    "StandardRB_compiler": RB_COMPILER,
}
SILENT = lambda message: None  # noqa: E731


def _gates(n: int, *, seed: int = 0) -> list[int]:
    return [((seed + i) % (CZ + 1)) for i in range(n)]


def _node(*, use_input_stream: bool) -> SimpleNamespace:
    return SimpleNamespace(parameters=SimpleNamespace(use_input_stream=use_input_stream))


class _NamedPairs:
    def __init__(self, names: list[str]):
        self._names = names

    def get_names(self) -> list[str]:
        return list(self._names)


def _event(pair: int, depth: int, sequence: int, shot: int) -> int:
    """Distinct science label so aggregate means cannot hide an axis swap."""
    return pair * 1_000_000 + depth * 10_000 + sequence * 100 + shot


def _pair_batches(n_pairs: int, batch_size: int) -> list[list[int]]:
    return [list(range(i, min(i + batch_size, n_pairs))) for i in range(0, n_pairs, batch_size)]


def _reshape_declared(events: list[int], n_shots: int, n_depths: int, n_seq: int) -> np.ndarray:
    """Mirror ``.buffer(sequence).buffer(circuit_depth).buffer(shots)``."""
    arr = np.asarray(events, dtype=int)
    assert arr.size == n_shots * n_depths * n_seq
    return arr.reshape(n_shots, n_depths, n_seq)


def _reshape_streamed(events: list[int], n_shots: int, n_depths: int, n_seq: int) -> np.ndarray:
    """Mirror ``.buffer(num_shots).buffer(num_circuits_per_depth).buffer(num_depths)``."""
    arr = np.asarray(events, dtype=int)
    assert arr.size == n_shots * n_depths * n_seq
    return arr.reshape(n_depths, n_seq, n_shots)


def _simulate_declared(n_pairs: int, batch_size: int, n_depths: int, n_seq: int, n_shots: int) -> list[list[int]]:
    streams = [[] for _ in range(n_pairs)]
    for batch in _pair_batches(n_pairs, batch_size):
        for shot in range(n_shots):
            for depth in range(n_depths):
                for seq in range(n_seq):
                    for pair in batch:
                        streams[pair].append(_event(pair, depth, seq, shot))
    return streams


def _simulate_streamed(n_pairs: int, batch_size: int, n_shots: int, chunks_per_depth) -> list[list[int]]:
    """Host-side replica of multiplex → chunk → circuit → shot (shots replay a circuit)."""
    streams = [[] for _ in range(n_pairs)]
    flat_chunks: list[tuple[int, list[int]]] = []
    for depth, sub_chunks in enumerate(chunks_per_depth):
        for circuit_seqs in sub_chunks:
            flat_chunks.append((depth, list(circuit_seqs)))
    for batch in _pair_batches(n_pairs, batch_size):
        for depth, circuit_seqs in flat_chunks:
            for seq in circuit_seqs:
                for shot in range(n_shots):
                    for pair in batch:
                        streams[pair].append(_event(pair, depth, seq, shot))
    return streams


def _dataset_from_raw(stacked, pair_names, depths, n_seq, n_shots, *, use_input_stream: bool) -> xr.Dataset:
    axes = build_sweep_axes(_NamedPairs(pair_names), n_shots, depths, n_seq, use_input_stream=use_input_stream)
    dim_order = list(axes)
    expected_dims = list(STREAMED_RAW_DIMS if use_input_stream else DECLARED_RAW_DIMS)
    assert dim_order == expected_dims
    coords = {name: np.asarray(da.values) for name, da in axes.items()}
    ds = xr.Dataset({"state": (dim_order, stacked)}, coords=coords)
    return stamp_execution_format(ds, _node(use_input_stream=use_input_stream))


# ------------------------------------------------------------------- identity and stamps


def test_encoding_identity_is_v5_phase_folded_and_frozen():
    assert RB_ENCODING_VERSION == 5
    assert RB_COMPILER == "xz_phase_folded_xy"
    assert CURRENT_IDENTITY == (5, "xz_phase_folded_xy")
    assert RB_EXECUTION_FORMAT_VERSION == 3
    assert RB_BASIS_GATES == ("cz", "rz", "sx", "x")
    assert HISTORICAL_ENCODING_VERSIONS == {"XY": 3, "XZ": 4}
    assert HISTORICAL_COMPILERS == {3: "analog_xy", 4: "virtual_z"}


def test_stamp_records_the_identity_and_no_basis_switch():
    stamped = stamp_execution_format(xr.Dataset(), _node(use_input_stream=False))
    assert stamped.attrs["rb_encoding_version"] == 5
    assert stamped.attrs["rb_compiler"] == "xz_phase_folded_xy"
    assert stamped.attrs["rb_basis_gates"] == "cz,rz,sx,x"
    assert "rb_single_qubit_basis" not in stamped.attrs
    assert dataset_identity(stamped.attrs) == CURRENT_IDENTITY


@pytest.mark.parametrize("engine", ["scipy", "netcdf4", "h5netcdf"])
@pytest.mark.parametrize("use_input_stream", [False, True])
def test_stamped_dataset_round_trips_through_netcdf(tmp_path, engine, use_input_stream):
    if engine != "scipy":
        pytest.importorskip("netCDF4" if engine == "netcdf4" else engine)
    ds = xr.Dataset({"fit_alpha": ("qubit_pair", [0.902])})
    stamped = stamp_execution_format(ds, _node(use_input_stream=use_input_stream))
    path = tmp_path / "ds_fit.nc"
    stamped.to_netcdf(path, engine=engine)
    with xr.open_dataset(path, engine=engine) as restored:
        xr.testing.assert_identical(restored, stamped)
        assert dataset_identity(restored.attrs) == CURRENT_IDENTITY
        assert np.asarray(restored.attrs["rb_use_input_stream"]).dtype.kind in "iu"
        assert restored.attrs["rb_use_input_stream"] == int(use_input_stream)


def test_historical_records_map_to_their_own_identity():
    assert dataset_identity({"rb_encoding_version": 3, "rb_single_qubit_basis": "XY"}) == (3, "analog_xy")
    assert dataset_identity({"rb_encoding_version": 4, "rb_single_qubit_basis": "XZ"}) == (4, "virtual_z")
    assert dataset_identity({"rb_encoding_version": 5, "rb_compiler": RB_COMPILER}) == CURRENT_IDENTITY
    assert dataset_identity({"rb_execution_format_version": 2}) is None


def test_stamped_identity_fails_closed_on_unknown_or_partial_stamps():
    assert stamped_identity(None, None, None) is None
    assert stamped_identity(None, None, "XZ") == (4, "virtual_z")
    assert stamped_identity(5, None) is None
    assert stamped_identity(6, "xz_phase_folded_xy") is None
    assert stamped_identity(5, "xz_phase_folded_xy") == CURRENT_IDENTITY
    assert describe_identity(None) == "an unstamped (legacy) encoding"
    assert describe_identity(CURRENT_IDENTITY) == "encoding v5 (xz_phase_folded_xy)"


def test_carry_keeps_a_historical_raw_identity_on_derived_data():
    raw = xr.Dataset(attrs={"rb_execution_format_version": 2, "rb_encoding_version": 4, "rb_single_qubit_basis": "XZ"})
    derived = carry_execution_format(raw, xr.Dataset({"fit_alpha": ("qubit_pair", [0.9])}))
    assert dataset_identity(derived.attrs) == (4, "virtual_z")
    assert derived.attrs["rb_execution_format_version"] == 2
    assert "rb_compiler" not in derived.attrs


def test_identity_fields_are_the_state_stamps():
    assert identity_fields() == {"encoding_version": 5, "compiler": "xz_phase_folded_xy"}


# ------------------------------------------------------------------- obsolete parameter


@pytest.mark.parametrize("basis", ["XY", "XZ"])
def test_explicit_single_qubit_basis_is_rejected_with_migration_guidance(basis):
    with pytest.raises(ValueError, match="obsolete") as exc:
        reject_obsolete_single_qubit_basis(SimpleNamespace(single_qubit_basis=basis))
    message = str(exc.value)
    assert repr(basis) in message
    assert "preflight_xy_operations" in message and "play_phase_folded_gate" in message


def test_unset_single_qubit_basis_is_accepted_and_historical_values_still_load():
    reject_obsolete_single_qubit_basis(SimpleNamespace(single_qubit_basis=None))
    assert NodeSpecificParameters().single_qubit_basis is None
    assert NodeSpecificParameters(single_qubit_basis="XZ").single_qubit_basis == "XZ"


# ------------------------------------------------------------------- phase-folded packing


def test_round_trip_with_empty_consecutive_and_opcode_38_circuits():
    circuits = [[], [CZ], [38, 0, 1], [], []]
    packet = pack_phase_folded_circuits(circuits)
    assert packet == [5, 0, 1, CZ, 3, 38, 0, 1, 0, 0]
    assert unpack_phase_folded_packet(packet) == circuits
    assert science_readout_count(circuits) == len(circuits)
    assert circuit_gate_ranges(packet) == [(2, 2), (3, 4), (5, 8), (9, 9), (10, 10)]


def test_opcode_bounds_are_enforced_and_bools_are_rejected():
    assert validate_phase_folded_opcode(0) == 0
    assert validate_phase_folded_opcode(49) == 49
    for bad in (-1, 50, 3.0, True, "5"):
        with pytest.raises(CircuitPackingError):
            validate_phase_folded_opcode(bad)


def test_chunks_never_split_a_circuit_and_never_cross_depths():
    circuits = [_gates(2, seed=0), _gates(2, seed=1), _gates(2, seed=2), _gates(1, seed=3)]
    one_circuit = packed_packet_words(circuits[:1])
    chunks, declared = build_phase_folded_depth_chunks(circuits, [0, 4], 2, max_chunk_ints=one_circuit)
    assert [len(depth) for depth in chunks] == [2, 2]
    assert [unpack_phase_folded_packet(p) for p in chunks[0]] == [[circuits[0]], [circuits[1]]]
    assert [unpack_phase_folded_packet(p) for p in chunks[1]] == [[circuits[2]], [circuits[3]]]
    padded = flatten_phase_folded_chunks(chunks, declared)
    assert all(len(packet) == declared for packet in padded)
    for packet in padded:
        last_stop = circuit_gate_ranges(packet)[-1][1]
        assert all(word == PHASE_FOLDED_PAD_VALUE for word in packet[last_stop:])


def test_oversized_circuit_names_depth_and_sequence_and_capacity():
    circuits = [_gates(5, seed=0), _gates(20, seed=1)]
    capacity = packed_packet_words([_gates(5)])
    with pytest.raises(CircuitPackingError, match="sequence_index=1") as exc:
        build_phase_folded_depth_chunks(circuits, [7], 2, max_chunk_ints=capacity)
    assert "depth=7" in str(exc.value) and f"available_capacity={capacity}" in str(exc.value)
    with pytest.raises(CircuitPackingError, match="cannot hold"):
        validate_chunk_capacity(1)
    assert pad_packet(pack_phase_folded_circuits([[CZ]]), 6)[-3:] == [PHASE_FOLDED_PAD_VALUE] * 3


def test_support_like_gate_counts_round_trip_through_split_depth_chunks():
    counts = [0, 0, 113, 102, 195, 185, 300, 288, 391, 393]
    circuits = [_gates(n, seed=i) for i, n in enumerate(counts)]
    chunks, declared = build_phase_folded_depth_chunks(circuits, [0, 8], 5, max_chunk_ints=15000)
    recovered = [c for depth in chunks for packet in depth for c in unpack_phase_folded_packet(packet)]
    assert recovered == circuits
    assert [len(c) for c in recovered] == counts
    assert science_readout_count(recovered) == 10


# ------------------------------------------------------------------- declared versus streamed data identity


def test_declared_and_streamed_data_round_trip_to_the_same_canonical_array():
    pair_names = ["q0-q1", "q2-q3", "q4-q5"]
    n_pairs, batch_size = 3, 2
    assert _pair_batches(n_pairs, batch_size)[-1] == [2]
    depths, n_seq, n_shots = [0, 4], 3, 2

    per_depth_circuits = [_gates(2, seed=d * 10 + s) for d in depths for s in range(n_seq)]
    two_fit = packed_packet_words(per_depth_circuits[:2])
    chunks, declared = build_phase_folded_depth_chunks(per_depth_circuits, depths, n_seq, max_chunk_ints=two_fit)
    assert len(chunks[0]) == 2
    seq_chunks = []
    for depth_packets in chunks:
        seq_at, depth_seq = 0, []
        for packet in depth_packets:
            n_here = packet[0]
            depth_seq.append(list(range(seq_at, seq_at + n_here)))
            seq_at += n_here
        assert seq_at == n_seq
        seq_chunks.append(depth_seq)
    assert seq_chunks[0] == [[0, 1], [2]]

    padded = flatten_phase_folded_chunks(chunks, declared)
    for packet in padded:
        unpack_phase_folded_packet(packet, allow_padding=True)

    streamed_events = _simulate_streamed(n_pairs, batch_size, n_shots, seq_chunks)
    declared_events = _simulate_declared(n_pairs, batch_size, len(depths), n_seq, n_shots)
    streamed_stack = np.stack([_reshape_streamed(ev, n_shots, len(depths), n_seq) for ev in streamed_events])
    declared_stack = np.stack([_reshape_declared(ev, n_shots, len(depths), n_seq) for ev in declared_events])

    ds_stream = _dataset_from_raw(streamed_stack, pair_names, depths, n_seq, n_shots, use_input_stream=True)
    ds_decl = _dataset_from_raw(declared_stack, pair_names, depths, n_seq, n_shots, use_input_stream=False)
    assert tuple(ds_stream["state"].dims) == STREAMED_RAW_DIMS
    assert tuple(ds_decl["state"].dims) == DECLARED_RAW_DIMS
    assert ds_stream.attrs["rb_execution_format_version"] == RB_EXECUTION_FORMAT_VERSION
    assert ds_stream.attrs["rb_encoding_version"] == RB_ENCODING_VERSION
    assert ds_stream.attrs["rb_raw_acquisition_order"] == ",".join(STREAMED_RAW_DIMS)
    assert ds_decl.attrs["rb_raw_acquisition_order"] == ",".join(DECLARED_RAW_DIMS)

    proc_s = process_raw_dataset(ds_stream, _node(use_input_stream=True))
    proc_d = process_raw_dataset(ds_decl, _node(use_input_stream=False))
    assert tuple(proc_s["state"].dims) == CANONICAL_ANALYSIS_DIMS
    assert tuple(proc_d["state"].dims) == CANONICAL_ANALYSIS_DIMS
    xr.testing.assert_equal(proc_s["state"], proc_d["state"])

    for p, name in enumerate(pair_names):
        for d_i, depth in enumerate(depths):
            for seq in range(n_seq):
                for shot in range(n_shots):
                    got = int(
                        proc_s["state"].sel(qubit_pair=name, circuit_depth=depth, sequence=seq, shots=shot).item()
                    )
                    assert got == _event(p, d_i, seq, shot)

    assert rb_progress_total(n_shots, n_seq, len(depths), use_input_stream=True) == n_shots * n_seq * len(depths)
    assert rb_progress_total(n_shots, n_seq, len(depths), use_input_stream=False) == n_shots


# ------------------------------------------------------------------- cache identity


def test_cache_key_is_bound_to_the_current_identity():
    key = cache_key(0, [0, 4], 2)
    assert key != historical_cache_key(0, [0, 4], 2, single_qubit_basis="XY")
    assert key != historical_cache_key(0, [0, 4], 2, single_qubit_basis="XZ")
    assert cache_key(0, [4, 0], 2) == key
    assert cache_key(0, [0, 4], 2, target_gate="cz") != key
    assert cache_key(1, [0, 4], 2) != key


def test_try_load_hits_only_the_current_identity(tmp_path):
    key = cache_key(0, [0, 4], 2)
    save(tmp_path, key, {"circuits_as_ints": [[], [CZ, 7]], **STATS})
    loaded = try_load(tmp_path, key)
    assert loaded is not None
    assert loaded["circuits_as_ints"] == [[], [CZ, 7]]
    assert loaded["encoding_version"] == 5 and loaded["compiler"] == RB_COMPILER

    misses = {
        "unstamped": {"circuits_as_ints": [[7]]},
        "v4 XZ": {"encoding_version": 4, "single_qubit_basis": "XZ", "circuits_as_ints": [[7]]},
        "v3 XY": {"encoding_version": 3, "single_qubit_basis": "XY", "circuits_as_ints": [[7]]},
        "other compiler": {"encoding_version": 5, "compiler": "xy_analog", "circuits_as_ints": [[7]]},
        "bool version": {"encoding_version": True, "compiler": RB_COMPILER, "circuits_as_ints": [[7]]},
        "opcode outside alphabet": {
            "encoding_version": 5,
            "compiler": RB_COMPILER,
            "circuits_as_ints": [[50]],
        },
    }
    for name, payload in misses.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")
        assert try_load(tmp_path, key) is None, name
    (tmp_path / f"{key}.json").write_text("{not-json", encoding="utf-8")
    assert try_load(tmp_path, key) is None


def test_save_stamps_the_identity_and_rejects_opcodes_outside_the_alphabet(tmp_path):
    key = cache_key(0, [0], 1)
    save(tmp_path, key, {"circuits_as_ints": [[CZ]]})
    payload = json.loads((tmp_path / f"{key}.json").read_text(encoding="utf-8"))
    assert payload["encoding_version"] == 5 and payload["compiler"] == "xz_phase_folded_xy"
    with pytest.raises(CircuitPackingError):
        save(tmp_path, cache_key(1, [0], 1), {"circuits_as_ints": [[50]]})


def test_statistics_are_identity_bound_and_legacy_statistics_never_carry_opcodes(tmp_path):
    seed, depths, n_per = 0, [0, 4], 2
    key = cache_key(seed, depths, n_per)
    save(tmp_path, key, {"circuits_as_ints": [[CZ]], **STATS})
    stats = try_load_statistics(tmp_path, key)
    assert stats["average_gates_per_clifford"] == 1.5
    assert "circuits_as_ints" not in stats

    historical = historical_cache_key(seed, depths, n_per, single_qubit_basis="XZ")
    legacy_payload = {"encoding_version": 4, "single_qubit_basis": "XZ", "circuits_as_ints": [[1, 36]], **STATS}
    (tmp_path / f"{historical}.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    assert try_load_statistics(tmp_path, historical) is None
    legacy = try_load_legacy_statistics(tmp_path, seed, depths, n_per, single_qubit_basis="XZ")
    assert legacy["avg_cz_per_clifford"] == 0.5
    assert "circuits_as_ints" not in legacy
    assert try_load_legacy_statistics(tmp_path, seed, depths, n_per, single_qubit_basis="XY") is None
    assert try_load(tmp_path, historical) is None


# ------------------------------------------------------------------- lowering and emitted physical counts


def test_lowered_depth_counts_emitted_pulses_and_czs_not_transpiled_gates():
    qc = QuantumCircuit(2)
    qc.sx(0)
    qc.barrier()
    qc.cz(0, 1)
    qc.barrier()
    qc.x(1)
    qc.barrier()
    log: list[str] = []
    lowered, summary = lower_transpiled_depth(1, [qc], log_callable=log.append)
    assert lowered == [[7, CZ, 5]]
    assert summary["total_cliffords"] == 3
    assert summary["n_total_transpiled_gates"] == 3
    assert summary["n_total_transpiled_physical_gates"] == 3
    assert summary["total_1q_gates"] == 2 and summary["total_cz_gates"] == 1
    assert summary["avg_physical_gates_per_clifford"] == pytest.approx(1.0)
    assert len(log) == 1 and "depth=1" in log[0]


def test_virtual_frame_change_is_logical_but_not_a_physical_gate():
    qc = QuantumCircuit(2)
    qc.append(RZGate(np.pi / 2), [0])
    qc.barrier()
    lowered, summary = lower_transpiled_depth(1, [qc], log_callable=SILENT)
    assert lowered == [[]]
    assert summary["n_total_transpiled_gates"] == 1
    assert summary["n_total_transpiled_physical_gates"] == 0
    assert summary["total_cliffords"] == 1


def test_lowered_counts_match_the_emitted_opcodes_on_seeded_rb():
    rb = StandardRB([2, 4], 3, seed=11, show_progress=False)
    for depth in (2, 4):
        circuits = rb.transpiled_circuits[depth]
        lowered, summary = lower_transpiled_depth(depth, circuits, log_callable=SILENT)
        pulses = sum((op // 7 != 0) + (op % 7 != 0) for ops in lowered for op in ops if op != CZ)
        czs = sum(op == CZ for ops in lowered for op in ops)
        assert summary["n_total_transpiled_physical_gates"] == pulses + czs
        assert summary["total_1q_gates"] == pulses and summary["total_cz_gates"] == czs
        assert czs == sum(qc.count_ops().get("cz", 0) for qc in circuits)
        assert summary["total_cliffords"] == sum(qc.count_ops().get("barrier", 0) for qc in circuits)


def test_depth_zero_lowers_to_empty_circuits_with_no_physical_gates():
    rb = StandardRB([0], 3, seed=596, show_progress=False)
    lowered, summary = lower_transpiled_depth(0, rb.transpiled_circuits[0], log_callable=SILENT)
    assert lowered == [[], [], []]
    assert summary["n_total_transpiled_physical_gates"] == 0


def test_seeded_lowering_is_deterministic():
    first = StandardRB([1, 3], 2, seed=7, show_progress=False)
    second = StandardRB([1, 3], 2, seed=7, show_progress=False)
    for depth in (1, 3):
        a, _ = lower_transpiled_depth(depth, first.transpiled_circuits[depth], log_callable=SILENT)
        b, _ = lower_transpiled_depth(depth, second.transpiled_circuits[depth], log_callable=SILENT)
        assert a == b


def test_generators_transpile_only_to_the_production_gate_set():
    rb = StandardRB([1, 3], 2, seed=5, show_progress=False)
    irb = InterleavedRB("cz", [1, 3], 2, seed=5, show_progress=False)
    assert rb.basis_gates == ["cz", "rz", "sx", "x"]
    for circuits in list(rb.transpiled_circuits.values()) + list(irb.transpiled_circuits.values()):
        for qc in circuits:
            assert {instruction.operation.name for instruction in qc.data} <= {"cz", "rz", "sx", "x", "barrier"}
    for depth in (1, 3):
        assert all(
            CZ in ops for ops in lower_transpiled_depth(depth, irb.transpiled_circuits[depth], log_callable=SILENT)[0]
        )


def test_the_basis_is_not_a_constructor_argument_and_idle_2q_is_not_lowered():
    with pytest.raises(TypeError):
        StandardRB([1], 1, basis_gates=["cz"], show_progress=False)
    with pytest.raises(ValueError, match="phase-folded"):
        InterleavedRB("idle_2q", [1], 1, show_progress=False)


def test_no_global_qiskit_equivalence_is_registered():
    assert not hasattr(rb_utils, "_register_analog_xy_equivalences")
    assert not hasattr(rb_utils, "sel")


# ------------------------------------------------------------------- QUA dispatch and preflight


class _CZMacro:
    def apply(self, align_elements=True):
        return None


def _xy_pair(missing_on_target=()):
    control_ops = {op: object() for op in XY_OPERATIONS}
    target_ops = {op: object() for op in XY_OPERATIONS if op not in missing_on_target}
    return SimpleNamespace(
        name="qA2-qA1",
        qubit_control=SimpleNamespace(name="qA2", xy=SimpleNamespace(name="qA2.xy", operations=control_ops)),
        qubit_target=SimpleNamespace(name="qA1", xy=SimpleNamespace(name="qA1.xy", operations=target_ops)),
        macros={"cz_unipolar": _CZMacro()},
    )


def _handler_node(*, use_input_stream: bool = False, max_chunk_ints: int = 15000) -> SimpleNamespace:
    return SimpleNamespace(
        parameters=SimpleNamespace(
            operation="cz_unipolar",
            num_circuits_per_depth=2,
            max_chunk_ints=max_chunk_ints,
            use_input_stream=use_input_stream,
            verbose_memory_log=False,
            reset_type="active",
            simulate=True,
            measure_leakage=False,
            num_shots=2,
        ),
        namespace={"circuit_depths": [0, 4]},
        log=SILENT,
    )


HANDLER_CIRCUITS = [[], [7, CZ], [5], [CZ, CZ, 0]]


def test_handler_refuses_a_pair_missing_a_calibrated_xy_operation():
    with pytest.raises(qua_utils.XYOperationsUnavailable, match="'-y90'"):
        qua_utils.QuaProgramHandler(_handler_node(), 1, HANDLER_CIRCUITS, None, [_xy_pair(("-y90",))])


def test_handler_packs_the_declared_array_from_phase_folded_opcodes():
    handler = qua_utils.QuaProgramHandler(_handler_node(), 1, HANDLER_CIRCUITS, None, [_xy_pair()])
    assert handler.packed_sequence == pack_phase_folded_circuits(HANDLER_CIRCUITS)


def test_handler_streams_padded_chunks_that_unpack_to_the_circuits():
    handler = qua_utils.QuaProgramHandler(
        _handler_node(use_input_stream=True, max_chunk_ints=6), 1, HANDLER_CIRCUITS, None, [_xy_pair()]
    )
    padded = handler._padded_chunks()
    assert len(padded) > 1
    assert all(len(packet) == handler.declared_size for packet in padded)
    recovered = [c for packet in padded for c in unpack_phase_folded_packet(packet, allow_padding=True)]
    assert recovered == HANDLER_CIRCUITS


def test_legacy_dispatch_is_gone_from_qua_utils():
    assert not hasattr(qua_utils, "play_gate")
    assert not hasattr(qua_utils, "build_single_depth_chunks")
    assert callable(qua_utils.play_phase_folded_gate)
    assert callable(qua_utils.play_sequence)


# ------------------------------------------------------------------- reference identity in the fits


def _survival_dataset(seed: int = 0, shots: int = 2000, sequences: int = 4) -> xr.Dataset:
    depths = np.array([0, 2, 4, 8, 16, 32, 64])
    survival = 0.75 * 0.97**depths + 0.25
    rng = np.random.default_rng(seed)
    success = rng.random((shots, depths.size, sequences)) < survival[None, :, None]
    return xr.Dataset(
        {"state": (("shots", "circuit_depth", "sequence"), np.where(success, 0, 1))},
        coords={"shots": np.arange(shots), "circuit_depth": depths, "sequence": np.arange(sequences)},
    )


def _saved_ds_fit(attrs: dict) -> xr.Dataset:
    depths = np.array([0, 2, 4, 8, 16, 32, 64])
    curve = (0.75 * 0.97**depths + 0.25)[None, :]
    return xr.Dataset(
        {
            "survival_probability": (("qubit_pair", "circuit_depth"), curve),
            "fitted_curve": (("qubit_pair", "circuit_depth"), curve),
            "fit_alpha": ("qubit_pair", [0.97]),
        },
        coords={"qubit_pair": ["qA2-qA1"], "circuit_depth": depths},
        attrs=attrs,
    )


def _irb_node(fidelity: dict):
    logs: list[str] = []
    macro = SimpleNamespace(fidelity=fidelity, extras={})
    node = SimpleNamespace(
        parameters=SimpleNamespace(operation="cz_unipolar"),
        namespace={},
        machine=SimpleNamespace(qubit_pairs={"qA2-qA1": SimpleNamespace(macros={"cz_unipolar": macro})}),
        log=logs.append,
    )
    return node, logs


def test_irb_uses_a_reference_of_the_same_identity_silently():
    node, logs = _irb_node(dict(V5_REFERENCE))
    ds_fit = fit_irb_pair(_survival_dataset(), node, "qA2-qA1", identity=CURRENT_IDENTITY)
    assert np.isfinite(float(ds_fit.fidelity))
    assert float(ds_fit.standard_rb_alpha) == pytest.approx(0.97)
    assert logs == []


@pytest.mark.parametrize(
    "stamp",
    [
        {"StandardRB_encoding_version": 4, "StandardRB_compiler": "virtual_z"},
        {"StandardRB_single_qubit_basis": "XY"},
        {},
    ],
    ids=["v4-XZ", "v3-XY", "unstamped"],
)
def test_irb_rejects_a_reference_of_another_encoding(stamp):
    node, logs = _irb_node({"StandardRB_alpha": 0.97, "StandardRB": 0.977, **stamp})
    ds_fit = fit_irb_pair(_survival_dataset(), node, "qA2-qA1", identity=CURRENT_IDENTITY)
    assert np.isnan(float(ds_fit.fidelity))
    assert np.isnan(float(ds_fit.standard_rb_alpha))
    assert not bool(ds_fit.success)
    assert REFERENCE_IDENTITY_SKIPPED_ISSUE in str(ds_fit.fit_issues.values)
    assert len(logs) == 1 and "rejected" in logs[0]


def test_saved_reference_identity_takes_precedence_over_the_state(monkeypatch):
    monkeypatch.setattr(
        fit_utils,
        "load_saved_ds_fit",
        lambda load_id: _saved_ds_fit({"rb_encoding_version": 4, "rb_compiler": "virtual_z"}),
    )
    node, logs = _irb_node({**V5_REFERENCE, "StandardRB_load_id": 7})
    ds_fit = fit_irb_pair(_survival_dataset(), node, "qA2-qA1", identity=CURRENT_IDENTITY)
    assert np.isnan(float(ds_fit.fidelity))
    assert len(logs) == 1 and "encoding v4" in logs[0] and "rejected" in logs[0]


def test_historical_record_is_fitted_against_its_own_encoding(monkeypatch):
    monkeypatch.setattr(
        fit_utils,
        "load_saved_ds_fit",
        lambda load_id: _saved_ds_fit({"rb_encoding_version": 4, "rb_single_qubit_basis": "XZ"}),
    )
    node, logs = _irb_node({"StandardRB_alpha": 0.97, "StandardRB": 0.977, "StandardRB_load_id": 7})
    ds_fit = fit_irb_pair(_survival_dataset(), node, "qA2-qA1", identity=(4, "virtual_z"))
    assert np.isfinite(float(ds_fit.fidelity))
    assert logs == []


def test_require_standard_rb_compatible_refuses_another_encoding_before_acquisition():
    historical = {"StandardRB_alpha": 0.97, "StandardRB_encoding_version": 4, "StandardRB_compiler": "virtual_z"}
    node, _ = _irb_node(historical)
    with pytest.raises(ValueError, match="Rerun 37a"):
        require_standard_rb_compatible(node, [SimpleNamespace(name="qA2-qA1")])


def test_require_standard_rb_compatible_accepts_the_current_identity():
    pairs = [SimpleNamespace(name="qA2-qA1")]
    node, logs = _irb_node(dict(V5_REFERENCE))
    require_standard_rb_compatible(node, pairs)
    assert logs == []


# ------------------------------------------------------------------- historical NetCDF records (v3 XY, v4 XZ)

HISTORICAL_RECORDS = [
    pytest.param(
        {"rb_execution_format_version": 2, "rb_encoding_version": 3, "rb_single_qubit_basis": "XY"},
        (3, "analog_xy"),
        3.4,
        id="v3-XY",
    ),
    pytest.param(
        {"rb_execution_format_version": 2, "rb_encoding_version": 4, "rb_single_qubit_basis": "XZ"},
        (4, "virtual_z"),
        2.9,
        id="v4-XZ",
    ),
]
HISTORICAL_FIT_VARS = ["fit_alpha", "fidelity", "epc", "epg", "average_gates_per_clifford"]


def _historical_raw(attrs: dict) -> xr.Dataset:
    depths = np.array([0, 2, 4, 8, 16, 32, 64])
    survival = 0.70 * 0.97**depths + 0.25  # A + B = 0.95 keeps the fitted model physical (A + B <= 1) under shot noise
    success = np.random.default_rng(7).random((2000, depths.size, 4)) < survival[None, :, None]
    return xr.Dataset(
        {"state": (("qubit_pair", "shots", "circuit_depth", "sequence"), np.where(success, 0, 1)[None])},
        coords={
            "qubit_pair": ["qA2-qA1"],
            "shots": np.arange(2000),
            "circuit_depth": depths,
            "sequence": np.arange(4),
        },
        attrs=attrs,
    )


def _historical_node(epg_denominator: float):
    logs: list[str] = []
    pair = SimpleNamespace(
        name="qA2-qA1",
        qubit_control=SimpleNamespace(name="qA2", T1=None, T2echo=None),
        qubit_target=SimpleNamespace(name="qA1", T1=None, T2echo=None),
        macros={"cz_unipolar": SimpleNamespace(fidelity={}, extras={})},
    )
    node = SimpleNamespace(
        parameters=SimpleNamespace(use_input_stream=False, operation="cz_unipolar"),
        namespace={"qubit_pairs": [pair], "average_gates_per_clifford": epg_denominator},
        log=logs.append,
    )
    return node, logs


@pytest.mark.parametrize("attrs, identity, epg_denominator", HISTORICAL_RECORDS)
def test_historical_netcdf_record_keeps_identity_epg_denominator_and_fit(tmp_path, attrs, identity, epg_denominator):
    raw = _historical_raw(attrs)
    node, _ = _historical_node(epg_denominator)
    ds_direct, results_direct = fit_raw_data(process_raw_dataset(raw, node), node, mode=RBMode.STANDARD)

    path = tmp_path / "historical_raw.nc"
    raw.to_netcdf(path, engine="scipy")
    with xr.open_dataset(path, engine="scipy") as opened:
        reloaded = opened.load()
    reload_node, reload_logs = _historical_node(epg_denominator)
    ds_reload, results_reload = fit_raw_data(
        process_raw_dataset(reloaded, reload_node), reload_node, mode=RBMode.STANDARD
    )

    assert dataset_identity(reloaded.attrs) == identity
    assert any(f"encoding v{identity[0]} ({identity[1]})" in message for message in reload_logs)
    fit = results_reload["qA2-qA1"]
    assert fit.success and fit.alpha == pytest.approx(0.97, abs=0.01)
    assert fit.average_gates_per_clifford == pytest.approx(epg_denominator)  # the record's own EPG denominator
    assert fit.epg == pytest.approx(fit.epc / epg_denominator)
    xr.testing.assert_allclose(ds_reload[HISTORICAL_FIT_VARS], ds_direct[HISTORICAL_FIT_VARS], rtol=1e-12)


# Execute the node scripts with an in-memory machine. Hardware and plotting actions
# are outside these tests. The decorators still evaluate each production skip condition.
def _run_rb_actions(monkeypatch, node, script, actions):
    def run_action(*, skip_if=False):
        def decorate(fn):
            if not skip_if and fn.__name__ in actions:
                fn(node)
            return fn
        return decorate

    node.run_action = run_action
    node.modes = SimpleNamespace(external=True)
    factory = MagicMock()
    factory.__getitem__.return_value.return_value = node
    monkeypatch.setattr("qualibrate.QualibrationNode", factory)
    monkeypatch.setattr("quam_config.Quam.load", lambda: node.machine)
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "calibrations" / "CZ_calibrations" / script))


SRB_SCRIPT = "37a_two_qubit_standard_rb.py"
IRB_SCRIPT = "37b_two_qubit_interleaved_cz_rb.py"


def _snapshot_node(load_id):
    node, _ = _historical_node(None)
    pair = node.namespace["qubit_pairs"][0]
    del node.namespace["average_gates_per_clifford"]
    node.machine = SimpleNamespace(qubit_pairs={pair.name: pair})
    node.parameters.qubit_pairs = [pair.name]
    node.parameters.load_data_id = load_id
    node.parameters.simulate = False
    node.parameters.measure_leakage = False
    node.parameters.seed = 11
    node.parameters.num_circuits_per_depth = 4
    node.snapshot_idx = 87
    node.record_state_updates = Mock(side_effect=nullcontext)
    node.load_from_id = Mock()
    node.save = Mock()
    return node, pair


def _irb_acquisition(monkeypatch, *, simulate=False):
    node, pair = _snapshot_node(None)
    node.parameters.simulate = simulate
    node.parameters.interval_spacing = "linear"
    node.parameters.num_intervals = 2
    node.parameters.max_circuit_depth = 1
    node.parameters.num_shots = 8
    node.results = {}
    node.machine.connect = Mock()
    node.machine.generate_config = Mock()
    monkeypatch.setattr("calibration_utils.two_qubit_rb.try_load", lambda *args: {"circuits_as_ints": [[]] * 8})
    monkeypatch.setattr("calibration_utils.two_qubit_rb.QuaProgramHandler", MagicMock())
    return node, pair


@pytest.mark.parametrize(
    "state,saved",
    [
        ({}, None),
        ({"StandardRB_alpha": 0.98}, None),
        ({**V5_REFERENCE, "StandardRB_encoding_version": 4, "StandardRB_compiler": "virtual_z"}, None),
        ({**V5_REFERENCE, "StandardRB_alpha": np.nan}, None),
        ({**V5_REFERENCE, "StandardRB_alpha": 0.0}, None),
        ({**V5_REFERENCE, "StandardRB_load_id": 11}, _saved_ds_fit({"rb_single_qubit_basis": "XZ"})),
        ({**V5_REFERENCE, "StandardRB_load_id": 11}, _saved_ds_fit({})),
        ({**V5_REFERENCE, "StandardRB_load_id": 11}, _saved_ds_fit({"rb_single_qubit_basis": "XZ"})[["fit_alpha"]]),
        (
            {**V5_REFERENCE, "StandardRB_load_id": 11},
            _saved_ds_fit({"rb_encoding_version": 5, "rb_compiler": RB_COMPILER}).assign(
                success=("qubit_pair", [False])
            ),
        ),
    ],
    ids=[
        "missing",
        "unstamped",
        "historical",
        "nan",
        "zero",
        "saved-historical",
        "saved-unstamped",
        "saved-historical-no-curve",
        "saved-failed",
    ],
)
def test_37b_stops_before_connect_if_any_pair_lacks_a_usable_reference(monkeypatch, state, saved):
    node, pair = _irb_acquisition(monkeypatch)
    good = deepcopy(pair)
    good.name = "good-pair"
    good.macros[node.parameters.operation].fidelity.update(V5_REFERENCE)
    node.machine.qubit_pairs[good.name] = good
    node.parameters.qubit_pairs = [good.name, pair.name]
    pair.macros[node.parameters.operation].fidelity.update(state)
    monkeypatch.setattr(fit_utils, "load_saved_ds_fit", lambda _: saved)
    node.machine.connect.side_effect = AssertionError(
        "37b attempted a hardware connection before rejecting the reference"
    )
    with pytest.raises(ValueError, match=f"{pair.name}.*Rerun 37a"):
        _run_rb_actions(monkeypatch, node, IRB_SCRIPT, {"create_qua_program", "execute_qua_program"})
    node.machine.connect.assert_not_called()


@pytest.mark.parametrize("use_saved", [True, False], ids=["saved-fit", "machine-fallback"])
def test_37b_fit_uses_the_reference_checked_before_acquisition(monkeypatch, use_saved):
    node, pair = _irb_acquisition(monkeypatch)
    state = pair.macros[node.parameters.operation].fidelity
    state.update(V5_REFERENCE, StandardRB_alpha=0.985, StandardRB_load_id=42)
    saved = _saved_ds_fit({"rb_encoding_version": 5, "rb_compiler": RB_COMPILER})
    read_reference = Mock(return_value=saved if use_saved else None)
    monkeypatch.setattr(fit_utils, "load_saved_ds_fit", read_reference)

    _run_rb_actions(monkeypatch, node, IRB_SCRIPT, {"create_qua_program"})
    assert "qua_program" in node.namespace
    state["StandardRB_alpha"] = 0.5
    read_reference.return_value = _saved_ds_fit({"rb_single_qubit_basis": "XY"})
    node.results["ds_raw"] = _historical_raw({"rb_encoding_version": 5, "rb_compiler": RB_COMPILER})
    node.parameters.fidelity_threshold = None
    _run_rb_actions(monkeypatch, node, IRB_SCRIPT, {"analyse_data"})
    fit = node.results["ds_fit"].sel(qubit_pair=pair.name)
    assert float(fit.standard_rb_alpha) == pytest.approx(0.97 if use_saved else 0.985)
    assert float(fit.fidelity) == pytest.approx(1 - 0.75 * (1 - float(fit.fit_alpha / fit.standard_rb_alpha)))
    read_reference.assert_called_once_with(42)


@pytest.mark.parametrize(
    "state", [{}, {"StandardRB_alpha": 0.97, "StandardRB_single_qubit_basis": "XZ"}], ids=["missing", "older-encoding"]
)
def test_37b_waveform_simulation_reaches_simulator_without_a_usable_37a_reference(monkeypatch, state):
    node, pair = _irb_acquisition(monkeypatch, simulate=True)
    simulate = Mock(return_value=(None, None, Mock(to_dict=lambda: {"ports": []})))
    monkeypatch.setattr("qualibration_libs.runtime.simulate_and_plot", simulate)
    read_reference = Mock()
    monkeypatch.setattr(fit_utils, "load_saved_ds_fit", read_reference)
    pair.macros[node.parameters.operation].fidelity.update(state, StandardRB_load_id=42)
    _run_rb_actions(monkeypatch, node, IRB_SCRIPT, {"create_qua_program", "simulate_qua_program"})
    simulate.assert_called_once()
    read_reference.assert_not_called()
    assert node.results["simulation"]["wf_report"] == {"ports": []}


@pytest.mark.parametrize(
    "stamp,legacy_basis,stored_count,current_cache,expected",
    [
        ({"rb_single_qubit_basis": "XZ"}, "XZ", None, True, 7),
        ({"rb_encoding_version": 3}, "XY", None, True, 7),
        ({"rb_single_qubit_basis": "XY"}, "XY", 9, True, 9),
        ({"rb_single_qubit_basis": "XZ"}, None, None, True, None),
        ({"rb_single_qubit_basis": "XY"}, None, None, False, None),
        ({}, "XY", None, True, None),
        ({"rb_encoding_version": 4, "rb_compiler": "other"}, "XZ", None, True, None),
        ({"rb_encoding_version": 5, "rb_compiler": RB_COMPILER}, "XZ", None, True, 3),
    ],
    ids=[
        "v4",
        "v3-version-only",
        "stored-count",
        "legacy-cache-miss",
        "no-caches",
        "unstamped",
        "other-compiler",
        "v5",
    ],
)
def test_srb_snapshot_uses_only_its_own_counts(
    monkeypatch, tmp_path, stamp, legacy_basis, stored_count, current_cache, expected
):
    node, pair = _snapshot_node(25)
    raw = _historical_raw(stamp)
    node.results = {"ds_raw": raw}
    if stored_count is not None:
        node.results["ds_fit"] = xr.Dataset(attrs={"average_gates_per_clifford": stored_count})
    args = (node.parameters.seed, raw.circuit_depth.values.tolist(), node.parameters.num_circuits_per_depth)
    if current_cache:
        save(tmp_path, cache_key(*args), {"average_gates_per_clifford": 3})
    if legacy_basis:
        key = historical_cache_key(*args, single_qubit_basis=legacy_basis)
        payload = {
            "encoding_version": HISTORICAL_ENCODING_VERSIONS[legacy_basis],
            "single_qubit_basis": legacy_basis,
            "average_gates_per_clifford": 7,
        }
        (tmp_path / f"{key}.json").write_text(json.dumps(payload))
    read_json = rb_cache._read_json
    monkeypatch.setattr(rb_cache, "_read_json", lambda directory, key: read_json(tmp_path, key))
    _run_rb_actions(monkeypatch, node, SRB_SCRIPT, {"load_data", "analyse_data", "update_state", "save_results"})
    node.save.assert_called_once()
    fit = node.results["fit_results"][pair.name]
    assert fit["success"] and fit["epc"] == pytest.approx(0.75 * (1 - fit["alpha"]))
    assert fit["average_gates_per_clifford"] == expected
    if expected is None:
        assert np.isnan(fit["epg"])
    else:
        assert fit["epg"] == pytest.approx(fit["epc"] / expected)
    assert dataset_identity(node.results["ds_fit"].attrs) == dataset_identity(stamp)


@pytest.mark.parametrize("script", [SRB_SCRIPT, IRB_SCRIPT], ids=["37a", "37b"])
@pytest.mark.parametrize("load_id", [25, None], ids=["snapshot", "acquisition"])
def test_only_acquisition_publishes_rb_state(monkeypatch, script, load_id):
    node, pair = _snapshot_node(load_id)
    macro = pair.macros[node.parameters.operation]
    macro.fidelity.update(V5_REFERENCE, StandardRB_load_id=42, InterleavedRB=0.98)
    macro.extras.update(leakage_per_2q_clifford={"l1": 0.001}, leakage_per_cz={"l1": 0.002})
    before = deepcopy((macro.fidelity, macro.extras))
    node.parameters.measure_leakage = True
    if load_id is not None:
        node.namespace["rb_active_machine"] = node.machine
    rates = {"pair": {"l1": 0.01, "l2": 0.02, "l1_stderr": 0.001, "l2_stderr": 0.002}}
    node.results = {
        "fit_results": {pair.name: {"alpha": 0.94, "fidelity": 0.955}},
        "leakage_results": {pair.name: {"success": True, "per_clifford": rates, "per_cz": rates}},
    }
    node.outcomes = {pair.name: "successful"}
    _run_rb_actions(monkeypatch, node, script, {"update_state", "save_results"})
    node.save.assert_called_once()
    if load_id is None:
        if script == SRB_SCRIPT:
            kind, leakage = "StandardRB", "leakage_per_2q_clifford"
        else:
            kind, leakage = "InterleavedRB", "leakage_per_cz"
        assert macro.fidelity[kind] == 0.955 and macro.fidelity[kind + "_alpha"] == 0.94
        assert macro.fidelity[kind + "_compiler"] == RB_COMPILER
        assert macro.extras[leakage]["pair"]["l1"] == 0.01
        if script == SRB_SCRIPT:
            assert macro.fidelity["StandardRB_load_id"] == node.snapshot_idx
    else:
        assert (macro.fidelity, macro.extras) == before
        saved_reference = Mock(return_value=_saved_ds_fit({"rb_encoding_version": 5, "rb_compiler": RB_COMPILER}))
        monkeypatch.setattr(fit_utils, "load_saved_ds_fit", saved_reference)
        node.parameters.load_data_id = None  # next live 37b acquisition
        require_standard_rb_compatible(node, [pair])
        fit = fit_irb_pair(_survival_dataset(), node, pair.name, identity=CURRENT_IDENTITY)
        saved_reference.assert_called_once_with(42)
        assert float(fit.standard_rb_alpha) == pytest.approx(0.97)


def test_refit_save_and_reload_preserve_active_machine_on_disk(monkeypatch, tmp_path):
    from qualibrate import QualibrationNode
    from quam_config import Quam
    from calibration_utils.two_qubit_rb.analysis import load_rb_snapshot, save_rb_results
    from calibration_utils.two_qubit_rb.parameters import Parameters

    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    active_path = tmp_path / "active.json"
    config = tmp_path / "config.toml"
    config.write_text(
        f'[qualibrate]\nlog_folder="{tmp_path.as_posix()}"\n[qualibrate.storage]\n'
        f'location="{snapshots.as_posix()}"\n[quam]\nstate_path="{active_path.as_posix()}"\n'
    )
    monkeypatch.setenv("QUALIBRATE_CONFIG_FILE", str(config))

    def new_node(machine, load_id=None):
        return QualibrationNode[Parameters, Quam](
            name="rb_archive_test", parameters=Parameters(load_data_id=load_id), machine=machine
        )

    old_machine = Quam()
    old_machine.extras["reference"] = "historical"
    acquired = new_node(old_machine)
    acquired.results["ds_fit"] = xr.Dataset({"epc": 0.03}, attrs={"rb_single_qubit_basis": "XZ"})
    save_rb_results(acquired)
    acquisition_id = acquired.snapshot_idx
    live_machine = Quam()
    live_machine.extras["reference"] = "current"
    live_machine.save(active_path)
    original_state = active_path.read_bytes()

    refit = new_node(live_machine, acquisition_id)
    load_rb_snapshot(refit)
    assert refit.machine.extras["reference"] == "historical"
    refit.results["ds_fit"]["epc"] = 0.02
    save_rb_results(refit)
    assert refit.machine is live_machine
    assert active_path.read_bytes() == original_state
    assert refit.snapshot_idx != acquisition_id

    reloaded = new_node(live_machine, refit.snapshot_idx)
    load_rb_snapshot(reloaded)
    assert reloaded.machine.extras["reference"] == "historical"
    assert reloaded.results["rb_acquisition_id"] == acquisition_id
    assert float(reloaded.results["ds_fit"].epc) == pytest.approx(0.02)
    assert dataset_identity(reloaded.results["ds_fit"].attrs) == (4, "virtual_z")
    assert active_path.read_bytes() == original_state

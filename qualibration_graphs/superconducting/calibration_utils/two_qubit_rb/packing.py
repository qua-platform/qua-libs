"""Host-side packing of phase-folded two-qubit RB circuits: the single XZ-to-XY production encoding.

Packed layout (headers are never passed to the gate switch)::

    [n_circuits, len0, gate0_0, ..., len1, gate1_0, ..., ...]

Example: ``[[], [49, 14, 0], []]`` becomes ``[3, 0, 3, 49, 14, 0, 0]``.

Gate fields are phase-folded opcodes in ``[0, 49]``: ``7 * control + target`` over the slot order
``I, X90, Y90, -X90, -Y90, X180, Y180`` for 0-48, and 49 for CZ. Opcode 0 is a deliberate timed idle. A length header
may equal 49 or any other value without meaning a gate: only gate fields are validated.

Chunk capacity counts the circuit-count header and every length word: ``1 + sum(1 + len(circuit))``. Coherent circuits
are never split. Padding, if any, sits after the last parsed circuit and is not a pulse.
"""

from __future__ import annotations

from numbers import Integral
from typing import Iterable, Literal, Sequence

# ---------------------------------------------------------------------------------------------------------------------
# Encoding identity. Every executable circuit list, cache payload, fitted dataset and QUAM reference carries it.
# ---------------------------------------------------------------------------------------------------------------------
RB_ENCODING_VERSION = 5
RB_COMPILER = "xz_phase_folded_xy"
RB_BASIS_GATES = ("cz", "rz", "sx", "x")
RBIdentity = tuple[int, str]
CURRENT_IDENTITY: RBIdentity = (RB_ENCODING_VERSION, RB_COMPILER)

# Pre-v5 encodings were selected by a single-qubit basis: XY (analog y90 / y180 / -y90, v3) and XZ (virtual z, v4).
# Their records are read for analysis only: they are never executed and never match a current reference.
SingleQubitBasis = Literal["XZ", "XY"]
HISTORICAL_ENCODING_VERSIONS: dict[str, int] = {"XY": 3, "XZ": 4}
HISTORICAL_COMPILERS: dict[int, str] = {3: "analog_xy", 4: "virtual_z"}

PHASE_FOLDED_MIN_OPCODE = 0
PHASE_FOLDED_MAX_OPCODE = 49
PHASE_FOLDED_PAD_VALUE = 0

# Smallest legal packet: one empty circuit -> [1, 0].
MIN_CHUNK_CAPACITY = 2


class CircuitPackingError(ValueError):
    """Invalid phase-folded circuits, packed packet, or chunk capacity."""


def stamped_identity(
    encoding_version: object = None,
    compiler: object = None,
    legacy_basis: object = None,
) -> RBIdentity | None:
    """Identity recorded by a stamp, or ``None`` when nothing usable is stamped.

    ``encoding_version`` and ``compiler`` are the v5 stamps. A pre-v5 record carries only ``legacy_basis``
    (``XY`` or ``XZ``), which maps to its historical encoding version.
    """
    if encoding_version is None:
        if legacy_basis not in HISTORICAL_ENCODING_VERSIONS:
            return None
        encoding_version = HISTORICAL_ENCODING_VERSIONS[str(legacy_basis)]
    version = int(encoding_version)
    if version == RB_ENCODING_VERSION:
        label = compiler
    elif version in HISTORICAL_COMPILERS:
        label = compiler if compiler is not None else HISTORICAL_COMPILERS[version]
    else:
        return None
    return None if label is None else (version, str(label))


def describe_identity(identity: RBIdentity | None) -> str:
    """Human-readable identity for logs and migration messages."""
    if identity is None:
        return "an unstamped (legacy) encoding"
    version, compiler = identity
    return f"encoding v{version} ({compiler})"


def _require_int(value: object, *, what: str, context: str = "") -> int:
    suffix = f" ({context})" if context else ""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise CircuitPackingError(f"{what} must be an integer, got {value!r} ({type(value).__name__}){suffix}.")
    return int(value)


def _circuit_context(depth: int | None, sequence_index: int | None) -> str:
    parts = []
    if depth is not None:
        parts.append(f"depth={depth}")
    if sequence_index is not None:
        parts.append(f"sequence_index={sequence_index}")
    return ", ".join(parts)


def packed_circuit_words(circuit: Sequence[int]) -> int:
    """Words for one circuit: length header plus gate fields."""
    return 1 + len(circuit)


def packed_packet_words(circuits: Sequence[Sequence[int]]) -> int:
    """Words for a length-delimited packet, including the circuit-count header."""
    return 1 + sum(packed_circuit_words(circuit) for circuit in circuits)


def validate_chunk_capacity(max_chunk_ints: object) -> int:
    """Reject non-positive or too-small capacities before packing."""
    capacity = _require_int(max_chunk_ints, what="max_chunk_ints")
    if capacity < MIN_CHUNK_CAPACITY:
        raise CircuitPackingError(
            f"max_chunk_ints={capacity} cannot hold a packed circuit "
            f"(need at least {MIN_CHUNK_CAPACITY} words: circuit-count header + length)."
        )
    return capacity


def pad_packet(packet: Sequence[int], declared_size: int, *, pad_value: int = PHASE_FOLDED_PAD_VALUE) -> list[int]:
    """Pad *packet* to *declared_size* with *pad_value* after the last circuit."""
    size = _require_int(declared_size, what="declared_size")
    if size < len(packet):
        raise CircuitPackingError(f"declared_size={size} is smaller than packet length {len(packet)}.")
    padded = list(packet)
    padded.extend([pad_value] * (size - len(packet)))
    return padded


def _parse_headers(packet: Sequence[object]) -> list[tuple[int, int, int]]:
    """Return ``(length_index, gate_start, gate_stop)`` for each circuit."""
    if len(packet) < 1:
        raise CircuitPackingError("Packed packet is empty (missing circuit-count header).")
    n_circuits = _require_int(packet[0], what="n_circuits header")
    if n_circuits < 0:
        raise CircuitPackingError(f"n_circuits header must be >= 0, got {n_circuits}.")
    cursor = 1
    meta: list[tuple[int, int, int]] = []
    for circ_idx in range(n_circuits):
        if cursor >= len(packet):
            raise CircuitPackingError(
                f"Packed packet overrun: expected length header for circuit {circ_idx} of {n_circuits}."
            )
        length_index = cursor
        length = _require_int(packet[cursor], what="circuit length header", context=f"circuit_index={circ_idx}")
        if length < 0:
            raise CircuitPackingError(f"Circuit length header must be >= 0, got {length} (circuit_index={circ_idx}).")
        start = cursor + 1
        stop = start + length
        if stop > len(packet):
            raise CircuitPackingError(
                f"Packed packet overrun: circuit_index={circ_idx} length={length} "
                f"needs indices [{start}, {stop}), packet length {len(packet)}."
            )
        meta.append((length_index, start, stop))
        cursor = stop
    return meta


def circuit_gate_ranges(packet: Sequence[object]) -> list[tuple[int, int]]:
    """Absolute ``[start, stop)`` indices of gate fields in *packet*.

    Empty circuits have ``start == stop`` immediately after their length header.
    Headers are excluded so a QUA gate loop never sees ``n_circuits`` or lengths.
    """
    return [(start, stop) for _, start, stop in _parse_headers(packet)]


def science_readout_count(circuits: Iterable[Sequence[int]]) -> int:
    """One science readout per circuit, including empty circuits."""
    return sum(1 for _ in circuits)


def validate_phase_folded_opcode(opcode: object, *, context: str = "") -> int:
    """Return ``opcode`` if it is an integer in ``[0, 49]``; rejects bools, floats and out-of-range values."""
    value = _require_int(opcode, what="Phase-folded opcode", context=context)
    if value < PHASE_FOLDED_MIN_OPCODE or value > PHASE_FOLDED_MAX_OPCODE:
        suffix = f" ({context})" if context else ""
        raise CircuitPackingError(
            f"Phase-folded opcode {value} is outside [{PHASE_FOLDED_MIN_OPCODE}, {PHASE_FOLDED_MAX_OPCODE}]{suffix}."
        )
    return value


def validate_phase_folded_circuit(
    circuit: object,
    *,
    depth: int | None = None,
    sequence_index: int | None = None,
) -> list[int]:
    """Return a copy of *circuit* after validating every phase-folded opcode."""
    loc = _circuit_context(depth, sequence_index)
    if not isinstance(circuit, (list, tuple)):
        suffix = f" ({loc})" if loc else ""
        raise CircuitPackingError(
            f"Circuit must be a list of phase-folded opcodes{suffix}, got {type(circuit).__name__}."
        )
    return [
        validate_phase_folded_opcode(opcode, context=f"{loc} gate_index={i}".strip())
        for i, opcode in enumerate(circuit)
    ]


def validate_phase_folded_circuit_list(
    circuits: Sequence[object],
    *,
    circuit_depths: Sequence[int] | None = None,
    num_circuits_per_depth: int | None = None,
) -> list[list[int]]:
    """Validate phase-folded circuits and, when given, the depth-major count ``len(depths) * n_per``."""
    if circuit_depths is None and num_circuits_per_depth is None:
        return [validate_phase_folded_circuit(circuit, sequence_index=i) for i, circuit in enumerate(circuits)]
    if circuit_depths is None or num_circuits_per_depth is None:
        raise CircuitPackingError("Provide both circuit_depths and num_circuits_per_depth, or neither.")
    n_per = _require_int(num_circuits_per_depth, what="num_circuits_per_depth")
    if n_per < 0:
        raise CircuitPackingError(f"num_circuits_per_depth must be >= 0, got {n_per}.")
    depths = [_require_int(d, what="circuit depth", context=f"index={i}") for i, d in enumerate(circuit_depths)]
    expected = len(depths) * n_per
    if len(circuits) != expected:
        raise CircuitPackingError(
            "Number of circuits must equal len(circuit_depths) * num_circuits_per_depth: "
            f"got {len(circuits)} circuits, expected {len(depths)} x {n_per} = {expected}."
        )
    return [
        validate_phase_folded_circuit(circuit, depth=depths[i // n_per], sequence_index=i % n_per)
        for i, circuit in enumerate(circuits)
    ]


def pack_phase_folded_circuits(circuits: Sequence[Sequence[int]], *, validate: bool = True) -> list[int]:
    """Pack phase-folded circuits as ``[n, len0, gates0..., len1, ...]``; empty circuits are ``len=0``."""
    gates = validate_phase_folded_circuit_list(circuits) if validate else [list(circuit) for circuit in circuits]
    packet = [len(gates)]
    for circuit in gates:
        packet.append(len(circuit))
        packet.extend(circuit)
    return packet


def unpack_phase_folded_packet(
    packet: Sequence[object],
    *,
    allow_padding: bool = False,
    pad_value: int = PHASE_FOLDED_PAD_VALUE,
) -> list[list[int]]:
    """Parse a phase-folded packet into ordered opcode lists; only header-delimited words are gates.

    Unused trailing words are allowed only when ``allow_padding`` is true and every one equals ``pad_value``.
    """
    if not isinstance(packet, (list, tuple)):
        raise CircuitPackingError(f"Packed packet must be a sequence, got {type(packet).__name__}.")
    meta = _parse_headers(packet)
    circuits = [
        validate_phase_folded_circuit(list(packet[start:stop]), sequence_index=i)
        for i, (_, start, stop) in enumerate(meta)
    ]
    cursor = meta[-1][2] if meta else 1
    leftover = packet[cursor:]
    if leftover:
        if not allow_padding:
            raise CircuitPackingError(f"Packed packet has {len(leftover)} unused word(s) after {len(meta)} circuit(s).")
        for offset, word in enumerate(leftover):
            value = _require_int(word, what="padding word", context=f"index={cursor + offset}")
            if value != pad_value:
                raise CircuitPackingError(
                    f"Unused non-padding data at index {cursor + offset}: {value} (expected pad_value={pad_value})."
                )
    return circuits


def _single_circuit_too_large_message(
    *,
    depth: int,
    sequence_index: int,
    circuit_len: int,
    required_words: int,
    max_chunk_ints: int,
) -> str:
    return (
        f"Single circuit too large for one packed input-stream chunk: depth={depth} "
        f"Cliffords, sequence_index={sequence_index}, gate_count={circuit_len}, "
        f"required_words={required_words} (1 circuit-count header + 1 length + "
        f"{circuit_len} gates), available_capacity={max_chunk_ints}. "
        "Streaming cannot split a coherent circuit; reduce depth, raise "
        "max_chunk_ints (must stay below the OPX QUA variable budget), or reduce "
        "num_circuits_per_depth."
    )


def build_phase_folded_depth_chunks(
    circuits: Sequence[Sequence[int]],
    circuit_depths: Sequence[int],
    num_circuits_per_depth: int,
    max_chunk_ints: int,
) -> tuple[list[list[list[int]]], int]:
    """Greedily pack complete phase-folded circuits into per-depth length-delimited chunks.

    Depth boundaries and circuits are never split. Returns ``(chunks_per_depth, declared_size)`` with unpadded
    sub-chunk packets; ``declared_size`` is the longest packet (padding is applied later).
    """
    capacity = validate_chunk_capacity(max_chunk_ints)
    n_per = _require_int(num_circuits_per_depth, what="num_circuits_per_depth")
    depths = [_require_int(d, what="circuit depth", context=f"index={i}") for i, d in enumerate(circuit_depths)]
    gates = validate_phase_folded_circuit_list(circuits, circuit_depths=depths, num_circuits_per_depth=n_per)

    chunks_per_depth: list[list[list[int]]] = []
    declared_size = 0
    for depth_idx, depth in enumerate(depths):
        group = gates[depth_idx * n_per : (depth_idx + 1) * n_per]
        sub_chunks_circuits: list[list[list[int]]] = []
        current: list[list[int]] = []
        for seq_idx, circuit in enumerate(group):
            required = packed_packet_words([circuit])
            if required > capacity:
                raise CircuitPackingError(
                    _single_circuit_too_large_message(
                        depth=depth,
                        sequence_index=seq_idx,
                        circuit_len=len(circuit),
                        required_words=required,
                        max_chunk_ints=capacity,
                    )
                )
            if current and packed_packet_words(current + [circuit]) > capacity:
                sub_chunks_circuits.append(current)
                current = []
            current.append(circuit)
        if current:
            sub_chunks_circuits.append(current)

        packed_sub = [pack_phase_folded_circuits(chunk, validate=False) for chunk in sub_chunks_circuits]
        for packet in packed_sub:
            declared_size = max(declared_size, len(packet))
        chunks_per_depth.append(packed_sub)
    return chunks_per_depth, declared_size


def flatten_phase_folded_chunks(
    chunks_per_depth: Sequence[Sequence[Sequence[int]]],
    declared_size: int,
    *,
    pad_value: int = PHASE_FOLDED_PAD_VALUE,
) -> list[list[int]]:
    """Depth-major list of sub-chunks, each padded to *declared_size* with *pad_value* after the last circuit."""
    return [
        pad_packet(sub_chunk, declared_size, pad_value=pad_value)
        for sub_chunks in chunks_per_depth
        for sub_chunk in sub_chunks
    ]

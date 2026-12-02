"""Lightweight file-system cache for pre-computed phase-folded RB circuits.

A key hashes the sequence parameters and the encoding identity (``RB_ENCODING_VERSION``, ``RB_COMPILER``), so a payload
written by an older encoding is never looked up under a current key. Each entry is a small JSON file holding gate-only
phase-folded opcodes (0-49) with their identity stamps and per-depth emitted-gate statistics.

A payload is a hit only if both stamps match the current identity. Pre-v5 files (XY v3, XZ v4) are read for statistics
only, through :func:`try_load_legacy_statistics`; their opcodes are never returned. Packed packets are built after load,
so a later change in chunk capacity does not retranspile.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .packing import (
    CURRENT_IDENTITY,
    HISTORICAL_COMPILERS,
    HISTORICAL_ENCODING_VERSIONS,
    RB_BASIS_GATES,
    RB_COMPILER,
    RB_ENCODING_VERSION,
    CircuitPackingError,
    RBIdentity,
    SingleQubitBasis,
    validate_phase_folded_circuit_list,
)

__all__ = [
    "RB_BASIS_GATES",
    "cache_key",
    "historical_cache_key",
    "save",
    "try_load",
    "try_load_legacy_statistics",
    "try_load_statistics",
    "try_load_record_statistics",
]

_STATISTICS_KEYS = (
    "average_gates_per_clifford",
    "avg_1q_per_clifford",
    "avg_cz_per_clifford",
    "depth_summaries",
)

# Gate sets the pre-v5 keys were hashed with. Only used to reproduce those keys for statistics lookups.
_HISTORICAL_BASIS_GATES: dict[str, tuple[str, ...]] = {
    "XZ": ("cz", "rz", "sx", "x"),
    "XY": ("cz", "sx", "x", "ry", "y"),
}


def _key_blob(
    seed: int,
    circuit_depths: list[int],
    num_circuits_per_depth: int,
    target_gate: str | None,
) -> dict[str, Any]:
    blob_dict: dict[str, Any] = {
        "seed": seed,
        "circuit_depths": sorted(circuit_depths),
        "num_circuits_per_depth": num_circuits_per_depth,
    }
    if target_gate is not None:
        blob_dict["target_gate"] = target_gate
    return blob_dict


def _digest(blob_dict: dict[str, Any]) -> str:
    blob = json.dumps(blob_dict, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def cache_key(
    seed: int,
    circuit_depths: list[int],
    num_circuits_per_depth: int,
    *,
    target_gate: str | None = None,
) -> str:
    """Return the hex SHA-256 key of an RB sequence set under the current encoding identity.

    When *target_gate* is supplied the hash includes it, so standard and interleaved caches never collide.
    """
    blob_dict = _key_blob(seed, circuit_depths, num_circuits_per_depth, target_gate)
    blob_dict["encoding_version"] = RB_ENCODING_VERSION
    blob_dict["compiler"] = RB_COMPILER
    blob_dict["basis_gates"] = sorted(RB_BASIS_GATES)
    return _digest(blob_dict)


def historical_cache_key(
    seed: int,
    circuit_depths: list[int],
    num_circuits_per_depth: int,
    *,
    single_qubit_basis: SingleQubitBasis,
    target_gate: str | None = None,
) -> str:
    """Return the key a pre-v5 run wrote (XY v3 or XZ v4). Used to read its statistics only."""
    blob_dict = _key_blob(seed, circuit_depths, num_circuits_per_depth, target_gate)
    blob_dict["single_qubit_basis"] = single_qubit_basis
    blob_dict["encoding_version"] = HISTORICAL_ENCODING_VERSIONS[single_qubit_basis]
    blob_dict["basis_gates"] = sorted(_HISTORICAL_BASIS_GATES[single_qubit_basis])
    return _digest(blob_dict)


def _read_json(cache_dir: Path, key: str) -> dict[str, Any] | None:
    path = Path(cache_dir) / f"{key}.json"
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _is_current(data: dict[str, Any]) -> bool:
    version = data.get("encoding_version")
    return (
        not isinstance(version, bool)
        and isinstance(version, int)
        and version == RB_ENCODING_VERSION
        and data.get("compiler") == RB_COMPILER
    )


def try_load(cache_dir: Path, key: str) -> dict[str, Any] | None:
    """Return the executable payload of the current encoding, or *None* on a miss.

    Misses: missing or unreadable files, payloads stamped with another encoding or compiler (including unstamped),
    and any opcode outside the phase-folded alphabet. Such files are left on disk.
    """
    data = _read_json(cache_dir, key)
    if data is None or not _is_current(data):
        return None
    circuits = data.get("circuits_as_ints")
    if not isinstance(circuits, list):
        return None
    try:
        data["circuits_as_ints"] = validate_phase_folded_circuit_list(circuits)
    except CircuitPackingError:
        return None
    return data


def try_load_statistics(cache_dir: Path, key: str) -> dict[str, Any] | None:
    """Return gate statistics of the current encoding (never circuit opcodes), or *None*."""
    data = _read_json(cache_dir, key)
    if data is None or not _is_current(data):
        return None
    stats = {k: data[k] for k in _STATISTICS_KEYS if k in data}
    return stats or None


def try_load_legacy_statistics(
    cache_dir: Path,
    seed: int,
    circuit_depths: list[int],
    num_circuits_per_depth: int,
    *,
    single_qubit_basis: SingleQubitBasis,
    target_gate: str | None = None,
) -> dict[str, Any] | None:
    """Gate statistics of a pre-v5 run (XY v3 or XZ v4) under its historical key, or *None*.

    Returned for ``load_data`` reanalysis, so the EPG denominator of an old record stays the one it was acquired with.
    Opcodes are never returned.
    """
    key = historical_cache_key(
        seed, circuit_depths, num_circuits_per_depth, single_qubit_basis=single_qubit_basis, target_gate=target_gate
    )
    data = _read_json(cache_dir, key)
    if data is None:
        return None
    if data.get("encoding_version") != HISTORICAL_ENCODING_VERSIONS[single_qubit_basis]:
        return None
    if data.get("single_qubit_basis") != single_qubit_basis:
        return None
    stats = {k: data[k] for k in _STATISTICS_KEYS if k in data}
    return stats or None


def try_load_record_statistics(
    cache_dir: Path, seed: int, circuit_depths: list[int], num_circuits_per_depth: int, *, identity: RBIdentity | None
) -> dict[str, Any] | None:
    """Look up standard RB counts under the encoding that produced the saved shots."""
    if identity == CURRENT_IDENTITY:
        return try_load_statistics(cache_dir, cache_key(seed, circuit_depths, num_circuits_per_depth))
    for basis, version in HISTORICAL_ENCODING_VERSIONS.items():
        if identity == (version, HISTORICAL_COMPILERS[version]):
            return try_load_legacy_statistics(
                cache_dir, seed, circuit_depths, num_circuits_per_depth, single_qubit_basis=basis
            )
    return None


def save(cache_dir: Path, key: str, data: dict[str, Any]) -> None:
    """Atomically write *data* as JSON (write to tmp then rename), stamped with the current identity.

    Validates ``circuits_as_ints`` when present so the on-disk payload is gate-only and phase-folded.
    """
    payload = dict(data)
    payload["encoding_version"] = RB_ENCODING_VERSION
    payload["compiler"] = RB_COMPILER
    circuits = payload.get("circuits_as_ints")
    if circuits is not None:
        payload["circuits_as_ints"] = validate_phase_folded_circuit_list(circuits)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.json"
    fd, tmp_path = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

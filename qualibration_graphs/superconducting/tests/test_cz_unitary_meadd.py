"""Tests for the CZ unitary reconstruction analysis (40_cz_unitary_MEADD) against noise-free simulated circuits."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.cz_unitary_meadd.analysis import fit_raw_data, gate_unitary  # noqa: E402
from calibration_utils.cz_unitary_meadd.circuits import (  # noqa: E402
    EXP_FLOQUET,
    EXP_PHI,
    EXP_THETA_XX,
    EXP_THETA_YX,
    PREP_0P,
    PREP_10,
    PREP_P0,
    RO_XODD,
    RO_XX,
    RO_YODD,
    RO_YY,
    build_circuit_table,
)

_X = np.array([[0, 1], [1, 0]])
_Y = np.array([[0, -1j], [1j, 0]])


def _rot(axis, angle):
    return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * axis


def _rz(angle):
    return np.diag([np.exp(-1j * angle / 2), np.exp(1j * angle / 2)])


_PULSES = {
    None: np.eye(2),
    "x180": _rot(_X, np.pi),
    "y180": _rot(_Y, np.pi),
    "x90": _rot(_X, np.pi / 2),
    "y90": _rot(_Y, np.pi / 2),
    "-y90": _rot(_Y, -np.pi / 2),
}


def _pair(control, target):
    return np.kron(_PULSES[control], _PULSES[target])


def _corrected(raw_unitary, x_control, x_target):
    """The gate as used: raw gate, then the macro's virtual-Z corrections (phase_shift in units of 2π)."""
    return np.kron(_rz(-2 * np.pi * x_control), _rz(-2 * np.pi * x_target)) @ raw_unitary


def _simulate(rows, raw_unitary, x_control, x_target):
    """Joint probabilities [P00, P01, P10, P11] of every circuit, following the QUA program of the node.

    The CZ in the Bell-basis readout is taken as ideal.
    """
    used = _corrected(raw_unitary, x_control, x_target)
    preparations = {PREP_P0: ("y90", None), PREP_0P: (None, "y90"), PREP_10: ("x180", None)}
    cycles = {
        EXP_PHI: _pair("x180", "x180") @ used,
        EXP_THETA_XX: _pair("x180", "x180") @ raw_unitary,
        EXP_THETA_YX: _pair("y180", "x180") @ raw_unitary,
        EXP_FLOQUET: used,
    }
    probs = []
    for r in rows:
        psi = _pair(*preparations[r["prep"]]) @ np.array([1, 0, 0, 0], dtype=complex)
        psi = np.linalg.matrix_power(cycles[r["exp"]], r["ncz"]) @ psi
        if r["ro"] == RO_XX:
            psi = _pair("-y90", "-y90") @ psi
        elif r["ro"] == RO_YY:
            psi = _pair("x90", "x90") @ psi
        elif r["ro"] in (RO_XODD, RO_YODD):
            psi = np.diag([1, 1, 1, -1]) @ _pair(None, "-y90") @ psi
            psi = _pair("-y90" if r["ro"] == RO_XODD else "x90", "y90") @ psi
        probs.append(np.abs(psi) ** 2)
    return np.array(probs)


def _fit(raw_angles, x_control=0.0, x_target=0.0, correction_target="ideal_cz", max_cz_meadd=24):
    """Simulate the node for a raw gate (angles phi, theta, chi, gamma, zeta) and run the analysis."""
    rows = build_circuit_table(max_cz_meadd, 2, 20)
    probs = _simulate(rows, gate_unitary(*raw_angles), x_control, x_target)
    ds = xr.Dataset(
        {
            "probs": (("qubit_pair", "circuit", "outcome"), probs[None]),
            "phase_shift_control": ("qubit_pair", [x_control]),
            "phase_shift_target": ("qubit_pair", [x_target]),
        },
        coords={
            "qubit_pair": ["qA-qB"],
            **{name: ("circuit", [r[key] for r in rows]) for name, key in _COORDS.items()},
        },
    )
    node = SimpleNamespace(
        namespace={"qubit_pairs": [SimpleNamespace(name="qA-qB")]},
        parameters=SimpleNamespace(correction_target=correction_target),
    )
    return fit_raw_data(ds, node)[1]["qA-qB"]


_COORDS = {"experiment": "exp", "preparation": "prep", "readout": "ro", "ncz": "ncz"}


def _overlap(u, v):
    """|Tr(U† V)| / 4: 1 if the two unitaries are equal up to a global phase."""
    return abs(np.trace(u.conj().T @ v)) / 4


def _fitted_unitary(r):
    return gate_unitary(r.phi, r.theta, r.chi, r.gamma, r.zeta)


@pytest.mark.parametrize(
    "x_control, x_target",
    [(0.0, 0.0), (0.06, -0.03), (-0.12, 0.2)],
)
def test_known_angles_are_recovered(x_control, x_target):
    raw = (np.pi + 0.05, 0.03, 0.7, 0.1, 0.2)
    r = _fit(raw, x_control, x_target)

    assert r.success
    assert r.phi == pytest.approx(raw[0], abs=1e-3)
    assert r.theta == pytest.approx(raw[1], abs=1e-3)
    # gamma, zeta and chi describe the gate with the macro's virtual-Z corrections
    expected = {
        "gamma": raw[3] + np.pi * (x_control + x_target),
        "zeta": raw[4] - np.pi * (x_control - x_target),
        "chi": raw[2] + np.pi * (x_control - x_target),
    }
    for name, value in expected.items():
        assert np.angle(np.exp(1j * (getattr(r, name) - value))) == pytest.approx(0, abs=5e-3), name


@pytest.mark.parametrize(
    "raw, x_control, x_target",
    [
        # gamma outside [-π/2, π/2]: the fit reports the equivalent (γ, ζ, χ) + π
        ((np.pi + 0.05, 0.03, 0.7, 2.0, 0.2), 0.1, -0.2),
        # gamma of the raw gate and of the gate as used on opposite sides of π/2
        ((np.pi - 0.04, 0.04, -1.2, 1.4, -0.3), -0.06, -0.02),
    ],
)
def test_fitted_angles_describe_the_gate_as_used(raw, x_control, x_target):
    r = _fit(raw, x_control, x_target)

    assert r.success
    assert -np.pi <= r.chi < np.pi
    assert _overlap(_corrected(gate_unitary(*raw), x_control, x_target), _fitted_unitary(r)) == pytest.approx(
        1, abs=1e-5
    )


@pytest.mark.parametrize("correction_target", ["ideal_cz", "max_fidelity"])
def test_suggested_phase_shifts_zero_zeta_and_set_gamma(correction_target):
    raw = (np.pi + 0.08, 0.03, 0.7, 0.3, -0.25)
    first = _fit(raw, 0.04, -0.07, correction_target=correction_target)
    second = _fit(
        raw,
        first.suggested_phase_shift_control,
        first.suggested_phase_shift_target,
        correction_target=correction_target,
    )

    gamma_target = 0.0 if correction_target == "ideal_cz" else -(raw[0] - np.pi) / 2
    assert second.success
    assert second.zeta == pytest.approx(0, abs=5e-3)
    assert second.gamma == pytest.approx(gamma_target, abs=1e-3)
    assert second.fidelity == pytest.approx(first.corrected_fidelity, abs=1e-5)


@pytest.mark.parametrize("theta", [0.07, 0.1, 0.15, 0.2])
@pytest.mark.parametrize("chi", [0.0, 0.3, -2.0])
def test_theta_rotation_past_pi_is_fitted(theta, chi):
    # 4θ * max_cz_meadd / 2 > π: the theta circuits rotate past the opposite pole
    r = _fit((np.pi, theta, chi, 0.0, 0.1))

    assert r.success
    assert r.theta == pytest.approx(theta, rel=0.02)
    assert np.angle(np.exp(1j * (r.chi - chi))) == pytest.approx(0, abs=0.05)

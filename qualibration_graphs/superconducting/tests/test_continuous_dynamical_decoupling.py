"""Tests for the continuous DD (spin-locking) schedule, amplitude calibration, per-curve fit and Omega selection (06d_continuous_dynamical_decoupling)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.continuous_dynamical_decoupling import (  # noqa: E402
    Parameters,
    assign_spin_lock_coords,
    fit_spin_lock_data,
    get_spin_lock_schedule,
    mean_square_drive,
)
from calibration_utils.continuous_dynamical_decoupling.parameters import (
    get_durations_cc,
    pi_pulse_area,
    prep_operation,
)  # noqa: E402


def _op(length, amplitude=None, waveform=None):
    w = np.full(length, amplitude) if waveform is None else np.asarray(waveform)
    return SimpleNamespace(length=length, amplitude=amplitude, calculate_waveform=lambda: w)


def _qubit(name="q1", pi_area=9.0, T1=30e-6):
    t = np.arange(48)
    cos = 0.5 * (1 - np.cos(2 * np.pi * (t + 0.5) / 48))
    ops = {
        "x180": _op(48, waveform=cos * pi_area / cos.sum()),
        "x90": _op(48, waveform=cos * pi_area / cos.sum() / 2),
        "y90": _op(48, waveform=cos * pi_area / cos.sum() / 2),
    }
    return SimpleNamespace(name=name, T1=T1, xy=SimpleNamespace(operations=ops))


def _params(**lock):
    p = Parameters()
    for k, v in lock.items():
        setattr(p.lock, k, v)
    return p


# --- Schedule -------------------------------------------------------------------------------------------------------


def test_amplitude_scale_from_pi_area():
    q = _qubit(pi_area=9.0)
    assert pi_pulse_area(q) == pytest.approx(9.0)
    sch = get_spin_lock_schedule(_params(rabi_frequencies_mhz=[1.0, 4.0]), [q])
    # Omega = V / (2 A_pi) -> V = 2 * 9 V ns * 1e-3 /ns = 0.018 V -> scale 0.18 at 1 MHz
    np.testing.assert_allclose(sch["amplitude_scales"]["q1"], [0.18, 0.72])


def test_rejects_unreachable_rabi_frequency():
    with pytest.raises(ValueError, match="No Rabi frequency"):
        get_spin_lock_schedule(_params(rabi_frequencies_mhz=[12.0]), [_qubit(pi_area=9.0)])


def test_default_omegas_are_capped_by_the_weakest_qubit():
    """Default [1, 2, 4, 6, 8] MHz; Omegas above the lowest reachable maximum among the qubits are dropped."""
    assert Parameters().lock.rabi_frequencies_mhz == [1.0, 2.0, 4.0, 6.0, 8.0]
    strong, weak = _qubit("q1", pi_area=9.0), _qubit("q2", pi_area=13.5)  # max 11.1 and 7.4 MHz at 0.1 V
    sch = get_spin_lock_schedule(_params(), [strong, weak])
    np.testing.assert_allclose(sch["rabi_frequencies_mhz"], [1, 2, 4, 6])
    assert sch["dropped_rabi_frequencies_mhz"] == [8.0]
    assert sch["max_rabi_frequency_mhz"] == pytest.approx(7.41, abs=0.01)
    assert sch["durations_cc"]["parallel"].shape[0] == 4 and sch["amplitude_scales"]["q2"].shape == (4,)
    assert get_spin_lock_schedule(_params(), [strong])["dropped_rabi_frequencies_mhz"] == []


@pytest.mark.parametrize(
    "lock_axis, case, prep",
    [("y", "parallel", "x90"), ("y", "perpendicular", "y90"), ("x", "parallel", "y90"), ("x", "perpendicular", "x90")],
)
def test_prep_puts_state_parallel_or_perpendicular_to_lock(lock_axis, case, prep):
    assert prep_operation(lock_axis, case) == prep


def test_omegas_run_weakest_first_with_matching_scales():
    q = _qubit()
    sch = get_spin_lock_schedule(_params(rabi_frequencies_mhz=[4.0, 1.0, 2.0]), [q])
    np.testing.assert_allclose(sch["rabi_frequencies_mhz"], [1.0, 2.0, 4.0])
    np.testing.assert_allclose(sch["amplitude_scales"]["q1"], [0.18, 0.36, 0.72])
    assert sch["cases"] == ["parallel", "perpendicular"]
    shapes = {c: d.shape for c, d in sch["durations_cc"].items()}
    assert len(set(shapes.values())) == 1 and shapes["parallel"][0] == 3


def test_default_lock_length_per_case():
    sch = get_spin_lock_schedule(_params(), [_qubit(T1=30e-6)])
    assert sch["max_time_ns"] == {"parallel": pytest.approx(300e3), "perpendicular": pytest.approx(120e3)}
    assert 4 * sch["durations_cc"]["perpendicular"].max() <= 120e3 + 4


def test_run_time_estimate():
    from calibration_utils.continuous_dynamical_decoupling import estimate_run_time_s

    sch = get_spin_lock_schedule(_params(rabi_frequencies_mhz=[1.0]), [_qubit(T1=30e-6)])
    expected = 1e-9 * 300 * sum(float(np.sum(4.0 * d + 1000)) for d in sch["durations_cc"].values())
    assert estimate_run_time_s(sch, 300, 1000) == pytest.approx(expected)


def test_durations_start_at_zero_and_respect_minimum():
    cc = get_durations_cc(1000, 40)
    assert cc[0] == 0 and np.all(cc[1:] >= 4) and np.all(np.diff(cc) > 0)


@pytest.mark.parametrize("f_mhz", [0.25, 1.0, 3.0, 10.0])
def test_perpendicular_durations_are_whole_rabi_periods(f_mhz):
    cc = get_durations_cc(100e3, 40, rabi_frequency_mhz=f_mhz)
    periods = 4 * cc * f_mhz * 1e-3
    # Within the 4 ns rounding of each point (no accumulated drift)
    np.testing.assert_allclose(periods, np.round(periods), atol=2 * f_mhz * 1e-3 + 1e-9)


def test_rotary_echo_durations_split_in_two_valid_halves():
    sch = get_spin_lock_schedule(_params(rotary_echo=True), [_qubit()])
    for d in sch["durations_cc"].values():
        nz = d[d > 0]
        assert np.all(nz % 2 == 0) and np.all(nz // 2 >= 4)


def test_power_report_default_is_gentler_than_pi_train():
    q = _qubit()
    sch = get_spin_lock_schedule(_params(), [q])
    p = mean_square_drive(sch, [q])["q1"]
    assert p["lock"] == pytest.approx((0.1 * sch["amplitude_scales"]["q1"].max()) ** 2)
    assert 0 < p["lock"] < p["pi_train"]


def test_coords_shape_matches_fit():
    q = _qubit()
    sch = get_spin_lock_schedule(_params(rabi_frequencies_mhz=[1.0, 2.0]), [q])
    n = sch["durations_cc"]["parallel"].shape[1]
    ds = xr.Dataset(
        {"I": (("qubit", "initial_state", "rabi_frequency", "point"), np.zeros((1, 2, 2, n)))},
        coords={"qubit": ["q1"], "initial_state": sch["cases"], "rabi_frequency": [1.0, 2.0], "point": range(n)},
    )
    ds = assign_spin_lock_coords(ds, sch)
    assert ds.time.shape == (1, 2, 2, n) and ds.amplitude_scale.shape == (1, 2)
    np.testing.assert_allclose(
        ds.time.sel(initial_state="perpendicular").values[0], 4 * sch["durations_cc"]["perpendicular"]
    )


# --- Fit and selection ----------------------------------------------------------------------------------------------


def _synthetic(T_par, T_perp, floors=None, noise=0.001, seed=0):
    """Signal (qubit, initial_state, rabi_frequency, point) with per-case T1rho and optional per-Omega floor offsets."""
    rng = np.random.default_rng(seed)
    f = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    t = np.linspace(0, 4 * max(max(T_par), max(T_perp)), 40)
    floors = np.zeros(len(f)) if floors is None else np.asarray(floors)
    y = np.stack([0.5 * np.exp(-t[None, :] / np.asarray(T)[:, None]) + 0.5 + floors[:, None] for T in (T_par, T_perp)])
    y = y + noise * rng.standard_normal(y.shape)
    return xr.DataArray(
        y[None],
        dims=("qubit", "initial_state", "rabi_frequency", "point"),
        coords={
            "qubit": ["q1"],
            "initial_state": ["parallel", "perpendicular"],
            "rabi_frequency": f,
            "point": range(len(t)),
            "time": (
                ("qubit", "initial_state", "rabi_frequency", "point"),
                np.broadcast_to(t, (1, 2, len(f), len(t))).copy(),
            ),
        },
    )


def test_average_is_harmonic_mean_of_cases():
    T_par = [10e3, 20e3, 40e3, 55e3, 60e3]
    T_perp = [10e3, 15e3, 20e3, 30e3, 30e3]
    ds_fit, _ = fit_spin_lock_data(_synthetic(T_par, T_perp))
    expected = 2 / (1 / np.array(T_par) + 1 / np.array(T_perp))
    np.testing.assert_allclose(ds_fit.T1rho_avg.sel(qubit="q1").values, expected, rtol=0.1)


def test_selection_uses_the_average_not_the_best_case():
    # Parallel keeps improving, but perpendicular saturates at 2 MHz: the average saturates at 2-4 MHz
    T_par = [10e3, 20e3, 40e3, 55e3, 60e3]
    T_perp = [10e3, 15e3, 30e3, 30e3, 30e3]
    _, res = fit_spin_lock_data(_synthetic(T_par, T_perp), max_relative_T1rho_loss=0.15, uncertainty_margin_sigma=0)
    r = res["q1"]
    assert r.success
    assert r.rabi_frequency in (pytest.approx(2e6), pytest.approx(4e6))
    assert set(r.T1rho) == {"parallel", "perpendicular"}
    assert r.T1rho_avg == pytest.approx(2 / (1 / r.T1rho["parallel"] + 1 / r.T1rho["perpendicular"]), rel=1e-6)


def test_per_curve_floor_is_not_biased_by_drive_dependent_level():
    """#103 failure mode: the strong-drive curves settle higher; with their own floor, T1rho is not inflated."""
    T = [10e3, 20e3, 40e3, 50e3, 55e3]
    floors = [0, 0, 0.05, 0.05, 0.08]
    ds_fit, res = fit_spin_lock_data(_synthetic(T, T, floors=floors))
    np.testing.assert_allclose(ds_fit.T1rho.sel(qubit="q1", initial_state="parallel").values, T, rtol=0.1)
    # Flagged for information, but still used
    assert res["q1"].floor_shifted["parallel"]
    assert res["q1"].rabi_frequency_best == pytest.approx(8e6)


def test_single_case_average_equals_that_case():
    sig = _synthetic([10e3, 20e3, 40e3, 50e3, 55e3], [10e3] * 5).sel(initial_state=["parallel"])
    ds_fit, res = fit_spin_lock_data(sig)
    np.testing.assert_allclose(
        ds_fit.T1rho_avg.sel(qubit="q1").values, ds_fit.T1rho.sel(qubit="q1", initial_state="parallel").values
    )
    assert res["q1"].cases == ["parallel"]


# --- Temporary lock pulse -------------------------------------------------------------------------------------------


def test_lock_needs_no_operation_in_the_state():
    """The qubit has no square pulse; the lock amplitude comes from lock.max_amplitude (amp() scale at most 2)."""
    from calibration_utils.continuous_dynamical_decoupling.parameters import LOCK_OPERATION

    q = _qubit(pi_area=9.0)
    sch = get_spin_lock_schedule(_params(max_amplitude=0.4), [q])
    assert sch["lock_operation"] == LOCK_OPERATION and sch["lock_amplitude"] == pytest.approx(0.2)
    # Omega_max = 0.4 V / (2 * 9 V ns) = 22.2 MHz: all default Omegas reachable
    assert sch["dropped_rabi_frequencies_mhz"] == []
    np.testing.assert_allclose(sch["amplitude_scales"]["q1"][0], 2 * 9.0 * 1e-3 / 0.2)


def test_lock_pulse_is_added_and_removed():
    from calibration_utils.continuous_dynamical_decoupling import add_lock_pulse, remove_lock_pulse
    from calibration_utils.continuous_dynamical_decoupling.parameters import LOCK_OPERATION, LOCK_PULSE_LENGTH_NS

    q = _qubit()
    before = set(q.xy.operations)
    add_lock_pulse([q], 0.1)
    pulse = q.xy.operations[LOCK_OPERATION]
    assert pulse.amplitude == 0.1 and pulse.length == LOCK_PULSE_LENGTH_NS
    remove_lock_pulse([q])
    remove_lock_pulse([q])  # idempotent
    assert set(q.xy.operations) == before


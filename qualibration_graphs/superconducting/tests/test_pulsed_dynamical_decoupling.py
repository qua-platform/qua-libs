"""Tests for the pulsed DD sweep schedule, fit and tau selection (06c_pulsed_dynamical_decoupling)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.pulsed_dynamical_decoupling import (  # noqa: E402
    assign_tau_schedule_coords,
    fit_dd_tau_data,
    get_tau_sweep_schedule,
    get_tau_values,
)
from calibration_utils.pulsed_dynamical_decoupling.analysis import fit_tau_raw_data  # noqa: E402
from calibration_utils.pulsed_dynamical_decoupling.parameters import (  # noqa: E402
    Parameters,
    restore_parameter_groups,
)
from quam_builder.architecture.superconducting.custom_gates.dynamical_decoupling import (  # noqa: E402
    dd_block_steps,
    get_dd_sequence,
)


def _qubit(name="q1", t_pi=48, ops=("x90", "y90", "x180", "y180")):
    ops = {op: SimpleNamespace(length=t_pi) for op in ops}
    return SimpleNamespace(name=name, T1=40e-6, xy=SimpleNamespace(operations=ops))


def _params(**seq):
    p = Parameters()
    for k, v in seq.items():
        setattr(p.sequence, k, v)
    return p


def test_default_tau_values_are_valid():
    tau = get_tau_values(_params())
    assert tau[0] == 16 and np.all(tau % 4 == 0) and np.all(np.diff(tau) > 0)


@pytest.mark.parametrize("bad", [[10], [20, 30], [8]])
def test_tau_values_reject_bad_input(bad):
    with pytest.raises(ValueError):
        get_tau_values(_params(tau_ns=bad))


@pytest.mark.parametrize("name", ["CPMG", "XY4", "XY8"])
def test_block_has_exact_tau_spacing(name):
    """Each scanned tau plays one block tau - P - 2tau - ... - P - tau exactly (quam-builder block, as the macro)."""
    schedule = get_tau_sweep_schedule(_params(sequence=name, tau_ns=[16, 100, 1000]), [_qubit()])
    p = get_dd_sequence(name).pulses_per_block
    for tau in schedule["tau_ns"]:
        waits = [4 * s[1] for s in dd_block_steps(1, name, int(tau) // 4) if s[0] == "wait"]
        assert waits == [tau] + [2 * tau] * (p - 1) + [tau]


def test_time_axis_spans_max_time_for_every_tau():
    q1, q2 = _qubit("q1", 40), _qubit("q2", 48)
    p = _params(tau_ns=[16, 200, 2000])
    p.sweep.max_time_us, p.sweep.num_time_points = 50.0, 20
    schedule = get_tau_sweep_schedule(p, [q1, q2])
    ds = xr.Dataset(
        {"I": (("qubit", "tau", "point"), np.zeros((2, 3, 20)))},
        coords={"qubit": ["q1", "q2"], "tau": schedule["tau_ns"], "point": range(20)},
    )
    ds = assign_tau_schedule_coords(ds, schedule)
    t_end = ds.time.isel(point=-1).values
    assert np.all(ds.time.isel(point=0).values == 0)
    assert np.all(np.abs(t_end - 50e3) < 2 * 4 * (2 * 2000 + 48))  # within one block of the target
    # Same blocks for both qubits, longer pi pulse -> longer time
    assert np.all(ds.time.sel(qubit="q2") >= ds.time.sel(qubit="q1"))


def _synthetic(T2_ns, alpha=1.0, floor=None, noise=0.003, seed=0):
    """Single-state signal (qubit, tau, point); fit_dd_tau_data treats it as the "parallel" state."""
    rng = np.random.default_rng(seed)
    tau = np.array([16, 32, 64, 128, 256, 512, 1024])
    t = np.linspace(0, 3 * max(T2_ns), 40)
    time = np.broadcast_to(t, (1, len(tau), len(t))).copy()
    floor = np.zeros(len(tau)) if floor is None else np.asarray(floor)
    y = 0.5 * np.exp(-((t[None, :] / np.asarray(T2_ns)[:, None]) ** alpha)) + 0.5 + floor[:, None]
    y = y + noise * rng.standard_normal(y.shape)
    return xr.DataArray(
        y[None],
        dims=("qubit", "tau", "point"),
        coords={"qubit": ["q1"], "tau": tau, "point": range(len(t)), "time": (("qubit", "tau", "point"), time)},
    )


def test_fit_recovers_T2_per_tau():
    T2 = [40e3, 42e3, 41e3, 38e3, 30e3, 20e3, 12e3]
    ds_fit, _ = fit_dd_tau_data(_synthetic(T2))
    np.testing.assert_allclose(ds_fit.T2.sel(qubit="q1", initial_state="parallel").values, T2, rtol=0.1)


def test_state_discrimination_reads_the_measured_state():
    """With use_state_discrimination the measured "state" sits next to the "initial_state" axis."""
    T2 = [40e3, 42e3, 41e3, 38e3, 30e3, 20e3, 12e3]
    one = _synthetic(T2)
    signal = xr.concat(
        [one, one], dim=xr.DataArray(["parallel", "perpendicular"], dims="initial_state", name="initial_state")
    )
    ds = xr.Dataset({"state": signal})
    p = Parameters()
    p.use_state_discrimination = True
    p.visualization.show_noise_spectrum = False
    node = SimpleNamespace(parameters=p, namespace={"qubits": [_qubit("q1")]})
    ds_fit, fit_results = fit_tau_raw_data(ds, node)
    np.testing.assert_allclose(ds_fit.T2.sel(qubit="q1", initial_state="perpendicular").values, T2, rtol=0.1)
    assert "state" not in ds_fit.dims and "state" not in ds_fit.coords  # only the initial_state axis
    assert "q1" in fit_results


def test_selection_is_longest_tau_within_loss():
    # Plateau up to 64 ns, then T2 falls: 128 ns loses 10%, so 64 ns is selected with a 5% budget
    T2 = [40e3, 40e3, 40e3, 36e3, 30e3, 20e3, 12e3]
    _, res = fit_dd_tau_data(_synthetic(T2, noise=0.001), max_relative_T2_loss=0.05, uncertainty_margin_sigma=0)
    r = res["q1"]
    assert r.success
    assert r.tau_opt == pytest.approx(64e-9)
    assert r.T2_avg == pytest.approx(40e-6, rel=0.05)
    assert r.T2["parallel"] == pytest.approx(r.T2_avg)
    # Looser budget moves the selection to a longer tau
    _, res = fit_dd_tau_data(_synthetic(T2, noise=0.001), max_relative_T2_loss=0.15, uncertainty_margin_sigma=0)
    assert res["q1"].tau_opt == pytest.approx(128e-9)


def test_pulse_error_dip_at_short_tau_is_flagged_at_edge_only_if_best_is_shortest():
    T2 = [30e3, 38e3, 40e3, 40e3, 30e3, 20e3, 12e3]  # short tau hurt by pulse errors
    _, res = fit_dd_tau_data(_synthetic(T2, noise=0.001), uncertainty_margin_sigma=0)
    assert not res["q1"].at_boundary
    assert res["q1"].tau_best in (pytest.approx(64e-9), pytest.approx(128e-9))


def test_floor_shift_is_excluded():
    T2 = [40e3, 40e3, 40e3, 40e3, 30e3, 20e3, 12e3]
    floor = [0.15, 0, 0, 0, 0, 0, 0]  # shortest tau settles elsewhere (leakage/heating)
    ds_fit, res = fit_dd_tau_data(_synthetic(T2, floor=floor, noise=0.001))
    assert bool(ds_fit.floor_shifted.sel(qubit="q1", initial_state="parallel").values[0])
    assert res["q1"].floor_shifted_tau["parallel"] == [pytest.approx(16e-9)]
    assert float(ds_fit.floor_shift.sel(qubit="q1", initial_state="parallel").isel(tau=0)) == pytest.approx(
        0.15, abs=0.02
    )


def test_slow_decay_short_span_uses_shared_floor():
    """Run #94 failure mode: slow curves stop at ~0.3 coherence; the shared floor (from fast curves) pins them."""
    T2 = [40e3, 40e3, 40e3, 25e3, 18e3, 10e3, 8e3]
    sig = _synthetic(T2, noise=0.003)
    t = np.linspace(0, 60e3, 40)  # 60 us only
    sig = sig.assign_coords(time=(("qubit", "tau", "point"), np.broadcast_to(t, sig.shape).copy()))
    y = 0.5 * np.exp(-t[None, :] / np.asarray(T2)[:, None]) + 0.5
    sig = sig.copy(data=(y + 0.003 * np.random.default_rng(1).standard_normal(y.shape))[None])
    ds_fit, _ = fit_dd_tau_data(sig)
    f = ds_fit.sel(qubit="q1", initial_state="parallel")
    np.testing.assert_allclose(f.T2.values[:3], 40e3, rtol=0.15)
    assert np.all(f.T2_error.values[:3] < 0.15 * 40e3)


def test_noisy_point_cannot_be_the_best():
    T2 = [40e3, 40e3, 40e3, 36e3, 30e3, 20e3, 12e3]
    ds_fit, _ = fit_dd_tau_data(_synthetic(T2, noise=0.001), uncertainty_margin_sigma=0)
    # Fake a huge, very uncertain T2 at the shortest tau: it must not become the reference
    ds_fit["T2_avg"].loc[dict(qubit="q1", tau=16)] = 80e3
    ds_fit["T2_avg_error"].loc[dict(qubit="q1", tau=16)] = 40e3
    from calibration_utils.pulsed_dynamical_decoupling.analysis import _select_tau

    _, res = _select_tau(ds_fit, 0.05, 1.0)
    assert res["q1"].tau_best != pytest.approx(16e-9)
    assert res["q1"].T2_avg_best == pytest.approx(40e-6, rel=0.1)


def test_default_max_time_follows_T1():
    from calibration_utils.pulsed_dynamical_decoupling.parameters import get_max_time_ns

    q1, q2 = _qubit("q1"), _qubit("q2")
    q2.T1 = 25e-6
    assert get_max_time_ns(_params(), [q1, q2]) == pytest.approx(6 * 40e3)
    q1.T1 = q2.T1 = None
    assert get_max_time_ns(_params(), [q1, q2]) == pytest.approx(100e3)
    p = _params()
    p.sweep.max_time_us = 50.0
    assert get_max_time_ns(p, [q1]) == pytest.approx(50e3)


def test_shifted_curve_does_not_bias_shared_floor():
    T2 = [40e3, 40e3, 40e3, 40e3, 30e3, 20e3, 12e3]
    floor = [0.15, 0, 0, 0, 0, 0, 0]
    ds_fit, res = fit_dd_tau_data(_synthetic(T2, floor=floor, noise=0.001))
    f = ds_fit.sel(qubit="q1", initial_state="parallel")
    assert float(f.offset.isel(tau=1)) == pytest.approx(0.5, abs=0.01)  # shared floor of the clean curves
    assert float(f.offset.isel(tau=0)) == pytest.approx(0.65, abs=0.02)  # shifted curve keeps its own floor
    np.testing.assert_allclose(f.T2.values[1:], T2[1:], rtol=0.1)


def test_states_select_prep_pulse_relative_to_reference_axis():
    from calibration_utils.pulsed_dynamical_decoupling.parameters import prep_operation, reference_axis

    assert reference_axis(get_dd_sequence("CPMG")) == "y"  # y180 pulses
    assert reference_axis(get_dd_sequence("XY4")) == "x"  # first pulse x180
    assert prep_operation("CPMG", "parallel") == "x90"  # state along y
    assert prep_operation("CPMG", "perpendicular") == "y90"  # state along x
    assert prep_operation("XY4", "parallel") == "y90"  # state along x
    assert prep_operation("XY4", "perpendicular") == "x90"
    with pytest.raises(ValueError):
        prep_operation("CPMG", "z")


def test_schedule_records_states_and_checks_operation():
    q = _qubit(ops=("x90", "x180", "y180"))  # no y90: the perpendicular CPMG state cannot be prepared
    with pytest.raises(ValueError, match="y90"):
        get_tau_sweep_schedule(_params(), [q])
    assert get_tau_sweep_schedule(_params(initial_states=["parallel"]), [q])["states"] == ["parallel"]
    sch = get_tau_sweep_schedule(_params(), [_qubit()])
    assert sch["states"] == ["parallel", "perpendicular"] and sch["reference_axis"] == "y"
    assert sch["prep_operations"] == {"parallel": "x90", "perpendicular": "y90"}


def test_average_over_states_is_harmonic_and_drives_selection():
    T_par = [40e3, 40e3, 40e3, 36e3, 30e3, 20e3, 12e3]
    T_perp = [10e3, 20e3, 30e3, 34e3, 30e3, 20e3, 12e3]  # CPMG-like: pulse errors at short tau
    sig = xr.concat([_synthetic(T_par, noise=0.001), _synthetic(T_perp, noise=0.001, seed=1)], dim="initial_state")
    sig = sig.assign_coords(initial_state=["parallel", "perpendicular"]).transpose(
        "qubit", "initial_state", "tau", "point"
    )
    ds_fit, res = fit_dd_tau_data(sig, max_relative_T2_loss=0.05, uncertainty_margin_sigma=0)
    expected = 2 / (1 / np.array(T_par) + 1 / np.array(T_perp))
    np.testing.assert_allclose(ds_fit.T2_avg.sel(qubit="q1").values, expected, rtol=0.1)
    r = res["q1"]
    assert r.tau_best in (pytest.approx(64e-9), pytest.approx(128e-9))  # not where only the parallel state peaks
    assert set(r.T2) == {"parallel", "perpendicular"}


def test_one_outlier_curve_does_not_flag_the_others():
    """qB3 #118: one curve settles far below the rest; only it is flagged, the others keep the shared floor."""
    T2 = [50e3, 45e3, 40e3, 40e3, 30e3, 20e3, 12e3]
    floor = [0, 0, 0, -0.3, 0, 0, 0]
    ds_fit, res = fit_dd_tau_data(_synthetic(T2, floor=floor, noise=0.001))
    flagged = ds_fit.floor_shifted.sel(qubit="q1", initial_state="parallel").values
    assert flagged.tolist() == [False, False, False, True, False, False, False]
    keep = [0, 1, 2, 4, 5, 6]
    np.testing.assert_allclose(
        ds_fit.T2.sel(qubit="q1", initial_state="parallel").values[keep], np.array(T2)[keep], rtol=0.15
    )


def test_noise_spectrum_recovers_power_law():
    """T2(tau) generated from S_f = A (1 MHz / f)^beta with T1: the fit returns A and beta (parallel state)."""
    A, beta, T1, t_pi = 2e3, 1.0, 40e-6, 48.0
    tau = np.array([16, 32, 64, 128, 256, 512, 1024])
    f0 = 1e9 / (2 * (2 * tau + t_pi))
    gamma_phi = 8 * A * (1e6 / f0) ** beta
    T2_ns = 1e9 / (gamma_phi + 1 / (2 * T1))
    ds_fit, res = fit_dd_tau_data(
        _synthetic(T2_ns, noise=0.0005), T1={"q1": T1}, pi_length_ns={"q1": t_pi}, fit_noise_spectrum=True
    )
    np.testing.assert_allclose(ds_fit.noise_frequency.sel(qubit="q1").values, f0)
    r = res["q1"]
    assert r.noise_exponent == pytest.approx(beta, abs=0.2)
    assert r.noise_amplitude == pytest.approx(A, rel=0.3)


def test_noise_spectrum_is_nan_without_pi_length():
    ds_fit, res = fit_dd_tau_data(_synthetic([40e3] * 7))
    assert np.all(np.isnan(ds_fit.noise_frequency.values)) and np.isnan(res["q1"].noise_amplitude)


def _t2_from_spectrum(S_f, T1=40e-6, t_pi=48.0):
    tau = np.array([16, 32, 64, 128, 256, 512, 1024])
    f0 = 1e9 / (2 * (2 * tau + t_pi))
    return 1e9 / (8 * S_f(f0) + 1 / (2 * T1)), f0


def test_lorentzian_spectrum_is_recognised():
    """Flat-then-rolling-off spectrum (one correlation time): the Lorentzian wins and returns S0 and f_c."""
    S0, fc = 2000.0, 1.5e6
    T2_ns, f0 = _t2_from_spectrum(lambda f: S0 / (1 + (f / fc) ** 2))
    _, res = fit_dd_tau_data(_synthetic(T2_ns, noise=0.0005), T1={"q1": 40e-6}, pi_length_ns={"q1": 48.0})
    r = res["q1"]
    assert r.noise_model == "lorentzian"
    assert r.noise_lorentzian_level == pytest.approx(S0, rel=0.25)
    assert r.noise_lorentzian_corner == pytest.approx(fc, rel=0.35)


def test_power_law_spectrum_is_still_chosen_as_power_law():
    T2_ns, _ = _t2_from_spectrum(lambda f: 2000.0 * (1e6 / f) ** 1.0)
    _, res = fit_dd_tau_data(_synthetic(T2_ns, noise=0.0005), T1={"q1": 40e-6}, pi_length_ns={"q1": 48.0})
    assert res["q1"].noise_model == "power_law"


def test_parameter_groups_are_restored_after_loading():
    """load_from_id rebuilds parameters without validation: nested groups come back as dicts."""
    from calibration_utils.continuous_dynamical_decoupling import Parameters as CwParameters
    from calibration_utils.pulsed_dynamical_decoupling import restore_parameter_groups

    for cls, attr in ((Parameters, "decision"), (CwParameters, "lock")):
        loaded = cls.model_construct(**cls().model_dump())
        assert isinstance(getattr(loaded, attr), dict)
        restore_parameter_groups(loaded)
        assert not isinstance(getattr(loaded, attr), dict)
    assert loaded.lock.rotary_echo is True and loaded.decision.max_relative_T1rho_loss == 0.05


# --- Choice of macros["dd"] -----------------------------------------------------------------------------------------


def test_dd_reference_picks_the_longest_t2():
    from quam_builder.architecture.superconducting.custom_gates import DDCwMacro, DDMacro, EchoMacro
    from quam_builder.architecture.superconducting.qubit import FixedFrequencyTransmon
    from calibration_utils.pulsed_dynamical_decoupling import select_dd_reference

    q = FixedFrequencyTransmon(id="q0")
    assert select_dd_reference(q) == "dd_echo"  # nothing known: the echo, added if missing
    assert isinstance(q.macros["dd"], EchoMacro)
    q.macros["dd_pulsed"], q.macros["dd_cw"] = DDMacro(tau=48e-9), DDCwMacro()
    q.T2echo, q.T2dd, q.T2dd_cw = 20e-6, 80e-6, 60e-6
    assert select_dd_reference(q) == "dd_pulsed" and q.macros.get_raw_value("dd") == "#./dd_pulsed"
    q.T2dd_cw = 90e-6
    assert select_dd_reference(q) == "dd_cw"
    q.T2echo = 100e-6
    assert select_dd_reference(q) == "dd_echo"
    q.T2echo, q.T2dd, q.T2dd_cw = 40e-6, 41e-6, None
    assert select_dd_reference(q, {"dd_pulsed": 2e-6}) == "dd_echo"  # better, but within one sigma
    assert select_dd_reference(q, {"dd_pulsed": 0.5e-6}) == "dd_pulsed"

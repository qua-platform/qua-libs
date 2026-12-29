"""Tests for the analysis of node 28_chi_kappa_power on synthetic ac Stark shift data."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.chi_kappa_power import Parameters, fit_raw_data, process_raw_dataset  # noqa: E402
from calibration_utils.chi_kappa_power.analysis import stark_shift_lorentzian  # noqa: E402

CHI, KAPPA, N_BAR, F_R = -1.0e6, 0.6e6, 10.0, 7.0e9


def test_chi_kappa_and_photon_number_are_recovered():
    drive = np.arange(-3e6, 3e6, 0.06e6)
    probe = np.arange(-35e6, 5e6, 0.1e6)
    state = np.zeros((1, 2, drive.size, probe.size))
    # The dressed resonances sit at -chi for "g" and +chi for "e" around the readout frequency
    for j, center in enumerate([-CHI, CHI]):
        shift = stark_shift_lorentzian(drive, 2 * CHI * N_BAR, center, KAPPA, 0.0)
        flip = 0.8 / (1 + ((probe[None, :] - shift[:, None]) / 1.5e6) ** 2)
        # The raw signal is the probability of |e>, so it is inverted for a qubit prepared in "e"
        state[0, j] = flip if j == 0 else 1 - flip

    ds = xr.Dataset(
        {"state": (["qubit", "initial_state", "resonator_detuning", "qubit_detuning"], state)},
        coords={"qubit": ["q1"], "initial_state": ["g", "e"], "resonator_detuning": drive, "qubit_detuning": probe},
    )
    qubit = SimpleNamespace(
        name="q1", chi=None, xy=SimpleNamespace(RF_frequency=5.0e9), resonator=SimpleNamespace(RF_frequency=F_R)
    )
    node = SimpleNamespace(parameters=Parameters(use_state_discrimination=True), namespace={"qubits": [qubit]})

    _, results = fit_raw_data(process_raw_dataset(ds, node), node)
    result = results["q1"]

    assert result.success
    assert result.chi == pytest.approx(CHI, rel=0.02)
    assert result.kappa == pytest.approx(KAPPA, rel=0.05)
    assert result.photon_number == pytest.approx(N_BAR, rel=0.05)
    assert result.resonator_frequency == pytest.approx(F_R, abs=0.02e6)

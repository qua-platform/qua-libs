"""Tests for the fit helpers shared by the pulsed (06c) and continuous (06d) DD nodes.

The DD sequences and their pulse train are tested in quam-builder (custom_gates/dynamical_decoupling).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.pulsed_dynamical_decoupling.fitting import fit_noise_power_law  # noqa: E402


def test_noise_power_law_fit():
    f = np.linspace(0.5e6, 6e6, 12)
    psd = 2000 * (1e6 / f) ** 0.9 + 400
    rng = np.random.default_rng(0)
    noisy = psd * (1 + 0.03 * rng.standard_normal(f.size))
    res = fit_noise_power_law(f, noisy, 0.03 * noisy, alpha=np.ones(f.size))
    assert abs(res["amplitude"] / 2000 - 1) < 0.15
    assert abs(res["exponent"] - 0.9) < 0.15
    assert abs(res["floor"] / 400 - 1) < 0.3
    # Unreliable (alpha > 1.5) and invalid points are excluded; too few points -> no fit
    alpha = np.array([2.0] * 9 + [1.0] * 3)
    assert fit_noise_power_law(f, noisy, 0.03 * noisy, alpha=alpha) is None
    # A rising spectrum cannot be described by a decaying power law: no fit instead of a degenerate one
    rising = 500 * (f / 1e6) ** 1.5
    assert fit_noise_power_law(f, rising, 0.03 * rising) is None

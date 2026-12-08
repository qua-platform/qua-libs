"""Tests for the DD pulse sequences and the shared fit helpers (pulsed_dynamical_decoupling)."""

import re
from types import SimpleNamespace
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_utils.pulsed_dynamical_decoupling import DD_SEQUENCES, get_dd_sequence  # noqa: E402
from calibration_utils.pulsed_dynamical_decoupling.fitting import fit_noise_power_law  # noqa: E402


def _waits(steps):
    return [s[1] for s in steps if s[0] == "wait"]


# --- Sequences ---------------------------------------------------------------------------------------------------


def test_sequence_block_sizes():
    assert {name: s.pulses_per_block for name, s in DD_SEQUENCES.items()} == {
        "CPMG": 2,
        "XY4": 4,
        "XY8": 8,
        "XY16": 16,
    }


def test_sequence_pulse_order():
    assert DD_SEQUENCES["CPMG"].pulse_train(4) == [("y180", 0.0)] * 4
    assert DD_SEQUENCES["XY4"].pulse_train(8) == [("x180", 0.0), ("y180", 0.0)] * 4
    xy8 = [op for op, _ in DD_SEQUENCES["XY8"].pulse_train(8)]
    assert xy8 == ["x180", "y180", "x180", "y180", "y180", "x180", "y180", "x180"]
    xy16 = DD_SEQUENCES["XY16"].pulse_train(16)
    assert [op for op, _ in xy16] == xy8 * 2
    assert [ph for _, ph in xy16] == [0.0] * 8 + [180.0] * 8


def test_pulse_train_rejects_partial_blocks():
    with pytest.raises(ValueError, match="multiple of 4"):
        DD_SEQUENCES["XY4"].pulse_train(6)


def test_unknown_sequence():
    with pytest.raises(ValueError, match="Unknown DD sequence"):
        get_dd_sequence("UDD")


@pytest.mark.parametrize("name", list(DD_SEQUENCES))
@pytest.mark.parametrize("free_cc", [400, 401, 403, 457])
def test_window_spacing_is_uniform_including_boundaries(name, free_cc):
    """Gaps between pulses (also across two consecutive windows) differ by at most one clock cycle, and the waits add
    up to exactly the free evolution time."""
    sequence = DD_SEQUENCES[name]
    n = 16
    steps = sequence.window_steps(n, free_cc)
    waits = _waits(steps)
    assert sum(waits) == free_cc
    assert [s[0] for s in steps] == ["wait", "play"] * n + ["wait"]
    gaps = waits[1:-1] + [waits[-1] + waits[0]]  # inner gaps + gap across the window boundary
    assert max(gaps) - min(gaps) <= 1
    assert min(waits) >= 4


def test_window_rejects_too_short_spacing():
    with pytest.raises(ValueError, match="minimum"):
        DD_SEQUENCES["CPMG"].window_steps(4, 4 * 7)  # 7 cycles per gap < 8


def test_play_generates_strict_timing_qua():
    """Build the QUA code with a stand-in qubit and check the loop body and phase handling."""
    from qm import generate_qua_script
    from qm.qua import declare, frame_rotation_2pi, play, program, wait

    xy = SimpleNamespace(
        play=lambda op: play(op, "q1.xy"),
        wait=lambda cc: wait(cc, "q1.xy"),
        frame_rotation_2pi=lambda angle: frame_rotation_2pi(angle, "q1.xy"),
    )
    with program() as prog:
        n_windows, j = declare(int, value=3), declare(int)
        DD_SEQUENCES["XY16"].play(SimpleNamespace(xy=xy), n_windows, j, n_pulses=16, free_cc=150)
    script = generate_qua_script(prog)
    assert "strict_timing_()" in script
    plays = re.findall(r"play\(['\"]([^'\"]+)['\"], ['\"]q1.xy['\"]\)", script)
    assert plays == ["x90"] + [op for op, _ in DD_SEQUENCES["XY16"].pulse_train(16)] + ["x90"]
    # Each phase-shifted pulse is wrapped in a +/- 0.5 (180 deg) frame rotation
    assert script.count("frame_rotation_2pi(0.5,") == 8
    assert script.count("frame_rotation_2pi(-0.5,") == 8
    waits = [int(w) for w in re.findall(r"wait\((\d+), ['\"]q1.xy", script)]
    assert sum(waits) == 150


# --- Shared fit helpers ------------------------------------------------------------------------------------------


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

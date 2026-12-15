"""Parameters and sweep schedule of the spin-locking node (06d_continuous_dynamical_decoupling).

A constant drive at Rabi frequency Omega is applied along an equator axis (the lock axis) for a variable time, with
the superposition prepared either along that axis ("parallel") or along the perpendicular equator axis
("perpendicular"):

- parallel: in the rotating frame the state is parallel to the drive field ("locked"); frequency noise slower than
  Omega is suppressed and the decay time T1rho probes the noise at Omega (continuous limit of CPMG).
- perpendicular: the state rotates at Omega around the lock axis. It is sampled at whole Rabi periods (or refocused by
  a rotary echo), so the decay shows the drive-amplitude noise and the Omega accuracy.

An arbitrary state is a mix of both, so the figure of merit is the average decay RATE of the two:
T1rho_avg = 2 / (1 / T_parallel + 1 / T_perpendicular).

Everything runs as one QUA program, with the Omega values as consecutive blocks from the weakest to the strongest
drive: each block finishes all its shots (both cases) before the next, so strong drives do not heat the weak-drive
curves.

The drive strength is taken from the calibrated pi pulse: a pi rotation needs an envelope area A_pi = integral of the
pi pulse, so a constant amplitude V gives Omega = V / (2 A_pi) (in cycles per ns). The lock itself is a square pulse
that the node adds to each qubit in memory for the run (LOCK_OPERATION) and removes before saving; its amplitude is
lock.max_amplitude / MAX_AMPLITUDE_SCALE, rescaled with amp() to reach each Omega.
"""

from typing import List, Literal, Optional

import numpy as np
from pydantic import Field
from quam.components.pulses import SquarePulse
from qualibrate import NodeParameters
from qualibrate.core.parameters import GroupParameters
from qualibration_libs.parameters import QubitsExperimentNodeParameters, CommonNodeParameters

MAX_AMPLITUDE_SCALE = 2.0  # QUA amp() limit
MIN_DURATION_CC = 4  # shortest variable-duration play (16 ns); duration 0 skips the lock pulse
#: Temporary square pulse the node adds to qubit.xy for the run; its duration is set in real time, so its length is
#: only the QUA template.
LOCK_OPERATION = "dd_cw_lock"
LOCK_PULSE_LENGTH_NS = 100
DEFAULT_MAX_TIME_NS = 100e3  # when no qubit has a T1
# Default lock length in T1 per case: parallel curves reach ~2T1, perpendicular ones at most 4T1/3
DEFAULT_MAX_TIME_T1 = {"parallel": 10, "perpendicular": 4}
CASES = ("parallel", "perpendicular")
# Prep pulse putting the state along x or y (the lock-axis phase is applied by quam-builder's play_dd_cw_drive):
# x90 rotates |0> onto the y axis, y90 onto the x axis
PREP_FOR_STATE_AXIS = {"y": "x90", "x": "y90"}
OTHER_AXIS = {"x": "y", "y": "x"}


class SpinLockParameters(GroupParameters):
    """Lock drive."""

    rabi_frequencies_mhz: List[float] = [1.0, 2.0, 4.0, 6.0, 8.0]
    """Lock Rabi frequencies Omega to scan, in MHz (nominal, from the pi-pulse area). Values above what the lock
    operation reaches on any of the selected qubits (amp() scale at most 2) are dropped, with a log message. Below
    ~1 MHz the lock barely helps; the drive power grows as Omega^2. Default is [1, 2, 4, 6, 8]."""
    lock_axis: Literal["x", "y"] = "y"
    """Equator axis of the lock drive. Default is "y"."""
    initial_states: List[Literal["parallel", "perpendicular"]] = ["parallel", "perpendicular"]
    """Initial state relative to the lock axis. Both are needed for the average over states. Default is both."""
    rotary_echo: bool = True
    """Flip the drive phase by 180 deg halfway through the lock, refocusing static drive-amplitude errors and the
    Omega calibration error (mainly helps the perpendicular case; on qC1 it raised T1rho_perpendicular from ~18 to
    ~30 us). Default is True."""
    max_amplitude: float = 0.2
    """Highest lock drive amplitude (as a pulse amplitude on qubit.xy). Omegas that need more on any selected qubit
    are dropped, with a log message. Default is 0.2."""
    pi_operation: str = "x180"
    """Calibrated pi pulse whose envelope area sets the drive strength. Default is "x180"."""


class SpinLockSweepParameters(GroupParameters):
    """Sampling of the decay curves."""

    num_shots: int = 300
    """Number of averages. Default is 300."""
    max_time_us: Optional[float] = None
    """Longest lock duration for both cases, in us. If None, per case from the longest T1 among the qubits: 10 T1 for
    parallel (decays up to 2T1) and 4 T1 for perpendicular (at most 4T1/3); 100 us when no qubit has a T1.
    Default is None."""
    num_time_points: int = 30
    """Points per decay curve between 0 and the longest lock. Default is 30."""


class SpinLockDecisionParameters(GroupParameters):
    """Choice of the lock Rabi frequency."""

    max_relative_T1rho_loss: float = 0.05
    """Accepted loss of the state-averaged T1rho relative to the best Omega; the selection is the lowest Omega within
    it (least drive power). Default is 0.05."""
    uncertainty_margin_sigma: float = 1.0
    """Noise allowance in standard errors before an Omega is rejected. Default is 1.0."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    QubitsExperimentNodeParameters,
):

    lock: SpinLockParameters = Field(default_factory=SpinLockParameters)
    sweep: SpinLockSweepParameters = Field(default_factory=SpinLockSweepParameters)
    decision: SpinLockDecisionParameters = Field(default_factory=SpinLockDecisionParameters)


def prep_operation(lock_axis: str, case: str) -> str:
    """Prep pulse (played again at the end) putting the state along the lock axis (parallel) or the other equator
    axis (perpendicular)."""
    if case not in CASES:
        raise ValueError(f"case must be one of {CASES}, got {case!r}.")
    state_axis = lock_axis if case == "parallel" else OTHER_AXIS[lock_axis]
    return PREP_FOR_STATE_AXIS[state_axis]


def pi_pulse_area(qubit, pi_operation: str = "x180") -> float:
    """Envelope area of the calibrated pi pulse, in V ns (real part of the waveform, 1 ns samples)."""
    op = qubit.xy.operations[pi_operation]
    return float(np.sum(np.real(np.asarray(op.calculate_waveform()))))


def _check_operations(node_parameters: Parameters, qubit) -> None:
    lock = node_parameters.lock
    needed = {lock.pi_operation} | {prep_operation(lock.lock_axis, c) for c in lock.initial_states}
    missing = sorted(op for op in needed if op not in qubit.xy.operations)
    if missing:
        raise ValueError(f"{qubit.name}: operations {missing} are not defined.")


def lock_amplitude(node_parameters: Parameters) -> float:
    """Amplitude of the temporary lock pulse: amp() scales it by at most MAX_AMPLITUDE_SCALE, up to lock.max_amplitude."""
    if node_parameters.lock.max_amplitude <= 0:
        raise ValueError(f"lock.max_amplitude must be > 0, got {node_parameters.lock.max_amplitude}.")
    return node_parameters.lock.max_amplitude / MAX_AMPLITUDE_SCALE


def max_rabi_frequency_mhz(node_parameters: Parameters, qubit) -> float:
    """Highest Omega in MHz reachable with lock.max_amplitude."""
    _check_operations(node_parameters, qubit)
    area = pi_pulse_area(qubit, node_parameters.lock.pi_operation)
    return 1e3 * node_parameters.lock.max_amplitude / (2 * area)


def get_amplitude_scales(node_parameters: Parameters, qubit, rabi_frequencies_mhz=None) -> np.ndarray:
    """amp() scale of the lock pulse for each Omega: V = Omega * 2 A_pi, scale = V / lock_amplitude.

    rabi_frequencies_mhz defaults to lock.rabi_frequencies_mhz; every value must be reachable (see
    max_rabi_frequency_mhz)."""
    _check_operations(node_parameters, qubit)
    lock = node_parameters.lock
    f_mhz = lock.rabi_frequencies_mhz if rabi_frequencies_mhz is None else rabi_frequencies_mhz
    area = pi_pulse_area(qubit, lock.pi_operation)
    lock_amp = lock_amplitude(node_parameters)
    scales = 1e-3 * np.asarray(f_mhz, dtype=float) * 2 * area / lock_amp
    if np.any(scales > MAX_AMPLITUDE_SCALE) or np.any(scales <= 0):
        raise ValueError(
            f"{qubit.name}: Rabi frequencies must be in (0, {max_rabi_frequency_mhz(node_parameters, qubit):.2f}] MHz "
            f"with lock.max_amplitude = {lock.max_amplitude} and the {area:.2f} V ns pi-pulse area, got {list(f_mhz)}."
        )
    return scales


def get_max_time_ns(node_parameters: Parameters, qubits, case: str = "parallel") -> float:
    """Longest lock time in ns for a case: max_time_us if set, else DEFAULT_MAX_TIME_T1[case] x the longest T1 among
    the qubits, else 100 us."""
    if node_parameters.sweep.max_time_us is not None:
        return 1e3 * node_parameters.sweep.max_time_us
    T1 = [q.T1 for q in qubits if getattr(q, "T1", None) is not None and np.isfinite(q.T1) and q.T1 > 0]
    return DEFAULT_MAX_TIME_T1[case] * 1e9 * max(T1) if T1 else DEFAULT_MAX_TIME_NS


def get_durations_cc(
    max_time_ns: float, num_points: int, rabi_frequency_mhz: Optional[float] = None, even: bool = False
) -> np.ndarray:
    """Lock durations in clock cycles, starting at 0 (no lock pulse), distinct and >= MIN_DURATION_CC otherwise.

    With rabi_frequency_mhz, durations are whole Rabi periods (k / Omega, each rounded to 4 ns without accumulating
    the rounding), so a state perpendicular to the lock returns to its start at every point. With even=True they are
    even (two equal halves for the rotary echo) and >= 2 MIN_DURATION_CC.
    """
    if rabi_frequency_mhz is None:
        cc = np.round(np.linspace(0, max_time_ns / 4, num_points)).astype(int)
    else:
        period_ns = 1e3 / rabi_frequency_mhz
        k = np.unique(np.round(np.linspace(0, max_time_ns / period_ns, num_points)).astype(int))
        cc = np.round(k * period_ns / 4).astype(int)
    min_cc = 2 * MIN_DURATION_CC if even else MIN_DURATION_CC
    cc = np.where(cc > 0, np.maximum(cc, min_cc), 0)
    if even:
        cc = cc + cc % 2
    return np.unique(cc)


def get_spin_lock_schedule(node_parameters: Parameters, qubits) -> dict:
    """Compute the sweep: per case the prep pulse, the longest lock and the lock durations for each Omega (all cases
    padded to the same number of points by repeating the last duration), plus per-qubit amplitude scales. The Omega
    values are sorted from the weakest to the strongest drive (the order in which they run); values above the lowest
    reachable maximum among the qubits are dropped (listed in dropped_rabi_frequencies_mhz)."""
    lock = node_parameters.lock
    if not lock.initial_states:
        raise ValueError("At least one case is needed.")
    cases = [c for c in CASES if c in lock.initial_states]
    # Shared Omega list: drop values above the lowest reachable maximum among the qubits
    omega_max = min(max_rabi_frequency_mhz(node_parameters, q) for q in qubits)
    requested = sorted(float(f) for f in lock.rabi_frequencies_mhz)
    f_mhz = np.array([f for f in requested if 0 < f <= omega_max])
    dropped = [f for f in requested if f not in f_mhz]
    if not len(f_mhz):
        raise ValueError(
            f"No Rabi frequency in {requested} MHz is reachable: the highest common Omega is {omega_max:.2f} MHz "
            f"with lock.max_amplitude = {lock.max_amplitude}. Lower the values or raise lock.max_amplitude."
        )
    n = node_parameters.sweep.num_time_points
    max_time = {c: get_max_time_ns(node_parameters, qubits, c) for c in cases}
    durations = {}
    for case in cases:
        stroboscopic = case == "perpendicular" and not lock.rotary_echo
        durations[case] = [
            get_durations_cc(max_time[case], n, f if stroboscopic else None, even=lock.rotary_echo) for f in f_mhz
        ]
    n_pts = max(len(r) for rows in durations.values() for r in rows)
    durations = {
        c: np.array([np.pad(r, (0, n_pts - len(r)), mode="edge") for r in rows]) for c, rows in durations.items()
    }
    return {
        "lock_axis": lock.lock_axis,
        "lock_operation": LOCK_OPERATION,
        "lock_amplitude": lock_amplitude(node_parameters),
        "rotary_echo": lock.rotary_echo,
        "cases": cases,
        "prep_operations": {c: prep_operation(lock.lock_axis, c) for c in cases},
        "rabi_frequencies_mhz": f_mhz,
        "amplitude_scales": {q.name: get_amplitude_scales(node_parameters, q, f_mhz) for q in qubits},
        "dropped_rabi_frequencies_mhz": dropped,
        "max_rabi_frequency_mhz": omega_max,
        "max_time_ns": max_time,
        "durations_cc": durations,  # case -> (rabi_frequency, point)
    }


def estimate_run_time_s(schedule: dict, num_shots: int, per_shot_overhead_ns: float) -> float:
    """Machine time of the program in s: shots x sum over cases, Omegas and points of (lock + per-shot overhead)."""
    total_ns = 0.0
    for d in schedule["durations_cc"].values():
        total_ns += float(np.sum(4.0 * d + per_shot_overhead_ns))
    return 1e-9 * num_shots * total_ns


def mean_square_drive(schedule: dict, qubits) -> dict:
    """Per qubit: V^2 of the lock drive at the highest Omega, and the time-averaged V^2 of a back-to-back pi-pulse
    train (the CPMG tau -> 0 limit) as a heating reference. In V^2."""
    out = {}
    for q in qubits:
        v = float(schedule["lock_amplitude"]) * float(np.max(schedule["amplitude_scales"][q.name]))
        w = np.real(np.asarray(q.xy.operations["x180"].calculate_waveform()))
        out[q.name] = {"lock": v**2, "pi_train": float(np.mean(w**2))}
    return out


def assign_spin_lock_coords(ds, schedule: dict):
    """Attach coordinates to a dataset with dims (qubit, initial_state, rabi_frequency, point): the lock duration (ns), shaped
    (qubit, initial_state, rabi_frequency, point) for the per-curve fit, and the amplitude scales."""
    names = [str(q) for q in ds.qubit.values]
    cases = [str(c) for c in ds.initial_state.values]
    t = np.array([4.0 * schedule["durations_cc"][c] for c in cases])  # (case, rabi_frequency, point)
    return ds.assign_coords(
        time=(
            ("qubit", "initial_state", "rabi_frequency", "point"),
            np.broadcast_to(t, (len(names),) + t.shape).copy(),
            {"long_name": "lock duration", "units": "ns"},
        ),
        amplitude_scale=(("qubit", "rabi_frequency"), np.array([schedule["amplitude_scales"][q] for q in names])),
        lock_axis=schedule["lock_axis"],
        rotary_echo=bool(schedule["rotary_echo"]),
    )


def add_lock_pulse(qubits, amplitude: float) -> None:
    """Add the temporary square lock pulse (LOCK_OPERATION) to each qubit's xy, in memory; replaces a leftover one."""
    for q in qubits:
        q.xy.operations[LOCK_OPERATION] = SquarePulse(length=LOCK_PULSE_LENGTH_NS, amplitude=amplitude, axis_angle=0)


def remove_lock_pulse(qubits) -> None:
    """Remove the temporary lock pulse, so it is never saved to the state."""
    for q in qubits:
        if LOCK_OPERATION in q.xy.operations:
            del q.xy.operations[LOCK_OPERATION]

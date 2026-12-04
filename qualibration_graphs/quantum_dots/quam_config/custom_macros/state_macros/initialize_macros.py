"""Example initialize macros for quantum-dot QUAM state preparation.

Reference implementation details for the underlying macro infrastructure can
be found in the
[`quam-builder` operations package](https://github.com/qua-platform/quam-builder/tree/main/quam_builder/architecture/quantum_dots/operations).

This file shows the recommended pattern for defining custom state macros:

1. Subclass ``CustomStateMacro``.
2. Declare the configurable fields directly on the macro dataclass.
3. Let ``CustomStateMacro.Parameters`` automatically derive a Qualibrate-friendly
   parameter model from those dataclass fields. Those fields are exposed in
   nodes when the macro is selected in ``quam_config/my_macros.py``.
4. Implement ``inferred_duration`` when you can estimate how long the macro
   takes to run. This value should be returned in seconds. It is useful when
   larger macros are composed from smaller ones, or when other code wants to
   reason about the expected timing of a macro. If the duration is not known
   ahead of time, returning ``None`` is acceptable.

As in ``quam-builder``, duration fields are in clock cycles (1 cycle = 4 ns).
Convert them with ``clock_cycles_to_ns`` before passing them to
``VoltageSequence`` commands, which take nanoseconds.

The examples progress from a minimal placeholder macro, to a balanced
round-trip initialize sequence, to a heralded initialize routine built on
top of that round-trip primitive.
"""

from typing import Optional, Literal

from quam_builder.architecture.quantum_dots import CustomStateMacro
from quam_builder.tools.qua_tools import clock_cycles_to_ns
from quam.core import quam_dataclass

from qm.qua import align, strict_timing_, assign, declare, if_, while_, Cast

__all__ = [
    "InitializeMacro",
    "BalancedRoundTripInitializeMacro",
    "HeraldedInitializeMacro",
]


##############################
##### Example Initialize #####
##############################


@quam_dataclass
class InitializeMacro(CustomStateMacro):
    """Template for a custom initialize macro.

    Use it as a starting point if you want to replace the provided balanced
    or heralded examples with your own initialize behaviour. ``apply()`` is
    not implemented and raises until you fill it in, so wiring this class
    unchanged fails loudly instead of silently skipping initialization.
    """

    initialize_macro_point_duration: int = 250
    """Hold duration of the Initialize voltage point, in clock cycles."""

    @property
    def inferred_duration(self) -> float | None:
        return None

    def apply(
        self,
        **kwargs,
    ):
        owner = self.owner
        params = self.resolve_params(**kwargs)
        initialize_macro_point_duration = params["initialize_macro_point_duration"]
        raise NotImplementedError("InitializeMacro is a template: implement apply() before wiring it in my_macros.py.")


##########################################
##### Balanced Round Trip Initialize #####
##########################################


@quam_dataclass
class BalancedRoundTripInitializeMacro(CustomStateMacro):
    """Balanced round-trip: ramp 0 → -V → +V → 0 through a named voltage point.

    Shape (per channel):

        0  ──ramp──▶  -V  ──hold──  -V  ──ramp──▶  +V  ──hold──  +V  ──ramp──▶  0

    Ramp 1 and ramp 3 are mirror triangles of each other; ramp 2 is
    antisymmetric about 0 V and integrates to zero. The two holds are
    equal, so their +V and -V contributions cancel. Net integrated
    voltage: zero on every channel.

    Ramp 2 covers twice the voltage of ramps 1 and 3, so its duration is
    ``2 * ramp_duration`` to preserve the same slope (consistent dV/dt).
    """

    initialize_macro_zero_duration: int = 25
    """The amount of time to idle at zero voltage after the round trip, in clock cycles."""
    initialize_macro_ramp_duration: int = 125
    """The ramp duration to the initialize voltage coordinate, in clock cycles."""
    initialize_macro_hold_duration: int = 125
    """The hold duration at the initialize voltage coordinate, in clock cycles."""
    initialize_macro_point_name: str = "initialize"
    """The voltage point name. A dict of voltages is also accepted as a runtime override."""

    @property
    def inferred_duration(self) -> float | None:
        return (
            4 * self.initialize_macro_ramp_duration
            + 2 * self.initialize_macro_hold_duration
            + self.initialize_macro_zero_duration
        ) * 4e-9

    def apply(
        self,
        **kwargs,
    ):
        owner = self.owner  # The QuantumDotPair object that is the ultimate owner of this macro
        params = self.resolve_params(**kwargs)
        # Check if any arguments have been passed to the macro, and make sure to fall back to the
        # class attribute as a default.
        # Macro durations are in clock cycles; the VoltageSequence takes nanoseconds.
        ramp = clock_cycles_to_ns(params["initialize_macro_ramp_duration"])
        hold = clock_cycles_to_ns(params["initialize_macro_hold_duration"])
        zero = clock_cycles_to_ns(params["initialize_macro_zero_duration"])
        point_name = params["initialize_macro_point_name"]

        # Create dicts of positive and negative voltage points
        positive_voltages = self.point_voltages(point_name)
        negative_voltages = {k: -v for k, v in positive_voltages.items()}
        zero_voltages = {k: 0.0 for k, _ in positive_voltages.items()}

        # This macro operates using the VoltageSequence
        vs = owner.voltage_sequence
        gates = [ch_name for ch_name in vs.gate_set.channels.keys()]

        # Align all the gates before the start of the sequence
        align(*gates)

        with strict_timing_():
            vs.ramp_to_voltages(
                negative_voltages,
                duration=hold,
                ramp_duration=ramp,
                ensure_align=False,
            )
            vs.ramp_to_voltages(
                positive_voltages,
                duration=hold,
                ramp_duration=2 * ramp,
                ensure_align=False,
            )
            vs.ramp_to_voltages(
                zero_voltages,
                duration=zero,
                ramp_duration=ramp,
                ensure_align=False,
            )


###############################
##### Heralded Initialize #####
###############################


@quam_dataclass
class HeraldedInitializeMacro(BalancedRoundTripInitializeMacro):
    """
    Heralded / active-reset initialize built on the balanced round trip.

    The flow:
    - Initialize using the BalancedInitializeMacro
    - Measure the state
    - If the state is NOT the desired state, drive the specified qubit, and repeat the above
    - If the state is the desired state, exit the loop

    This class also optionally allows one to extract the number of loops performed as a stream
    """

    heralded_max_loops: int = 2
    """The maximum number of active reset loops to perform before exiting the loop and continuing with the program."""
    heralded_return_n_loops: bool = False
    """A bool option to extract the number of loops the active reset initialize has performed."""
    heralded_target_state: Literal[0, 1] = 0
    """The qubit state to try to initialize into."""
    heralded_qubit_role: Literal["target", "control"] = "control"
    """For a qubit pair, whether to pulse on the control or the target qubit. """
    heralded_qubit_operation: str = "x180"
    """The operation to play on the qubit."""
    heralded_qubit_name_to_drive: Optional[str] = None
    """The name of the qubit to drive."""
    heralded_meas_ramp_duration: Optional[int] = None
    """The ramp duration to the measure point, in clock cycles."""
    heralded_meas_buffer_duration: Optional[int] = None
    """The buffer duration in the measure macro, in clock cycles."""

    @property
    def inferred_duration(self) -> float | None:
        single_initialize_trip = super().inferred_duration
        measure_macro_duration = self.owner.macros["measure"].inferred_duration
        if measure_macro_duration is None:
            return None

        max_loops = self.heralded_max_loops

        # Change this to match your qubit's drive length in seconds if you want a tighter bound.
        estimated_qubit_drive_duration = None
        length = single_initialize_trip + measure_macro_duration
        if estimated_qubit_drive_duration is not None:
            length += estimated_qubit_drive_duration

        return length * max_loops

    def apply(
        self,
        **kwargs,
    ):
        owner = self.owner
        params = self.resolve_params(**kwargs)
        max_loops = params["heralded_max_loops"]
        return_n_loops = params["heralded_return_n_loops"]
        target_state = params["heralded_target_state"]
        qubit_role = params["heralded_qubit_role"]
        operation = params["heralded_qubit_operation"]
        qubit_name = params["heralded_qubit_name_to_drive"]
        meas_ramp_duration = params["heralded_meas_ramp_duration"]
        meas_buffer_duration = params["heralded_meas_buffer_duration"]

        if qubit_name is None:
            # Extract the qubit pair whose quantum_dot_pair is the owner
            qubit_pair = next(qp for qp in owner.machine.qubit_pairs.values() if qp.quantum_dot_pair is owner)
            qubit_attr = getattr(qubit_pair, f"qubit_{qubit_role}", None)
            if qubit_attr is None:
                raise ValueError("Failed to resolve qubit")
            qubit_name = qubit_attr.name

        vs = owner.voltage_sequence
        gates = [ch_name for ch_name in vs.gate_set.channels.keys()]
        loop_start_n, loop_start_bool = 0, True

        n_count = declare(int)
        assign(n_count, loop_start_n)

        cond = declare(bool)
        assign(cond, loop_start_bool)

        with while_((cond) & (n_count < max_loops)):

            # First initialise. super() should be BalancedInitializeMacro
            super().apply(**kwargs)

            # Now measure the state
            state = owner.measure(
                return_iq=False,
                ramp_duration=meas_ramp_duration,
                buffer_duration=meas_buffer_duration,
            )

            # As long as the state is in the initial value, the loop will continue until max_loops
            assign(cond, Cast.to_bool(state - target_state))
            assign(n_count, n_count + 1)
            qubit = owner.machine.qubits[qubit_name]
            with if_(cond):
                align(*gates, qubit.xy.name, owner.sensor_dots[0].readout_resonator.id)
                qubit.apply(operation)

        if return_n_loops:
            return n_count
        return None

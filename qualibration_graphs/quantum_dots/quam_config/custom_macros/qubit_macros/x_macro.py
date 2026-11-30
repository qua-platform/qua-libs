"""Example custom qubit macros.

Reference implementation details for the underlying macro infrastructure can
be found in the
[`quam-builder` operations package](https://github.com/qua-platform/quam-builder/tree/main/quam_builder/architecture/quantum_dots/operations).

Both examples subclass ``CustomQubitMacro``:

1. ``CustomX180Macro`` replaces the built-in ``x180`` gate. ``gate_suffix = "x180"``
   selects ``{pulse_family}_x180`` from ``qubit.xy.operations`` as the pulse that
   ``super().apply(...)`` plays. Because this class overrides ``apply``, the pulse
   is only played by its ``super().apply(...)`` line. Calibration nodes call it with
   ``amplitude_scale`` and ``duration``, and update it with
   ``qubit.macros["x180"].update(amplitude_scale=...)`` or ``update(duration=...)``,
   so ``apply`` accepts both arguments and passes them to ``super().apply(...)``.
2. ``CustomEOX180Macro`` plays no XY pulse. It leaves ``gate_suffix`` unset and
   writes its own ``apply``, which steps the qubit to a voltage point instead.
"""

from quam.core import quam_dataclass

from quam_builder.architecture.quantum_dots import CustomQubitMacro

__all__ = [
    "CustomX180Macro",
    "CustomEOX180Macro",
]


@quam_dataclass
class CustomX180Macro(CustomQubitMacro):
    """Example replacement for ``x180`` that waits before playing the pi pulse."""

    gate_suffix: str = "x180"
    """Plays ``{pulse_family}_x180``."""
    pre_wait: int = 4
    """Wait before the pulse, in clock cycles (1 cycle = 4 ns)."""

    @property
    def inferred_duration(self) -> float | None:
        return self.pre_wait * 4e-9 + super().inferred_duration

    def apply(self, amplitude_scale=None, duration=None, **kwargs):
        """Wait ``pre_wait``, then play the pulse.

        ``amplitude_scale`` multiplies the pulse amplitude for this call only.
        ``duration`` overrides the pulse length for this call only, in clock cycles.
        """
        params = self.resolve_params(**kwargs)
        self.owner.idle(params["pre_wait"])
        super().apply(amplitude_scale=amplitude_scale, duration=duration)


@quam_dataclass
class CustomEOX180Macro(CustomQubitMacro):
    """Example exchange-only x180 macro, which steps the qubit to a voltage point."""

    point_name: str = "exchange"
    """Name of the qubit's voltage point, as passed to ``qubit.add_point``."""
    point_duration: int = 100
    """Hold duration at the point, in ns."""

    @property
    def inferred_duration(self) -> float | None:
        return self.point_duration * 1e-9

    def apply(self, **kwargs):
        params = self.resolve_params(**kwargs)
        self.owner.step_to_point(params["point_name"], duration=params["point_duration"])

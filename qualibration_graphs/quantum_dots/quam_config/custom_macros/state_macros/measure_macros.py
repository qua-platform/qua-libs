"""Example measure macros for quantum-dot QUAM state readout.

Reference implementation details for the underlying macro infrastructure can
be found in the
[`quam-builder` operations package](https://github.com/qua-platform/quam-builder/tree/main/quam_builder/architecture/quantum_dots/operations).

Use the same pattern as in ``initialize_macros.py``:

1. Subclass ``CustomStateMacro``.
2. Put configurable fields directly on the macro dataclass.
3. Let ``CustomStateMacro.Parameters`` automatically expose those fields to
   ``quam_config/my_macros.py`` as an optional parameter model. Those fields
   are exposed in nodes when the macro is selected in ``selected_macros``.
4. Implement ``inferred_duration`` when you can estimate how long the macro
   takes to run. Return the duration in seconds. This is especially useful
   when another macro builds on the measure macro and needs a timing estimate.
   If the duration cannot be known ahead of time, returning ``None`` is fine.
5. Keep duration fields in clock cycles (1 cycle = 4 ns), as in ``quam-builder``.

This file currently contains only a template measure macro whose ``apply()``
raises ``NotImplementedError``. Implement it when your lab needs custom
readout behaviour beyond the default measure macro provided by
``quam-builder``; until then, leave it out of ``selected_macros``.
"""

from quam_builder.architecture.quantum_dots import CustomStateMacro
from quam.core import quam_dataclass

__all__ = [
    "MeasureMacro",
]

###########################
##### Example Measure #####
###########################


@quam_dataclass
class MeasureMacro(CustomStateMacro):
    """Template for a custom measure macro.

    ``apply()`` is not implemented: fill it in before adding this class to
    ``selected_macros`` in ``my_macros.py``. Wiring it unchanged would replace
    the working default measure macro, so ``apply()`` raises instead.
    """

    measure_macro_point_duration: int = 250
    """Example hold duration for a custom measure point, in clock cycles."""

    @property
    def inferred_duration(self) -> float | None:
        return None

    def apply(
        self,
        **kwargs,
    ):
        owner = self.owner
        params = self.resolve_params(**kwargs)
        raise NotImplementedError("MeasureMacro is a template: implement apply() before wiring it in my_macros.py.")

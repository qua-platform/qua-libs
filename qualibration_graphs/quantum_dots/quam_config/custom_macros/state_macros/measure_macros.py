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

This file contains two measure macros:

- ``MeasurePSB`` is a complete example of reusing a ``quam-builder`` default
  macro as a custom macro, so that you can wire it onto specific
  ``QuantumDotPair`` instances in your QUAM state. It needs no code of its own.
- ``MeasureMacro`` is a template whose ``apply()`` raises
  ``NotImplementedError``. Implement it when your lab needs custom readout
  behaviour beyond the measure macros provided by ``quam-builder``; until
  then, leave it out of ``selected_macros``.
"""

from quam_builder.architecture.quantum_dots import CustomStateMacro
from quam_builder.architecture.quantum_dots.operations import MeasurePSBPairMacro
from quam.core import quam_dataclass

__all__ = [
    "MeasureMacro",
]

###########################
##### Example Measure #####
###########################


@quam_dataclass
class MeasurePSB(CustomStateMacro, MeasurePSBPairMacro):
    """Example: reuse a ``quam-builder`` default macro as a custom macro.

    ``MeasurePSBPairMacro`` is the PSB measure macro from ``quam-builder``.
    Inheriting from both it and ``CustomStateMacro`` gives a custom macro that
    behaves exactly like the default one: it has the same fields (``point``,
    ``buffer_duration``, ``ramp_duration``), the same ``apply()`` and the same
    ``inferred_duration``. The class body can stay empty.

    Use this pattern when a macro from ``quam-builder`` already does what you
    want, but you want to choose which ``QuantumDotPair`` instances use it,
    for example to use plain PSB readout on some pairs of a machine wired with
    a different measure macro. To do so:

    1. Add it to ``selected_macros`` in ``my_macros.py`` under the measure
       macro name.
    2. Set ``dot_pairs`` in ``my_macros.py`` to the pairs that should use it.
    3. Run ``my_macros.py``. Only those pairs are changed in the saved
       QUAM state.

    The same pattern works for any other ``quam-builder`` state macro: list
    ``CustomStateMacro`` first, then the default macro class.

    Some macros contain parameters that are incompatible with Qualibrate.
    When this macro is in ``selected_macros``, ``my_macros.py``
    therefore leaves it out of ``MacroParameters`` and prints a warning. The
    macro is still wired and runs normally, but none of its fields are
    exposed as node parameters through ``MacroParameters``.
    """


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

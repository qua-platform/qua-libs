# Custom State Macros

This folder contains custom initialize and measure macros for the quantum-dot
QUAM.

Reference implementation details for the underlying macro infrastructure can
be found in the
[`quam-builder` operations package](https://github.com/qua-platform/quam-builder/tree/main/quam_builder/architecture/quantum_dots/operations).

If you are editing macros for the first time, the goal is simple:

1. define the macro logic here
2. register the macro in [`quam_config/my_macros.py`](../../my_macros.py)
3. from the `quam_config` folder, run `python my_macros.py` to wire it into the machine state

## Recommended Pattern

Each macro in this folder should usually have:

1. a macro class inheriting from `CustomStateMacro`
2. configurable fields declared directly on that macro dataclass
3. an `apply(...)` method containing the QUA logic
4. an `inferred_duration` property describing the macro duration, when known

As in `quam-builder`, duration fields are in clock cycles (1 cycle = 4 ns).
Convert them with `clock_cycles_to_ns` (from `quam_builder.tools.qua_tools`)
before passing them to `VoltageSequence` commands, which take nanoseconds.

Example:

```python
@quam_dataclass
class MyInitializeMacro(CustomStateMacro):
    initialize_macro_ramp_duration: int = 50  # clock cycles
    initialize_macro_hold_duration: int = 100  # clock cycles

    @property
    def inferred_duration(self) -> float | None:
        return (self.initialize_macro_ramp_duration + self.initialize_macro_hold_duration) * 4e-9

    def apply(self, **kwargs):
        params = self.resolve_params(**kwargs)
        ramp = params["initialize_macro_ramp_duration"]
        hold = params["initialize_macro_hold_duration"]
        ...
```

## Naming Macro Fields

Prefix every field with the macro type, e.g. `initialize_macro_ramp_duration`
or `measure_macro_point_duration`, never a bare `ramp_duration`.

When a node runs, every node parameter whose name matches a field of a wired
macro is written onto that macro for the duration of the run and reverted
afterwards (see `change_macro_tracked` in
`calibration_utils/common_utils/macro_updates.py`). This is how the fields
exposed through `MacroParameters` reach the macro. A bare name can also match
a node's own, unrelated parameter: for example, 05d defines its own
`ramp_duration`, which would silently replace a macro's `ramp_duration` on
every 05d run, in different units. Prefixed names avoid this, and
also keep two selected macros from exposing the same field name in
`MacroParameters`.

## What `Parameters` Means

Every `CustomStateMacro` subclass automatically exposes a `Parameters` attribute. 
The `Parameters` attribute is the bridge between a macro's necessary attributes, 
and a Qualibrate node's `Parameters` usage. `CustomStateMacro` auto-generates the 
`Parameters` class by reading the macro's class attributes. 

`my_macros.py` uses it like this:

```python
selected_macros = {
    # initialize_macro_name: HeraldedInitializeMacro,
    # measure_macro_name: YourMeasureMacro,
}

class MacroParameters(
    RunnableParameters,
    *(macro.Parameters for macro in selected_macros.values()),
):
    pass
```

This means that any fields declared on a macro class listed in `selected_macros`
can be exposed
in a node's `parameters.py` files without manually creating a separate
parameters class. If a macro is not listed in `selected_macros`, its
parameter fields are not mixed into `MacroParameters`.

## What `resolve_params(...)` Does

`resolve_params(**kwargs)` is a convenience helper provided by `CustomStateMacro`.
It builds a dictionary by iterating over the macro's dataclass fields and, for
each field name, choosing between:

- the value currently stored on the macro instance, `self.<field_name>`
- the override passed in `kwargs[field_name]`, if that override is not `None`

More precisely, for every dataclass field on the macro, it does the equivalent
of:

```python
override = kwargs.get(field_name)
value = self.<field_name> if override is None else override
```

Two details are important:

- it only considers dataclass field names already defined on the macro
- passing `None` is treated the same as not passing an override at all

So `resolve_params(...)` is convenient to be able to pass override arguments
into the macro's `apply(...)` without manually listing them all in the function
declaration. 

**Importantly, this is optional**. You **do not need** to use `resolve_params(...)` 
in a custom macro. You can just as easily declare explicit arguments on `apply(...)`
and perform the fallback logic yourself. Both approaches work; `resolve_params(...)`
is just a convenience for macros that have several overridable fields, allowing you to 
centralize the attributes logic. 

### Pattern 1: using `resolve_params(...)`

```python
params = self.resolve_params(**kwargs)
ramp = params["initialize_macro_ramp_duration"]
hold = params["initialize_macro_hold_duration"]
```

Example:

```python
@quam_dataclass
class MyInitializeMacro(CustomStateMacro):
    initialize_macro_ramp_duration: int = 50  # clock cycles
    initialize_macro_hold_duration: int = 100  # clock cycles

    @property
    def inferred_duration(self) -> float | None:
        return (self.initialize_macro_ramp_duration + self.initialize_macro_hold_duration) * 4e-9

    def apply(self, **kwargs):
        params = self.resolve_params(**kwargs)
        ramp = params["initialize_macro_ramp_duration"]
        hold = params["initialize_macro_hold_duration"]
        ...
```

Calling:

```python
my_macro.apply(initialize_macro_ramp_duration=800)
```

will use:

- `initialize_macro_ramp_duration = 800`
- `initialize_macro_hold_duration = self.initialize_macro_hold_duration`

### Pattern 2: explicit arguments without `resolve_params(...)`

The same behavior can be written out directly:

```python
@quam_dataclass
class MyInitializeMacro(CustomStateMacro):
    initialize_macro_ramp_duration: int = 50  # clock cycles
    initialize_macro_hold_duration: int = 100  # clock cycles

    @property
    def inferred_duration(self) -> float | None:
        return (self.initialize_macro_ramp_duration + self.initialize_macro_hold_duration) * 4e-9

    def apply(
        self,
        initialize_macro_ramp_duration: int | None = None,
        initialize_macro_hold_duration: int | None = None,
        **kwargs,
    ):
        ramp = self.initialize_macro_ramp_duration if initialize_macro_ramp_duration is None else initialize_macro_ramp_duration
        hold = self.initialize_macro_hold_duration if initialize_macro_hold_duration is None else initialize_macro_hold_duration
        ...
```

This can be easier to read when a macro has only a few arguments, or when you
want the `apply(...)` signature itself to document the expected keyword names.

## What `inferred_duration` Is For

`inferred_duration` is the macro's best estimate of how long it takes to run,
in seconds.

It is useful when:

- other code wants to reason about timing
- a larger macro is built from smaller macros
- the duration can be derived from the macro fields

If the duration cannot be known ahead of time, returning `None` is fine.

## Who `owner` Usually Is

For these state macros, the `owner` is designed to be a `QuantumDotPair`. The reason for this 
is that in many spin qubit/quantum dot experiments, initialization and measurement is done 
pair-wise; our Quam structure mirrors this real, physical experimental structure. 

That is why many macros access things like:

- `owner.voltage_sequence`
- `owner.measure(...)`
- `owner.machine`

Because the macro is wired at the `QuantumDotPair` level, a single pair-level
macro is reused underneath calls such as:

- `qubit.initialize()`
- `qubit_pair.initialize()`
- `dot_pair.initialize()`

The same idea applies to measure macros.

## Where To Start

- `initialize_macros.py`: edit this when you want to customize how the system
  is prepared before an experiment. `BalancedRoundTripInitializeMacro` and
  `HeraldedInitializeMacro` are complete examples; `InitializeMacro` is a
  template.
- `measure_macros.py`: edit this when you want to customize the readout flow or
  expose readout-specific parameters. `MeasureMacro` is a template.

The templates' `apply()` raises `NotImplementedError` until you implement it.
Do not add a template to `selected_macros` as is: it would replace the working
default macro from `quam-builder` on every wired `QuantumDotPair`.

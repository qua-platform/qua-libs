# Custom Macros

This folder contains custom state-level and qubit-level macros for the spin qubit
QUAM.

Reference implementation details for the underlying macro infrastructure can
be found in the
[`quam-builder` operations package](https://github.com/qua-platform/quam-builder/tree/main/quam_builder/architecture/quantum_dots/operations).

If you are editing macros for the first time, the goal is simple:

1. define the macro logic here
2. register the macro in `../my_macros.py`
3. run `python ../my_macros.py` to wire it into the machine state

## Recommended Pattern

Each macro in this folder should usually have:

1. a macro class inheriting from `CustomStateMacro` or `CustomQubitMacro`
2. configurable fields declared directly on that macro dataclass
3. an `apply(...)` method containing the QUA logic
4. an `inferred_duration` property describing the macro duration, when known

Example:

```python
@quam_dataclass
class MyInitializeMacro(CustomStateMacro):
    ramp_duration: int = 200
    hold_duration: int = 400

    @property
    def inferred_duration(self) -> float | None:
        return (self.ramp_duration + self.hold_duration) * 1e-9

    def apply(self, **kwargs):
        params = self.resolve_params(**kwargs)
        ramp = params["ramp_duration"]
        hold = params["hold_duration"]
        ...
```

## What `Parameters` Means

Every `BaseCustomMacro` subclass automatically exposes a `Parameters` attribute. 
The `Parameters` attribute is the bridge between a macro's necessary attributes, 
and a Qualibrate node's `Parameters` usage. `BaseCustomMacro` auto-generates the 
`Parameters` class from the fields declared on your macro class. Framework fields
such as `id`, `duration`, `pulse_family` and `gate_suffix` are not included.

`my_macros.py` uses it like this:

```python
selected_macros = {
    # initialize_macro_name: HeraldedInitializeMacro,
    # measure_macro_name: MeasureMacro,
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

`resolve_params(**kwargs)` is a convenience helper provided by `BaseCustomMacro`.
It builds a dictionary by iterating over the fields declared on your macro class
and, for each field name, choosing between:

- the value currently stored on the macro instance, `self.<field_name>`
- the override passed in `kwargs[field_name]`, if that override is not `None`

More precisely, for every field declared on your macro class, it does the
equivalent of:

```python
override = kwargs.get(field_name)
value = self.<field_name> if override is None else override
```

Two details are important:

- it only considers field names declared on your macro class, so framework
  fields such as `id` and `duration` are not in the dictionary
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
ramp = params["ramp_duration"]
hold = params["hold_duration"]
```

Example:

```python
@quam_dataclass
class MyInitializeMacro(CustomStateMacro):
    ramp_duration: int = 200
    hold_duration: int = 400

    @property
    def inferred_duration(self) -> float | None:
        return (self.ramp_duration + self.hold_duration) * 1e-9

    def apply(self, **kwargs):
        params = self.resolve_params(**kwargs)
        ramp = params["ramp_duration"]
        hold = params["hold_duration"]
        ...
```

Calling:

```python
my_macro.apply(ramp_duration=800)
```

will use:

- `ramp_duration = 800`
- `hold_duration = self.hold_duration`

### Pattern 2: explicit arguments without `resolve_params(...)`

The same behavior can be written out directly:

```python
@quam_dataclass
class MyInitializeMacro(CustomStateMacro):
    ramp_duration: int = 200
    hold_duration: int = 400

    @property
    def inferred_duration(self) -> float | None:
        return (self.ramp_duration + self.hold_duration) * 1e-9

    def apply(
        self,
        ramp_duration: int | None = None,
        hold_duration: int | None = None,
        **kwargs,
    ):
        ramp = self.ramp_duration if ramp_duration is None else ramp_duration
        hold = self.hold_duration if hold_duration is None else hold_duration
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

### State Macros

For state macros, the `owner` is designed to be a `QuantumDotPair`. The reason for this 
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

### Qubit Macros 

For qubit macros, the `owner` is designed to be a `Qubit` object. 

## Qubit Macros and XY Gates

`CustomQubitMacro` provides a default `apply(amplitude_scale=..., duration=...)`
that plays one XY pulse. `gate_suffix` selects which pulse:
`qubit.xy.operations[f"{pulse_family}_{gate_suffix}"]`. For example,
`gate_suffix = "x180"` selects `gaussian_x180`, or `drag_x180` after
`machine.set_pulse_family("drag")`.

- If `gate_suffix` is `None` (the default), the default `apply` has no pulse to
  play and raises `ValueError`. You must write your own `apply`.
- If `gate_suffix` is set and you do not write `apply`, the default `apply`
  plays the selected pulse.
- If `gate_suffix` is set and you write your own `apply`, your `apply` replaces
  the default one. The pulse is only played where your `apply` calls
  `super().apply(...)`.

### Replacing a built-in XY gate

Calibration nodes find XY gates by name (`x180`, `x90`, ...), so a macro wired
under one of those names is used by every node that calls it. Those nodes rely
on three things:

- `gate_suffix` is set, and `qubit.xy.operations` contains
  `{pulse_family}_{gate_suffix}` for every pulse family you switch to. The macro
  raises `KeyError` before playing or updating if it does not.
- `apply(amplitude_scale=..., duration=...)` plays the pulse. If you write your
  own `apply`, accept both arguments and pass them to `super().apply(...)`.
  `duration` is in clock cycles (1 cycle = 4 ns).
- `update(amplitude_scale=..., duration=...)`, which is already provided.
  `amplitude_scale` multiplies the stored pulse amplitude and `duration` sets
  the pulse length in ns. Other keywords update your own fields.

The example below waits before playing the pulse. The pulse is played by the
`super().apply(...)` line.

```python
@quam_dataclass
class CustomX180Macro(CustomQubitMacro):
    gate_suffix: str = "x180"
    pre_wait: int = 4

    def apply(self, amplitude_scale=None, duration=None, **kwargs):
        params = self.resolve_params(**kwargs)
        self.owner.idle(params["pre_wait"])
        super().apply(amplitude_scale=amplitude_scale, duration=duration)
```

### Macros with no XY pulse

Leave `gate_suffix` as `None` and write your own `apply(...)`, without calling
`super().apply(...)`. For example, an exchange-only gate that steps the qubit to
a voltage point:

```python
@quam_dataclass
class CustomEOMacro(CustomQubitMacro):
    point_name: str = "exchange"
    point_duration: int = 100

    def apply(self, **kwargs):
        params = self.resolve_params(**kwargs)
        self.owner.step_to_point(params["point_name"], duration=params["point_duration"])
```

## Where To Start

- `state_macros/initialize_macros.py`: edit this when you want to customize how
  the system is prepared before an experiment.
- `state_macros/measure_macros.py`: edit this when you want to customize the
  readout flow or expose readout-specific parameters.
- `qubit_macros/x_macro.py`: edit this when you want to replace a built-in XY
  gate, or add a qubit-level gate with no XY pulse.

"""Select, expose, and wire the custom macros used by this QUAM.

This file is the main user-facing entry point for custom macros.

It has three roles:

1. Choose which custom macro classes are considered "active" for this
   project, in ``selected_macros``.
2. Export ``MacroParameters``, the Qualibrate parameter mixin that exposes
   the fields of whichever custom macros are in ``selected_macros``.
3. Provide a small ``main()`` helper that wires the selected macros onto the
   machine and saves the updated QUAM state.

The actual macro implementations live in ``custom_macros/``. State macros
inherit from ``CustomStateMacro`` and qubit macros from ``CustomQubitMacro``;
both auto-generate a ``Parameters`` model from the fields declared on the
macro class. ``MacroParameters`` below simply mixes the generated parameter
models of the macros listed in ``selected_macros``.

State macros (``selected_macros["state_macros"]``) are wired at the
``QuantumDotPair`` level. In practice this means calls such as
``qubit.initialize()``, ``qubit_pair.initialize()``, and
``dot_pair.initialize()`` all resolve to the same underlying pair-level
macro. Qubit macros (``selected_macros["qubit_macros"]``) are wired on each
qubit, so a macro selected under ``x180`` is what ``qubit.x180()`` runs.
"""

#########################
# %%     Imports ########
#########################

from quam_builder.architecture.quantum_dots.macro_engine import wire_machine_macros
from quam_builder.architecture.quantum_dots.operations.names import SingleQubitMacroName

from qualibrate.core.parameters import RunnableParameters
from quam_config import Quam
from quam_config.custom_macros.state_macros import (
    HeraldedInitializeMacro, 
    MeasureMacro,
)
from quam_config.custom_macros.qubit_macros import CustomX180Macro

# Extract the name from the list of default macro names
initialize_macro_name = SingleQubitMacroName.INITIALIZE
measure_macro_name = SingleQubitMacroName.MEASURE

x180_macro_name = SingleQubitMacroName.X_180

# If you want to wire the macros in, un-comment the dictionary entries here. 
selected_macros = {
    "state_macros": {
        # initialize_macro_name : HeraldedInitializeMacro,
        # measure_macro_name : MeasureMacro,
    }, 
    "qubit_macros": {
        # x180_macro_name : CustomX180Macro
    }
}

__all__ = ["MacroParameters"]

class MacroParameters(
    RunnableParameters, 
    *dict.fromkeys(macro.Parameters for group in selected_macros.values() for macro in group.values()),
):
    """Expose the active macro fields to Qualibrate nodes."""
    pass


# Wiring the macros into the machine
def main():
    ##############################
    ######## Load machine ########
    ##############################

    machine = Quam.load()

    ############################################################
    ######## Specify the dot pairs and qubits to update ########
    ############################################################

    # Create a list of dot pair names here if you would like to update only a subset of dot pair macros
    dot_pairs = machine.quantum_dot_pairs.keys()

    # Create a list of qubit names here if you would like to update only a subset of qubit macros
    qubits = machine.qubits.keys()

    #########################################################
    ######## Wire the custom macros into the machine ########
    #########################################################

    # Wire the state level macros into the QuantumDotPairs
    wire_machine_macros(
        machine=machine,
        instance_overrides={
            f"quantum_dot_pairs.{qdp}": selected_macros["state_macros"]
            for qdp in dot_pairs
        },
    )

    # Wire the qubit level macros into the Qubits
    wire_machine_macros(
        machine=machine,
        instance_overrides={
            f"qubits.{q}": selected_macros["qubit_macros"]
            for q in qubits
        },
    )

    ######################################
    ######## Save machine changes ########
    ######################################

    machine.save()

    ###############################################################
    ######## Test the state to see if the macros are there ########
    ###############################################################

    machine = Quam.load()

    components_to_check = [
        ("Dot pair", machine.quantum_dot_pairs, dot_pairs, selected_macros["state_macros"]),
        ("Qubit", machine.qubits, qubits, selected_macros["qubit_macros"]),
    ]
    for label, collection, names, macros in components_to_check:
        for name in names:
            component = collection[name]
            for macro_name, macro_cls in macros.items():
                macro_object = component.macros[macro_name]
                print(f"{label} {name}'s {macro_name} is mapped to {type(macro_object)}.")
                assert isinstance(macro_object, macro_cls), (
                    f"{label} {name}'s {macro_name} is mapped to {type(macro_object)} and not {macro_cls}"
                )

if __name__ == "__main__":
    main()

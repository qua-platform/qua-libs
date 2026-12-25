"""Parameter definitions for XY-Z delay calibration experiment."""

from typing import List, Annotated

from qualang_tools.bakery import baking
from qualibrate import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters, QubitsExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: Annotated[int, "Number of averages to perform. Default: 50."] = 50
    delay_start_ns: Annotated[int, "Start of Z-XY offset scan in ns (inclusive, flattens to int). Default: -150ns."] = (
        -150
    )
    delay_stop_ns: Annotated[int, "Stop of Z-XY offset scan in ns (inclusive, flattens to int). Default: 150ns."] = 150
    delay_step_ns: Annotated[
        int, "Step size for Z-XY offset scan in ns (inclusive, flattens to int). Default: 5ns."
    ] = 5
    z_pulse_amplitude: Annotated[float, "Amplitude of Z pulse to detune qubit frequency. Default: 0.1V."] = 0.1


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitsExperimentNodeParameters,
):
    pass


def baked_flux_xy_segments(config: dict, waveform: List[float], qb, zeros_left_side: int):
    """Bake Z-only segments with i leading zeros at index i.

    Parameters
    ----------
    config : dict
        Full QUA configuration dict.
    waveform : list[float]
        Flux (Z) pulse samples (without padding) matching x180 length.
    qb : AnyTransmon-like
        Qubit object providing access to the z channel.
    zeros_left_side : int
        Max number of zeroes before the flux pulse to pad with.

    Returns
    -------
    list
        List of baking objects, each representing one relative timing segment.
    """
    pulse_segments = []
    for i in range(zeros_left_side):
        with baking(config, padding_method="right") as b:
            wf = [0.0] * i + waveform
            b.add_op("flux_pulse", qb.z.name, wf)
            b.play("flux_pulse", qb.z.name)
        pulse_segments.append(b)
    return pulse_segments

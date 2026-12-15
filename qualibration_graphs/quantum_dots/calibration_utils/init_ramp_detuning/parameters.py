from qualibrate.core import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters
from qualibration_libs.parameters import QubitPairExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 100
    """Number of shots per (ramp_duration, detuning) point."""
    use_simulated_data: bool = False
    """If True, bypass hardware execution and generate a synthetic ``ds_raw``."""
    ramp_duration_min: int = 16
    """Minimum ramp duration in ns (must be multiple of 4)."""
    ramp_duration_max: int = 2000
    """Maximum ramp duration in ns (must be multiple of 4)."""
    ramp_duration_step: int = 40
    """Ramp duration step in ns (must be multiple of 4)."""
    init_macro_ramp_duration_name: str = "ramp_duration"
    """Name of the initialize macro attribute holding the ramp duration. It is swept and updated by
    this node. Change it to the matching field name when using a custom initialize macro."""
    init_macro_point_name: str = "point"
    """Name of the initialize macro attribute holding the initialize voltage point name. It is overridden with the
    swept detuning voltages. Change it to the matching field name when using a custom initialize macro."""
    detuning_min: float = -0.4
    """Minimum detuning voltage in V."""
    detuning_max: float = 0.4
    """Maximum detuning voltage in V."""
    detuning_step: float = 0.01
    """Detuning voltage step in V."""
    find_minimum: bool = True
    """If True, find the (ramp, detuning) pair yielding the minimum average state
    (purest ground-state preparation). If False, find the maximum."""
    plot_fft: bool = False
    """If True, include FFT plots. Default is False."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitPairExperimentNodeParameters,
):
    """Parameter set for 07b_init_ramp_detuning_calibration."""

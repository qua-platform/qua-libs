from qualibrate.core import NodeParameters
from qualibrate.core.parameters import RunnableParameters
from qualibration_libs.parameters import CommonNodeParameters
from qualibration_libs.parameters import QubitPairExperimentNodeParameters


class NodeSpecificParameters(RunnableParameters):
    num_shots: int = 100
    """Number of shots per ramp-duration point. Default is 100."""
    use_simulated_data: bool = False
    """If True, bypass hardware execution and generate a synthetic ``ds_raw``."""
    ramp_duration_min: int = 16
    """Minimum ramp duration in ns (must be multiple of 4). Default is 16."""
    ramp_duration_max: int = 2000
    """Maximum ramp duration in ns (must be multiple of 4). Default is 2000."""
    ramp_duration_step: int = 4
    """Ramp duration step in ns (must be multiple of 4). Default is 4."""
    init_macro_ramp_duration_name: str = "ramp_duration"
    """Name of the initialize macro attribute holding the ramp duration. It is swept and updated by
    this node. Change it to the matching field name when using a custom initialize macro."""
    find_minimum: bool = True
    """If True, find the ramp duration yielding the minimum average state
    (purest ground-state preparation). If False, find the maximum. Default is True."""
    plot_fft: bool = False
    """If True, include FFT plots. Default is False."""


class Parameters(
    NodeParameters,
    CommonNodeParameters,
    NodeSpecificParameters,
    QubitPairExperimentNodeParameters,
):
    """Parameter set for 07_init_ramp_rate_calibration."""

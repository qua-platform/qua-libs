from typing import Optional

import numpy as np
import xarray as xr
from qualibrate.core import QualibrationNode


def process_raw_dataset(ds: xr.Dataset, node: Optional[QualibrationNode] = None):
    """
    Process the raw charge stability dataset.

    Parameters:
    -----------
    ds : xr.Dataset
        Dataset containing the raw I and Q quadrature data.
    node : QualibrationNode
        The calibration node containing parameters.

    Returns:
    --------
    xr.Dataset
        Processed dataset with amplitude added.
    """
    # Compute amplitude from I and Q
    amplitude = np.sqrt(ds.I**2 + ds.Q**2)
    ds = ds.assign({"amplitude": amplitude})
    ds.amplitude.attrs = {"long_name": "IQ amplitude", "units": "V"}

    # Compute phase from I and Q
    phase = np.arctan2(ds.Q, ds.I)
    ds = ds.assign({"phase": phase})
    ds.phase.attrs = {"long_name": "IQ phase", "units": "rad"}

    return ds

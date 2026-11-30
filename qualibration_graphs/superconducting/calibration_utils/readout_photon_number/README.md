# Readout CKP

`23g_readout_ckp.py` characterizes the resonator linewidth, the signed
dispersive shift and the steady-state photon number with one square readout
drive. It is numbered 23g because 23e and 23f on main are the DRACHMA zeta
and kappa nodes. The node does not update calibrated machine state.

From the repository root, activate the superconducting calibration environment:

```sh
PYTHONPATH="$PWD/qualibration_graphs/superconducting" \
  python qualibration_graphs/superconducting/calibrations/1Q_calibrations/23g_readout_ckp.py
```

`PHOTON_QUBITS`, `PHOTON_SHOTS`, `PHOTON_AMPS`, `PHOTON_OPERATION` and
`PHOTON_DRIVE_DETUNING_MHZ` override local defaults. For example,
`PHOTON_AMPS=0,0.2,0.4,0.6`. GUI and graph runs use the node parameter model
instead. Historical runs can be reanalysed with `load_data_id`. CKP splits
the requested shots into equal short batches (`max_shots_per_batch=10` by
default) to stay within cloud execution limits, and averages the batch
datasets before fitting.

CKP prepares both computational states, rings up the resonator, and applies a
frequency-swept qubit probe **while the resonator drive is still on**. It fits
probe transition centers, then jointly fits the state-dependent Stark curves
using Eq. (7) of [Sank et al., Phys. Rev. Applied 23, 024055 (2025)](https://doi.org/10.1103/PhysRevApplied.23.024055).
The generated CKP config assigns the resonator a separate core, so its drive
actually overlaps the XY probe even when the saved machine uses a shared
qubit core. This changes only the run config.

The square probe area is 0.8 of the waveform area of the calibrated
`reference_operation` pi gate (`x180` by default). This does not assume the
separate square gate is calibrated. Its default 100 ns duration follows the
paper. Increase frequency spans if probe lines or the resonator linewidth are
truncated; weak shifts can require more averages.

The summary reports:

- `linewidth_mhz`: the resonator power-profile FWHM, kappa/(2 pi).
- `chi_mhz`: signed half-separation chi/(2 pi).
- `dispersive_shift_mhz`: signed excited-minus-ground separation 2 chi/(2 pi).
- `photon_number`: ground-state **steady-state** occupation at the comparison
  drive frequency, separately fitted at each nonzero amplitude.

This is a different measurement from `24_resonator_kappa_chi_circle_fit`,
which fits a low-power notch-port circle to complex S21. CKP drives the
resonator and reads the AC-Stark ridges of the qubit, so kappa, chi and the
photon number come from the same square pulse that is used for readout.


## qA1 hardware validation

The figure is measured qA1 data acquired on October 8, 2026. CKP used 20
shots per sweep point (two equal batches) and a 1 MHz qubit probe step, with
amplitude factors `[0, 0.2, 0.4, 0.6]`, a square base amplitude of 0.0153729 V
and a 7.125943 GHz comparison drive frequency. CKP reports linewidth
**0.689 ± 0.010 MHz** and signed dispersive separation
**2 chi / (2 pi) = −1.060 ± 0.008 MHz**.

| Square amplitude factor | CKP photon number |
| --- | --- |
| 0 | 0 (reference) |
| 0.2 | 1.55 ± 0.07 |
| 0.4 | 6.63 ± 0.16 |
| 0.6 | 14.19 ± 0.29 |

Zero drive is a reference defined by the model; its zero uncertainty does
not measure a bound on residual thermal photons.

![qA1 CKP Stark maps, linewidth, dispersive shift and photon number](images/ckp_qA1.png)

Each map title reports the ground-state steady-state occupation at the fixed
comparison drive frequency. This quantity differs from the peak occupation
at each state-dependent resonator resonance (`peak_photon_number`).

Local run provenance: CKP #401. The raw dataset and machine configuration are
not included in this package.

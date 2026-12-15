# Quantum Dots Calibration Graphs

This package contains QUAlibrate calibration nodes, analysis helpers, and QUAM
configuration utilities for quantum dot experiments, starting with Loss-DiVincenzo
spin qubits read out by Pauli spin blockade (PSB) and RF reflectometry on sensor dots.

The shared [qualibration_graphs/README.md](../README.md) explains the general concepts
(QUAlibrate, QUAM, nodes). This page covers what is specific to quantum dots.

- To build the QUAM state for your setup, see [quam_config/README.md](quam_config/README.md).
- To write custom initialize / measure macros, see [quam_config/custom_macros/state_macros/README.md](quam_config/custom_macros/state_macros/README.md).
- To set up a development environment and contribute, see [contributing.md](contributing.md).

## Setup

1. **Install** (Python 3.11 or newer, up to 3.14), from this `quantum_dots` directory:
   ```bash
   pip install -e .
   ```
   Only editable installs are supported: the nodes are run from the source tree.
2. **Configure QUAlibrate** by running `setup-qualibrate-config` from this directory.
   When asked for the calibration library folder, enter `./calibrations/loss_divincenzo`:
   QUAlibrate does not search subfolders, so the default `./calibrations` shows no nodes.
3. **Build the QUAM state** ([details](quam_config/README.md)):
   1. Run the wiring example that matches your hardware from `quam_config/wiring_examples/`
      (or your copy of it in `quam_config/generate_quam.py`) to create `wiring.json` and `state.json`.
   2. Edit and run `quam_config/populate_quam_lf_mw_fems.py` (OPX1000 LF/MW FEMs) or
      `quam_config/populate_quam_opxp_octave.py` (OPX+ / Octave) to set initial values.
      Both scripts mark every qubit and qubit pair as active.
   3. Optional: wire custom state macros with `quam_config/my_macros.py`.
4. **Start QUAlibrate** with `qualibrate start` and open http://127.0.0.1:8001. The nodes below
   are listed there and can also be run as plain Python scripts.

## Calibration nodes

The nodes live in [`calibrations/loss_divincenzo/`](calibrations/loss_divincenzo/) and are numbered in the
order they are usually run. By default a node acts on all sensor dots, or on the active qubits / qubit pairs
of the QUAM state; pass `sensor_names`, `qubits` or `qubit_pairs` to select a subset. Every node except the
`00_*` utilities and `01a_mixer_calibration` writes its results back to the QUAM state.

| Node | Purpose | Acts on | Hardware notes |
| --- | --- | --- | --- |
| `00_hello_qua` | Connectivity check: sweeps one gate per quantum dot. | quantum dots | |
| `00_close_all_qms` | Closes all open QMs. | | |
| `00_run_video_mode` | Interactive 2D charge-stability dashboard for live tuning. | sensors | |
| `01a_mixer_calibration` | Octave IQ mixer calibration. | sensors, qubits | OPX+ / Octave only |
| `01a_time_of_flight` | Time of flight and ADC input offsets. | sensors | OPX+ or LF-FEM readout |
| `01b_time_of_flight_mw_fem` | Same, for MW-FEM readout. | sensors | MW-FEM readout |
| `02a_resonator_spectroscopy` | Sensor resonator frequency. | sensors | |
| `02b_resonator_spectroscopy_vs_power` | Sensor readout amplitude. | sensors | |
| `03a_sensor_gate_sweep_opx` | Sensor-dot operating point, swept with the OPX. | sensors | |
| `03b_sensor_gate_sweep_dac` | Same, swept with an external DAC. | sensors | External DAC (VirtualDCSet) |
| `04a_bias_tee_filters_single_shot` | Bias-tee time constant from a DC step response, written as the output's exponential filter. | gates (`elements`, default all dots) | |
| `05a_charge_stability_opx` | 2D charge-stability map, both axes on the OPX. | sensors | Optional external DC source (`dc_control`) |
| `05b_charge_stability_qdac` | 2D charge-stability map, axes on the OPX and/or QDAC. | sensors | QDAC |
| `05c_charge_stability_opx_dac` | 2D charge-stability map, fast axis on the OPX, slow axis on an external DAC. | sensors | External DAC |
| `05d_charge_state_readout_time_optimization` | Per-pair readout length, integration-weight angle and threshold. | dot pairs | |
| `06a`–`06e` `PSB_search_*` | Locate the PSB readout point: detuning, readout length, ramp rate, labeled two-state readout, detuning vs buffer. | qubit pairs (06d: qubits) | |
| `07a`–`07c` `init_*` | Initialization ramp duration, wait and detuning. | qubit pairs | |
| `08a_qubit_spectroscopy_chirp` | Coarse Larmor frequency search with chirped drive. | qubits | |
| `08b_qubit_spectroscopy` | Larmor frequency. | qubits | |
| `09a_power_rabi`, `09b_power_rabi_error_amplification` | π-pulse amplitude. | qubits | |
| `10a_time_rabi`, `10b_time_rabi_chevron` | π-pulse duration (and drive frequency for the chevron). | qubits | |
| `11_T1` | T1. | qubits | |
| `11a_ramsey`, `11b_ramsey_detuning`, `11c_ramsey_chevron` | Qubit frequency fine-tuning and T2*. | qubits | |
| `12_hahn_echo`, `13_xy8` | T2 echo and dynamical-decoupling coherence. | qubits | |
| `14_single_qubit_randomized_benchmarking` | Average single-qubit Clifford fidelity. | qubits | |

### Trying nodes without hardware

All nodes except the `00_*` utilities, `01a_mixer_calibration` and `05a`–`05c` accept
`use_simulated_data=True`. They then generate synthetic data instead of running the QUA program, so
the analysis and plots can be checked without a QOP.

### Graphs

No calibration graphs ship yet: run the nodes individually, in order.

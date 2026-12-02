readout_len = 10_000  # Readout length in ns
con = "con1"
fem = 5  # LF-FEM slot
sampling_rate = int(1e9)  # 1 GS/s

config = {
    "version": 1,
    "controllers": {
        con: {
            "type": "opx1000",
            "fems": {
                fem: {
                    "type": "LF",
                    "analog_outputs": {
                        1: {
                            "offset": +0.0,  # in V
                            "output_mode": "direct",
                            "sampling_rate": sampling_rate,
                            "upsampling_mode": "pulse",
                        },
                        2: {
                            "offset": +0.0,  # in V
                            "output_mode": "direct",
                            "sampling_rate": sampling_rate,
                            "upsampling_mode": "pulse",
                        },
                    },
                    "digital_outputs": {1: {}, 2: {}},
                    "analog_inputs": {
                        1: {"offset": +0.0, "gain_db": 0, "sampling_rate": sampling_rate},  # in V
                    },
                },
            },
        },
    },
    "elements": {
        "qdac_trigger1": {
            "singleInput": {"port": (con, fem, 2)},  # Not used
            "digitalInputs": {
                "ext1": {
                    "port": (con, fem, 1),
                    "delay": 0,
                    "buffer": 0,
                },
            },
            "operations": {
                "trig": "const_pulse",
            },
        },
        "qdac_trigger2": {
            "singleInput": {"port": (con, fem, 2)},  # Not used
            "digitalInputs": {
                "ext2": {
                    "port": (con, fem, 2),
                    "delay": 0,
                    "buffer": 0,
                },
            },
            "operations": {
                "trig": "const_pulse",
            },
        },
        "readout_element": {
            "singleInput": {"port": (con, fem, 2)},
            "intermediate_frequency": 0,
            "operations": {
                "readout": "readout_pulse",
            },
            "outputs": {
                "out1": (con, fem, 1),
            },
            "time_of_flight": 200,
            "smearing": 0,
        },
    },
    "pulses": {
        "const_pulse": {
            "operation": "control",
            "length": 1000,  # in ns
            "waveforms": {"single": "const_wf"},
            "digital_marker": "ON",
        },
        "readout_pulse": {
            "operation": "measurement",
            "length": readout_len,
            "waveforms": {
                "single": "zero_wf",
            },
            "integration_weights": {
                "const": "const_weights",
            },
            "digital_marker": "ON",
        },
    },
    "waveforms": {
        "const_wf": {"type": "constant", "sample": 0.0},  # in V
        "zero_wf": {"type": "constant", "sample": 0.0},  # in V
    },
    "digital_waveforms": {
        "ON": {"samples": [(1, 0)]},
    },
    "integration_weights": {
        "const_weights": {
            "cosine": [(1.0, readout_len)],
            "sine": [(0.0, readout_len)],
        },
    },
}

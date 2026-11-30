"""Plot raw CKP maps and fitted photon occupations."""

import matplotlib.pyplot as plt


def plot_ckp(ds, fit_results):
    """Plot state-dependent Stark maps, fitted ridges and photon occupations."""
    figures = {}
    for name in ds.qubit.values:
        selected = ds.sel(qubit=name)
        result = fit_results[str(name)]
        figure, axes = plt.subplots(ds.sizes["amp_factor"], 2, figsize=(12, 3 * ds.sizes["amp_factor"]), squeeze=False)
        for ai, amplitude in enumerate(ds.amp_factor.values):
            photon_label = ""
            if result["success"]:
                photon = float(selected.photon_number.isel(amp_factor=ai))
                uncertainty = float(selected.photon_number_uncertainty.isel(amp_factor=ai))
                photon_label = rf"; $n_g$={photon:.2f} ± {uncertainty:.2f}"
            for si in range(2):
                axis = axes[ai, si]
                line = selected.isel(amp_factor=ai, prepared_state=si)
                probability = line.state if si == 0 else 1 - line.state
                axis.pcolormesh(ds.resonator_detuning, ds.qubit_detuning, probability.T, shading="auto", vmin=0, vmax=1)
                axis.plot(ds.resonator_detuning, line.stark_ridge_mhz, "w.", ms=3)
                axis.plot(ds.resonator_detuning, line.stark_ridge_fit_mhz, color="orange")
                axis.set(
                    title=f"{name}: amp={amplitude:g}, prepare |{si}>" + photon_label,
                    xlabel="resonator detuning (MHz)",
                    ylabel="qubit probe detuning (MHz)",
                )
        if result["success"]:
            figure.suptitle(
                f"CKP: linewidth={result['linewidth_mhz']:.3g} MHz; 2chi={result['dispersive_shift_mhz']:.3g} MHz\n"
                r"$n_g$: ground-state steady-state photon number at comparison drive frequency"
            )
        else:
            figure.suptitle(f"CKP FIT FAILED: {result.get('reason', 'parameters unresolved')}")

        figure.tight_layout()
        figures[f"ckp_{name}"] = figure
    return figures

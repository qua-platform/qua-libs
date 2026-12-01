from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from .analysis import PHASE_MODE, model

SIGNIFICANCE_FOR_ANGLE = 2.0
"""The angle of c is given only when |c| exceeds this many standard deviations."""
MATRIX_DPI = 150
"""Resolution of the crosstalk matrix figure (also used when it is saved)."""
FONTS = {"axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "figure.titlesize": 14}
"""Font sizes of the axis labels, tick labels and figure title of both figures."""


@plt.rc_context(FONTS)
def plot_pair_fits(ds_fit: xr.Dataset):
    """
    Plots, for every measured pair, the residual crosstalk on top of the applied compensation: the victim's response
    over the extra tone u = z - applied (applied = 0, or -c stored in the state with apply_stored_compensation), as in
    Nuerbolati et al., arXiv:2204.02946, Fig. 2(b):

    - Ramsey (phase mode): S = (1 + cos(Ramsey phase - phase at the null)) / 2, from 0 to 1. Population mode: P_e.
    - Background and white lines: the fit, over the measured region only; circles: the measured points, on the same
      colour scale. The lines of equal response are circles around the null u = -residual (red x, +/- 1 sigma), where
      the leak is cancelled. Black +: u = 0, the applied compensation. Without residual crosstalk the circles are
      centred on the + and all the points of a ring have the same colour.
    - Title: the residual leak |c + applied| (its angle when > 2 sigma) and the total c that the state stores (the
      compensation to play is -c). Without applied compensation the residual is c itself.

    Returns:
    --------
    matplotlib.figure.Figure
    """
    pairs = [str(p) for p in ds_fit.qubit_pair.values]
    ncols = min(len(pairs), 4)
    nrows = int(np.ceil(len(pairs) / ncols))
    legend_columns = 2 if ncols >= 3 else 1
    legend_height = 0.3 * int(np.ceil(4 / legend_columns)) + 0.3  # inches below the panels for the legend
    height = 4.6 * nrows + legend_height + 0.3
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, height), squeeze=False)
    for ax in axes.flat[len(pairs) :]:
        ax.axis("off")
    for ax, pair in zip(axes.flat, pairs):
        fit = ds_fit.sel(qubit_pair=pair)
        measured = np.isfinite(fit.obs.values)
        z, obs = (fit.z_re.values + 1j * fit.z_im.values)[measured], fit.obs.values[measured]
        c, c_err = complex(fit.c_re, fit.c_im), float(fit.c_err)
        a, e0 = float(fit.curvature), float(fit.offset)
        applied = complex(fit.center_re, fit.center_im) if "center_re" in fit else 0j
        residual = c + applied  # the leak left on top of the applied compensation
        u = z - applied  # extra tone relative to the applied compensation
        phase_mode = str(fit["mode"].values) == PHASE_MODE

        # Map of the fitted response over the measured region (+/- 1.12 times the largest extra tone)
        half = 1.12 * np.max(np.abs(u))
        x = np.linspace(-half, half, 301)
        grid = x[None, :] + 1j * x[:, None]
        if phase_mode:
            # the phase relative to its value at the null, where the leak is cancelled (S = 1)
            fitted = 0.5 * (1 + np.cos(model(applied + grid, a, c, e0) - e0))
            points = 0.5 * (1 + np.cos(obs - e0))
            vmin, vmax, label = 0.0, 1.0, "S"
        else:
            fitted, points = model(applied + grid, a, c, e0), obs
            vmin, vmax = min(fitted.min(), points.min()), max(fitted.max(), points.max())
            label = "P_e"
        extent = (-half, half, -half, half)
        success = bool(fit.success)
        # A failed fit is greyed out: faded map, no lines and no null, so that it does not read as a measurement
        im = ax.imshow(
            fitted, extent=extent, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, alpha=1.0 if success else 0.25
        )
        if success:
            ax.contour(x, x, fitted, levels=np.linspace(vmin, vmax, 11)[1:-1], colors="w", linewidths=0.6, alpha=0.7)
        ax.scatter(
            u.real, u.imag, c=points, cmap="viridis", vmin=vmin, vmax=vmax, s=60, edgecolors="k", linewidths=1, zorder=3
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(label)
        ax.plot(0, 0, "k+", ms=14, mew=2, zorder=4)
        if success:
            ax.plot(-residual.real, -residual.imag, "rx", ms=11, mew=2.5, zorder=5)
            ax.add_patch(Circle((-residual.real, -residual.imag), c_err, fill=False, ec="r", lw=1.2, zorder=5))
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        compensated = applied != 0
        ax.set_xlabel("Re u: extra tone on top of the applied -c" if compensated else "Re u = Re z (nothing applied)")
        ax.set_ylabel("Im u")

        if not success:
            ax.set_title(
                f"{pair}: fit failed, nothing stored\n(measured points only; reason in the log)",
                fontsize=11,
                color="firebrick",
            )
            continue
        what = "residual" if compensated else "leak |c|"
        title = f"{pair}: {what} = {100 * abs(residual):.2f} +/- {100 * c_err:.2f} %"
        if compensated:
            title += f" ({abs(residual) / c_err:.1f}σ)"
        if abs(residual) > SIGNIFICANCE_FOR_ANGLE * c_err:
            title += f" at {np.rad2deg(np.angle(residual)):.0f} deg"
        if compensated:
            title += f"\ntotal c = {100 * abs(c):.2f} % at {np.rad2deg(np.angle(c)):.0f} deg (stored -c applied)"
        elif abs(c) > SIGNIFICANCE_FOR_ANGLE * c_err:
            title += f"\ncancel with -c at {np.rad2deg(np.angle(-c)):.0f} deg (red x)"
        else:
            title += "\nnot significant"
        ax.set_title(title, fontsize=11)
    handles = [
        Line2D([], [], marker="o", ls="", mfc="0.6", mec="k", label="measured (same colour scale)"),
        Line2D([], [], color="0.4", lw=0.8, label="equal response, from the fit (circles around the null)"),
        Line2D([], [], marker="+", ls="", color="k", mew=2, ms=11, label="applied compensation (u = 0; none: no tone)"),
        Line2D(
            [], [], marker="x", ls="", color="r", mew=2, ms=10, label="null: where the leak is cancelled (+/-1 sigma)"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=legend_columns, fontsize=11, frameon=False)
    fig.suptitle(
        "Residual drive-line crosstalk (none left: circles centred on +)\n"
        "S = (1 + cos(Ramsey phase - phase at the null)) / 2; population mode: P_e"
    )
    fig.tight_layout(rect=(0, legend_height / height, 1, 1))
    return fig


@plt.rc_context(FONTS)
def plot_crosstalk_matrix(
    matrix: dict, names: List[str], unmeasurable: Iterable[Tuple[str, str]] = (), residual: bool = False
):
    """Plots |c[victim, source]| (in % of amplitude) and its phase, from state_matrix or residual_matrix.

    residual=False (the QUAM state): the total c that the state holds after this run, i.e. the compensation to play
    (-c). Outlines: green, written by this run; red, measured by this run without a passing fit (the stored value, if
    any, is kept). Hatched: stored value whose victim LO or source frequency changed since.
    residual=True (this run): the crosstalk left on top of the applied compensation (= c when nothing is applied).
    Outlines: green, fit passed; red, fit failed.
    "n/a": pair this node cannot measure. Empty: never measured (state) or not measured by this run (residual).

    Returns:
    --------
    matplotlib.figure.Figure
    """
    n = len(names)
    c = matrix["c"]
    what = "residual" if residual else "c"
    unmeasurable = set(unmeasurable)
    # Cells of a fixed size in inches, so that the numbers stay readable for any number of qubits
    cell = 0.65 if n <= 12 else 0.5
    fontsize, na_fontsize = (12, 9) if n <= 12 else (10, 7)
    side = max(n * cell, 3.0)
    legend_height = 1.0
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * (side + 1.8), side + 1.9 + legend_height), dpi=MATRIX_DPI, squeeze=False
    )
    axes = axes[0]
    panels = (
        (axes[0], 100 * np.abs(c), f"|{what}| [% of amplitude]", "magma", 0, None, "{:.1f}"),
        (axes[1], np.rad2deg(np.angle(c)), f"phase of {what} [deg]", "twilight", -180, 180, "{:.0f}"),
    )
    for ax, data, title, cmap, vmin, vmax, fmt in panels:
        ax.set_facecolor("whitesmoke")
        im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=12)
        for j in range(n):  # victim
            for i in range(n):  # source
                if i == j:
                    ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, color="lightgray"))
                    continue
                if (names[i], names[j]) in unmeasurable and not np.isfinite(data[j, i]):
                    ax.text(i, j, "n/a", ha="center", va="center", fontsize=na_fontsize, color="0.6")
                if matrix["stale"][j, i]:
                    ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fill=False, hatch="///", ec="gray", lw=0))
                if matrix["updated"][j, i] or matrix["failed"][j, i]:
                    color = "limegreen" if matrix["updated"][j, i] else "red"
                    ax.add_patch(Rectangle((i - 0.45, j - 0.45), 0.9, 0.9, fill=False, ec=color, lw=2))
                if np.isfinite(data[j, i]):
                    # Dark text on bright cells, white text on dark ones
                    r, g, b, _ = im.cmap(im.norm(data[j, i]))
                    color = "k" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "w"
                    ax.text(
                        i,
                        j,
                        fmt.format(data[j, i]),
                        ha="center",
                        va="center",
                        fontsize=fontsize,
                        color=color,
                        fontweight="bold",
                    )
        ax.set_xticks(range(n), names, rotation=90, fontsize=12)
        ax.set_yticks(range(n), names, fontsize=12)
        ax.set_xlabel("source qubit", fontsize=13)
        ax.set_ylabel("victim qubit", fontsize=13)
        ax.set_title(title, fontsize=14)
    if residual:
        handles = [
            Patch(fill=False, ec="limegreen", lw=2, label="fit passed"),
            Patch(fill=False, ec="red", lw=2, label="fit failed (nothing stored)"),
            Patch(fc="whitesmoke", ec="gray", label="empty: not measured in this run, n/a: not measurable"),
        ]
        title = "Residual drive-line crosstalk\n(after the applied compensation; none applied: = c)"
    else:
        handles = [
            Patch(fill=False, ec="limegreen", lw=2, label="updated by this run"),
            Patch(fill=False, ec="red", lw=2, label="failed in this run (stored value kept)"),
            Patch(fill=False, hatch="///", ec="gray", label="stale (victim LO or source frequency changed)"),
            Patch(fc="whitesmoke", ec="gray", label="empty: never measured, n/a: not measurable"),
        ]
        title = (
            "Drive-line crosstalk matrix in the QUAM state, total c[victim <- source]\n"
            "(compensation: play -c on the victim line)"
        )
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=12, frameon=False)
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, legend_height / fig.get_figheight(), 1, 1))
    return fig

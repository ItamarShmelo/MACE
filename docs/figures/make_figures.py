"""Make the figures of the project README, each for a light and a dark background.

Usage: python docs/figures/make_figures.py [kernel_map|spectra|matrices|validation|methods ...]

Every curve is computed here with MACE. Needs matplotlib. The SVG files are
written next to this script.
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, LogNorm, SymLogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

import compton_matrix as cm

OUTPUT_DIR = Path(__file__).parent
SOLVER = cm.ComptonKernelSolver()

BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": ["#257de0", "#f47230", "#00b894"],
        "ordinal": ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
        "sequential": ["#ffffff", *BLUES],
        "diverging": ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f7b3b3", "#dc3c3d", "#8a1a1c"],
    },
    "dark": {
        "surface": "#0d1117",
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": ["#338ced", "#e76624", "#00a888"],
        "ordinal": ["#1757ac", "#2f7fdd", "#6aabf1", "#cce3fd"],
        "sequential": ["#0d1117", *BLUES[::-1]],
        "diverging": ["#cce3fd", "#519ced", "#1757ac", "#383838", "#a03032", "#eb6263", "#fbd0d0"],
    },
}


def style(theme):
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 11,
        "figure.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"],
        "axes.facecolor": theme["surface"],
        "text.color": theme["ink"],
        "axes.titlecolor": theme["ink"],
        "axes.labelcolor": theme["muted"],
        "axes.edgecolor": theme["axis"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": theme["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": theme["axis"],
        "ytick.color": theme["axis"],
        "xtick.labelcolor": theme["muted"],
        "ytick.labelcolor": theme["muted"],
        "legend.frameon": False,
        "legend.labelcolor": theme["ink"],
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "image.interpolation": "nearest",
        "svg.fonttype": "path",
        "svg.hashsalt": "mace",
    }


def ramp(colors):
    return LinearSegmentedColormap.from_list("ramp", colors, N=512)


def tint(color, surface, weight=0.45):
    mix = weight * np.array(mpl.colors.to_rgb(color)) + (1 - weight) * np.array(mpl.colors.to_rgb(surface))
    return tuple(mix)


def plain_log_axis(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))


def colorbar(fig, image, axes, label, **kwargs):
    bar = fig.colorbar(image, ax=axes, pad=0.015, **kwargs)
    bar.outline.set_visible(False)
    bar.ax.minorticks_off()
    bar.set_label(label)
    return bar


# ── Kernel map ───────────────────────────────────────────────────────────


def compute_kernel_map():
    E = 100.0
    temperatures = [0.5, 5.0, 50.0]
    ratio = np.linspace(0.4, 1.6, 420)
    xi = np.linspace(-0.999, 0.999, 260)
    maps = [
        np.array([SOLVER.sigma_E_vec(E * cm.kev, ratio * E * cm.kev, x, kT * cm.kev_kelvin)[0] for x in xi])
        for kT in temperatures
    ]
    scale = E * cm.kev / (3 * cm.sigma_thomson / (8 * np.pi))  # E / r_e^2
    return {"E": E, "temperatures": temperatures, "ratio": ratio, "xi": xi, "maps": [scale * m for m in maps]}


def draw_kernel_map(data, theme):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, layout="constrained")
    norm = LogNorm(1e-3, 1e1, clip=True)
    gamma = data["E"] * cm.kev / cm.me_c2
    xi = data["xi"]
    for ax, kT, values in zip(axes, data["temperatures"], data["maps"], strict=True):
        image = ax.pcolormesh(
            data["ratio"],
            xi,
            np.maximum(values, 1e-3),
            norm=norm,
            cmap=ramp(theme["sequential"]),
            rasterized=True,
        )
        ax.plot(1 / (1 + gamma * (1 - xi)), xi, color=theme["series"][1], linewidth=1.6)
        ax.set_title(f"kT = {kT:g} keV")
        ax.set_xlabel("$E'/E$")
        ax.set_xticks([0.5, 1.0, 1.5])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.grid(False)
    axes[0].set_ylabel(r"$\xi = \cos\theta$")
    axes[0].text(0.95, -0.55, "Electron at rest", color=theme["ink"], fontsize=10)
    axes[0].annotate(
        "",
        xy=(1 / (1 + gamma * 1.5) + 0.012, -0.5),
        xytext=(0.94, -0.5),
        arrowprops={"arrowstyle": "-", "color": theme["muted"], "linewidth": 0.8},
    )
    colorbar(fig, image, axes, r"$E\,\Sigma_E/r_e^2$ [1/sr]", extend="min")
    return fig


# ── Spectra ──────────────────────────────────────────────────────────────


def compute_spectra():
    E = 10.0
    temperatures = [0.1, 1.0, 10.0, 100.0]
    boundaries = [1.0 * cm.kev, 100.0 * cm.kev]
    multigroup = cm.ComptonMultigroupKernel(boundaries, cm.UniformWeightFunction())
    ratio = np.geomspace(0.25, 6.0, 700)
    spectra, derivatives = [], []
    for kT in temperatures:
        T = kT * cm.kev_kelvin
        scale = 2 * np.pi * E * cm.kev / cm.sigma_thomson
        args = [(SOLVER, E * cm.kev, r * E * cm.kev, 1, T) for r in ratio]
        spectra.append(scale * np.array([multigroup.compute_xi_integral_sigma(*a)[0] for a in args]))
        derivatives.append(scale * T * np.array([multigroup.compute_xi_integral_dsigma_dT(*a)[0] for a in args]))
    return {"E": E, "temperatures": temperatures, "ratio": ratio, "spectra": spectra, "derivatives": derivatives}


def draw_spectra(data, theme):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for i, kT in enumerate(data["temperatures"]):
        spectrum = data["spectra"][i]
        for ax, values in zip(axes, [spectrum, data["derivatives"][i] / spectrum.max()], strict=True):
            ax.plot(data["ratio"], values, color=theme["ordinal"][i], label=f"{kT:g} keV", zorder=5 - i)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(0.25, 6)
        plain_log_axis(ax.xaxis, [0.25, 0.5, 1, 2, 4])
        ax.set_xlabel("$E'/E$")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-3, 30)
    axes[0].set_title(f"Spectrum of scattered photons, E = {data['E']:g} keV")
    axes[0].set_ylabel(r"$(E/\sigma_T)\; d\sigma/dE'$")
    axes[0].legend(title="kT", loc="upper right")
    axes[1].set_title("Its temperature derivative, relative to the peak")
    axes[1].set_ylabel(r"$T\, \partial_T(d\sigma/dE')\; /\; \max(d\sigma/dE')$")
    axes[1].axhline(0, color=theme["axis"], linewidth=1, zorder=1)
    return fig


# ── Group matrices ───────────────────────────────────────────────────────


def compute_matrices():
    temperatures = [1.0, 10.0, 100.0]
    boundaries_kev = np.geomspace(1.0, 1000.0, 61)
    boundaries = boundaries_kev * cm.kev
    multigroup = cm.ComptonMultigroupKernel(boundaries, cm.UniformWeightFunction())
    sigma, derivative = [], []
    for kT in temperatures:
        T = kT * cm.kev_kelvin
        s, d = multigroup.compute_sigma_and_dsigma_dT(SOLVER, T=T)
        sigma.append(s / cm.sigma_thomson)
        derivative.append(T * d / cm.sigma_thomson)
    return {"temperatures": temperatures, "boundaries": boundaries_kev, "sigma": sigma, "derivative": derivative}


def draw_matrices(data, theme):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True, layout="constrained")
    edges = data["boundaries"]
    floor = 1e-6
    for column, kT in enumerate(data["temperatures"]):
        top = axes[0, column].pcolormesh(
            edges,
            edges,
            np.maximum(data["sigma"][column], floor),
            norm=LogNorm(floor, 1.0, clip=True),
            cmap=ramp(theme["sequential"]),
            rasterized=True,
        )
        bottom = axes[1, column].pcolormesh(
            edges,
            edges,
            data["derivative"][column],
            norm=SymLogNorm(1e-4, linscale=0.5, vmin=-1.0, vmax=1.0),
            cmap=ramp(theme["diverging"]),
            rasterized=True,
        )
        axes[0, column].set_title(f"kT = {kT:g} keV")
        axes[1, column].set_xlabel("Outgoing energy $E'$ [keV]")
    for ax in axes.flat:
        ax.grid(False)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_aspect("equal")
        plain_log_axis(ax.xaxis, [1, 10, 100, 1000])
        plain_log_axis(ax.yaxis, [1, 10, 100, 1000])
    for ax in axes[:, 0]:
        ax.set_ylabel("Incoming energy $E$ [keV]")
    colorbar(fig, top, axes[0], r"$\sigma_{g\to g'}/\sigma_T$", extend="min")
    bar = colorbar(fig, bottom, axes[1], r"$T\,(d\sigma_{g\to g'}/dT)/\sigma_T$")
    bar.set_ticks([-1, -1e-2, -1e-4, 0, 1e-4, 1e-2, 1])
    return fig


# ── Validation ───────────────────────────────────────────────────────────


def klein_nishina(gamma):
    """Total Klein-Nishina cross section for an electron at rest, over sigma_T."""
    log = np.log1p(2 * gamma)
    first = (1 + gamma) / gamma**3 * (2 * gamma * (1 + gamma) / (1 + 2 * gamma) - log)
    return 0.75 * (first + log / (2 * gamma) - (1 + 3 * gamma) / (1 + 2 * gamma) ** 2)


def compute_validation():
    # Total cross section
    energies = np.geomspace(3.0, 2000.0, 60)
    temperatures = [0.1, 10.0, 50.0, 200.0]
    multigroup = cm.ComptonMultigroupKernel([1.0 * cm.kev, 100.0 * cm.kev], cm.UniformWeightFunction())
    totals = []
    for kT in temperatures:
        total = []
        for E in energies:
            edges = np.geomspace(E * 1e-4, max(60 * E, 80 * kT), 41) * cm.kev
            parts = [
                multigroup.compute_Ep_xi_integral_sigma(SOLVER, E * cm.kev, lo, hi, 8, kT * cm.kev_kelvin).sum()
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            ]
            total.append(2 * np.pi * sum(parts) / cm.sigma_thomson)
        totals.append(np.array(total))
    reference = klein_nishina(energies * cm.kev / cm.me_c2)

    # Monte Carlo
    boundaries_kev = np.geomspace(1.0, 300.0, 25)
    boundaries = boundaries_kev * cm.kev
    weight = cm.UniformWeightFunction()
    T = 20.0 * cm.kev_kelvin
    config = cm.MGIntegrationConfig(cutoff_ratio=None)
    deterministic, _ = cm.ComptonMultigroupKernel(boundaries, weight, config).compute_sigma_and_dsigma_dT(SOLVER, T=T)
    monte_carlo = cm.ComptonMonteCarloKernel(boundaries, weight, cm.MCIntegrationConfig(num_samples=250_000, seed=1))
    samples = np.array([monte_carlo.compute_sigma_matrix(T) for _ in range(256)])
    mean = samples.mean(axis=0)
    error = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    used = mean > 1e-4 * mean.max()
    pull = (mean - deterministic)[used] / error[used]
    print(f"kT = 0.1 keV against Klein-Nishina: at most {np.max(np.abs(totals[0] / reference - 1)):.1e}")
    print(f"Monte Carlo: {used.sum()} elements, rms pull {np.sqrt(np.mean(pull**2)):.2f}, largest {np.abs(pull).max():.1f}")
    print(f"Monte Carlo: L1 difference {np.abs(mean - deterministic).sum() / deterministic.sum():.1e}")
    return {
        "energies": energies,
        "temperatures": temperatures,
        "totals": totals,
        "boundaries": boundaries_kev,
        "deterministic": deterministic / cm.sigma_thomson,
        "mean": mean / cm.sigma_thomson,
        "error": error / cm.sigma_thomson,
    }


def draw_validation(data, theme):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    ax = axes[0]
    for i, kT in enumerate(data["temperatures"]):
        ax.plot(data["energies"], data["totals"][i], color=theme["ordinal"][i], label=f"kT = {kT:g} keV")
    dots = np.geomspace(3.0, 2000.0, 16)
    ax.plot(
        dots,
        klein_nishina(dots * cm.kev / cm.me_c2),
        "o",
        color=theme["series"][1],
        markeredgecolor=theme["surface"],
        markeredgewidth=1.5,
        markersize=8,
        label="Klein–Nishina, electron at rest",
    )
    ax.set_xscale("log")
    plain_log_axis(ax.xaxis, [3, 10, 30, 100, 300, 1000])
    ax.set_ylim(0, 1.05)
    ax.set_title("Total cross section")
    ax.set_xlabel("Photon energy $E$ [keV]")
    ax.set_ylabel(r"$\sigma/\sigma_T$")
    ax.legend(loc="lower left")

    ax = axes[1]
    edges = data["boundaries"]
    centers = np.sqrt(edges[:-1] * edges[1:])
    for color, g in zip(theme["series"], [4, 11, 20], strict=True):
        shown = data["mean"][g] > 3e-6
        ax.stairs(np.maximum(data["deterministic"][g], 1e-12), edges, color=color, linewidth=2)
        ax.errorbar(
            centers[shown],
            data["mean"][g][shown],
            yerr=data["error"][g][shown],
            fmt="o",
            color=color,
            markeredgecolor=theme["surface"],
            markeredgewidth=1.2,
            markersize=7,
            elinewidth=1.2,
        )
        peak = int(np.argmax(data["deterministic"][g]))
        ax.annotate(
            f"{edges[g]:.3g}–{edges[g + 1]:.3g} keV",
            (centers[peak], data["deterministic"][g][peak]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
    ax.plot([], [], color=theme["muted"], label="Deterministic")
    ax.plot([], [], "o", color=theme["muted"], markersize=7, label="Monte Carlo")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(3e-6, 20)
    ax.set_xlim(edges[0], edges[-1])
    plain_log_axis(ax.xaxis, [1, 3, 10, 30, 100, 300])
    ax.set_title("Three rows of a matrix at kT = 20 keV")
    ax.set_xlabel("Outgoing energy $E'$ [keV]")
    ax.set_ylabel(r"$\sigma_{g\to g'}/\sigma_T$")
    ax.legend(loc="upper right", ncols=2)
    return fig


# ── Choice of the method, and its accuracy ───────────────────────────────


def tau_alpha(gamma, gamma_p, xi, tau):
    a = 1 - xi
    difference = gamma_p - gamma
    product = gamma * gamma_p * a
    lambda_plus = difference / 2 + np.sqrt((1 + product / 2) * (1 + difference**2 / (2 * product)))
    rho = min((lambda_plus + gamma) ** 2, (lambda_plus - gamma_p) ** 2)
    return tau / np.sqrt(rho + (1 + xi) / a), (lambda_plus - 1) / tau


def compute_methods():
    # The method is the one that returns the same bits as the solver.
    methods = [
        [cm.ComptonKernelAsymptoticSeries(), cm.ComptonKernelAsymptoticSeries(high_precision=True)],
        [cm.ComptonPowerSeries(eps_rel=1e-10)],
        [cm.ComptonKernelRational()],
    ]
    energies = np.geomspace(0.1, 2000.0, 260)
    temperatures = np.geomspace(0.1, 500.0, 220)
    chosen = np.full((len(temperatures), len(energies)), -1)
    for i, kT in enumerate(temperatures):
        for j, E in enumerate(energies):
            args = (E * cm.kev, E * cm.kev, 0.0, kT * cm.kev_kelvin)
            value = SOLVER.sigma_E(*args).value
            cold = tau_alpha(E * cm.kev / cm.me_c2, E * cm.kev / cm.me_c2, 0.0, kT * cm.kev / cm.me_c2)[0] < 0.035
            for m in [0, 2] if cold else [1, 2]:
                for kernel in methods[m]:
                    try:
                        if chosen[i, j] < 0 and kernel.sigma_E(*args).value == value:
                            chosen[i, j] = m
                    except (ValueError, RuntimeError):
                        pass
    print(f"Points without an identified method: {(chosen < 0).sum()}")

    # Errors at random hot points, against the power series in double-double.
    rng = np.random.default_rng(1)
    reference = cm.ComptonPowerSeries(high_precision=True, eps_rel=1e-13, n_max=2000)
    errors = []
    while len(errors) < 100_000:
        gamma = 10 ** rng.uniform(-4, 0.6)
        tau = 10 ** rng.uniform(np.log10(0.02), np.log10(2))
        xi = rng.uniform(-1, 1)
        gamma_p = gamma * np.exp(rng.normal() * 2 * np.sqrt(2 * tau))
        size, exponent = tau_alpha(gamma, gamma_p, xi, tau)
        if size < 0.035 or exponent > 300:
            continue
        args = (gamma * cm.me_c2, gamma_p * cm.me_c2, xi, tau * cm.me_c2 / cm.k_boltz)
        try:
            exact = reference.sigma_E(*args), reference.dsigma_E_dT(*args)
        except RuntimeError:
            continue
        if max(r.estimated_rel_error for r in exact) > 1e-10:
            continue
        result = SOLVER.sigma_E_and_dsigma_E_dT(*args)
        errors.append([abs(r.value / e.value - 1) for r, e in zip(result, exact, strict=True)])
    errors = np.array(errors)
    print(f"Median errors {np.median(errors, axis=0)}, 99.9% {np.quantile(errors, 0.999, axis=0)}, largest {errors.max(axis=0)}")
    return {"energies": energies, "temperatures": temperatures, "chosen": chosen, "errors": errors}


def draw_methods(data, theme):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    ax = axes[0]
    ax.grid(False)
    ax.pcolormesh(
        data["energies"],
        data["temperatures"],
        data["chosen"],
        cmap=ListedColormap([tint(color, theme["surface"]) for color in theme["series"]]),
        norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3),
        rasterized=True,
    )
    for x, y, text in [(10, 1.5, "Asymptotic series"), (270, 220, "Power series"), (1.6, 100, "Rational kernel")]:
        ax.text(x, y, text, ha="center", va="center", color=theme["ink"], fontsize=11, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_axis(ax.xaxis, [0.1, 1, 10, 100, 1000])
    plain_log_axis(ax.yaxis, [0.1, 1, 10, 100])
    ax.set_title(r"Method chosen at $E' = E$, $\xi = 0$")
    ax.set_xlabel("Photon energy $E$ [keV]")
    ax.set_ylabel("kT [keV]")

    ax = axes[1]
    share = 1 - np.arange(len(data["errors"])) / len(data["errors"])
    labels = [r"$\Sigma_E$", r"$\partial\Sigma_E/\partial T$"]
    for column, label in enumerate(labels):
        ax.plot(np.sort(data["errors"][:, column]), share, color=theme["series"][column], label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-16, 1e-5)
    ax.set_ylim(1e-5, 1.5)
    ax.set_yticks([1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5], ["100%", "10%", "1%", "0.1%", "0.01%", "0.001%"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_title("Share of points with a larger error")
    ax.set_xlabel("Relative error of the solver")
    ax.legend(loc="lower left")
    return fig


FIGURES = {
    "kernel_map": (compute_kernel_map, draw_kernel_map),
    "spectra": (compute_spectra, draw_spectra),
    "matrices": (compute_matrices, draw_matrices),
    "validation": (compute_validation, draw_validation),
    "methods": (compute_methods, draw_methods),
}


def main():
    for name in sys.argv[1:] or FIGURES:
        compute, draw = FIGURES[name]
        data = compute()
        for mode, theme in THEMES.items():
            with mpl.rc_context(style(theme)):
                fig = draw(data, theme)
                fig.savefig(OUTPUT_DIR / f"{name}_{mode}.svg", dpi=200, metadata={"Date": None})
                plt.close(fig)
        print(f"Saved {name}")


if __name__ == "__main__":
    main()

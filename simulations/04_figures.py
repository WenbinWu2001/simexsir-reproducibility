"""Stage 4: manuscript simulation figures, one PNG per sub-panel.

Goal: redraw the four simulation figures of the manuscript from the stored
replications (stage 2) and summaries (stage 3), in the plain shared style.

Figures and panels (``outputs/simulations/figures/``):
- ``fig:sim-sir-bias-sampling-unified``, eight panels (a-d rotation, e-h
  invariance): population bias D(rho) with the global bound G(rho); D(rho)
  with the first-order approximation a_U rho; RMS error to the clean target
  for n = 500, 2000, 10000; mean squared sampling error to the contaminated
  subspace for rho = 0, 1, 2.5 with an n^{-1} guide. Rotation is the
  weak_rotation geometry. Error bars are 2.5th-97.5th replication percentiles
  (of the unsquared sine distance in the clean-target panels).
- ``fig:sim-simex-comparison-unified``, four panels (known Sigma_U): (a, b)
  unsquared sine distance along the averaged projector path of one
  replication (99 for rotation, 0 for invariance), the clean-data fit, and
  the three extrapolated endpoints, drawn at tau = -1 with display offsets of
  -3, 0, and 3 points; (c, d) paired distance differences SIMEX minus naive
  across replications, with diamonds at the means; the means, quoted in
  the text, are also written to ``fig_sim-simex-comparison-unified_cd_means.csv``.
- ``fig:additional-sir``, six panels (a-f): mean squared clean-target loss of
  naive SIR (rho = 1) and clean-data SIR (rho = 0) under strong rotation
  versus n, with one Monte Carlo standard error; the partial two-index panel
  adds the identifiable and unidentified components of the naive loss.
- ``fig:additional-calibration-comparison``, one panel: mean paired
  estimated-minus-known covariance loss differences (x 10^3, m = 250, main
  model, strong rotation) with one Monte Carlo standard error.

Command from the repository root:
    python simulations/04_figures.py
Options: ``--illustrative-replications ROTATION INVARIANCE`` (default 99 0,
the replications chosen for the manuscript; a reduced run must pass
replications it contains).

Measured on an 8-core Apple laptop with the full run: 2.5 s, peak resident
memory 0.24 GB, disk 1 MB for 19 PNG files.
"""

import argparse

import numpy as np
import pandas as pd
from matplotlib.transforms import ScaledTranslation

import study
from repro.plotting import METHOD_COLORS, plt, save_panel

C = study.CONFIG
SETTINGS = {"weak_rotation": "Rotation", "invariance": "Invariance"}
SIMEX = ["linear", "quadratic", "cubic"]
NAMES = {"naive": "Naive SIR", "adjusted": "Adjusted surrogate", "plugin": "Plug-in",
         "regularized": "Regularized plug-in", "linear": "Linear SIMEXSIR",
         "quadratic": "Quadratic SIMEXSIR", "cubic": "Cubic SIMEXSIR", "clean": "Clean-data SIR"}
MODEL_NAMES = {"main": "Main", "linear": "Linear", "symmetric": "Square", "folded": "Folded",
               "partial2": "Partial two-index", "full2": "Two-index", "full3": "Three-index"}
DISPLAY_N = (500, 2000, 10000)
DISPLAY_RHO = (0.0, 1.0, 2.5)
ENDPOINT_OFFSETS_POINTS = (-3, 0, 3)


def figure_path(label, panel=None):
    name = f"fig_{label}" + (f"_{panel}" if panel else "") + ".png"
    return study.output_dir("simulations", "figures") / name


def ratio_axis(ax):
    ax.set_xlim(-0.005, 0.255)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_xticklabels([f"{100 * v:g}%" for v in ax.get_xticks()])
    ax.set_xlabel("Measurement-error-to-signal variance ratio")


def sir_figure():
    label = "sim-sir-bias-sampling-unified"
    rho_grid = np.asarray(C["rho"])
    rho = np.unique(np.r_[np.linspace(0, 0.25, 101), np.linspace(0, 2.5, 501), rho_grid])
    marks = [int(np.flatnonzero(rho == level)[0]) for level in rho_grid]
    purple = plt.get_cmap("Purples")(np.array([0.48, 0.68, 0.91]))
    orange = plt.get_cmap("Oranges")(np.array([0.48, 0.68, 0.91]))
    panels = {}
    for geometry in SETTINGS:
        data = study.load_cell("main", geometry)
        sigma_x, sigma_u = study.covariance_pair("main", geometry)
        ratio = np.trace(sigma_u) / np.trace(sigma_x)
        distance = np.sqrt(data["sir_losses"][..., 0])
        panels[geometry] = dict(
            exact=study.population_curve("main", geometry, rho), ratio=ratio, rows=len(data["replication"]),
            rms=np.sqrt(np.nanmean(data["sir_losses"][..., 0], axis=0)),
            dist_lo=np.nanquantile(distance, 0.025, axis=0), dist_hi=np.nanquantile(distance, 0.975, axis=0),
            samp=np.nanmean(data["sir_sampling_losses"], axis=0),
            samp_lo=np.nanquantile(data["sir_sampling_losses"], 0.025, axis=0),
            samp_hi=np.nanquantile(data["sir_sampling_losses"], 0.975, axis=0))
    # Shared vertical ranges across the two settings, as in the manuscript figure.
    n_index = [C["sir_n"].index(n) for n in DISPLAY_N]
    r_index = [C["rho"].index(r) for r in DISPLAY_RHO]
    focus = 1.1 * max(max(v["dist_hi"][n_index].max(), v["exact"]["bias"].max(), 2.5 * v["exact"]["slope"])
                      for v in panels.values())
    low = min(v["samp_lo"][:, r_index].min() for v in panels.values())
    high = max(v["samp_hi"][:, r_index].max() for v in panels.values())
    for si, (geometry, setting) in enumerate(SETTINGS.items()):
        v = panels[geometry]
        x, exact = v["ratio"] * rho, v["exact"]
        names = ["global_bound", "local_approximation", "clean_target_error", "sampling_rate"]
        axes = {}
        for name in names[:3]:
            fig, ax = plt.subplots(figsize=(3.4, 2.8))
            ax.plot(x, exact["bias"], color="black", lw=1.5, label="Exact bias D",
                    marker="o" if name != "clean_target_error" else None, markevery=marks, ms=3)
            ratio_axis(ax)
            ax.set_ylabel("Population subspace bias" if name != "clean_target_error" else "RMS sine error")
            axes[name] = (fig, ax)
        fig, ax = axes["global_bound"]
        ax.plot(x, exact["global_bound"], color="#0072B2", ls="--", lw=1.3, marker="s",
                markevery=marks, ms=3.5, label="Global bound G")
        ax.set_ylim(-0.025 * 0.55, 0.55)
        fig, ax = axes["local_approximation"]
        ax.plot(x, rho * exact["slope"], color="#009E9E", ls="--", lw=1.3, marker="^", markevery=marks,
                ms=4, mfc="none", label=r"First order $a_U\rho$")
        ax.set_ylim(-0.025 * focus, focus)
        fig, ax = axes["clean_target_error"]
        for k, (i, n) in enumerate(zip(n_index, DISPLAY_N)):
            rms, lo, hi = v["rms"][i], v["dist_lo"][i], v["dist_hi"][i]
            ax.errorbar(v["ratio"] * rho_grid, rms, yerr=[rms - lo, hi - rms], color=purple[k], marker="o",
                        ms=3, lw=1, capsize=2, label=f"$n={n}$")
        ax.set_ylim(-0.025 * focus, focus)
        for col, name in enumerate(names[:3]):
            fig, ax = axes[name]
            letter = "abcdefgh"[4 * si + col]
            ax.set_title(f"({letter}) {setting}: {name.replace('_', ' ')}", fontsize=9)
            ax.legend(fontsize=7)
            save_panel(fig, figure_path(label, f"{letter}_{setting.lower()}_{name}"))
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        sizes = np.asarray(C["sir_n"])
        for k, (j, level) in enumerate(zip(r_index, DISPLAY_RHO)):
            mean, lo, hi = v["samp"][:, j], v["samp_lo"][:, j], v["samp_hi"][:, j]
            ax.errorbar(sizes, mean, yerr=[mean - lo, hi - mean], color=orange[k], marker="os^"[k],
                        ms=3, lw=1, capsize=2, label=f"ratio {100 * v['ratio'] * level:g}%")
        guide = np.geomspace(200, 10000, 50)
        ax.plot(guide, 1 / guide, color="black", ls="--", lw=1, label="$n^{-1}$ guide")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.8 * low, 1.25 * high)
        ax.set_xlabel("Sample size $n$")
        ax.set_ylabel("Mean squared sine error")
        letter = "abcdefgh"[4 * si + 3]
        ax.set_title(f"({letter}) {setting}: sampling rate", fontsize=9)
        ax.legend(fontsize=7)
        save_panel(fig, figure_path(label, f"{letter}_{setting.lower()}_sampling_rate"))


def simex_figure(illustrative):
    label = "sim-simex-comparison-unified"
    taus = np.asarray(C["tau"])
    columns = [0, 4, 5, 6]  # naive, linear, quadratic, cubic
    tops, bottoms, means = {}, {}, []
    for geometry in SETTINGS:
        data = study.load_cell("main", geometry)
        rep = illustrative[geometry]
        where = np.flatnonzero(data["replication"] == rep)
        if not len(where):
            raise SystemExit(f"replication {rep} of main/{geometry} is not in this run; pass "
                             f"--illustrative-replications with replications that were run")
        k = where[0]
        distances = np.sqrt(data["comparison_losses"][:, 0, columns, 0])  # known Sigma_U
        tops[geometry] = dict(rep=rep, path=np.sqrt(data["path_losses"][k, 0]),
                              clean=np.sqrt(data["clean_losses"][k, 0]), endpoints=distances[k, 1:])
        bottoms[geometry] = distances[:, 1:] - distances[:, :1]
        mean = np.nanmean(bottoms[geometry], axis=0)
        means += [dict(geometry=geometry, method=m, mean_naive_distance=np.nanmean(distances[:, 0]),
                       mean_simex_minus_naive=v, replications=len(distances)) for m, v in zip(SIMEX, mean)]
        print(f"SIMEX {geometry}: mean naive distance {np.nanmean(distances[:, 0]):.4f}; mean SIMEX-minus-naive "
              + ", ".join(f"{m} {v:+.4f}" for m, v in zip(SIMEX, mean)))
    pd.DataFrame(means).to_csv(figure_path(label, "cd_means").with_suffix(".csv"), index=False)
    top_max = 1.13 * max(np.nanmax(np.r_[t["path"], t["clean"], t["endpoints"]]) for t in tops.values())
    values = np.concatenate([b[np.isfinite(b)] for b in bottoms.values()])
    spread = values.max() - values.min()
    bottom_lim = (values.min() - 0.1 * spread, values.max() + 0.18 * spread)
    for col, (geometry, setting) in enumerate(SETTINGS.items()):
        t = tops[geometry]
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        ax.axvspan(-1.1, 0, color="#F1F1F1", zorder=0)
        ax.axvline(0, color="0.65", lw=0.8)
        ax.scatter(taus[1:], t["path"][1:], color="#222222", s=18, zorder=5, label="SIMEX grid")
        ax.scatter([0], [t["path"][0]], facecolor="white", edgecolor="#222222", s=50, lw=1.5, zorder=6,
                   label="Naive SIR")
        ax.scatter([-1], [t["clean"]], marker="D", facecolor="white", edgecolor="#555555", s=40, lw=1.2,
                   zorder=6, label="Clean-data SIR")
        for i, (method, marker) in enumerate(zip(SIMEX, "os^")):
            offset = ScaledTranslation(ENDPOINT_OFFSETS_POINTS[i] / 72, 0, fig.dpi_scale_trans)
            ax.scatter([-1], [t["endpoints"][i]], color=METHOD_COLORS[method], marker=marker, s=30,
                       zorder=9 - i, transform=ax.transData + offset, label=NAMES[method])
        sigma_x, sigma_u = study.covariance_pair("main", geometry)
        base = np.trace(sigma_u) / np.trace(sigma_x)
        ticks = np.r_[-1.0, taus]
        labels = [f"{100 * (1 + tau) * base:g}%" for tau in ticks]
        labels[0] += "\n" + r"($\tau=-1$)"
        labels[1] += "\n" + r"($\tau=0$)"
        ax.set_xticks(ticks, labels, fontsize=7)
        ax.set_xlim(-1.1, 1.57)
        ax.set_ylim(0, top_max)
        ax.set_xlabel("Measurement-error-to-signal variance ratio")
        ax.set_ylabel("Sine distance to the clean target")
        ax.set_title(f"({'ab'[col]}) {setting}, replication {t['rep']}", fontsize=9)
        ax.legend(fontsize=6.5, loc="lower right", ncol=2)
        save_panel(fig, figure_path(label, f"{'ab'[col]}_{setting.lower()}_path"))

        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        diff = bottoms[geometry]
        box = ax.boxplot([d[np.isfinite(d)] for d in diff.T], positions=[1, 2, 3], widths=0.47,
                         patch_artist=True, medianprops=dict(color="#222222", lw=1.2),
                         flierprops=dict(marker=".", ms=3, markeredgecolor="0.5", alpha=0.6))
        for i, (method, patch) in enumerate(zip(SIMEX, box["boxes"])):
            patch.set(facecolor=METHOD_COLORS[method], alpha=0.25, edgecolor=METHOD_COLORS[method])
            ax.scatter(i + 1, np.nanmean(diff[:, i]), marker="D", color=METHOD_COLORS[method],
                       edgecolor="white", s=30, zorder=5)
        ax.axhline(0, color="0.4", lw=1, ls="--")
        ax.set_xticks([1, 2, 3], ["Linear", "Quadratic", "Cubic"])
        ax.set_ylim(bottom_lim)
        ax.set_ylabel("SIMEX minus naive sine distance")
        ax.set_title(f"({'cd'[col]}) {setting}, {len(diff)} replications", fontsize=9)
        save_panel(fig, figure_path(label, f"{'cd'[col]}_{setting.lower()}_paired_differences"))


def additional_sir_figure():
    label = "additional-sir"
    table = pd.read_csv(study.output_dir("simulations", "summaries") / "sir_summary.csv")
    sizes = C["sir_n"]
    for index, model in enumerate(["linear", "symmetric", "folded", "partial2", "full2", "full3"]):
        cell = table[(table.model == model) & (table.geometry == "strong_rotation")]
        fig, ax = plt.subplots(figsize=(3.6, 2.9))
        curves = [(1.0, "full", "Naive SIR", METHOD_COLORS["naive"], "-", "o"),
                  (0.0, "full", "Clean-data SIR", "0.55", "--", "s")]
        if model == "partial2":
            curves += [(1.0, "identifiable", "Naive: identifiable", "#009E73", "--", "o"),
                       (1.0, "unidentified", "Naive: unidentified", "#CC79A7", ":", "o")]
        for rho, component, name, color, line, marker in curves:
            rows = cell[(cell.rho == rho) & (cell.loss_component == component)].set_index("n").loc[sizes]
            ax.errorbar(sizes, rows["mean"], yerr=rows["mcse"], color=color, ls=line, marker=marker,
                        ms=3, lw=1.1, capsize=2, label=name)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Sample size $n$")
        ax.set_ylabel("Mean squared loss")
        ax.set_title(f"({'abcdef'[index]}) {MODEL_NAMES[model]}", fontsize=9)
        ax.legend(fontsize=7)
        save_panel(fig, figure_path(label, f"{'abcdef'[index]}_{model}"))


def calibration_figure():
    label = "additional-calibration-comparison"
    table = pd.read_csv(study.output_dir("simulations", "summaries") / "covariance_differences.csv")
    methods = ["adjusted", "plugin", "linear", "quadratic", "cubic"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for i, method in enumerate(methods):
        row = table[(table.model == "main") & (table.geometry == "strong_rotation")
                    & (table.covariance_input == "m250") & (table.method == method)].iloc[0]
        if row.successful < row.attempted:
            print(f"WARNING: calibration {method}: {row.successful}/{row.attempted} defined pairs")
        ax.errorbar(1000 * row["mean"], i, xerr=1000 * row["mcse"], fmt="o", color=METHOD_COLORS[method],
                    ms=5, capsize=3, lw=1.4)
    ax.set_yticks(range(len(methods)), [NAMES[m] for m in methods])
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.axvline(0, color="0.4", ls="--", lw=0.8)
    ax.set_xlabel(r"Estimated minus known covariance loss ($\times 10^3$)")
    save_panel(fig, figure_path(label))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--illustrative-replications", type=int, nargs=2, default=[99, 0],
                        metavar=("ROTATION", "INVARIANCE"))
    args = parser.parse_args()
    sir_figure()
    simex_figure(dict(zip(SETTINGS, args.illustrative_replications)))
    additional_sir_figure()
    calibration_figure()


if __name__ == "__main__":
    main()

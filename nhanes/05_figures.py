"""Draw the NHANES wrist-accelerometry figure panels, one PNG per sub-panel.

Goal
    Regenerate the panels of ``fig:wrist-age-correction`` (a-c),
    ``fig:wrist-age-interpretation`` (a-d), and ``fig:wrist-error-covariance``
    from the saved fits, in a plain common style without the manuscript layout.

Major steps
    correction (a)      sine distance of naive SIR and SIMEXSIR (tau_k = 1/k - 1)
                        to the k-window references, k = 2, 3, 6.
    correction (b)      naive and SIMEXSIR (tau = -5/6) coefficients minus the
                        six-window reference coefficients.
    correction (c)      naive and SIMEXSIR (tau = -5/6) scores against the
                        six-window reference scores, with the identity line,
                        OLS lines, RMSE, and slope.
    interpretation (a)  partial R^2 of the seven non-baseline age regressions.
    interpretation (b)  SIMEXSIR (tau = -1) score histogram colored by K-means
                        group, with dashed group boundaries.
    interpretation (c)  six-window mean predictors divided by their SD, rows
                        ordered by group and by Ward clustering within group.
    interpretation (d)  within-group age density histograms, two-year bins,
                        shared vertical scale, heights proportional to group size.
    error covariance    lower triangle of the estimated Sigma_U.

Command (from the repository root)
    python nhanes/05_figures.py

Defaults
    Reads ``outputs/nhanes/intermediate``; writes
    ``outputs/nhanes/fig_<label>_<panel>.png``.

Cost (measured on a laptop, December 2026)
    About 1.5 s; peak memory 170 MB; disk 0.5 MB.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from repro.plotting import METHOD_COLORS, plt, save_panel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist  # noqa: E402

NAIVE, SIMEX = METHOD_COLORS["naive"], METHOD_COLORS["quadratic"]
GROUP_COLORS = ["#4477AA", "#44AA99", "#DDCC77", "#CC6677"]
MODEL_LABELS = {"Full-predictor OLS": "OLS on eight predictors",
                "SIMEXSIR-score OLS": "OLS on SIMEXSIR score",
                "Naive-score OLS": "OLS on naive SIR score",
                "Plug-in-score OLS": "OLS on plug-in SIR score",
                "Adjusted-surrogate-score OLS": "OLS on adj.-surrogate SIR score",
                "SIMEXSIR-score spline": "Spline on SIMEXSIR score",
                "Full-predictor spline": "Additive spline on eight predictors"}


def correction_panels(out, a, data):
    comparison = pd.read_csv(data / "reference_comparison.csv")
    distance = comparison.pivot(index="k", columns="method", values="sine_distance")
    fig, ax = plt.subplots(figsize=(4.2, 1.9))
    for i, (k, row) in enumerate(distance.iterrows()):
        ax.annotate("", (row.simex, i), (row.naive, i),
                    arrowprops=dict(arrowstyle="-|>", color=".6", shrinkA=5, shrinkB=5))
        ax.scatter(row.naive, i, s=30, facecolors="white", edgecolors=NAIVE, zorder=3,
                   label="Naive SIR" if i == 0 else None)
        ax.scatter(row.simex, i, s=30, color=SIMEX, zorder=3,
                   label="Quadratic SIMEXSIR" if i == 0 else None)
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set(yticks=range(len(distance)), yticklabels=[f"k = {k}" for k in distance.index],
           ylim=(len(distance) - .5, -.5), xlim=(-.015, .6),
           xlabel="Sine distance to k-window reference direction")
    ax.legend(loc="upper right", fontsize=7)
    save_panel(fig, out / "fig_wrist-age-correction_a.png")

    coef = pd.read_csv(data / "coefficients_k6.csv")
    naive, simex = coef.naive - coef.reference, coef.simex - coef.reference
    y = np.arange(len(coef))
    limit = 1.12 * max(np.abs(naive).max(), np.abs(simex).max())
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.axvline(0, color="black", ls="--", lw=1)
    for i in y:
        ax.plot([naive[i], simex[i]], [i - .1, i + .1], color=".7", lw=.8)
    ax.scatter(naive, y - .1, s=28, facecolors="white", edgecolors=NAIVE, zorder=3, label="Naive SIR")
    ax.scatter(simex, y + .1, s=28, color=SIMEX, zorder=3, label=r"SIMEXSIR ($\tau=-5/6$)")
    ax.set(yticks=y, yticklabels=wrist.LABELS, ylim=(len(coef) - .5, -.5), xlim=(-limit, limit),
           xlabel="Coefficient minus reference coefficient (k = 6)")
    ax.legend(loc="upper right", fontsize=7)
    save_panel(fig, out / "fig_wrist-age-correction_b.png")

    metrics = pd.read_csv(data / "score_agreement_k6.csv").set_index("method")
    reference = a["reference_score"]
    comparison_scores = {"naive": a["W_mean"] @ a["directions"][:, 0], "simex": a["W_mean"] @ a["simex_k6"]}
    values = np.concatenate([reference, *comparison_scores.values()])
    limits = (values.min() - .3, values.max() + .3)
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.plot(limits, limits, color="black", ls="--", lw=1)
    for (method, color, label), y_text in zip((("naive", NAIVE, "Naive SIR"),
                                               ("simex", SIMEX, "SIMEXSIR")), (.14, .06)):
        row = metrics.loc[method]
        ax.scatter(reference, comparison_scores[method], s=1, color=color, alpha=.2, lw=0)
        x = np.array([reference.min(), reference.max()])
        ax.plot(x, row.intercept + row.slope * x, color=color, ls="--", lw=1)
        ax.text(.97, y_text, f"{label}: RMSE = {row.rmse:.3f}, slope = {row.slope:.3f}",
                transform=ax.transAxes, ha="right", color=color, fontsize=7)
    ax.set(xlim=limits, ylim=limits, xlabel="Six-window reference score",
           ylabel=r"SIR score (naive; SIMEXSIR at $\tau=-5/6$)")
    ax.set_aspect("equal")
    save_panel(fig, out / "fig_wrist-age-correction_c.png")


def interpretation_panels(out, a, data):
    regression = pd.read_csv(data / "regression_summary.csv").set_index("model")
    shown = regression.loc[list(MODEL_LABELS)]
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    positions = np.arange(len(shown))
    ax.barh(positions, shown.partial_r2, color=".55", height=.55)
    for i, value in enumerate(shown.partial_r2):
        ax.text(value + .005, i, f"{value:.3f}", va="center", fontsize=7)
    ax.set(yticks=positions, yticklabels=list(MODEL_LABELS.values()), ylim=(len(shown) - .5, -.5),
           xlim=(0, .36), xlabel=r"Partial $R^2$ for age")
    save_panel(fig, out / "fig_wrist-age-interpretation_a.png")

    score = a["scores"][:, list(a["methods"]).index("simex")]
    cuts, groups, n = a["cuts"], a["groups"], len(score)
    bins = np.unique(np.r_[np.linspace(score.min(), score.max(), 81), cuts])
    counts, _ = np.histogram(score, bins=bins)
    assert counts.sum() == n
    bin_groups = np.searchsorted(cuts, (bins[:-1] + bins[1:]) / 2)
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.bar(bins[:-1], counts, width=np.diff(bins), align="edge",
           color=np.array(GROUP_COLORS)[bin_groups], edgecolor="white", linewidth=.2)
    for cut in cuts:
        ax.axvline(cut, color="black", ls="--", lw=1)
    ax.set(xlabel=r"SIMEXSIR score ($\tau=-1$)", ylabel="Participants")
    save_panel(fig, out / "fig_wrist-age-interpretation_b.png")

    order = a["row_order"]
    ordered = groups[order]
    boundaries = np.flatnonzero(np.diff(ordered)) + .5
    fig, ((color_ax, blank), (ax, strip)) = plt.subplots(
        2, 2, figsize=(4.8, 5.0),
        gridspec_kw={"width_ratios": [30, 1], "height_ratios": [1, 40], "wspace": .03, "hspace": .08})
    blank.axis("off")
    image = ax.imshow((a["W_mean"] / a["predictor_sd"])[order], aspect="auto", interpolation="none",
                      cmap="RdBu_r", vmin=-3, vmax=3)
    ax.set(xticks=range(len(wrist.LABELS)), yticks=[], ylabel="Participants")
    ax.set_xticklabels(wrist.LABELS, rotation=40, ha="right")
    strip.imshow(ordered[:, None], aspect="auto", interpolation="none",
                 cmap=plt.matplotlib.colors.ListedColormap(GROUP_COLORS), vmin=.5, vmax=4.5)
    strip.set(xticks=[], yticks=[np.flatnonzero(ordered == g).mean() for g in range(1, 5)],
              yticklabels=[f"C{g}\nn = {(groups == g).sum():,}" for g in range(1, 5)])
    strip.yaxis.tick_right()
    strip.tick_params(length=0)
    for boundary in boundaries:
        ax.axhline(boundary, color="black", lw=1.5)
        strip.axhline(boundary, color="black", lw=1.5)
    fig.colorbar(image, cax=color_ax, orientation="horizontal", extend="both", ticks=[-3, 0, 3])
    color_ax.xaxis.set_ticks_position("top")
    color_ax.set_title("Predictor / SD across participant means", fontsize=8)
    fig.savefig(out / "fig_wrist-age-interpretation_c.png", format="png", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'fig_wrist-age-interpretation_c.png'}")

    age, sizes = a["age"], np.bincount(groups)[1:]
    age_bins = np.arange(20, 81, 2)
    densities = [np.histogram(age[groups == g], bins=age_bins, density=True)[0] for g in range(1, 5)]
    top = 1.2 * max(d.max() for d in densities)
    fig, axes = plt.subplots(4, 1, figsize=(3.6, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": sizes, "hspace": 0})
    for g, (axis, density) in enumerate(zip(axes, densities), start=1):
        axis.bar(age_bins[:-1], density, width=2, align="edge", color=GROUP_COLORS[g - 1],
                 edgecolor="white", lw=.3)
        axis.set(xlim=(20, 80), ylim=(0, top), yticks=[])
        axis.text(1.02, .5, f"C{g}\nn = {sizes[g - 1]:,}", transform=axis.transAxes, va="center",
                  fontsize=7)
    axes[-1].set(xticks=[20, 40, 60, 80], xlabel="Chronological age (years)")
    axes[0].set_title("Within-group density (shared scale)", fontsize=8)
    save_panel(fig, out / "fig_wrist-age-interpretation_d.png")


def covariance_panel(out, a):
    covariance = a["error_covariance"]
    p = len(covariance)
    limit = np.abs(covariance).max()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(np.ma.array(covariance, mask=np.triu(np.ones((p, p), bool), k=1)),
              cmap="RdBu_r", vmin=-limit, vmax=limit)
    for i in range(p):
        for j in range(i + 1):
            ax.text(j, i, f"{covariance[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(covariance[i, j]) > .6 * limit else "black")
    ax.set(xticks=range(p), yticks=range(p), yticklabels=wrist.LABELS,
           title="Estimated single-window error covariance")
    ax.set_xticklabels(wrist.LABELS, rotation=45, ha="right")
    save_panel(fig, out / "fig_wrist-error-covariance.png")


def main():
    data, out = wrist.intermediate_dir(), wrist.final_dir()
    a = dict(np.load(data / "interpretation.npz"))
    correction_panels(out, a, data)
    interpretation_panels(out, a, data)
    covariance_panel(out, a)


if __name__ == "__main__":
    main()

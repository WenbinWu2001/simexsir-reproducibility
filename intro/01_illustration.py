"""Introduction illustration: measurement error can rotate or preserve the SIR subspace.

Goal: regenerate the six sub-panels of Figure ``fig:introduction-sir-illustration``.
Steps:
  1. Draw n=500 clean predictors X ~ N_2(0, I), responses Y = g(beta'X) + eps with
     beta = (1, 0.5)/sqrt(1.25), g(t) = t + 0.2 t^3, eps ~ N(0, 0.2^2), and one
     shared standard Gaussian error draw scaled to Sigma_rot = diag(0.55, 0.05)
     and Sigma_inv = 0.3 I (seed 20260603).
  2. Compute population SIR directions (Sigma_X + Sigma_U)^{-1} Sigma_X beta.
  3. Define five response quintiles from the 500 responses and average clean
     predictors within them in an independent reference sample of 10^6 draws
     (seed 20260604); weight the means by the inverse predictor covariance.
  4. Save the top row (responses against population SIR scores) and the bottom
     row (weighted slice means and subspaces) for each setting as PNG files.
Command (from the repository root): python intro/01_illustration.py
Outputs: outputs/intro/fig_introduction-sir-illustration_{a,b,c}_{top,bottom}.png
and outputs/intro/population_directions.csv.
Measured on a laptop: about 2 s, under 200 MB of memory, under 1 MB of disk.
No estimator is fitted; the figure shows population quantities.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm

from repro.paths import output_dir
from repro.plotting import save_panel

N, SEED, REFERENCE_N, REFERENCE_SEED = 500, 20260603, 1_000_000, 20260604
BETA = np.array([1.0, 0.5]) / np.sqrt(1.25)
SIGMA_X = np.eye(2)
SIGMA_U = {"a": np.zeros((2, 2)), "b": np.diag([0.55, 0.05]), "c": 0.3 * np.eye(2)}
TITLES = {"a": "No measurement error", "b": "Error rotating the subspace",
          "c": "Error preserving the subspace"}
CUBIC, NOISE_SD = 0.2, 0.2


def g(t):
    return t + CUBIC * t**3


def generate():
    """Clean predictors, responses, and the three predictor sets with paired errors."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    x = rng.standard_normal((N, 2))
    eps = rng.normal(0.0, NOISE_SD, N)
    z = rng.standard_normal((N, 2))
    y = g(x @ BETA) + eps
    predictors = {k: x + z * np.sqrt(np.diag(cov)) for k, cov in SIGMA_U.items()}
    return y, predictors


def population_directions():
    """Unit population SIR directions in each setting, oriented toward beta."""
    out = {}
    for k, cov in SIGMA_U.items():
        b = np.linalg.solve(SIGMA_X + cov, SIGMA_X @ BETA)
        b /= np.linalg.norm(b)
        out[k] = b if b @ BETA >= 0 else -b
    return out


def reference_slice_means(edges):
    """Clean predictor means within fixed response intervals, from a large sample."""
    rng = np.random.default_rng(REFERENCE_SEED)
    x = rng.multivariate_normal(np.zeros(2), SIGMA_X, REFERENCE_N)
    y = g(x @ BETA) + rng.normal(0, NOISE_SD, REFERENCE_N)
    groups = np.searchsorted(edges[1:-1], y, side="right")
    return np.array([x[groups == h].mean(axis=0) for h in range(len(edges) - 1)])


def main():
    out = output_dir("intro")
    y, predictors = generate()
    directions = population_directions()
    # Known answers from the appendix: beta_rot = (42, 31)/sqrt(2725), beta_inv = beta.
    np.testing.assert_allclose(directions["b"], np.array([42, 31]) / np.sqrt(2725), atol=1e-14)
    np.testing.assert_allclose(directions["c"], BETA, atol=1e-14)
    edges = np.r_[-np.inf, np.quantile(y, np.arange(1, 5) / 5), np.inf]
    quintile = np.searchsorted(edges[1:-1], y, side="right")
    raw = reference_slice_means(edges)
    weighted = {k: np.linalg.solve(SIGMA_X + cov, raw.T).T for k, cov in SIGMA_U.items()}

    cmap, norm = plt.get_cmap("cividis_r", 5), BoundaryNorm(np.arange(6), 5)
    colors = cmap(np.arange(5))
    scores = {k: predictors[k] @ directions[k] for k in SIGMA_U}
    score_lim = float(np.ceil(1.05 * max(np.abs(s).max() for s in scores.values())))
    center_lim = float(np.ceil(1.15 * max(np.abs(w).max() for w in weighted.values()) * 4) / 4)
    response_lim = float(np.ceil(1.08 * np.abs(y).max()))
    curve = np.linspace(-score_lim, score_lim, 401)
    for k in SIGMA_U:
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        ax.scatter(scores[k], y, c=quintile + 0.5, cmap=cmap, norm=norm, s=10, edgecolors="none")
        ax.plot(curve, g(curve), color="#888888", lw=1.5, label="clean response function")
        ax.set(xlim=(-score_lim, score_lim), ylim=(-response_lim, response_lim), xlabel="population SIR score", ylabel="Y",
               title=TITLES[k])
        save_panel(fig, out / f"fig_introduction-sir-illustration_{k}_top.png")

        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        ax.axline((0, 0), directions["a"], color="#292929", lw=1.8, label="clean SIR subspace")
        ax.axline((0, 0), directions[k], color="#D55E00", lw=1.3, ls="--",
                  label="population SIR subspace")
        if k != "a":
            ax.scatter(*weighted["a"].T, facecolors="white", edgecolors=colors, s=60, lw=1.4,
                       label="clean weighted slice means")
        ax.scatter(*weighted[k].T, c=colors, s=40, edgecolors="#444444", lw=0.4,
                   label="weighted slice means")
        ax.set(xlim=(-center_lim, center_lim), ylim=(-center_lim, center_lim), aspect="equal",
               xlabel="coordinate 1", ylabel="coordinate 2", title=TITLES[k])
        ax.legend(fontsize=6, loc="upper left")
        save_panel(fig, out / f"fig_introduction-sir-illustration_{k}_bottom.png")

    table = pd.DataFrame([{"setting": TITLES[k], "direction_1": d[0], "direction_2": d[1],
                           "angle_to_beta_degrees": np.degrees(np.arccos(min(1.0, d @ BETA))),
                           "error_to_signal_trace_ratio": np.trace(SIGMA_U[k]) / np.trace(SIGMA_X)}
                          for k, d in directions.items()])
    table.to_csv(out / "population_directions.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

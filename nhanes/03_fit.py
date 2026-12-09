"""Fit naive SIR, k-window references, per-window SIMEXSIR, and the direct corrections.

Goal
    Estimate the one-dimensional age-associated SIR direction at every
    measurement level of the NHANES wrist application.

Major steps
    1. Slice the age residual ``y`` into ten quantile slices
       (``simexsir.slice_labels``); the slices are shared by every fit.
    2. References: for k = 1, 2, 3, 6, fit SIR to the k-window mean of every
       subset of the six windows, average the C(6, k) projectors, and take the
       leading eigenvector. k = 1 is the naive direction.
    3. Error covariance: ``simexsir.error_covariance_from_replicates`` on the
       (n, 6, 8) array, denominator n(6 - 1).
    4. SIMEXSIR, separately for each window j: ``simexsir.simulation_path``
       on tau = 0, 0.5, 1, 1.5, 2 with 100 Gaussian pseudo-error draws reused
       across the grid, seeded by child j of ``SeedSequence([20261031, 1])``.
       Each path is computed once and extrapolated quadratically
       (``simexsir.extrapolate_projectors``) to tau = -1/2, -2/3, -5/6, -1.
       At each endpoint the six window directions are combined by averaging
       their projectors and taking the leading eigenvector.
    5. Plug-in and adjusted-surrogate SIR (``repro.comparators.comparison_fits``)
       for each window, subtracting Delta = Sigma_U (full correction) or
       Delta_k = (1 - 1/k) Sigma_U (remaining error Sigma_U / k, matching the
       k-window reference); the six projectors are averaged the same way.

Command (from the repository root)
    python nhanes/03_fit.py

Defaults
    Reads ``outputs/nhanes/intermediate/prepared.npz``; writes ``fits.npz``
    in the same directory.

Cost (measured on a laptop, December 2026)
    About 1 s on an idle machine (6 windows x 100 draws x 5 grid points);
    peak memory 90 MB; disk 25 kB.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import simexsir as sx

from repro.comparators import comparison_fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist  # noqa: E402
from wrist import leading_direction  # noqa: E402


def averaged_direction(projectors):
    """Average rank-one projectors and return the mean and its leading direction."""
    mean = np.mean(projectors, axis=0)
    return mean, leading_direction(mean)


def direct_corrections(moments, delta):
    """Plug-in and adjusted-surrogate directions from six windows, subtracting ``delta``."""
    projectors = {"plugin": [], "adjusted": []}
    min_eigenvalues = []
    for covariance, inverse_mean in moments:
        fits = comparison_fits(covariance, inverse_mean, delta, wrist.DIMENSION)
        for method in projectors:
            if fits[method]["status"] != "ok":
                raise RuntimeError(f"{method} fit undefined: {fits[method]['reason']}")
            projectors[method].append(fits[method]["projector"])
        min_eigenvalues.append(fits["clean_covariance_min_eigenvalue"])
    return ({m: averaged_direction(p)[1] for m, p in projectors.items()},
            np.array(min_eigenvalues), fits)


def main():
    data = wrist.intermediate_dir()
    with np.load(data / "prepared.npz") as saved:
        W, y = saved["W"], saved["y"]
    n, k_windows, p = W.shape
    slices = sx.slice_labels(y, wrist.SLICES)
    counts = np.bincount(slices, minlength=wrist.SLICES)
    assert (counts > 0).all()
    print(f"slice sizes: {counts.tolist()}")

    # References at k = 1 (naive), 2, 3, 6 windows averaged.
    levels = (1,) + wrist.REFERENCE_WINDOWS
    reference_projectors, reference_directions = [], []
    for k in levels:
        projectors = []
        for subset in combinations(range(k_windows), k):
            basis = sx.sir(W[:, list(subset)].mean(axis=1), slices, wrist.DIMENSION)
            projectors.append(basis @ basis.T)
        mean, direction = averaged_direction(projectors)
        reference_projectors.append(mean)
        reference_directions.append(direction)
        print(f"k = {k}: {len(projectors)} subset fits")

    error_covariance = sx.error_covariance_from_replicates(W)
    observed_covariance = np.mean([np.cov(W[:, j], rowvar=False) for j in range(k_windows)], axis=0)
    variance_ratio = np.trace(error_covariance) / np.trace(observed_covariance)
    print(f"tr(Sigma_U) / tr(Sigma_W) = {variance_ratio:.4f} (manuscript: 0.5272); "
          f"added variance on the grid: {np.round(100 * variance_ratio * wrist.TAUS).tolist()} %")

    # Per-window SIMEXSIR: one path per window, four endpoints from each path.
    streams = np.random.SeedSequence(wrist.SEED).spawn(k_windows)
    paths = np.stack([
        sx.simulation_path(W[:, j], slices, wrist.DIMENSION, error_covariance, wrist.TAUS,
                           n_replicates=wrist.DRAWS, random_state=streams[j])
        for j in range(k_windows)])
    window_endpoint_directions = np.zeros((k_windows, len(wrist.TARGET_TAUS), p))
    for j in range(k_windows):
        for t, target in enumerate(wrist.TARGET_TAUS):
            fit = sx.extrapolate_projectors(wrist.TAUS, paths[j], wrist.DEGREE, wrist.DIMENSION, target)
            window_endpoint_directions[j, t] = fit.basis[:, 0]
    endpoint_mean_projectors = np.einsum("jta,jtb->tab", window_endpoint_directions,
                                         window_endpoint_directions) / k_windows
    simex_directions = np.array([leading_direction(m) for m in endpoint_mean_projectors])
    # The tau = 0 point of each path is that window's observed SIR projector.
    np.testing.assert_allclose(paths[:, 0].mean(axis=0), reference_projectors[0], atol=1e-12)

    # Direct corrections: full (Delta = Sigma_U) and matched to each k-window reference.
    moments = [sx.sir_moments(W[:, j], slices) for j in range(k_windows)]
    full, full_min_eig, _ = direct_corrections(moments, error_covariance)
    partial = {k: direct_corrections(moments, (1 - 1 / k) * error_covariance)[:2]
               for k in wrist.REFERENCE_WINDOWS}
    print(f"smallest eigenvalue of S_j - Sigma_U over windows: {full_min_eig.min():.4f} (> 0)")

    np.savez_compressed(
        data / "fits.npz", slices=slices, window_counts=np.array(levels),
        reference_projectors=np.array(reference_projectors),
        reference_directions=np.array(reference_directions),
        error_covariance=error_covariance, observed_covariance=observed_covariance,
        variance_ratio=variance_ratio, taus=wrist.TAUS, target_taus=wrist.TARGET_TAUS,
        window_projector_paths=paths, window_endpoint_directions=window_endpoint_directions,
        endpoint_mean_projectors=endpoint_mean_projectors, simex_directions=simex_directions,
        plugin_full=full["plugin"], adjusted_full=full["adjusted"], full_min_eigenvalues=full_min_eig,
        plugin_partial=np.array([partial[k][0]["plugin"] for k in wrist.REFERENCE_WINDOWS]),
        adjusted_partial=np.array([partial[k][0]["adjusted"] for k in wrist.REFERENCE_WINDOWS]),
        partial_min_eigenvalues=np.array([partial[k][1] for k in wrist.REFERENCE_WINDOWS]))
    print(f"wrote {data / 'fits.npz'}")


if __name__ == "__main__":
    main()

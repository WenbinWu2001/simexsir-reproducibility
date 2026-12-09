"""Joint SIR gene ranking of the three seqFISH embryos, naive and SIMEXSIR-corrected.

Goal
    Fit one SIR with spatial tiles as slices to the three filtered embryos,
    correct it by SIMEXSIR (Algorithm ``alg:simex-method-correction``) with
    quadratic and cubic extrapolation, and rank the 213 genes by their
    importance, the diagonal of the fitted rank-``d`` projector.

Major steps
    1. Pool the embryos. The size factor ``s`` of a cell is its total count
       over the 213 genes divided by the mean total count over all 54,290
       cells; the predictors are ``W = C/s``, so every cell's normalized
       counts sum to the same constant.
    2. Center each gene within each embryo and divide it by the standard
       deviation of the centered values over all cells. The standardized
       predictors are orthogonal to the closure direction ``sd`` (the gene
       standard deviations), so the fit works in the 212-dimensional frame
       of coordinates orthogonal to it; projectors are mapped back to the
       213 gene coordinates for the importance.
    3. Slices: within each embryo, cut each spatial coordinate into 16
       quantile intervals; the 703 occupied tiles are the slices.
    4. Naive SIR: ``simexsir.sir_moments`` and ``simexsir.sir_from_moments``
       on the frame coordinates and tile labels, ``d = 5``.
    5. Error covariance: diagonal, with entry ``mean(C/s**2)/sd**2`` per gene
       in the standardized coordinates; this entry is the error-to-observed
       variance ratio ``r_g``.
    6. SIMEX path on the grid tau in {0, 0.5, 1, 2, 3} with R = 100
       replicates: replicate ``r`` draws one Gaussian pseudo-error matrix
       ``U_r`` gene by gene with the diagonal error covariance and reuses
       it at every grid point, ``W + sqrt(tau) U_r``. Each pseudo-sample is
       centered within each embryo, as the observed data are, and fitted
       with the same package functions; the projectors are averaged over
       the replicates, and the observed fit stands at tau = 0.
    7. ``simexsir.extrapolate_projectors``: entrywise polynomial fit of
       degree 2 and 3, evaluation at tau = -1, and the nearest rank-5
       projector.
    8. Rank the genes (1 = largest importance; ties share the average rank).

    A known-answer check runs first: with one embryo, where centering within
    the embryo equals the overall centering of the package, the path of step
    6 with the package's own draws must equal ``simexsir.simulation_path``
    to rounding error. The two differ for pooled embryos only in that the
    package centers pseudo-errors over all cells, while this script keeps
    the within-embryo centering of the observed data.

Command (from the repository root)
    python st/05_fit.py

Defaults
    Reads ``data/lohoff_seqfish/processed/filtered/``; ``d = 5``, 16 tiles
    per axis, grid {0, 0.5, 1, 2, 3}, R = 100, degrees 2 and 3, endpoint -1,
    seed sequence (20261123, 0, 8, 2, 1) of ``numpy.random.default_rng``
    (the stream of the analysis behind the manuscript). Writes ``outputs/st/genes.csv``,
    ``outputs/st/fit.json``, and ``outputs/st/mean_projectors.npz``,
    overwriting them. ``--replicates`` reduces R for a smoke test.

Cost (measured on a laptop, single-threaded BLAS, 2026-12-09)
    2 min (117 s), 1.1 GB peak memory, 2 MB of disk.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Single-threaded BLAS unless the caller sets otherwise: the matrices here are small (212 x 212 and
# 54,290 x 212), and multi-threaded OpenBLAS was many times slower on them on the test machine.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from simexsir import extrapolate_projectors, matrix_square_root, simulation_path, sir_from_moments, sir_moments  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos as eb  # noqa: E402
from repro.paths import output_dir  # noqa: E402


def pool(parts):
    """Stack the embryos with pooled size factors; returns counts, size factors, embryo index, tile labels."""
    counts = np.vstack([part["counts"] for part in parts])
    group = np.repeat(np.arange(len(parts)), [len(part["cell"]) for part in parts])
    if eb.OUTSIDE in parts[0]["genes"]:
        raise ValueError("Xist must not be among the genes")
    library = counts.sum(axis=1)
    labels, offset, tiles = [], 0, []
    for part in parts:  # tiles are cut within each embryo and numbered consecutively
        own = eb.tile_labels(part["xy"], eb.TILES)
        labels.append(own + offset)
        tiles.append(int(own.max() + 1))
        offset += tiles[-1]
    return dict(counts=counts, size=library / library.mean(), group=group, labels=np.concatenate(labels),
                tiles=tiles, genes=parts[0]["genes"])


def centre_within(values, group):
    """Subtract the mean of each embryo from its cells."""
    means = np.vstack([values[group == g].mean(axis=0) for g in range(group.max() + 1)])
    return values - means[group]


def frame_basis(sd):
    """Orthonormal basis (p, p-1) of the standardized coordinates orthogonal to the closure direction ``sd``."""
    return np.linalg.qr(np.column_stack([sd, np.eye(len(sd))]))[0][:, 1:]


def mean_projectors(x, labels, group, dimension, draw, taus, replicates):
    """Unretracted mean SIR projectors along the SIMEX grid, in the coordinates of ``x``.

    ``draw()`` returns one pseudo-error matrix (n, q), reused at every
    positive grid point of its replicate. Each pseudo-sample
    ``x + sqrt(tau) U`` is centered within each embryo of ``group``
    (``x`` already is) and fitted by the package. The first grid point,
    tau = 0, holds the projector of the observed fit.
    """
    taus = np.asarray(taus, dtype=float)
    naive = sir_from_moments(*sir_moments(x, labels), dimension)[0]
    means = np.zeros((len(taus), x.shape[1], x.shape[1]))
    means[0] = naive @ naive.T
    for _ in range(replicates):
        error = centre_within(draw(), group)
        for step, tau in enumerate(taus[1:], start=1):
            basis = sir_from_moments(*sir_moments(x + np.sqrt(tau) * error, labels), dimension)[0]
            means[step] += basis @ basis.T / replicates
    return means


def package_check(x, labels, group, error_covariance, dimension, taus, seed=1, replicates=2):
    """Largest absolute difference from ``simexsir.simulation_path`` on the first embryo alone."""
    rows = group == 0
    x1, labels1 = x[rows], labels[rows]
    root, rng = matrix_square_root(error_covariance), np.random.default_rng(seed)
    ours = mean_projectors(x1, labels1, np.zeros(rows.sum(), dtype=int), dimension,
                           lambda: rng.standard_normal(x1.shape) @ root, taus, replicates)
    theirs = simulation_path(x1, labels1, dimension, error_covariance, taus, replicates, random_state=seed)
    return float(np.abs(ours - theirs).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replicates", type=int, default=eb.REPLICATES, help="Monte Carlo replicates R")
    args = parser.parse_args()
    start = time.time()
    data = pool([eb.load_filtered(number) for number in eb.EMBRYOS])
    counts, size, group, labels, genes = data["counts"], data["size"], data["group"], data["labels"], data["genes"]
    n, p = counts.shape
    values = counts / size[:, None]
    total = values.sum(axis=1)
    if np.ptp(total) > 1e-8 * total.mean():
        raise ValueError("the normalized counts of the cells do not sum to a constant")
    centred = centre_within(values, group)
    sd = centred.std(axis=0, ddof=1)
    basis_frame = frame_basis(sd)
    x = centred / sd @ basis_frame                      # (n, p - 1) frame coordinates
    share = eb.poisson_variance(counts, size) / sd ** 2  # error-to-observed variance ratio r_g
    error_frame = basis_frame.T @ np.diag(share) @ basis_frame
    taus, d = np.array(eb.TAUS), eb.DIMENSION

    check = package_check(x, labels, group, error_frame, d, taus)
    print(f"known-answer check against simexsir.simulation_path: largest difference {check:.2e}", flush=True)
    if check > 1e-8:
        raise SystemExit("the SIMEX path does not reproduce the package on one embryo")

    rng = np.random.default_rng(list(eb.SEED))
    root_share = np.sqrt(share)

    def draw():
        # Gene by gene, as in the analysis behind the manuscript: independent N(0, r_g) errors in standardized
        # coordinates, then expressed in the frame.
        return (rng.standard_normal((n, p)) * root_share) @ basis_frame

    path = mean_projectors(x, labels, group, d, draw, taus, args.replicates)
    print(f"SIMEX path: {args.replicates} replicates, {time.time() - start:.0f} s", flush=True)

    naive = sir_from_moments(*sir_moments(x, labels), d)[0]
    fits, endpoints = {"naive": basis_frame @ naive}, {}
    for degree, name in zip(eb.DEGREES, ("quadratic", "cubic")):
        out = extrapolate_projectors(taus, path, degree, d, target_tau=-1.0)
        fits[name] = basis_frame @ out.basis
        endpoints[name] = dict(weights=out.weights.tolist(), eigenvalue_max=float(out.spectrum[0]),
                               eigenvalue_d=float(out.spectrum[d - 1]), eigenvalue_next=float(out.spectrum[d]),
                               eigenvalue_min=float(out.spectrum[-1]), trace=float(out.spectrum.sum()))
    table = pd.DataFrame(dict(gene=genes, mean_count=counts.mean(axis=0), poisson_share=share))
    for name, basis in fits.items():
        table[f"importance_{name}"] = (basis ** 2).sum(axis=1)
    sums = {name: float(table[f"importance_{name}"].sum()) for name in fits}
    if max(abs(value - d) for value in sums.values()) > 1e-8:
        raise ValueError(f"importance does not sum to d: {sums}")
    for name in fits:
        table[f"rank_{name}"] = eb.ranks(table[f"importance_{name}"])
    for name in ("quadratic", "cubic"):
        table[f"rank_change_{name}"] = table["rank_naive"] - table[f"rank_{name}"]

    out = output_dir("st")
    table.to_csv(out / "genes.csv", index=False, float_format="%.10g")
    np.savez_compressed(out / "mean_projectors.npz", taus=taus, genes=genes.astype(str),
                        mean_projectors=basis_frame @ path @ basis_frame.T, frame=basis_frame, sd=sd, share=share)
    report = dict(
        cells=[int(c) for c in np.bincount(group)], cells_total=int(n), genes=int(p), frame=int(basis_frame.shape[1]),
        tiles=data["tiles"], tiles_total=int(sum(data["tiles"])), dimension=d, taus=taus.tolist(),
        replicates=args.replicates, degrees=list(eb.DEGREES), target_tau=-1.0, seed=list(eb.SEED),
        ratio_min=float(share.min()), ratio_median=float(np.median(share)), ratio_max=float(share.max()),
        added_to_observed_variance=[float(t * share.sum() / p) for t in taus],
        package_check_max_difference=check, importance_sums=sums, endpoints=endpoints,
        seconds=round(time.time() - start, 1))
    (out / "fit.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{n} cells, {p} genes, frame {basis_frame.shape[1]}, {sum(data['tiles'])} tiles; wrote {out}")


if __name__ == "__main__":
    main()

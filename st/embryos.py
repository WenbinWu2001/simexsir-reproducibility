"""Shared settings and data helpers of the spatial transcriptomics pipeline.

The numbered scripts in ``st/`` import this module for the file locations,
the analysis settings of the manuscript, the cell and gene filter, the
spatial tiles, and the ranking conventions. Arrays have cells in rows and
genes in columns. Importing the module has no side effects.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import rankdata, spearmanr

from repro.paths import DATA

# File locations (data/*/raw and data/*/processed are git-ignored).
SEQFISH_RAW = DATA / "lohoff_seqfish" / "raw"
UNFILTERED = DATA / "lohoff_seqfish" / "processed" / "unfiltered"
FILTERED = DATA / "lohoff_seqfish" / "processed" / "filtered"
ATLAS_RAW = DATA / "gastrulation_atlas" / "raw"
CELLTYPE_MEANS = DATA / "gastrulation_atlas" / "processed" / "atlas_celltype_means.tsv"

# Settings of the manuscript (appendix "Spatial transcriptomics: data, preprocessing, and SIMEXSIR settings").
EMBRYOS = (1, 2, 3)
OUTSIDE = "Xist"          # left out of the library size, as in the MouseGastrulationData package
CELL_FLOOR = 30           # smallest library size of a kept cell
GENE_CAP = 0.90           # largest error-to-observed variance ratio of a kept gene, in every embryo
TILES = 16                # quantile cuts per spatial axis within each embryo
DIMENSION = 5             # SIR dimension d
TAUS = (0.0, 0.5, 1.0, 2.0, 3.0)
REPLICATES = 100          # Monte Carlo replicates R
DEGREES = (2, 3)          # quadratic (appendix) and cubic (main) extrapolation
# Seed sequence of numpy.random.default_rng; it is the random stream of the analysis behind the manuscript,
# so the pseudo-errors are the same draws as those behind the manuscript.
SEED = (20261123, 0, 8, 2, 1)
MOVED = 20                # "genes moving by at least 20 ranks"


def load_unfiltered(folder):
    """Read one embryo exported by ``02_export.R``: counts (cells, genes), coordinates, cell and gene names."""
    folder = Path(folder)
    cells, genes = pd.read_csv(folder / "cells.csv"), pd.read_csv(folder / "genes.csv")
    counts = mmread(str(folder / "counts.mtx")).toarray().astype(np.int64)
    if counts.shape != (len(cells), len(genes)) or counts.min() < 0:
        raise ValueError(f"{folder}: the count matrix does not match the cells and genes")
    return dict(counts=counts, xy=cells[["x", "y"]].to_numpy(float), cell=cells["cell"].to_numpy(str),
                genes=genes["gene"].to_numpy(str))


def save_filtered(emb, path):
    """Write one filtered embryo as a compressed npz with fixed-width strings (no pickling)."""
    np.savez_compressed(path, counts=emb["counts"].astype(np.int32), size=emb["size"], xy=emb["xy"],
                        cell=emb["cell"].astype(str), genes=emb["genes"].astype(str))


def load_filtered(number, folder=FILTERED):
    """Read filtered embryo ``number`` written by ``03_filter.py``."""
    with np.load(Path(folder) / f"embryo{number}.npz") as data:
        emb = {name: data[name] for name in data.files}
    emb["counts"] = emb["counts"].astype(np.int64)
    return emb


def library_size(counts, genes, outside=OUTSIDE):
    """Total count of each cell over the genes other than ``outside``."""
    return counts[:, np.asarray(genes) != outside].sum(axis=1)


def restrict(emb, cells=None, genes=None, outside=OUTSIDE):
    """Keep the cells and genes of two boolean masks and recompute the size factors.

    The size factor is the library size over the kept genes other than
    ``outside`` divided by its mean over the kept cells.
    """
    cells = np.ones(len(emb["cell"]), dtype=bool) if cells is None else cells
    genes = np.ones(len(emb["genes"]), dtype=bool) if genes is None else genes
    out = dict(counts=emb["counts"][cells][:, genes], genes=emb["genes"][genes], xy=emb["xy"][cells],
               cell=emb["cell"][cells])
    library = library_size(out["counts"], out["genes"], outside)
    if not len(library) or library.min() <= 0:
        raise ValueError("a kept cell has no counts in the kept genes")
    out["size"] = library / library.mean()
    return out


def poisson_variance(counts, size):
    """Unbiased Poisson error variance of ``C/s`` per gene: the mean of ``C/s**2`` over the cells."""
    return (counts / np.asarray(size, dtype=float)[:, None] ** 2).mean(axis=0)


def poisson_shares(emb):
    """Per gene, the error-to-observed variance ratio of ``C/s`` within one embryo (inf without variance)."""
    variance = (emb["counts"] / emb["size"][:, None]).var(axis=0, ddof=1)
    noise = poisson_variance(emb["counts"], emb["size"])
    return np.divide(noise, variance, out=np.full(len(noise), np.inf), where=variance > 0)


def filter_embryos(parts, cell_floor=CELL_FLOOR, gene_cap=GENE_CAP, outside=OUTSIDE):
    """Cell filter, then one gene filter common to the embryos.

    A cell is kept when its library size over the genes other than ``outside``
    is at least ``cell_floor``. A gene is kept when its error-to-observed
    variance ratio, computed on the kept cells with size factors from all
    genes other than ``outside``, is at most ``gene_cap`` in every embryo.
    The size factors are then recomputed from the kept genes (``restrict``).
    Neither rule uses coordinates. Returns the filtered embryos and the
    per-embryo ratios of all genes, shape (embryos, genes).
    """
    kept = [library_size(part["counts"], part["genes"], outside) >= cell_floor for part in parts]
    cellwise = [restrict(part, cells=keep, outside=outside) for part, keep in zip(parts, kept)]
    shares = np.array([poisson_shares(part) for part in cellwise])
    genes = (shares <= gene_cap).all(axis=0)
    return [restrict(part, genes=genes, outside=outside) for part in cellwise], shares


def rank_cut(x, slices):
    """Zero-based version of R's ``as.integer(cut(rank(x), slices))``, the tiling of the wSIR package.

    R cuts the range of the average ranks into equal-width, right-closed
    intervals after widening the two outer breaks by 0.1% of the range, so
    each interval holds about the same number of cells.
    """
    order = rankdata(x, method="average")
    low, high = order.min(), order.max()
    if high == low:
        raise ValueError("constant coordinate")
    breaks = np.linspace(low, high, slices + 1)
    breaks[0], breaks[-1] = low - (high - low) / 1000, high + (high - low) / 1000
    return np.searchsorted(breaks, order, side="left") - 1


def tile_labels(xy, slices=TILES):
    """Consecutive labels of the occupied tiles of one embryo, cutting each axis into ``slices`` quantile intervals."""
    cuts = np.column_stack([rank_cut(column, slices) for column in np.asarray(xy, dtype=float).T])
    return np.unique(cuts[:, 0] * slices + cuts[:, 1], return_inverse=True)[1]


def ranks(values):
    """Ranks with 1 for the largest value and average ranks for ties."""
    return pd.Series(np.asarray(values, dtype=float)).rank(ascending=False, method="average").to_numpy()


def spearman(x, y):
    """Spearman correlation of two vectors."""
    return float(spearmanr(x, y)[0])

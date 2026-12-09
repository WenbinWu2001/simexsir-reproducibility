"""Per-embryo spatial signal of every gene, corrected for the counting error.

Goal
    Compute the "spatial signal" that defines the rows of Table
    ``tab:st-error-signal``: the share of a gene's variance that lies between
    tiles after the error variance is removed. It is computed in each embryo
    separately, with 16 x 16 quantile tiles, and averaged over the embryos in
    ``09_tables.py``.

Major steps (per embryo, on the filtered data of ``03_filter.py``)
    1. Normalize the counts to ``W = C/s`` with the per-embryo size factors
       and standardize every gene by its standard deviation in the embryo.
    2. Cut each spatial coordinate into 16 quantile intervals and form the
       occupied tiles (238, 237, and 228 tiles).
    3. Between-tile share: ``a_g`` = the diagonal of the tile-size-weighted
       covariance of the tile means, over the variance (one after
       standardization).
    4. Error-variance ratio: ``r_g`` = mean of ``C/s**2`` over the variance of
       ``C/s``.
    5. Expected inflation of ``a_g`` by the counting error of the tile means:
       for independent mean-zero errors with per-cell variance ``v_i``
       (``C_ig/s_i**2`` in standardized units), the expected increase of the
       weighted tile-mean variance is ``(sum_h vbar_h - vbar)/n``, where
       ``vbar_h`` is the mean of ``v`` in tile ``h`` and ``vbar`` the mean
       over all cells.
    6. Debiased clean spatial share: ``(a_g - noise_g)/(1 - r_g)``.

Command (from the repository root)
    python st/04_spatial_signal.py

Defaults
    Reads ``data/lohoff_seqfish/processed/filtered/`` and writes
    ``outputs/st/spatial_signal.csv`` (one row per embryo and gene),
    overwriting it.

Cost (measured on a laptop, 2026-12-09)
    1 s, 0.46 GB peak memory, 0.1 MB of disk.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos as eb  # noqa: E402
from repro.paths import output_dir  # noqa: E402


def tile_means(values, labels):
    """Tile means (tiles, genes) and tile sizes of the rows of ``values``."""
    n = len(labels)
    indicator = sparse.csr_matrix((np.ones(n), (labels, np.arange(n))))
    sizes = np.asarray(indicator.sum(axis=1)).ravel()
    return indicator @ values / sizes[:, None], sizes


def spatial_signal(emb, slices=eb.TILES):
    """One row per gene: error-to-observed variance ratio and the between-tile shares of one embryo."""
    counts, size = emb["counts"], emb["size"]
    values = counts / size[:, None]
    sd = values.std(axis=0, ddof=1)
    z = (values - values.mean(axis=0)) / sd
    labels = eb.tile_labels(emb["xy"], slices)
    n = len(labels)
    means, sizes = tile_means(z, labels)
    spatial = (sizes / n) @ means ** 2 / z.var(axis=0, ddof=1)
    share = eb.poisson_variance(counts, size) / sd ** 2
    cell_variance = counts / size[:, None] ** 2 / sd ** 2
    variance_means, _ = tile_means(cell_variance, labels)
    noise = (variance_means.sum(axis=0) - cell_variance.mean(axis=0)) / n
    table = pd.DataFrame(dict(gene=emb["genes"], mean_count=counts.mean(axis=0), poisson_share=share,
                              spatial_share=spatial, spatial_noise=noise,
                              clean_spatial_share_debiased=(spatial - noise) / (1 - share)))
    return table, int(labels.max() + 1)


def main():
    frames = []
    for number in eb.EMBRYOS:
        table, tiles = spatial_signal(eb.load_filtered(number))
        frames.append(table.assign(embryo=number))
        print(f"embryo {number}: {tiles} occupied tiles", flush=True)
    out = output_dir("st") / "spatial_signal.csv"
    table = pd.concat(frames, ignore_index=True)
    table[["embryo"] + [name for name in table.columns if name != "embryo"]].to_csv(out, index=False,
                                                                                     float_format="%.8g")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

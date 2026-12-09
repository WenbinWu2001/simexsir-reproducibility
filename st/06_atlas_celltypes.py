"""Mean expression of the seqFISH panel genes in each cell type of the gastrulation atlas at E8.5.

Goal
    Build the table from which ``07_enrichment.py`` assigns every panel gene
    to the cell type that expresses it most: for each cell type of the
    Pijuan-Sala et al. (2019) atlas cells at embryonic day 8.5 and each of the
    213 filtered panel genes, the number of cells, the mean of
    ``log(1 + count/size factor)``, and the share of cells with a count.

Major steps
    1. Read ``meta.tab.gz`` and keep the cells of stage E8.5 that are flagged
       neither as doublets nor as stripped nuclei (16,909 cells).
    2. Read ``genes.tsv.gz`` and locate each panel gene (the genes of the
       filtered seqFISH embryos) by its symbol; every panel gene must occur
       exactly once. Prkcdbp, the seqFISH name of Cavin3, is listed under
       that name in the atlas.
    3. Stream ``raw_counts.mtx.gz`` (genes in rows, cells in columns) in
       chunks: accumulate the library size of every kept cell over all
       29,452 genes, and keep only the counts of the panel genes. Only the
       panel genes are held in memory.
    4. Drop kept cells without any count; the size factor of a cell is its
       library size over the mean library size of the remaining cells.
    5. Per cell type (the atlas column ``celltype``; cells without a label
       are ``unlabelled``): number of cells, mean of ``log(1 + C/s)``, and
       share of cells with ``C > 0``, for every panel gene.

Command (from the repository root, after ``python st/01_download.py --atlas``
and ``python st/03_filter.py``)
    python st/06_atlas_celltypes.py

Defaults
    Reads ``data/gastrulation_atlas/raw/`` and the gene list of
    ``data/lohoff_seqfish/processed/filtered/embryo1.npz``; writes
    ``data/gastrulation_atlas/processed/atlas_celltype_means.tsv`` with the
    columns ``celltype``, ``cells``, ``gene``, ``mean_log``, ``detected``,
    the format of the table ``atlas_celltype_means.tsv``;
    overwrites it. ``--raw`` and ``--out`` change the two locations and
    ``--chunk`` the number of matrix entries parsed at a time.

Cost (measured on a laptop, 2026-12-09)
    Under 4.4 minutes, the measured time of the atlas download and this
    script together; most of it is decompressing and parsing the 483,512,215
    entries of the 1.53 GB matrix. Peak memory 0.9 GB with the default chunk
    of 5,000,000 entries; under 1 MB of disk.
"""

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos as eb  # noqa: E402

STAGE = "E8.5"


def logical(column):
    """A logical metadata column read as booleans; fails on any other value."""
    flags = column.map({True: True, False: False, "TRUE": True, "FALSE": False})
    if flags.isna().any():
        raise ValueError(f"column {column.name} is not logical")
    return flags.to_numpy(bool)


def stream_panel_counts(path, keep, panel_rows, chunk):
    """Library sizes of the kept cells and their counts of the panel genes, from a gzipped Matrix Market file.

    ``keep`` is a boolean mask over the matrix columns (cells) and
    ``panel_rows`` the zero-based matrix rows of the panel genes, in panel
    order. Returns the library sizes (kept cells) and the dense counts
    (kept cells, panel genes). The number of entries read must equal the
    header's count.
    """
    with gzip.open(path, "rt") as handle:
        header = handle.readline().split()
        if header[:3] != ["%%MatrixMarket", "matrix", "coordinate"] or header[3] not in ("integer", "real"):
            raise ValueError("not a coordinate Matrix Market file")
        line = handle.readline()
        while line.startswith("%"):
            line = handle.readline()
        rows, cols, entries = map(int, line.split())
        if len(keep) != cols:
            raise ValueError("the metadata do not match the matrix columns")
        column_position = np.full(cols, -1, dtype=np.int64)
        column_position[keep] = np.arange(keep.sum())
        row_position = np.full(rows, -1, dtype=np.int64)
        row_position[panel_rows] = np.arange(len(panel_rows))
        library = np.zeros(int(keep.sum()))
        counts = np.zeros((int(keep.sum()), len(panel_rows)), dtype=np.int64)
        found = 0
        value_type = np.int64 if header[3] == "integer" else np.float64
        for block in pd.read_csv(handle, sep=" ", header=None, names=["i", "j", "v"], chunksize=chunk,
                                 dtype={"i": np.int64, "j": np.int64, "v": value_type}):
            found += len(block)
            cell = column_position[block["j"].to_numpy() - 1]
            gene = row_position[block["i"].to_numpy() - 1]
            value = block["v"].to_numpy()
            inside = cell >= 0
            library += np.bincount(cell[inside], weights=value[inside], minlength=len(library))
            panel = inside & (gene >= 0)
            np.add.at(counts, (cell[panel], gene[panel]), value[panel].astype(np.int64))
            print(f"  {found:,d} of {entries:,d} entries", flush=True)
    if found != entries:
        raise ValueError(f"read {found} entries, expected {entries}")
    return library, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=eb.ATLAS_RAW, help="folder with the three atlas files")
    parser.add_argument("--out", type=Path, default=eb.CELLTYPE_MEANS)
    parser.add_argument("--chunk", type=int, default=5_000_000, help="matrix entries parsed at a time")
    args = parser.parse_args()
    panel = eb.load_filtered(eb.EMBRYOS[0])["genes"]
    meta = pd.read_csv(args.raw / "meta.tab.gz", sep="\t", low_memory=False)
    keep = (meta["stage"] == STAGE).to_numpy() & ~logical(meta["doublet"]) & ~logical(meta["stripped"])
    symbols = pd.read_csv(args.raw / "genes.tsv.gz", sep="\t", header=None, names=["id", "name"])["name"].to_numpy()
    rows = []
    for gene in panel:
        hits = np.flatnonzero(symbols == gene)
        if len(hits) != 1:
            raise ValueError(f"panel gene {gene} occurs {len(hits)} times in the atlas")
        rows.append(hits[0])
    print(f"{len(meta)} atlas cells, {keep.sum()} at {STAGE} without doublet or stripped flags; "
          f"{len(panel)} panel genes matched", flush=True)
    library, counts = stream_panel_counts(args.raw / "raw_counts.mtx.gz", keep, np.array(rows), args.chunk)
    alive = library > 0
    cells = meta.loc[keep, "cell"].astype(str).to_numpy()[alive]
    counts, size = counts[alive], library[alive] / library[alive].mean()
    celltype = meta.set_index("cell")["celltype"].reindex(cells).fillna("unlabelled").astype(str).to_numpy()
    values = np.log1p(counts / size[:, None])
    frames = [pd.DataFrame(dict(celltype=name, cells=int((celltype == name).sum()), gene=panel,
                                mean_log=values[celltype == name].mean(axis=0),
                                detected=(counts[celltype == name] > 0).mean(axis=0)))
              for name in sorted(set(celltype))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(args.out, sep="\t", index=False, float_format="%.6g")
    print(f"{len(cells)} cells with counts, {table['celltype'].nunique()} cell types; wrote {args.out}")


if __name__ == "__main__":
    main()

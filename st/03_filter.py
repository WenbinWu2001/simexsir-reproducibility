"""Filter the cells and genes of the three seqFISH embryos and compute the size factors.

Goal
    Apply the filter of the manuscript appendix: keep cells with a total count
    of at least 30, and genes whose error-to-observed variance ratio is at
    most 0.90 in every embryo, which leaves 213 genes and 18,836, 14,615, and
    20,839 cells.

Major steps
    1. Read the unfiltered embryos written by ``02_export.R``.
    2. Keep the cells whose library size (total count over the genes other
       than Xist) is at least 30.
    3. On the kept cells, with size factors ``s`` equal to the library size
       over its mean in the embryo, compute for every gene the ratio of the
       Poisson error variance of ``C/s``, the mean of ``C/s**2``, to the
       sample variance of ``C/s``; keep the genes whose ratio is at most 0.90
       in all three embryos.
    4. Recompute the size factors from the kept genes (Xist is not among
       them), so that the normalized counts of every cell sum to the same
       constant within an embryo, and write one file per embryo.

Command (from the repository root)
    python st/03_filter.py

Defaults
    Reads ``data/lohoff_seqfish/processed/unfiltered/`` and writes
    ``data/lohoff_seqfish/processed/filtered/embryo{1,2,3}.npz`` (counts,
    per-embryo size factors, coordinates, cell and gene names) and
    ``filter.json``; overwrites them. ``--cell-floor`` and ``--gene-cap``
    change the two thresholds.

Cost (measured on a laptop, 2026-12-09)
    6 s, 0.67 GB peak memory, 5 MB of disk.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos as eb  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell-floor", type=float, default=eb.CELL_FLOOR)
    parser.add_argument("--gene-cap", type=float, default=eb.GENE_CAP)
    args = parser.parse_args()
    parts = [eb.load_unfiltered(eb.UNFILTERED / f"embryo{number}") for number in eb.EMBRYOS]
    if any(list(part["genes"]) != list(parts[0]["genes"]) for part in parts):
        raise ValueError("the embryos differ in their genes")
    filtered, shares = eb.filter_embryos(parts, args.cell_floor, args.gene_cap)
    genes = filtered[0]["genes"]
    if eb.OUTSIDE in genes:
        raise ValueError("Xist is kept; the size factors would no longer make the normalized counts sum to a constant")
    eb.FILTERED.mkdir(parents=True, exist_ok=True)
    report = dict(cell_floor=args.cell_floor, gene_cap=args.gene_cap, genes_raw=len(parts[0]["genes"]),
                  genes_kept=len(genes), genes_dropped=sorted(set(parts[0]["genes"]) - set(genes)), embryos={})
    for number, before, after, share in zip(eb.EMBRYOS, parts, filtered, shares):
        eb.save_filtered(after, eb.FILTERED / f"embryo{number}.npz")
        report["embryos"][number] = dict(cells_raw=len(before["cell"]), cells_kept=len(after["cell"]),
                                         genes_below_cap_alone=int((share <= args.gene_cap).sum()),
                                         total_count=int(after["counts"].sum()))
        print(f"embryo {number}: {len(before['cell'])} -> {len(after['cell'])} cells, "
              f"{len(before['genes'])} -> {len(genes)} genes", flush=True)
    (eb.FILTERED / "filter.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {eb.FILTERED}")


if __name__ == "__main__":
    main()

"""Cell-type groups of the panel genes and the rank-sum tests of their rank changes.

Goal
    Assign each of the 213 panel genes to the atlas cell type in which its
    mean log-normalized expression is highest, and test, for each group with
    at least five genes, whether the rank changes of its genes differ from
    those of all other genes (Figure ``fig:st-gene-ranking``(d) and Table
    ``tab:st-quadratic``). The assignment and the tests are exploratory, as
    the manuscript states.

Major steps
    1. Read the table of mean expression by atlas cell type (from
       ``06_atlas_celltypes.py``, or a table supplied with ``--means``).
    2. Drop ``unlabelled`` cells; pool numbered subtypes of a cell type (for
       example Erythroid1 to Erythroid3) into one group, the mean over the
       pooled cells being the cell-number-weighted mean of the subtype
       means; drop groups with fewer than 20 atlas cells.
    3. Assign each gene to the group with the largest mean of
       ``log(1 + C/s)`` (22 groups in the manuscript).
    4. For each extrapolation degree (quadratic and cubic) and each group
       with at least five genes (20 groups, 206 genes): the mean rank
       change, the genes gaining and losing rank, the mean error-to-observed
       variance ratio, and the two-sided Wilcoxon rank-sum (Mann-Whitney)
       test of the group's rank changes against those of all other genes;
       Benjamini-Hochberg adjustment over the groups.

Command (from the repository root)
    python st/07_enrichment.py [--means PATH]

Defaults
    Reads ``outputs/st/genes.csv`` and
    ``data/gastrulation_atlas/processed/atlas_celltype_means.tsv``; a
    ``--means`` table must have the columns ``celltype``, ``cells``,
    ``gene``, ``mean_log`` (tab-separated if its name ends in .tsv or
    .tsv.gz, otherwise comma-separated). Writes
    ``outputs/st/celltype_groups.csv`` and
    ``outputs/st/celltype_enrichment.csv``, overwriting them.

Cost (measured on a laptop, 2026-12-09)
    1 s, 0.1 GB peak memory, under 0.1 MB of disk.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos as eb  # noqa: E402
from repro.paths import output_dir  # noqa: E402

MIN_CELLS, MIN_GENES = 20, 5
EXTRAPOLATIONS = ("quadratic", "cubic")


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p))
    out[order] = np.minimum.accumulate(scaled[::-1])[::-1].clip(max=1)
    return out


def assign_groups(means, min_cells=MIN_CELLS):
    """Assign each gene to the pooled atlas cell type with the largest mean log expression."""
    means = means[means["celltype"] != "unlabelled"].copy()
    means["group"] = means["celltype"].str.replace(r"\s*\d+$", "", regex=True)
    means["weighted"] = means["mean_log"] * means["cells"]
    pooled = means.groupby(["group", "gene"], as_index=False)[["weighted", "cells"]].sum()
    pooled["mean_log"] = pooled["weighted"] / pooled["cells"]
    pooled = pooled[pooled["cells"] >= min_cells]
    wide = pooled.pivot(index="gene", columns="group", values="mean_log")
    ordered = np.sort(wide.to_numpy(), axis=1)
    cells = pooled.drop_duplicates("group").set_index("group")["cells"]
    table = pd.DataFrame(dict(gene=wide.index, group=wide.idxmax(axis=1).to_numpy(), mean_log=ordered[:, -1],
                              margin_to_second=ordered[:, -1] - ordered[:, -2]))
    table["group_cells"] = table["group"].map(cells).to_numpy()
    return table


def rank_sum_tests(genes, change, min_genes=MIN_GENES):
    """Per group with at least ``min_genes`` genes: summaries and the two-sided rank-sum test of ``change``."""
    rows = []
    for group, part in genes.groupby("group"):
        if len(part) < min_genes:
            continue
        inside = (genes["group"] == group).to_numpy()
        values = genes[change].to_numpy()
        rows.append(dict(group=group, genes=len(part), mean_rank_change=part[change].mean(),
                         genes_gaining=int((part[change] > 0).sum()), genes_losing=int((part[change] < 0).sum()),
                         mean_poisson_share=part["poisson_share"].mean(),
                         p_change=mannwhitneyu(values[inside], values[~inside], alternative="two-sided").pvalue))
    table = pd.DataFrame(rows)
    table["q_change"] = bh(table["p_change"])
    return table.sort_values("p_change", kind="stable")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--means", type=Path, default=eb.CELLTYPE_MEANS, help="mean expression by atlas cell type")
    args = parser.parse_args()
    out = output_dir("st")
    fitted = pd.read_csv(out / "genes.csv")
    sep = "\t" if args.means.name.endswith((".tsv", ".tsv.gz")) else ","
    groups = assign_groups(pd.read_csv(args.means, sep=sep))
    missing = sorted(set(fitted["gene"]) - set(groups["gene"]))
    if missing:
        raise SystemExit(f"{len(missing)} panel genes are missing from the atlas table: {missing}")
    columns = ["gene", "poisson_share", "rank_naive"] + [f"{kind}_{name}" for name in EXTRAPOLATIONS
                                                         for kind in ("rank", "rank_change")]
    genes = fitted[columns].merge(groups, on="gene", validate="one_to_one")
    tables = [rank_sum_tests(genes, f"rank_change_{name}").assign(extrapolation=name) for name in EXTRAPOLATIONS]
    table = pd.concat(tables, ignore_index=True)
    table = table[["extrapolation"] + [name for name in table.columns if name != "extrapolation"]]
    genes.to_csv(out / "celltype_groups.csv", index=False, float_format="%.8g")
    table.to_csv(out / "celltype_enrichment.csv", index=False, float_format="%.6g")
    sizes = genes["group"].value_counts()
    print(f"{len(genes)} genes in {len(sizes)} groups; {int((sizes >= MIN_GENES).sum())} groups with at least "
          f"{MIN_GENES} genes ({int(sizes[sizes >= MIN_GENES].sum())} genes)")
    print(table[table["q_change"] < 0.05].round(4).to_string(index=False))
    print(f"wrote {out / 'celltype_groups.csv'} and {out / 'celltype_enrichment.csv'}")


if __name__ == "__main__":
    main()

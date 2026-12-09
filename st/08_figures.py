"""Sub-panels of the two spatial transcriptomics figures, one PNG each, in a plain style.

Goal
    Redraw the content of Figure ``fig:st-gene-ranking`` (panels a to d) and
    Figure ``fig:st-example-genes`` (one panel per gene) from the outputs of
    the earlier stages. The manuscript's final layouts were assembled by
    hand; only the sub-panels are reproduced here.

Major steps
    (a) Naive SIR rank of each gene against its error-to-observed variance
        ratio.
    (b) Rank change (naive rank minus SIMEXSIR rank, cubic) against the
        ratio; bands mark fifths of the genes by the ratio, and the line
        connects their mean rank changes.
    (c) Normalized expression ``C/s`` (per-embryo size factors) of Fezf1 and
        Tagln in the three embryos, cells without a count in gray, one color
        scale for both genes capped at the 0.99 quantile of their pooled
        positive values. Maps show the coordinate ``y`` horizontally and
        ``-x`` vertically, as in the manuscript.
    (d) Rank changes by cell-type group (groups with at least five genes),
        ordered by the mean rank change, points colored by the ratio,
        diamonds at the group means, filled when BH q < 0.05; the mean ratio
        of each group (%) is printed above its column.
    Appendix: Meox1, Fezf1, Tagln, and Mpl, one PNG per gene, on one color
    scale for the four genes.

Command (from the repository root)
    python st/08_figures.py

Defaults
    Reads ``outputs/st/genes.csv``, ``outputs/st/celltype_groups.csv``,
    ``outputs/st/celltype_enrichment.csv``, and the filtered embryos; writes
    ``outputs/st/fig_st-gene-ranking_{a,b,c,d}.png`` and
    ``outputs/st/fig_st-example-genes_{meox1,fezf1,tagln,mpl}.png``,
    overwriting them. ``--genes`` replaces the four appendix genes.

Cost (measured on a laptop, 2026-12-09)
    3 s, 0.3 GB peak memory, 1.6 MB of disk.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos as eb  # noqa: E402
from repro.paths import output_dir  # noqa: E402
from repro.plotting import save_panel  # noqa: E402

MAIN_EXAMPLES = ("Fezf1", "Tagln")
APPENDIX_EXAMPLES = ("Meox1", "Fezf1", "Tagln", "Mpl")
CAP = 0.99                 # quantile of the pooled positive values that ends the color scale
RATIO = "Error-to-observed variance ratio (%)"
POINT, EMPTY, BAND = "#8c8c8c", "#dddcd8", "#f1f0ec"
# The upper part of the Purples map, so that genes with the smallest ratio stay visible.
PURPLES = LinearSegmentedColormap.from_list("purples", plt.get_cmap("Purples")(np.linspace(0.35, 1, 256)))


def ratio_limits(share):
    pad = 0.05 * (share.max() - share.min())
    return share.min() - pad, share.max() + pad


def panel_a(genes, path):
    share = 100 * genes["poisson_share"]
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.scatter(share, genes["rank_naive"], s=8, color=POINT, linewidths=0)
    ax.invert_yaxis()
    ax.set_yticks([1, 50, 100, 150, 200])
    ax.set_xlim(ratio_limits(share))
    ax.set_xlabel(RATIO)
    ax.set_ylabel("Naive SIR rank")
    save_panel(fig, path)


def panel_b(genes, path):
    share, change = 100 * genes["poisson_share"], genes["rank_change_cubic"]
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    low, high = ratio_limits(share)
    edges = [low, *np.quantile(share, [0.2, 0.4, 0.6, 0.8]), high]
    for k in (0, 2, 4):
        ax.axvspan(edges[k], edges[k + 1], color=BAND, linewidth=0, zorder=0)
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.scatter(share, change, s=8, color=POINT, linewidths=0)
    fifth = pd.qcut(genes["poisson_share"], 5, labels=False)
    ax.plot(share.groupby(fifth).mean(), change.groupby(fifth).mean(), color="black", linewidth=1, marker="o",
            markersize=3)
    ax.set_xlim(low, high)
    ax.set_xlabel(RATIO)
    ax.set_ylabel("Rank change (naive - SIMEXSIR)")
    save_panel(fig, path)


def load_cells(gene_names):
    """Coordinates, embryo, and normalized expression C/s of the named genes in all filtered cells."""
    frames = []
    for number in eb.EMBRYOS:
        emb = eb.load_filtered(number)
        names = list(emb["genes"])
        frame = pd.DataFrame(dict(embryo=number, x=emb["xy"][:, 0], y=emb["xy"][:, 1]))
        for gene in gene_names:
            frame[gene] = emb["counts"][:, names.index(gene)] / emb["size"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def color_cap(cells, gene_names):
    values = np.concatenate([cells[gene].to_numpy() for gene in gene_names])
    return float(np.quantile(values[values > 0], CAP))


def map_row(axes, cells, gene, cap, spans):
    """Three embryo maps of one gene; returns the last scatter for the color bar."""
    points = None
    for ax, number in zip(axes, eb.EMBRYOS):
        part = cells[cells["embryo"] == number]
        value = part[gene].to_numpy()
        x, y, zero = part["y"].to_numpy(), -part["x"].to_numpy(), value == 0
        ax.scatter(x[zero], y[zero], s=0.3, color=EMPTY, linewidths=0, rasterized=True)
        order = np.argsort(value[~zero])
        points = ax.scatter(x[~zero][order], y[~zero][order], s=0.6, c=value[~zero][order], cmap="magma_r", vmin=0,
                            vmax=cap, linewidths=0, rasterized=True)
        ax.set_xlim(-spans[0], spans[0])
        ax.set_ylim(-spans[1], spans[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "bottom", "left"):  # a light frame of the same size around every embryo
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#b0b0b0")
        ax.set_title(f"Embryo {number}", fontsize=8)
    return points


def label(genes, gene):
    row = genes.set_index("gene").loc[gene]
    return (f"{gene}: ratio {100 * row['poisson_share']:.0f}%, naive rank {row['rank_naive']:.0f}, "
            f"SIMEXSIR rank {row['rank_cubic']:.0f}")


def maps(genes, cells, gene_names, cap, path):
    """One row of three embryo maps per gene, on one color scale."""
    spans = (np.abs(cells["y"]).max() * 1.03, np.abs(cells["x"]).max() * 1.03)
    fig, axes = plt.subplots(len(gene_names), 3, figsize=(6.4, 2.5 * len(gene_names)), squeeze=False)
    for row, gene in zip(axes, gene_names):
        points = map_row(row, cells, gene, cap, spans)
        row[0].text(0, 1.18, label(genes, gene), transform=row[0].transAxes, fontsize=8)
    bar = fig.colorbar(points, ax=axes.ravel().tolist(), orientation="horizontal", shrink=0.4, pad=0.04)
    bar.set_label("Normalized expression (count / size factor)")
    fig.savefig(path, format="png")  # tight_layout does not handle the shared color bar
    plt.close(fig)
    print(f"wrote {path}")


def panel_d(genes, table, path):
    table = table.sort_values("mean_rank_change", ascending=False).reset_index(drop=True)
    share = 100 * genes["poisson_share"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    rng = np.random.default_rng(0)  # horizontal jitter only
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    for x, row in table.iterrows():
        part = genes[genes["group"] == row["group"]]
        points = ax.scatter(x + rng.uniform(-0.2, 0.2, len(part)), part["rank_change_cubic"],
                            c=100 * part["poisson_share"], cmap=PURPLES, vmin=share.min(), vmax=share.max(),
                            s=10, linewidths=0.25, edgecolors="#6b6b6b", zorder=2)
        ax.scatter(x, row["mean_rank_change"], marker="D", s=24, zorder=4, edgecolors="black", linewidths=0.8,
                   facecolors="black" if row["q_change"] < 0.05 else "white")
        ax.text(x, 1.02, f"{100 * row['mean_poisson_share']:.0f}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6)
    ax.set_xticks(np.arange(len(table)), [f"{group} ({count})" for group, count in zip(table["group"], table["genes"])],
                  rotation=90, fontsize=7)
    ax.set_xlim(-0.5, len(table) - 0.5)
    ax.set_ylabel("Rank change")
    bar = fig.colorbar(points, ax=ax, pad=0.01, shrink=0.8)
    bar.set_label("Ratio (%)")
    handles = [plt.Line2D([], [], marker="D", linestyle="", markerfacecolor=face, markeredgecolor="black", label=text)
               for face, text in (("white", "Group mean"), ("black", "Group mean, BH q < 0.05"))]
    ax.legend(handles=handles, loc="lower left", fontsize=7)
    save_panel(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--genes", nargs="+", default=list(APPENDIX_EXAMPLES), help="genes of the appendix figure")
    args = parser.parse_args()
    out = output_dir("st")
    genes = pd.read_csv(out / "genes.csv")
    groups = pd.read_csv(out / "celltype_groups.csv")
    table = pd.read_csv(out / "celltype_enrichment.csv")
    table = table[table["extrapolation"] == "cubic"]
    panel_a(genes, out / "fig_st-gene-ranking_a.png")
    panel_b(genes, out / "fig_st-gene-ranking_b.png")
    cells = load_cells(sorted(set(MAIN_EXAMPLES) | set(args.genes)))
    cap = color_cap(cells, MAIN_EXAMPLES)
    maps(genes, cells, MAIN_EXAMPLES, cap, out / "fig_st-gene-ranking_c.png")
    print(f"panel (c) color scale capped at {cap:.2f}")
    panel_d(groups, table, out / "fig_st-gene-ranking_d.png")
    cap = color_cap(cells, args.genes)
    for gene in args.genes:
        maps(genes, cells, [gene], cap, out / f"fig_st-example-genes_{gene.lower()}.png")
    print(f"appendix color scale capped at {cap:.2f}")


if __name__ == "__main__":
    main()

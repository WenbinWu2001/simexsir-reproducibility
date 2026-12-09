"""Tables and quoted numbers of the spatial transcriptomics application.

Goal
    Rebuild Table ``tab:st-error-signal`` and Table ``tab:st-quadratic`` and
    every number that the manuscript quotes for the application, formatted
    at the manuscript's printed precision.

Major steps
    1. ``tab:st-error-signal``: cut the genes into thirds of the
       error-to-observed variance ratio and thirds of the spatial signal (the
       mean over the three embryos of the debiased clean spatial share of
       ``04_spatial_signal.py``); thirds are taken on ranks with ties broken
       by gene order (``pandas.qcut`` of ``rank(method="first")``). In each
       of the nine cells: the number of genes and the mean naive and
       SIMEXSIR (cubic) ranks.
    2. ``tab:st-quadratic``: for quadratic and cubic extrapolation, the
       Spearman correlation of SIMEXSIR importance with the ratio, that of
       the rank change with the ratio, the Spearman correlation of the naive
       and SIMEXSIR importances, the number of genes whose rank changes by
       at least 20, and the mean rank change and BH q of the Endothelium and
       Cardiomyocytes groups.
    3. Quoted numbers: the data sizes, the range of the ratio, the
       added-variance ratios of the grid, the correlations, the example
       genes, the cell-type summaries, and every entry of the two tables,
       each with its place in the manuscript and its reproduced value.

Command (from the repository root)
    python st/09_tables.py

Defaults
    Reads ``outputs/st/{genes.csv, fit.json, spatial_signal.csv,
    celltype_groups.csv, celltype_enrichment.csv}`` and
    ``data/lohoff_seqfish/processed/filtered/filter.json``; writes
    ``outputs/st/tab_st-error-signal.csv``, ``outputs/st/tab_st-quadratic.csv``,
    and ``outputs/st/st_quoted_numbers.csv``, overwriting them.

Cost (measured on a laptop, 2026-12-09)
    1 s, 0.1 GB peak memory, under 0.1 MB of disk.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos as eb  # noqa: E402
from repro.paths import output_dir  # noqa: E402

SIGNAL_LEVELS = ("Strong", "Middle", "Weak")   # thirds 2, 1, 0 of the spatial signal
ERROR_LEVELS = ("Low", "Middle", "High")       # thirds 0, 1, 2 of the ratio


def thirds(values):
    """0, 1, 2 for the lowest, middle, and highest third; ties are broken by order."""
    return pd.qcut(pd.Series(np.asarray(values, dtype=float)).rank(method="first"), 3, labels=False).to_numpy()


def signed(value, digits=1):
    return f"{value:+.{digits}f}"


def significant(value):
    """One significant digit, the precision of the q-values in the manuscript."""
    return f"{float(f'{value:.1g}'):g}"


def error_signal_table(genes, signal):
    error, strength = thirds(genes["poisson_share"]), thirds(signal)
    rows = []
    for level, signal_name in zip((2, 1, 0), SIGNAL_LEVELS):
        for third, error_name in zip((0, 1, 2), ERROR_LEVELS):
            inside = (strength == level) & (error == third)
            rows.append(dict(spatial_signal=signal_name, error=error_name, genes=int(inside.sum()),
                             mean_rank_naive=genes["rank_naive"][inside].mean(),
                             mean_rank_simexsir=genes["rank_cubic"][inside].mean()))
    return pd.DataFrame(rows)


def quadratic_table(genes, enrichment):
    share, rows = genes["poisson_share"], {}
    for name in ("quadratic", "cubic"):
        groups = enrichment[enrichment["extrapolation"] == name].set_index("group")
        rows[name] = dict(
            importance_ratio_spearman=eb.spearman(genes[f"importance_{name}"], share),
            rank_change_ratio_spearman=eb.spearman(genes[f"rank_change_{name}"], share),
            rank_correlation_with_naive=eb.spearman(genes["importance_naive"], genes[f"importance_{name}"]),
            genes_moving_at_least_20_ranks=int((genes[f"rank_change_{name}"].abs() >= eb.MOVED).sum()),
            endothelium_mean_rank_change=groups.loc["Endothelium", "mean_rank_change"],
            endothelium_q=groups.loc["Endothelium", "q_change"],
            cardiomyocytes_mean_rank_change=groups.loc["Cardiomyocytes", "mean_rank_change"],
            cardiomyocytes_q=groups.loc["Cardiomyocytes", "q_change"])
    return pd.DataFrame(rows).rename_axis("quantity").reset_index()


def quoted_numbers(genes, fit, filtering, groups, enrichment, error_signal, quadratic):
    rows = []

    def add(location, quantity, value):
        rows.append(dict(location=location, quantity=quantity, value=value))

    gene = genes.set_index("gene")
    share = genes["poisson_share"]
    main, app = "Section sec:real-data-st", "Appendix sec:app-st-preprocessing"
    add(main, "cells after filtering", f"{fit['cells_total']:,d}")
    add(main, "genes after filtering", str(fit["genes"]))
    add(main, "ratio, smallest (%)", f"{100 * share.min():.0f}")
    add(main, "ratio, largest (%)", f"{100 * share.max():.0f}")
    add(main, "ratio, median (%)", f"{100 * share.median():.0f}")
    add(main, "occupied tiles (slices)", str(fit["tiles_total"]))
    add(main, "Spearman, naive importance and ratio", f"{eb.spearman(genes['importance_naive'], share):.2f}")
    strong = error_signal[error_signal["spatial_signal"] == "Strong"].set_index("error")["mean_rank_naive"]
    gap = strong["High"] - strong["Low"]
    add(main, "strong signal: mean naive rank, high minus low error", f"{gap:.0f}")
    cubic = quadratic.set_index("quantity")["cubic"]
    add(main, "Spearman, rank change (cubic) and ratio", f"{cubic['rank_change_ratio_spearman']:.2f}")
    add(main, "Spearman, SIMEXSIR importance (cubic) and ratio", f"{cubic['importance_ratio_spearman']:.2f}")
    add(main, "rank correlation, naive and SIMEXSIR (cubic)", f"{cubic['rank_correlation_with_naive']:.2f}")
    add(main, "genes moving by at least 20 ranks (cubic)", str(int(cubic["genes_moving_at_least_20_ranks"])))
    fezf1, tagln = gene.loc["Fezf1"], gene.loc["Tagln"]
    add(main, "Fezf1 ratio (%)", f"{100 * fezf1['poisson_share']:.0f}")
    add(main, "Fezf1 rank, naive -> SIMEXSIR", f"{fezf1['rank_naive']:.0f} -> {fezf1['rank_cubic']:.0f}")
    add(main, "Tagln rank, naive -> SIMEXSIR", f"{tagln['rank_naive']:.0f} -> {tagln['rank_cubic']:.0f}")
    tested = enrichment[enrichment["extrapolation"] == "cubic"].set_index("group")
    add(main, "groups with q < 0.05 (cubic), of the tested groups", f"{int((tested['q_change'] < 0.05).sum())} of {len(tested)}")
    add(main, "Endothelium genes gaining rank", f"{tested.loc['Endothelium', 'genes_gaining']} of {tested.loc['Endothelium', 'genes']}")
    add(main, "Cardiomyocytes genes losing rank", f"{tested.loc['Cardiomyocytes', 'genes_losing']} of {tested.loc['Cardiomyocytes', 'genes']}")
    top = tested.sort_values("mean_poisson_share", ascending=False).head(3)
    add(main, "three groups with the highest mean ratio: ratio range (%)", f"{100 * top['mean_poisson_share'].min():.0f} to {100 * top['mean_poisson_share'].max():.0f}")
    add(main, "the same three groups: mean rank changes between", f"{top['mean_rank_change'].min():+.0f} to {top['mean_rank_change'].max():+.0f}")
    cells = [entry["cells_raw"] for entry in filtering["embryos"].values()]
    add(app, "raw data: genes, cells", f"{filtering['genes_raw']}, {sum(cells):,d}")
    add(app, "cells per embryo after filtering", ", ".join(f"{c:,d}" for c in fit["cells"]))
    add(app, "fitting frame dimension", str(fit["frame"]))
    add(app, "occupied tiles per embryo", ", ".join(map(str, fit["tiles"])))
    add(app, "added-to-observed total variance ratio on the grid (%)", ", ".join(f"{100 * value:.0f}" for value in fit["added_to_observed_variance"]))
    sizes = groups["group"].value_counts()
    add(app, "cell-type groups", str(len(sizes)))
    add(app, "groups with at least five genes, and their genes", f"{int((sizes >= 5).sum())}, {int(sizes[sizes >= 5].sum())}")
    meox1, mpl = gene.loc["Meox1"], gene.loc["Mpl"]
    add("Appendix sec:app-st-quadratic", "Meox1 rank, naive -> SIMEXSIR", f"{meox1['rank_naive']:.0f} -> {meox1['rank_cubic']:.0f}")
    add("Appendix sec:app-st-quadratic", "Mpl ratio (%)", f"{100 * mpl['poisson_share']:.0f}")
    add("Appendix sec:app-st-quadratic", "Mpl rank, naive and SIMEXSIR", f"{mpl['rank_naive']:.0f}, {mpl['rank_cubic']:.0f}")
    for row in error_signal.itertuples():
        add("Table tab:st-error-signal", f"{row.spatial_signal} signal, {row.error.lower()} error",
            f"{row.mean_rank_naive:.0f} -> {row.mean_rank_simexsir:.0f} ({row.genes})")
    add("Table tab:st-quadratic caption", "Spearman, naive importance and ratio", f"{eb.spearman(genes['importance_naive'], share):.2f}")
    for row in quadratic.itertuples():
        for name, value in zip(("quadratic", "cubic"), (row.quadratic, row.cubic)):
            if row.quantity.endswith("_q"):
                text = significant(value)
            elif row.quantity.endswith("mean_rank_change"):
                text = signed(value)
            elif row.quantity.startswith("genes_moving"):
                text = str(int(value))
            else:
                text = f"{value:.2f}"
            add("Table tab:st-quadratic", f"{row.quantity}, {name}", text)
    return pd.DataFrame(rows)


def main():
    out = output_dir("st")
    genes = pd.read_csv(out / "genes.csv")
    fit = json.loads((out / "fit.json").read_text())
    filtering = json.loads((eb.FILTERED / "filter.json").read_text())
    reference = pd.read_csv(out / "spatial_signal.csv")
    signal = reference.groupby("gene")["clean_spatial_share_debiased"].mean().loc[genes["gene"]].to_numpy()
    groups = pd.read_csv(out / "celltype_groups.csv")
    enrichment = pd.read_csv(out / "celltype_enrichment.csv")
    error_signal = error_signal_table(genes, signal)
    quadratic = quadratic_table(genes, enrichment)
    quoted = quoted_numbers(genes, fit, filtering, groups, enrichment, error_signal, quadratic)
    error_signal.to_csv(out / "tab_st-error-signal.csv", index=False, float_format="%.4g")
    quadratic.to_csv(out / "tab_st-quadratic.csv", index=False, float_format="%.6g")
    quoted.to_csv(out / "st_quoted_numbers.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(quoted.to_string(index=False))
    print(f"wrote {len(quoted)} quoted numbers and two tables to {out}")


if __name__ == "__main__":
    main()

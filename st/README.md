# Spatial transcriptomics gene ranking

Last updated on: 2026-12-09

This pipeline reproduces the spatial transcriptomics application of the manuscript (section `sec:real-data-st` and appendices `sec:app-st-preprocessing` and `sec:app-st-quadratic`).
It ranks 213 genes of three seqFISH mouse embryos by their importance in a SIR fit with spatial tiles as slices, before and after the SIMEXSIR correction, and summarizes the rank changes by measurement error, spatial signal, and cell-type group.
The appendix `sec:app-st-path` is theory only and has no computation.

## Data

| Dataset | File | URL | Bytes | Used by |
| --- | --- | --- | ---: | --- |
| seqFISH embryos (Lohoff et al., 2022) | `counts.Rds` | https://content.cruk.cam.ac.uk/jmlab/SpatialMouseAtlas2020/counts.Rds | 8,290,362 | `02_export.R` |
| seqFISH embryos | `metadata.Rds` | https://content.cruk.cam.ac.uk/jmlab/SpatialMouseAtlas2020/metadata.Rds | 26,924,289 | `02_export.R` |
| Gastrulation atlas (Pijuan-Sala et al., 2019) | `raw_counts.mtx.gz` | https://content.cruk.cam.ac.uk/jmlab/atlas_data/raw_counts.mtx.gz | 1,527,653,430 | `06_atlas_celltypes.py` |
| Gastrulation atlas | `genes.tsv.gz` | https://content.cruk.cam.ac.uk/jmlab/atlas_data/genes.tsv.gz | 228,898 | `06_atlas_celltypes.py` |
| Gastrulation atlas | `meta.tab.gz` | https://content.cruk.cam.ac.uk/jmlab/atlas_data/meta.tab.gz | 4,941,002 | `06_atlas_celltypes.py` |

- `python st/01_download.py` fetches the two seqFISH files into `data/lohoff_seqfish/raw/`, and `python st/01_download.py --atlas` also fetches the three atlas files into `data/gastrulation_atlas/raw/`; both folders are git-ignored.
- `python st/01_download.py --check --atlas` only sends HEAD requests; on 2026-12-09 all five URLs answered with status 200 and the byte counts above.
- The atlas also provides `sizefactors.tab.gz`, which is not needed: the size factors are recomputed from the counts.
- The atlas is needed only for the cell-type groups; `07_enrichment.py --means PATH` accepts a precomputed table of mean expression by cell type instead.

Citations:

- Lohoff, T., Ghazanfar, S., Missarova, A., et al. (2022). Integration of spatial and single-cell transcriptomic data elucidates mouse organogenesis. *Nature Biotechnology*, 40, 74-85. doi:10.1038/s41587-021-01006-2.
- Pijuan-Sala, B., Griffiths, J. A., Guibentif, C., et al. (2019). A single-cell molecular map of mouse gastrulation and early organogenesis. *Nature*, 566, 490-495. doi:10.1038/s41586-019-0933-9.

## Requirements

The Python stages use the environment of the repository (`environment.yml`) and the `simexsir` package.
`02_export.R` needs R (tested with 4.5.3) and the `Matrix` package (tested with 1.7.5) only; it converts the two `.Rds` files to Matrix Market and CSV files.

## Steps

Run from the repository root, in this order:

```bash
python st/01_download.py
Rscript --vanilla st/02_export.R
python st/03_filter.py
python st/04_spatial_signal.py
python st/05_fit.py
python st/01_download.py --atlas && python st/06_atlas_celltypes.py
python st/07_enrichment.py
python st/08_figures.py
python st/09_tables.py
```

| Script | What it does | Runtime | Peak memory | Disk |
| --- | --- | ---: | ---: | ---: |
| `01_download.py` | Downloads the seqFISH files (and the atlas files with `--atlas`) | 28 s (atlas: see `06`) | 0.11 GB | 35 MB (atlas: 1.53 GB) |
| `02_export.R` | Converts the `.Rds` files to one folder per embryo; renames Cavin3 to Prkcdbp | 3 s | 0.43 GB | 59 MB |
| `03_filter.py` | Cell filter (total count at least 30) and gene filter (ratio at most 0.90 in every embryo); size factors | 6 s | 0.67 GB | 5 MB |
| `04_spatial_signal.py` | Per-embryo spatial signal of every gene, debiased for the counting error of the tile means | 1 s | 0.46 GB | 0.1 MB |
| `05_fit.py` | Joint SIR fit of the three embryos, SIMEX path with $R=100$, quadratic and cubic extrapolation, gene ranks | 2 min | 1.1 GB | 2 MB |
| `06_atlas_celltypes.py` | Mean log-normalized expression of the panel genes by atlas cell type at E8.5 | 4.4 min together with the atlas download | 0.9 GB | under 1 MB |
| `07_enrichment.py` | Cell-type groups and rank-sum tests of the rank changes with Benjamini-Hochberg adjustment | 1 s | 0.1 GB | under 0.1 MB |
| `08_figures.py` | One PNG per figure sub-panel | 3 s | 0.3 GB | 1.6 MB |
| `09_tables.py` | Both tables and every number quoted in the text | 1 s | 0.1 GB | under 0.1 MB |

Runtimes and memory were measured on a laptop on 2026-12-09 (peak resident memory from `/usr/bin/time -l`).
`05_fit.py` sets single-threaded BLAS unless the caller sets `OPENBLAS_NUM_THREADS`, because multi-threaded OpenBLAS was many times slower on its small matrices.
`06_atlas_celltypes.py` streams the atlas matrix and keeps only the panel genes, so its memory stays near 1 GB.

## Manuscript assets

| Manuscript asset | Script | Output under `outputs/st/` |
| --- | --- | --- |
| `fig:st-gene-ranking` (a) naive rank against the ratio | `08_figures.py` | `fig_st-gene-ranking_a.png` |
| `fig:st-gene-ranking` (b) rank change against the ratio | `08_figures.py` | `fig_st-gene-ranking_b.png` |
| `fig:st-gene-ranking` (c) maps of Fezf1 and Tagln | `08_figures.py` | `fig_st-gene-ranking_c.png` |
| `fig:st-gene-ranking` (d) rank change by cell-type group | `08_figures.py` | `fig_st-gene-ranking_d.png` |
| `fig:st-example-genes`, one panel per gene | `08_figures.py` | `fig_st-example-genes_{meox1,fezf1,tagln,mpl}.png` |
| `tab:st-error-signal` | `09_tables.py` | `tab_st-error-signal.csv` |
| `tab:st-quadratic` | `09_tables.py` | `tab_st-quadratic.csv` |
| Numbers quoted in the text, at the printed precision | `09_tables.py` | `st_quoted_numbers.csv` |
| Gene importance and ranks of the naive, quadratic, and cubic fits | `05_fit.py` | `genes.csv`, `fit.json`, `mean_projectors.npz` |
| Spatial signal by embryo and gene | `04_spatial_signal.py` | `spatial_signal.csv` |
| Cell-type group of every gene and the group tests | `07_enrichment.py` | `celltype_groups.csv`, `celltype_enrichment.csv` |

The final figure layouts of the manuscript were assembled by hand; the PNG files reproduce the content of each sub-panel in a plain style.

## Method notes

- The size factor $s_i$ is the total count of cell $i$ over the 213 genes divided by the mean total count over all 54,290 cells, and the predictors are $W_{ig}=C_{ig}/s_i$.
- Each gene is centered within each embryo and divided by its standard deviation over all cells; the error covariance is diagonal with entries $n^{-1}\sum_i C_{ig}/s_i^2$ in the same units, so each entry equals the error-to-observed variance ratio $r_g$.
- The normalized counts of every cell sum to one constant, so the fit works in the 212-dimensional frame orthogonal to that direction, and the projector is mapped back to the 213 gene coordinates for the importance.
- `05_fit.py` uses `simexsir.sir_moments`, `simexsir.sir_from_moments`, and `simexsir.extrapolate_projectors` and writes its own loop over the replicates, because each pseudo-sample is centered within each embryo as the observed data are, while `simexsir.simulation_path` centers pseudo-errors over all rows.
- A known-answer check in `05_fit.py` runs the loop on one embryo, where the two centerings coincide, and it reproduces `simexsir.simulation_path` to $7\times10^{-15}$.
- The pseudo-errors are drawn gene by gene, $U_{ig}=\sqrt{r_g}\ Z_{ig}$ with standard Gaussian $Z$, from the seed sequence (20261123, 0, 8, 2, 1), which gives the draws behind the manuscript results.

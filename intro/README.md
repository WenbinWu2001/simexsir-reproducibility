# Introduction illustration

Last updated on: 2026-12-09

This pipeline regenerates the six sub-panels of the introduction figure (`fig:introduction-sir-illustration`), with settings given in the appendix section on the introductory example.
It draws $n=500$ observations from a single-index model in two dimensions and shows two error covariances with the same total variance: one rotates the population SIR subspace and the other preserves it.
All plotted subspaces and weighted slice means are population quantities; no estimator is fitted.

| Manuscript asset | Script | Output |
| --- | --- | --- |
| `fig:introduction-sir-illustration`, columns (a)-(c), top and bottom | `intro/01_illustration.py` | `outputs/intro/fig_introduction-sir-illustration_{a,b,c}_{top,bottom}.png` |
| Population directions and angles stated in the appendix | `intro/01_illustration.py` | `outputs/intro/population_directions.csv` |

Run from the repository root:

```bash
python intro/01_illustration.py
```

The script takes about 2 seconds, under 200 MB of memory, and under 1 MB of disk.
It uses the same seeds as the manuscript (20260603 for the displayed sample and 20260604 for the reference sample of $10^6$ draws), so the plotted values are reproduced exactly.
It checks the closed-form directions $\beta_{\mathrm{rot}}=(42,31)^\top/\sqrt{2725}$ and $\beta_{\mathrm{inv}}=\beta$ before plotting.

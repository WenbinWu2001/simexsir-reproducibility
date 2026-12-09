# Simulation studies
Last updated on: 2026-12-09

This pipeline reproduces the simulation figures and tables of the manuscript section "Simulation studies" and its appendices "Details of the simulation studies" and "Additional Simulation Results".
It runs the three experiments on shared simulated data: SIR under measurement error, SIMEXSIR with known error covariance, and the comparison of SIMEXSIR with the adjusted-surrogate, plug-in, and regularized plug-in corrections under estimated error covariance.
SIMEXSIR, SIR, and the replicate-based error covariance come from the `simexsir` package, and the comparator corrections and losses come from `repro.comparators`.

## Manuscript outputs

All outputs are written under `outputs/simulations/` (see `repro/paths.py`; set `SIMEXSIR_REPRO_OUTPUTS` to write elsewhere).
Figures have one PNG per sub-panel in plain style, without the manuscript layout; tables are plain CSV without formatting.

| Manuscript label | Content | Script | Output files |
| --- | --- | --- | --- |
| `fig:sim-sir-bias-sampling-unified` | Population bias, global bound, local approximation, clean-target error, and sampling rate in the rotation and invariance settings | `04_figures.py` | `figures/fig_sim-sir-bias-sampling-unified_{a..h}_*.png` (8 panels) |
| `fig:sim-simex-comparison-unified` | One replication's averaged projector path and paired SIMEX-minus-naive sine distances, known $\Sigma_U$ | `04_figures.py` | `figures/fig_sim-simex-comparison-unified_{a..d}_*.png` (4 panels) |
| `fig:additional-sir` | Naive and clean-data SIR loss against $n$ for six additional models, strong rotation | `04_figures.py` | `figures/fig_additional-sir_{a..f}_<model>.png` (6 panels) |
| `fig:additional-calibration-comparison` | Estimated-minus-known covariance loss differences, main model, strong rotation, $m=250$ | `04_figures.py` | `figures/fig_additional-calibration-comparison.png` |
| `tab:sim-plugin-unified` | Seven methods and clean-data SIR in six scenarios, with successful fit counts | `05_tables.py` | `tables/tab_sim-plugin-unified.csv` |
| `tab:additional-sir-diagnostics` (also `tab:additional-models`) | Response functions, $d$, $r$, and the clean sliced eigengap $\gamma_r$ | `05_tables.py` | `tables/tab_additional-sir-diagnostics.csv` |
| `tab:additional-comparison` | Method comparison across response models, strong rotation, $m=250$ | `05_tables.py` | `tables/tab_additional-comparison.csv` |
| `tab:additional-grids` | Simulation grid versus deterministic grid, estimated $\Sigma_U$ | `05_tables.py` | `tables/tab_additional-grids.csv` |
| `tab:app-sim-comparison-scenarios` | The six comparison scenarios, generated from `config.json` | `05_tables.py` | `tables/tab_app-sim-comparison-scenarios.csv` |

Losses in the tables and in `fig:additional-sir` and `fig:additional-calibration-comparison` are squared sine distances $d(\widehat B,B_0)^2$, with table entries multiplied by $10^3$.
`fig:sim-simex-comparison-unified` shows the unsquared distance $d(\widehat B,\beta)$, as in the manuscript.
In `tab_sim-plugin-unified.csv`, the plug-in mean under poor conditioning is conditional on the replications in which $\widehat\Sigma_W-\widehat\Sigma_U$ is positive definite; the columns `successful`, `attempted`, and `note` give the denominator, and `smallest_mean` marks the entry printed in bold.

## Stages

| Script | Purpose | Runtime | Peak memory | Disk |
| --- | --- | --- | --- | --- |
| `01_reference.py` | Reference samples of $10^6$ observations: response-noise variance, decile cutpoints, clean sliced SIR eigenvalues | 3.3 s | 0.37 GB | 44 KB |
| `02_replicate.py` | 400 paired replications of each of the 11 manuscript cells | 202 s with 6 workers (881 CPU-seconds) | 62 MB per process | 7.5 MB |
| `03_summarize.py` | Monte Carlo means, standard errors, and fit counts | 1 s | 0.16 GB | 0.3 MB |
| `04_figures.py` | 19 figure panels | 2.5 s | 0.24 GB | 1 MB |
| `05_tables.py` | 5 table CSV files | 0.3 s | 0.07 GB | 28 KB |

These values were measured on an 8-core Apple laptop with the full settings of `config.json`; memory is peak resident memory.
From the measured CPU time, stage 2 takes about 15 minutes in one process and about 2.5 minutes with eight workers.
The shared helpers are in `study.py`, which holds the design, one paired replication, block files, and the summary statistic.

A cell is a pair of response model and covariance geometry.
The manuscript uses 11 cells: the main model under all five geometries (invariance, weak rotation, strong rotation, larger error, poor conditioning), and the six additional models (linear, square, folded, partial two-index, two-index, three-index) under strong rotation.
The remaining 24 model-geometry cells do not enter the manuscript and are not run.

## Running

Run from the repository root.
End to end, with eight worker processes:

```bash
python simulations/01_reference.py
python simulations/02_replicate.py --workers 8
python simulations/03_summarize.py
python simulations/04_figures.py
python simulations/05_tables.py
```

Stage 2 writes one file per block of 25 replications, `outputs/simulations/replications/<model>/<geometry>/rSTART-STOP.npz`, and skips blocks that already exist, so an interrupted run resumes where it stopped.
To split the work without a scheduler, run disjoint chunks in separate processes or on machines that share `outputs/`, for example

```bash
python simulations/02_replicate.py --models main --workers 4
python simulations/02_replicate.py --models linear symmetric folded --workers 4
python simulations/02_replicate.py --models partial2 full2 full3 --replications 0:200
python simulations/02_replicate.py --models partial2 full2 full3 --replications 200:400
```

`--models` and `--geometries` filter the 11 cells, and `--replications START:STOP` selects replications; chunks must not overlap, and stage 3 refuses overlapping blocks and blocks run with different settings.
Stage 3 then gathers every block.

A reduced test of all stages takes under a minute:

```bash
export SIMEXSIR_REPRO_OUTPUTS=/tmp/simulations_test
python simulations/01_reference.py --reference-n 100000
python simulations/02_replicate.py --replications 0:3 --pseudo-samples 10 --workers 2
python simulations/03_summarize.py
python simulations/04_figures.py --illustrative-replications 0 0
python simulations/05_tables.py
```

Stage 3 prints a warning for every reduced cell, and stage 5 for every table that contains one.
`--illustrative-replications` is needed only when replications 99 (rotation) and 0 (invariance), the ones shown in `fig:sim-simex-comparison-unified`, were not run.

## Design

`config.json` is an unchanged copy of the frozen configuration of the manuscript analysis, and all scientific settings follow it.
Predictors have dimension $p=10$, the predictor covariances have trace 90, and the measurement error is $U\sim N_{10}(0,\Sigma_U)$ with $\Sigma_U=9r_U\lbrace I_{10}+\xi(qe_{10}^\top+e_{10}q^\top)\rbrace$.
The response noise variance is one tenth of the Monte Carlo signal variance from the reference sample, so the response signal-to-noise ratio is 10.
The nine decile cutpoints of the reference responses define $H=10$ slices that stay fixed across sample sizes, error levels, and replications.
The SIR experiment uses $n\in\lbrace 200,500,1000,2000,5000,10000\rbrace$ and $\rho\in\lbrace 0,0.1,0.25,0.5,1,1.5,2.5\rbrace$ with nested sample prefixes.
SIMEXSIR uses $n=2000$, $R=100$ pseudo-samples, the grid $\tau\in\lbrace 0,0.25,\ldots,1.5\rbrace$, and linear, quadratic, and cubic extrapolation of the same averaged projector path.
The error covariance is either known or estimated from $m\in\lbrace 50,250,1000\rbrace$ nested calibration pairs, and the regularized plug-in floors eigenvalues at $0.01\lambda_{\max}(\widehat\Sigma_W)$.
Each cell has 400 replications, and every summary is a mean over replications with Monte Carlo standard error $s/\sqrt{k}$ over the $k$ defined fits.

Within a replication, all methods share the data, the slices, and the supplied error covariance.
Known- and estimated-covariance SIMEXSIR fits share their standard Gaussian pseudo-error draws, so their differences are paired.
Seeds are fixed per model, predictor covariance, replication, and random stage; geometries with the same predictor covariance therefore share $X$, $Y$, and the standard error innovations.
Undefined fits, such as the plug-in fit when $\widehat\Sigma_W-\widehat\Sigma_U$ is not positive definite, are stored as missing with their reason, counted in `summaries/method_summary.csv`, and printed by stage 3.

## Implementation notes

- SIMEXSIR pseudo-errors are $Z_rS$, with $Z_r$ standard Gaussian draws and $S$ the symmetric square root of the supplied error covariance (`simexsir.simulation_path`).
- The estimated error covariance is `simexsir.error_covariance_from_replicates`, which equals $\frac{1}{2m}\sum_j D_jD_j^\top$ for the differences $D_j$ of the $m$ calibration pairs.
- Replications are sliced with the cutpoints of the reference sample, which is itself sliced with `simexsir.slice_labels`.
- The clean-data SIR curve of `fig:additional-sir` is computed in the strong-rotation cells at $\rho=0$; the clean data do not depend on the geometry.
- Each replication stores only losses, failure reasons, and the SIMEX path distances, not the fitted matrices.

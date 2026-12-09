# NHANES wrist accelerometry

Last updated on: 2026-12-09

These scripts reproduce the NHANES wrist-accelerometry application of the manuscript: the section "Age-related activity and sleep patterns in NHANES" and its appendix.
They estimate a one-dimensional SIR direction of age from eight activity and sleep predictors measured in six daily windows, correct it with quadratic SIMEXSIR, and compare it with directions from averages of $k=2,3,6$ windows.

## Data acquisition

The pipeline uses four public NHANES components for each of the 2011-2012 (suffix G) and 2013-2014 (suffix H) cycles, eight SAS transport files in total.
`nhanes/01_download.py` fetches them from the CDC into `data/nhanes/raw/<cycle>/`, which is ignored by Git.
The URL pattern is `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<FILE>_<G|H>.xpt` with year 2011 or 2013.
Replacing `.xpt` by `.htm` gives the codebook of each file.

| File | Content | 2011-2012 bytes | 2013-2014 bytes | Codebooks |
| --- | --- | ---: | ---: | --- |
| `PAXHD` | Monitor header: status, wrist placement, start day and time | 385,280 | 438,800 | [G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/PAXHD_G.htm), [H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/PAXHD_H.htm) |
| `PAXHR` | Hourly MIMS, wear, sleep, and quality-control minutes | 128,186,160 | 144,753,200 | [G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/PAXHR_G.htm), [H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/PAXHR_H.htm) |
| `DEMO` | Age, sex, pregnancy status | 3,753,760 | 3,833,200 | [G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/DEMO_G.htm), [H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/DEMO_H.htm) |
| `BMX` | Height and body mass index | 1,946,720 | 2,045,520 | [G](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BMX_G.htm), [H](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/BMX_H.htm) |

The eight files total 285,342,640 bytes (272 MiB); the downloads checked on 2026-12-09 were byte-identical to the copies used for the manuscript.
Existing files are never overwritten, and a response without a SAS transport header is rejected.
Every script that reads raw data accepts `--raw-dir DIR`, so an existing copy with the same `<cycle>/<FILE>_<suffix>.xpt` layout can be used instead.

## Running the pipeline

Run from the repository root with the environment of `environment.yml` and the `simexsir` package installed.

```sh
python nhanes/01_download.py     # or skip and pass --raw-dir to 02
python nhanes/02_prepare.py
python nhanes/03_fit.py
python nhanes/04_interpret.py
python nhanes/05_figures.py
python nhanes/06_tables.py
```

Intermediate arrays and CSV summaries go to `outputs/nhanes/intermediate/`, and manuscript assets go to `outputs/nhanes/`.
`06_tables.py` ends by printing every number quoted in the NHANES text with its reproduced value.

## Steps and settings

- `02_prepare.py` keeps adults aged 20-79 with monitor status 1, non-dominant wrist placement, no recorded pregnancy (missing status retained), and complete sex, height, and BMI; it then requires six valid noon-to-noon windows from day 2 to day 8, leaving $n=5554$.
  Window validity and predictor definitions are in `wrist.window_features`.
  Weekday and window-position effects are removed by one joint OLS fit with sum-to-zero contrasts, predictors are divided by their pooled SD (denominator $6n-1$), and age and the participant-mean predictors are residualized on an intercept, sex, height, and BMI.
- `03_fit.py` uses ten quantile slices of the age residual and $d=1$ in every fit.
  References average the SIR projectors of all $\binom{6}{k}$ window subsets for $k=1$ (naive), 2, 3, 6.
  $\widehat\Sigma_U$ is the pooled within-participant covariance with denominator $5n$.
  SIMEXSIR runs separately for each window on the grid $\tau\in\lbrace 0,0.5,1,1.5,2\rbrace$ with 100 Gaussian pseudo-error draws reused across the grid, seeded by child $j$ of `SeedSequence([20261031, 1])`; each path is extrapolated quadratically to $\tau=-1/2,-2/3,-5/6,-1$, and the six window directions are combined by averaging their projectors.
  Plug-in and adjusted-surrogate SIR subtract $\Delta=\widehat\Sigma_U$ for the full correction and $\Delta_k=(1-1/k)\widehat\Sigma_U$ for the comparison with the $k$-window reference, with the same projector averaging.
- `04_interpret.py` orients $\widehat b_6$ so its score is positively correlated with age and aligns all directions to it; scores use the six-window mean predictors.
  The age regressions use an intercept, sex, height, and BMI in every model; the splines are centered natural cubic splines (`patsy` `cr`, 4 df, quartile knots, observed boundaries).
  Groups come from one-dimensional K-means (4 groups, 50 starts, seed 20261101), with Ward ordering within groups for the heatmap.

## Assets

| Manuscript asset | Script | Output in `outputs/nhanes/` |
| --- | --- | --- |
| `fig:wrist-age-correction` (a) sine distance to $k$-window references | `05_figures.py` | `fig_wrist-age-correction_a.png` |
| `fig:wrist-age-correction` (b) coefficient differences at $\tau=-5/6$ | `05_figures.py` | `fig_wrist-age-correction_b.png` |
| `fig:wrist-age-correction` (c) score agreement at $\tau=-5/6$ | `05_figures.py` | `fig_wrist-age-correction_c.png` |
| `fig:wrist-age-interpretation` (a) partial $R^2$ of seven models | `05_figures.py` | `fig_wrist-age-interpretation_a.png` |
| `fig:wrist-age-interpretation` (b) score distribution and groups | `05_figures.py` | `fig_wrist-age-interpretation_b.png` |
| `fig:wrist-age-interpretation` (c) participant predictor heatmap | `05_figures.py` | `fig_wrist-age-interpretation_c.png` |
| `fig:wrist-age-interpretation` (d) age distributions by group | `05_figures.py` | `fig_wrist-age-interpretation_d.png` |
| `fig:wrist-error-covariance` | `05_figures.py` | `fig_wrist-error-covariance.png` |
| `tab:wrist-reference-comparisons` | `06_tables.py` | `tab_wrist-reference-comparisons.csv` |
| `tab:wrist-full-correction-directions` | `06_tables.py` | `tab_wrist-full-correction-directions.csv` |
| `tab:wrist-score-strata` | `06_tables.py` | `tab_wrist-score-strata.csv` |
| Numbers quoted in the text | `06_tables.py` | `nhanes_text_numbers.csv` |

Figures use a plain common style rather than the manuscript layout; the numerical content of each panel is unchanged.
Distances in the figures and tables are unsquared sine distances.

## Cost

Measured on a laptop in December 2026; times vary with machine load.

| Script | Runtime | Peak memory | Disk written |
| --- | ---: | ---: | ---: |
| `01_download.py` | 26 s (network) | 82 MB | 272 MiB |
| `02_prepare.py` | 34-55 s | 0.7 GB | 3.6 MB |
| `03_fit.py` | 1 s | 90 MB | 25 kB |
| `04_interpret.py` | 1.5 s | 200 MB | 0.6 MB |
| `05_figures.py` | 1.5 s | 170 MB | 0.5 MB |
| `06_tables.py` | under 1 s | 65 MB | 5 kB |

All outputs together occupy 4.6 MB.

## Notes on the implementation

The SIMEXSIR paths come from `simexsir.simulation_path`, which forms the SIR moments of each pseudo-sample from cross moments instead of refitting it; its pseudo-errors are drawn in a fixed order from fixed seed streams.
Plug-in and adjusted-surrogate fits use `repro.comparators.comparison_fits`; an undefined fit stops the pipeline instead of being dropped.
The age histograms use two-year bins, as in the manuscript figure.

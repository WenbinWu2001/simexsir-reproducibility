# Reproducibility code for SIMEXSIR

Last updated on: 2026-12-09

This repository regenerates every figure sub-panel and every table of the SIMEXSIR manuscript and its appendices.
The method itself is the separate `simexsir` package (version 0.1.0); every pipeline here calls it, and the comparator corrections that are not part of the method (plug-in, regularized plug-in, and adjusted surrogate) are in `repro/comparators.py`.

Figures are written as one PNG file per sub-panel in a plain style, and tables as plain CSV files.
The manuscript's panel layouts, table formatting, and typesetting are not reproduced.
Simulation results agree with the manuscript within Monte Carlo error; the data analyses reproduce the manuscript values to their printed precision.

## Installation

The code was run with Python 3.10 and the pinned versions in `pyproject.toml` and `environment.yml`.

```bash
conda env create -f environment.yml
conda activate simexsir-repro
pip install -e .
```

`pip install -e .` also installs the `simexsir` package, version 0.1.0, from [its repository](https://github.com/WenbinWu2001/simexsir-package).
The spatial transcriptomics export step also needs R (tested with 4.5.3) and its `Matrix` package; no other R package is used.

## Layout

| Folder | Manuscript part | Instructions |
| --- | --- | --- |
| `intro/` | Introduction illustration | [intro/README.md](intro/README.md) |
| `simulations/` | Simulation studies and their appendices | [simulations/README.md](simulations/README.md) |
| `nhanes/` | NHANES wrist accelerometry application and appendix | [nhanes/README.md](nhanes/README.md) |
| `st/` | Spatial transcriptomics application and appendices | [st/README.md](st/README.md) |
| `repro/` | Shared output paths, plotting style, and comparator corrections | |

Every script starts with a docstring giving its goal, steps, command, defaults, and measured cost.
Run every command from the repository root.
Outputs go to `outputs/<part>/` and downloaded data to `data/<dataset>/`; both are ignored by Git.
Set `SIMEXSIR_REPRO_OUTPUTS` to write outputs elsewhere.

## Manuscript assets

| Label | Content | Script | Output under `outputs/` |
| --- | --- | --- | --- |
| `fig:introduction-sir-illustration` | Population SIR subspaces under rotation and invariance, six panels | `intro/01_illustration.py` | `intro/fig_introduction-sir-illustration_*.png` |
| `fig:sim-sir-bias-sampling-unified` | SIR bias, bounds, and sampling rate, eight panels | `simulations/04_figures.py` | `simulations/figures/fig_sim-sir-bias-sampling-unified_*.png` |
| `fig:sim-simex-comparison-unified` | SIMEX paths and paired distance differences, four panels | `simulations/04_figures.py` | `simulations/figures/fig_sim-simex-comparison-unified_*.png` |
| `fig:additional-sir` | SIR loss against $n$ for six response models | `simulations/04_figures.py` | `simulations/figures/fig_additional-sir_*.png` |
| `fig:additional-calibration-comparison` | Estimated- minus known-covariance losses | `simulations/04_figures.py` | `simulations/figures/fig_additional-calibration-comparison.png` |
| `tab:sim-plugin-unified` | Method comparison in six scenarios | `simulations/05_tables.py` | `simulations/tables/tab_sim-plugin-unified.csv` |
| `tab:additional-models`, `tab:additional-sir-diagnostics` | Response models and clean sliced eigengaps | `simulations/05_tables.py` | `simulations/tables/tab_additional-sir-diagnostics.csv` |
| `tab:additional-comparison` | Method comparison across response models | `simulations/05_tables.py` | `simulations/tables/tab_additional-comparison.csv` |
| `tab:additional-grids` | Simulation versus deterministic grid | `simulations/05_tables.py` | `simulations/tables/tab_additional-grids.csv` |
| `tab:app-sim-comparison-scenarios` | The six comparison scenarios | `simulations/05_tables.py` | `simulations/tables/tab_app-sim-comparison-scenarios.csv` |
| `fig:wrist-age-correction` | Distances to window references, coefficient differences, score agreement | `nhanes/05_figures.py` | `nhanes/fig_wrist-age-correction_{a,b,c}.png` |
| `fig:wrist-age-interpretation` | Partial $R^2$, score groups, predictor heatmap, ages | `nhanes/05_figures.py` | `nhanes/fig_wrist-age-interpretation_{a,b,c,d}.png` |
| `fig:wrist-error-covariance` | Estimated error covariance | `nhanes/05_figures.py` | `nhanes/fig_wrist-error-covariance.png` |
| `tab:wrist-reference-comparisons` | Distances to window references | `nhanes/06_tables.py` | `nhanes/tab_wrist-reference-comparisons.csv` |
| `tab:wrist-full-correction-directions` | Fully corrected directions | `nhanes/06_tables.py` | `nhanes/tab_wrist-full-correction-directions.csv` |
| `tab:wrist-score-strata` | Score groups | `nhanes/06_tables.py` | `nhanes/tab_wrist-score-strata.csv` |
| `fig:st-gene-ranking` | Naive ranks, rank changes, two gene maps, cell-type groups | `st/08_figures.py` | `st/fig_st-gene-ranking_{a,b,c,d}.png` |
| `fig:st-example-genes` | Maps of four example genes | `st/08_figures.py` | `st/fig_st-example-genes_*.png` |
| `tab:st-error-signal` | Mean ranks by error and spatial signal | `st/09_tables.py` | `st/tab_st-error-signal.csv` |
| `tab:st-quadratic` | Quadratic against cubic extrapolation | `st/09_tables.py` | `st/tab_st-quadratic.csv` |

The numbers quoted in the text of the two data applications are collected in `nhanes/nhanes_text_numbers.csv` and `st/st_quoted_numbers.csv`.

## Data

| Dataset | Source | Size | How to obtain |
| --- | --- | ---: | --- |
| NHANES 2011-2014: `PAXHD`, `PAXHR`, `DEMO`, `BMX` | Centers for Disease Control and Prevention | 272 MiB | `python nhanes/01_download.py` |
| seqFISH mouse embryos (Lohoff et al., 2022) | Cancer Research UK Cambridge Institute | 35 MB | `python st/01_download.py`, then `Rscript --vanilla st/02_export.R` |
| Mouse gastrulation atlas (Pijuan-Sala et al., 2019) | Cancer Research UK Cambridge Institute | 1.53 GB | `python st/01_download.py --atlas` |

The download scripts never overwrite existing files; NHANES files must carry a SAS transport header, and the seqFISH and atlas files must have their recorded sizes; the URLs, byte counts, and citations are in the part READMEs.
The simulations and the introduction illustration need no data.

## Cost

Measured on an 8-core laptop on 2026-12-09; memory is peak resident memory.

| Part | Runtime | Peak memory | Disk |
| --- | ---: | ---: | ---: |
| `intro/` | 2 s | 0.2 GB | under 1 MB |
| `simulations/` | about 3.5 min with 6 workers (15 CPU-minutes) | 0.4 GB | 9 MB |
| `nhanes/` | about 1.5 min, including the download | 0.7 GB | 272 MiB data, 4.6 MB outputs |
| `st/` without the atlas | about 2.5 min, including the download | 1.1 GB | 100 MB data, 4 MB outputs |
| `st/06_atlas_celltypes.py` and its download | 4.4 min | 0.9 GB | 1.53 GB data |

Per-script figures are in each part's README.

## Implementation notes

- The SIMEXSIR paths use `simexsir.simulation_path`, which reuses each replicate's pseudo-errors across the grid and forms the SIR moments of every pseudo-sample from cross moments instead of refitting.
- The spatial transcriptomics fit centers each pseudo-sample within each embryo, as the observed data are centered, so `st/05_fit.py` runs its own loop over replicates with the package's `sir_moments`, `sir_from_moments`, and `extrapolate_projectors`; a built-in check reproduces `simexsir.simulation_path` on one embryo.
- All random streams are seeded, so a rerun gives identical outputs on the same platform.

## License

MIT; see [LICENSE](LICENSE).

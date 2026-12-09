"""Stage 5: manuscript simulation tables as plain CSV files.

Goal: write the numerical content of the five simulation tables of the
manuscript, one CSV per LaTeX label, without formatting.

Tables (``outputs/simulations/tables/``):
- ``tab_sim-plugin-unified.csv``: mean squared sine loss d(B, beta)^2 and its
  Monte Carlo standard error, both x 10^3, for the seven comparison methods
  and clean-data SIR in the six scenarios of the main model, with successful
  and attempted fits. Means of undefined fits are conditional on the
  successful replications (the unregularized plug-in under poor
  conditioning); ``smallest_mean`` marks the smallest mean among the seven
  comparison methods (bold in the manuscript).
- ``tab_additional-sir-diagnostics.csv``: response function, d, r, and the
  clean sliced SIR eigengap gamma_r under the diagonal Sigma_X, from the
  reference samples (stage 1).
- ``tab_additional-comparison.csv``: the same loss for the main, linear,
  folded, partial two-index (identifiable component), two-index, and
  three-index models under strong rotation with m = 250, without the
  regularized plug-in.
- ``tab_additional-grids.csv``: simulation-grid and deterministic-grid
  SIMEXSIR losses and their paired deterministic-minus-simulation
  differences (x 10^3) for the six scenarios, with estimated Sigma_U.
- ``tab_app-sim-comparison-scenarios.csv``: the six scenarios, generated from
  ``config.json`` (predictor covariance, its condition number, error
  correlation xi, error variance ratio, and calibration pairs m).

Command from the repository root:
    python simulations/05_tables.py
No options. Reads ``outputs/simulations/summaries/`` and
``outputs/simulations/references/reference_diagnostics.csv``.

Measured on an 8-core Apple laptop with the full run: 0.3 s, peak resident
memory 0.07 GB, disk 28 KB.
"""

import csv

import numpy as np
import pandas as pd

import study

C = study.CONFIG
SCALE = 1000
NAMES = {"naive": "Naive SIR", "adjusted": "Adjusted surrogate", "plugin": "Plug-in",
         "regularized": "Regularized plug-in", "linear": "Linear SIMEXSIR",
         "quadratic": "Quadratic SIMEXSIR", "cubic": "Cubic SIMEXSIR", "clean": "Clean-data SIR"}
FUNCTIONS = {"main": "sin(5 Z1) + Z1^3", "linear": "Z1", "symmetric": "Z1^2", "folded": "|Z1| + 0.3 Z1",
             "partial2": "Z1 + Z2^2", "full2": "Z1 + Z2 + Z2^2", "full3": "Z1 + Z2 + Z2^2 + Z3^3"}
MODEL_NAMES = {"main": "Main", "linear": "Linear", "symmetric": "Square", "folded": "Folded",
               "partial2": "Partial two-index", "full2": "Two-index", "full3": "Three-index"}
SIGMA_SYMBOLS = {"isotropic": "9 I_10", "diagonal": "D", "condition300": "D_300"}


def write_csv(name, rows):
    path = study.output_dir("simulations", "tables") / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def loss_cells(summary, columns, methods):
    """One row per (column, method), with the smallest mean among non-clean methods."""
    rows = []
    for keys, extra in columns:
        cell = summary
        for key, value in keys.items():
            cell = cell[cell[key] == value]
        block = []
        for method in methods:
            found = cell[cell.method == method]
            if len(found) != 1:
                raise ValueError(f"expected one summary row for {keys}, {method}; found {len(found)}")
            r = found.iloc[0]
            note = ""
            if r.successful < r.attempted:
                note = (f"mean conditional on {r.successful}/{r.attempted} defined fits; "
                        f"undefined: {r.failure_reasons}")
            block.append(dict(extra, method=method, method_label=NAMES[method],
                              mean_x1000=SCALE * r["mean"], mcse_x1000=SCALE * r.mcse,
                              successful=int(r.successful), attempted=int(r.attempted), note=note))
        candidates = [b for b in block if b["method"] != "clean" and np.isfinite(b["mean_x1000"])]
        best = min(candidates, key=lambda b: b["mean_x1000"])
        for b in block:
            b["smallest_mean"] = b is best
        rows += block
    reduced = sum(r["attempted"] != C["replications"] for r in rows)
    if reduced:
        print(f"WARNING: {reduced} of {len(rows)} entries have fewer than {C['replications']} "
              "attempted replications (reduced run)")
    return rows


def main():
    summaries = study.output_dir("simulations", "summaries")
    methods = pd.read_csv(summaries / "method_summary.csv")
    methods = methods[methods.loss_component.isin(["full", "identifiable"])]

    columns = [(dict(model="main", geometry=row["geometry"], covariance_input=f"m{row['m']}",
                     loss_component="full"),
                dict(scenario=row["scenario"], geometry=row["geometry"], calibration_pairs=row["m"]))
               for row in C["comparison_rows"]]
    write_csv("tab_sim-plugin-unified.csv", loss_cells(methods, columns, study.METHODS + ["clean"]))

    reference = pd.read_csv(study.output_dir("simulations", "references") / "reference_diagnostics.csv")
    rows = []
    for model, spec in C["models"].items():
        ref = reference[(reference.model == model) & (reference.predictor_covariance == "diagonal")].iloc[0]
        rows.append(dict(model=model, model_label=MODEL_NAMES[model], response_function=FUNCTIONS[model],
                         d=spec["d"], r=spec["r"], predictor_covariance="diagonal",
                         gamma_r=ref.sliced_gap_at_r if spec["r"] else "",
                         reference_n=int(ref.reference_n)))
    write_csv("tab_additional-sir-diagnostics.csv", rows)

    columns = [(dict(model=m, geometry="strong_rotation", covariance_input="m250",
                     loss_component="identifiable" if m == "partial2" else "full"),
                dict(model=m, model_label=MODEL_NAMES[m],
                     loss_component="identifiable" if m == "partial2" else "full"))
               for m in ["main", "linear", "folded", "partial2", "full2", "full3"]]
    keep = [m for m in study.METHODS if m != "regularized"] + ["clean"]
    write_csv("tab_additional-comparison.csv", loss_cells(methods, columns, keep))

    grid = pd.read_csv(summaries / "grid_summary.csv")
    rows = []
    for scenario in C["comparison_rows"]:
        cell = grid[(grid.model == "main") & (grid.geometry == scenario["geometry"])
                    & (grid.covariance_input == f"m{scenario['m']}")]
        for method in study.SIMEX_DEGREES:
            r = cell[cell.method == method].iloc[0]
            if r.paired < r.attempted:
                print(f"WARNING: grid {scenario['scenario']} {method}: {r.paired}/{r.attempted} paired")
            rows.append(dict(scenario=scenario["scenario"], calibration_pairs=scenario["m"], degree=method,
                             **{f"{k}_x1000": SCALE * r[k] for k in
                                ["simulation_mean", "simulation_mcse", "deterministic_mean",
                                 "deterministic_mcse", "difference_mean", "difference_mcse"]},
                             relative_difference=r.difference_mean / r.simulation_mean,
                             paired=int(r.paired), attempted=int(r.attempted)))
    write_csv("tab_additional-grids.csv", rows)

    rows = []
    for scenario in C["comparison_rows"]:
        spec = C["geometries"][scenario["geometry"]]
        sigma = np.diag(study.predictor_covariance(spec["sx"]))
        rows.append(dict(scenario=scenario["scenario"], geometry=scenario["geometry"],
                         predictor_covariance=spec["sx"], sigma_x=SIGMA_SYMBOLS[spec["sx"]],
                         sigma_x_condition_number=float(sigma.max() / sigma.min()),
                         sigma_x_trace=float(sigma.sum()), xi=spec["coupling"],
                         error_variance_ratio=spec["error_ratio"], calibration_pairs=scenario["m"]))
    write_csv("tab_app-sim-comparison-scenarios.csv", rows)


if __name__ == "__main__":
    main()

"""Stage 3: gather replication blocks and compute Monte Carlo summaries.

Goal: turn the per-replication losses of every available cell into the
compact summaries that the tables and the aggregate figure panels read.

Steps:
1. Load all block files of each manuscript cell, checking that blocks do not
   overlap and share one set of settings; warn when a cell has fewer than 400
   replications or uses a reduced R or reference sample.
2. For each cell, covariance input, method, and loss component: the mean over
   successful fits, its Monte Carlo standard error sd / sqrt(k), and the
   attempted, successful, and failed counts. Undefined fits are counted with
   their reasons and also printed, never dropped silently.
3. Paired estimated-minus-known covariance differences per method, over the
   replications where both fits are defined.
4. SIR experiment summaries for every sample size and error level.
5. Paired deterministic-minus-simulation grid differences.

Command from the repository root:
    python simulations/03_summarize.py
No options. Outputs under ``outputs/simulations/summaries/``:
``method_summary.csv``, ``covariance_differences.csv``, ``sir_summary.csv``,
``grid_summary.csv``, and ``run_inventory.csv``.

Measured on an 8-core Apple laptop with the full run: 1 s, peak resident
memory 0.16 GB, disk 0.3 MB.
"""

import csv

import numpy as np

import study

C = study.CONFIG


def write_csv(name, rows):
    path = study.output_dir("simulations", "summaries") / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def reason_text(reasons):
    found, counts = np.unique(reasons[reasons != ""], return_counts=True)
    return "; ".join(f"{r} (x{c})" for r, c in zip(found, counts))


def main():
    cells = study.available_cells()
    missing = [c for c in study.MANUSCRIPT_CELLS if c not in cells]
    if missing:
        print(f"WARNING: no replications for {len(missing)} manuscript cells: {missing}")
    method_rows, difference_rows, sir_rows, grid_rows, inventory = [], [], [], [], []
    for model, geometry in cells:
        data = study.load_cell(model, geometry)
        settings, reps = data["settings"], data["replication"]
        complete = (len(reps) == C["replications"] and settings["pseudo_samples"] == C["pseudo_samples"]
                    and settings["reference_n"] == C["reference_n"])
        if not complete:
            print(f"WARNING: {model}/{geometry} is a reduced run: {len(reps)} replications, "
                  f"R={settings['pseudo_samples']}, reference N={settings['reference_n']}")
        inventory.append(dict(model=model, geometry=geometry, replications=len(reps),
                              first_replication=int(reps[0]), last_replication=int(reps[-1]),
                              pseudo_samples=settings["pseudo_samples"], reference_n=settings["reference_n"],
                              manuscript_scale=complete, cpu_seconds=float(data["elapsed_seconds"].sum())))
        base = dict(model=model, geometry=geometry)
        losses, reasons = data["comparison_losses"], data["fit_reasons"]
        for ci, name in enumerate(study.INPUTS):
            for mi, method in enumerate(study.METHODS + ["clean"]):
                values = data["clean_losses"] if method == "clean" else losses[:, ci, mi]
                why = data["clean_reason"] if method == "clean" else reasons[:, ci, mi]
                for k, component in enumerate(study.COMPONENTS):
                    row = dict(base, covariance_input=name, method=method, loss_component=component,
                               **study.summarize(values[:, k]))
                    if method != "clean":
                        row["indefinite_clean_covariance"] = int(data["indefinite_clean_covariance"][:, ci].sum())
                    row["failure_reasons"] = reason_text(why)
                    method_rows.append(row)
                    if component == "full" and row["failed"]:
                        print(f"undefined fits: {model}/{geometry} {name} {method}: "
                              f"{row['failed']}/{row['attempted']} ({row['failure_reasons']})")
            if ci > 0:
                for mi, method in enumerate(study.METHODS):
                    difference_rows.append(dict(base, method=method, covariance_input=name,
                                                contrast="estimated-minus-known",
                                                **study.summarize(losses[:, ci, mi, 0] - losses[:, 0, mi, 0])))
            simulation = losses[:, ci, 4:, 0]
            deterministic = data["grid_losses"][:, ci, :, 0]
            for j, method in enumerate(study.SIMEX_DEGREES):
                paired = np.isfinite(simulation[:, j]) & np.isfinite(deterministic[:, j])
                row = dict(base, covariance_input=name, method=method, attempted=len(reps),
                           paired=int(paired.sum()),
                           simulation_failures=int((~np.isfinite(simulation[:, j])).sum()),
                           deterministic_failures=int((~np.isfinite(deterministic[:, j])).sum()),
                           max_tau0_naive_gap=float(np.nanmax(data["grid_naive_gap"][:, ci])))
                for label, values in (("simulation", simulation[paired, j]),
                                      ("deterministic", deterministic[paired, j]),
                                      ("difference", deterministic[paired, j] - simulation[paired, j])):
                    stat = study.summarize(values)
                    row[f"{label}_mean"], row[f"{label}_mcse"] = stat["mean"], stat["mcse"]
                grid_rows.append(row)
        su_trace = np.trace(study.covariance_pair(model, geometry)[1])
        sx_trace = np.trace(study.covariance_pair(model, geometry)[0])
        for i, n in enumerate(C["sir_n"]):
            for j, rho in enumerate(C["rho"]):
                for k, component in enumerate(study.COMPONENTS):
                    row = dict(base, n=n, rho=rho, error_to_signal_ratio=rho * su_trace / sx_trace,
                               loss_component=component, **study.summarize(data["sir_losses"][:, i, j, k]))
                    if k == 0:
                        sampling = study.summarize(data["sir_sampling_losses"][:, i, j])
                        row["sampling_mean"], row["sampling_mcse"] = sampling["mean"], sampling["mcse"]
                        row["failure_reasons"] = reason_text(data["sir_reasons"][:, i, j])
                    sir_rows.append(row)
    write_csv("method_summary.csv", method_rows)
    write_csv("covariance_differences.csv", difference_rows)
    write_csv("sir_summary.csv", sir_rows)
    write_csv("grid_summary.csv", grid_rows)
    write_csv("run_inventory.csv", inventory)
    gap = max(r["max_tau0_naive_gap"] for r in grid_rows)
    print(f"check: deterministic grid at tau=0 reproduces naive SIR, max |difference| {gap:.2e}")


if __name__ == "__main__":
    main()

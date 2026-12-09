"""Stage 1: reference samples for response noise, slice cutpoints, and eigengaps.

Goal: for each response model and predictor covariance the manuscript uses,
draw one independent reference sample of 10^6 observations and fix the
quantities that every replication reuses.

Steps:
1. Draw X ~ N_10(0, Sigma_X) and evaluate the response signal g(B0' X).
2. Estimate Var(g) with divisor N - 1 and set the response-noise variance to
   Var(g) / 10, so the response signal-to-noise ratio is 10.
3. Draw the response noise, take the nine empirical decile cutpoints of Y
   (NumPy linear quantiles), and slice with ``simexsir.slice_labels``.
4. Estimate the clean slice-mean covariance A and the clean sliced SIR
   eigenvalues of Sigma_X^{-1/2} A Sigma_X^{-1/2} with the generating Sigma_X.
5. Save one NPZ per (model, Sigma_X) and ``reference_diagnostics.csv``.

Nine references are built: the main model under the isotropic, diagonal, and
condition-300 covariances, and the six additional models under the diagonal
covariance, which also supplies the eigengap table for all seven models.

Command from the repository root:
    python simulations/01_reference.py
Options: ``--reference-n N`` (default 1000000 from config.json) for a reduced test.

Outputs (under ``outputs/simulations/``): ``references/<model>_<sigma>.npz``
and ``references/reference_diagnostics.csv``.

Measured on an 8-core Apple laptop (one process, N = 10^6): 3.3 s for all
nine references, peak resident memory 0.37 GB, disk 44 KB.
"""

import argparse
import csv
import time

import study


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-n", type=int, default=study.CONFIG["reference_n"])
    args = parser.parse_args()
    if args.reference_n != study.CONFIG["reference_n"]:
        print(f"WARNING: reduced reference sample N={args.reference_n} "
              f"(manuscript uses {study.CONFIG['reference_n']})")
    rows = []
    for model, sx_name in study.reference_pairs(study.MANUSCRIPT_CELLS):
        started = time.perf_counter()
        ref = study.build_reference(model, sx_name, args.reference_n)
        study.save_npz(study.reference_path(model, sx_name), ref)
        row = dict(model=model, predictor_covariance=sx_name, reference_n=args.reference_n,
                   signal_variance=float(ref["signal_variance"]),
                   signal_variance_mcse=float(ref["signal_variance_mcse"]),
                   noise_variance=float(ref["noise_variance"]),
                   sliced_gap_at_d=float(ref["sliced_gap_at_d"]),
                   sliced_gap_at_r=float(ref["sliced_gap_at_r"]),
                   min_slice_count=int(ref["slice_counts"].min()))
        row.update({f"cutpoint_{j + 1}": float(c) for j, c in enumerate(ref["cutpoints"])})
        row.update({f"eigenvalue_{j + 1}": float(v) for j, v in enumerate(ref["clean_sliced_eigenvalues"])})
        rows.append(row)
        print(f"reference {model}/{sx_name}: noise variance {row['noise_variance']:.6g}, "
              f"gap_r {row['sliced_gap_at_r']:.4g} ({time.perf_counter() - started:.1f} s)", flush=True)
    path = study.output_dir("simulations", "references") / "reference_diagnostics.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

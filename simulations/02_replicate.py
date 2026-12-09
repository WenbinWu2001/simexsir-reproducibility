"""Stage 2: paired simulation replications, in blocks that can run in parallel.

Goal: run the 400 replications of each manuscript cell and store, per
replication, only the numbers that the summaries, figures, and tables use.

A cell is a (response model, covariance geometry) pair. The manuscript uses
11 cells: the main model in all five geometries (invariance, weak_rotation,
strong_rotation, larger_error, poor_conditioning) and the six additional models
(linear, symmetric, folded, partial2, full2, full3) under strong_rotation.

Each replication (see ``study.run_replication``):
1. Draws X (n up to 10,000), Y with response SNR 10, the observed error U,
   and m = 1000 calibration pairs from fixed seeds; slices Y with the
   reference decile cutpoints.
2. SIR experiment: fits SIR to X + sqrt(rho) U for six sample sizes and seven
   error levels; records the loss to the clean target and, when r = d, the
   sampling loss to the contaminated population subspace.
3. At n = 2000 and rho = 1, for the known Sigma_U and the estimates from
   m = 50, 250, 1000 pairs (``simexsir.error_covariance_from_replicates``):
   naive, adjusted-surrogate, plug-in, and regularized plug-in SIR
   (``repro.comparators``); SIMEXSIR with R = 100 pseudo-samples on
   tau = 0, 0.25, ..., 1.5 and linear, quadratic, cubic extrapolation
   (``simexsir.simulation_path``, ``extrapolate_projectors``); the
   deterministic grid (``simexsir.deterministic_path``); and clean-data SIR.
4. Records squared sine losses (full, identifiable, unidentified), the
   distance path of the averaged projectors, and the reason for every
   undefined fit (for example the plug-in fit when S_W - Sigma_U is not
   positive definite).

Command from the repository root (all 11 cells, 400 replications each):
    python simulations/02_replicate.py --workers 8
Parallel chunks, for example on several machines sharing ``outputs/``:
    python simulations/02_replicate.py --models main --geometries strong_rotation --replications 0:200
    python simulations/02_replicate.py --models main --geometries strong_rotation --replications 200:400
Options: ``--models``, ``--geometries`` (filters of the 11 cells),
``--replications START:STOP`` (default 0:400), ``--block-size`` (default 25
replications per file), ``--workers`` (processes, default 1), and
``--pseudo-samples`` (default R = 100; smaller only for tests). Existing
block files are skipped, so an interrupted run resumes. Each block file
records its settings; stage 3 refuses to mix blocks with different settings.

Outputs: ``outputs/simulations/replications/<model>/<geometry>/rSTART-STOP.npz``.

Measured on an 8-core Apple laptop with the full settings: all 11 x 400 =
4,400 replications took 202 s with ``--workers 6`` (881 CPU-seconds, about
0.2 s per replication); 50 replications on one core took 9 s and 62 MB of
resident memory per process. Disk: 7.5 MB in total, about 1.7 KB per
replication. Extrapolated: about 15 min with ``--workers 1`` and about 2.5 min
with ``--workers 8``.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one BLAS thread per worker process

import argparse  # noqa: E402
import multiprocessing  # noqa: E402
import time  # noqa: E402

import study  # noqa: E402


def parse_range(text):
    start, stop = (int(v) for v in text.split(":"))
    if not 0 <= start < stop:
        raise argparse.ArgumentTypeError("--replications must be START:STOP with 0 <= START < STOP")
    return start, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(study.CONFIG["models"]))
    parser.add_argument("--geometries", nargs="+", choices=list(study.CONFIG["geometries"]))
    parser.add_argument("--replications", type=parse_range, default=(0, study.CONFIG["replications"]))
    parser.add_argument("--block-size", type=int, default=25)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pseudo-samples", type=int, default=study.CONFIG["pseudo_samples"])
    args = parser.parse_args()

    cells = [(m, g) for m, g in study.MANUSCRIPT_CELLS
             if (args.models is None or m in args.models)
             and (args.geometries is None or g in args.geometries)]
    if not cells:
        parser.error("no manuscript cell matches --models and --geometries")
    if args.pseudo_samples != study.CONFIG["pseudo_samples"]:
        print(f"WARNING: R={args.pseudo_samples} pseudo-samples (manuscript uses {study.CONFIG['pseudo_samples']})")
    for model, geometry in cells:
        path = study.reference_path(model, study.CONFIG["geometries"][geometry]["sx"])
        if not path.exists():
            parser.error(f"missing reference {path}; run simulations/01_reference.py first")

    start, stop = args.replications
    tasks, skipped = [], 0
    for model, geometry in cells:
        for first in range(start, stop, args.block_size):
            last = min(first + args.block_size, stop)
            if study.block_path(model, geometry, first, last).exists():
                skipped += 1
            else:
                tasks.append((model, geometry, first, last, args.pseudo_samples))
    print(f"{len(cells)} cells, replications {start}:{stop}, {len(tasks)} blocks to run, "
          f"{skipped} existing blocks skipped, {args.workers} workers", flush=True)

    started = time.perf_counter()
    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            results = pool.imap_unordered(study.run_block, tasks)
            for k, (model, geometry, first, last, seconds) in enumerate(results, 1):
                print(f"[{k}/{len(tasks)}] {model}/{geometry} r{first}-{last}: {seconds:.1f} CPU s, "
                      f"{time.perf_counter() - started:.0f} s elapsed", flush=True)
    else:
        for k, task in enumerate(tasks, 1):
            model, geometry, first, last, seconds = study.run_block(task)
            print(f"[{k}/{len(tasks)}] {model}/{geometry} r{first}-{last}: {seconds:.1f} s", flush=True)
    print(f"done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()

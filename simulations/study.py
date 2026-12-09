"""Shared design, replication, and loading code for the simulation pipeline.

Goal: hold everything the numbered stages share, so that each stage script only
parses its options, calls these functions, and writes its outputs.

Contents:
1. The frozen design from ``config.json``: loadings, response functions,
   predictor and measurement-error covariances, targets, and seeds.
2. The reference sample that fixes the response-noise variance and the decile
   slice cutpoints of each model and predictor covariance.
3. One paired replication, which evaluates the SIR experiment, the SIMEXSIR
   correction, the four comparator corrections, and the deterministic grid on
   the same simulated data.
4. Block files of replications, their loading, and Monte Carlo summaries.

Root command: none; this module is imported by ``simulations/0*_*.py``.
Direct execution performs no analysis.

Conventions follow the analysis behind the manuscript.
All subspaces and losses use the original predictor coordinates.
The loss is the squared Frobenius sine distance ``0.5 * ||P - P0||_F^2``; the
SIMEX figure alone displays its square root.
A fit that is numerically undefined is stored as NaN with its reason and is
counted, never dropped or repaired.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import simexsir as sx

from repro.comparators import REL_TOL, comparison_fits, sine_loss
from repro.paths import OUTPUTS, output_dir

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
P = CONFIG["p"]
INPUTS = ["known"] + [f"m{m}" for m in CONFIG["calibration_sizes"]]
METHODS = ["naive", "adjusted", "plugin", "regularized", "linear", "quadratic", "cubic"]
SIMEX_DEGREES = dict(zip(METHODS[4:], CONFIG["degrees"]))
COMPONENTS = ("full", "identifiable", "unidentified")

# The manuscript uses the main model in all five geometries and the six
# additional models under strong rotation only. The manuscript analysis also fitted
# the other 24 model-geometry cells; none of them enters the manuscript.
MANUSCRIPT_CELLS = ([("main", g) for g in CONFIG["geometries"]]
                    + [(m, "strong_rotation") for m in CONFIG["models"] if m != "main"])


# ---------------------------------------------------------------- design ---

def loadings(model):
    """Fixed, unnormalized p-by-d generating coefficients b_j = (e_j + e_{j+5}) / (3 sqrt 2)."""
    d = CONFIG["models"][model]["d"]
    b = np.zeros((P, d))
    for j in range(d):
        b[j, j] = b[j + 5, j] = 1 / (3 * np.sqrt(2))
    return b


def signal(model, z):
    """Response function g evaluated on an n-by-d array of generating indices."""
    if model == "main":
        return np.sin(5 * z[:, 0]) + z[:, 0] ** 3
    if model == "linear":
        return z[:, 0]
    if model == "symmetric":
        return z[:, 0] ** 2
    if model == "folded":
        return np.abs(z[:, 0]) + 0.3 * z[:, 0]
    out = z[:, 0] + z[:, 1] ** 2
    if model in ("full2", "full3"):
        out = out + z[:, 1]
    if model == "full3":
        out = out + z[:, 2] ** 3
    return out


def predictor_covariance(name):
    """Diagonal predictor covariances with trace 90: 9 I, D = diag(4.5..13.5), D_300."""
    if name == "isotropic":
        diag = np.full(P, 9.0)
    elif name == "diagonal":
        diag = np.arange(4.5, 14)
    elif name == "condition300":
        diag = 300.0 ** (np.arange(P) / 9)
        diag *= 90 / diag.sum()
    else:
        raise ValueError(name)
    return np.diag(diag)


def covariance_pair(model, geometry):
    """Generating Sigma_X and Sigma_U = 9 r_U {I + xi (q e_10' + e_10 q')} of one geometry."""
    spec = CONFIG["geometries"][geometry]
    q = loadings(model)[:, 0]
    q = q / np.linalg.norm(q)
    e = np.eye(P)[:, -1]
    su = 9 * spec["error_ratio"] * (np.eye(P) + spec["coupling"] * (np.outer(q, e) + np.outer(e, q)))
    return predictor_covariance(spec["sx"]), su


def projector(basis):
    """Orthogonal projector onto the column span of a full-rank basis."""
    q, _ = np.linalg.qr(basis)
    return q @ q.T


def targets(model):
    """Central-subspace projector and the projector onto its SIR-identifiable part."""
    b = loadings(model)
    r = CONFIG["models"][model]["r"]
    return projector(b), (projector(b[:, :r]) if r else np.zeros((P, P)))


def seed(model, sx_name, replication, stage, reference=False):
    """PCG64 seed shared by all geometries with the same predictor covariance.

    Replication stages: 1 X, 2 response noise, 3 observed error, 4 and 5 the
    two calibration errors, 6 pseudo-errors, 7 calibration X. Reference stages
    1 and 2 draw the reference X and response noise.
    """
    mi = list(CONFIG["models"]).index(model)
    si = CONFIG["predictor_covariances"].index(sx_name)
    return (CONFIG["seed_base"] + (100_000_000 if reference else 200_000_000)
            + mi * 1_000_000 + si * 100_000 + replication * 100 + stage)


def slice_by_cutpoints(y, cutpoints):
    """Slices (-inf, c1], (c1, c2], ..., (c9, inf) from fixed reference cutpoints."""
    return np.searchsorted(cutpoints, y, side="left")


def losses(estimated, target, identifiable):
    """Squared sine loss and its identifiable and unidentified components.

    For equal-rank projectors the full loss is ``d - tr(P P0)``, which splits
    exactly over the identifiable and unidentified parts of the target.
    """
    full = sine_loss(estimated, target)
    identified = np.trace(identifiable) - np.sum(estimated * identifiable)
    hidden = np.trace(target - identifiable) - np.sum(estimated * (target - identifiable))
    return np.array([full, identified, hidden])


def retract(matrix, dimension):
    """Nearest rank-d projector (largest algebraic eigenvalues); display use only."""
    _, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    basis = vectors[:, -dimension:]
    return basis @ basis.T


def fit_sir(covariance, inverse_mean, dimension):
    """SIR projector from moments, or (None, reason) when the fit is undefined."""
    try:
        basis, _ = sx.sir_from_moments(covariance, inverse_mean, dimension)
    except (sx.FitError, np.linalg.LinAlgError) as exc:
        return None, str(exc)
    return basis @ basis.T, ""


def population_curve(model, geometry, rho):
    """Exact population bias D(rho), global bound G(rho), and local slope a_U.

    D(rho) = ||(I - q q') q_rho|| with q_rho the unit direction of
    (Sigma_X + rho Sigma_U)^{-1} Sigma_X beta; single-index models only.
    """
    sigma_x, sigma_u = covariance_pair(model, geometry)
    q = loadings(model)[:, 0]
    q = q / np.linalg.norm(q)
    action = np.linalg.solve(sigma_x, sigma_u)
    complement = np.eye(P) - np.outer(q, q)
    directions = np.array([np.linalg.solve(sigma_x + t * sigma_u, sigma_x @ q) for t in rho])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return dict(bias=np.linalg.norm(directions @ complement, axis=1),
                global_bound=np.minimum(1, np.asarray(rho) * np.linalg.norm(action, 2)),
                slope=float(np.linalg.norm(complement @ action @ q)))


# ------------------------------------------------------------- reference ---

def reference_pairs(cells):
    """(model, predictor covariance) pairs whose reference samples the cells need."""
    pairs = []
    for model, geometry in cells:
        pair = (model, CONFIG["geometries"][geometry]["sx"])
        if pair not in pairs:
            pairs.append(pair)
    for model in CONFIG["models"]:  # the eigengap table uses D for every model
        if (model, "diagonal") not in pairs:
            pairs.append((model, "diagonal"))
    return pairs


def build_reference(model, sx_name, reference_n):
    """Fix noise variance, decile cutpoints, and clean sliced SIR eigenvalues.

    The signal variance uses divisor N - 1, and the noise variance is that
    estimate divided by the response SNR. The decile cutpoints and the clean
    inverse-mean covariance come from the same reference responses; the clean
    sliced eigenvalues standardize it by the generating Sigma_X.
    """
    sigma = predictor_covariance(sx_name)
    d, r = CONFIG["models"][model]["d"], CONFIG["models"][model]["r"]
    h = CONFIG["slices"]
    x_seed, e_seed = (seed(model, sx_name, 0, stage, reference=True) for stage in (1, 2))
    x = np.random.default_rng(x_seed).normal(size=(reference_n, P)) @ np.linalg.cholesky(sigma).T
    g = signal(model, x @ loadings(model))
    signal_variance = np.var(g, ddof=1)
    noise_variance = signal_variance / CONFIG["response_snr"]
    y = g + np.sqrt(noise_variance) * np.random.default_rng(e_seed).normal(size=reference_n)
    cutpoints = np.quantile(y, np.arange(1, h) / h, method="linear")
    labels = sx.slice_labels(y, h)
    if not np.array_equal(labels, slice_by_cutpoints(y, cutpoints)):
        raise AssertionError("package slices differ from the reference cutpoints")
    _, inverse_mean = sx.sir_moments(x, labels)
    _, spectrum = sx.sir_from_moments(sigma, inverse_mean, d)
    influence = (g - g.mean()) ** 2
    mcse = np.std(influence, ddof=1) / np.sqrt(reference_n)
    return dict(model=np.array(model), sx_name=np.array(sx_name), reference_n=np.array(reference_n),
                x_seed=np.array(x_seed), e_seed=np.array(e_seed),
                signal_variance=np.array(signal_variance), signal_variance_mcse=np.array(mcse),
                noise_variance=np.array(noise_variance), cutpoints=cutpoints,
                slice_counts=np.bincount(labels, minlength=h), clean_sliced_eigenvalues=spectrum,
                sliced_gap_at_d=np.array(spectrum[d - 1] - spectrum[d]),
                sliced_gap_at_r=np.array(spectrum[r - 1] - spectrum[r] if r else np.nan))


def reference_path(model, sx_name):
    return output_dir("simulations", "references") / f"{model}_{sx_name}.npz"


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def save_npz(path, arrays):
    """Write atomically so an interrupted run never leaves a partial file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


# ----------------------------------------------------------- replication ---

def run_replication(model, geometry, replication, reference, pseudo_samples):
    """All manuscript quantities of one paired replication, as compact arrays.

    X, Y, the observed error U, and the calibration pairs reproduce the
    draws of the manuscript analysis exactly (same seeds, stages, and lower Cholesky factors).
    Smaller sample sizes and calibration sizes use nested prefixes. SIMEXSIR
    uses ``simexsir.simulation_path`` with the stage-6 seed for every supplied
    covariance, so the known- and estimated-covariance paths share their
    standard Gaussian pseudo-error draws.
    """
    started = time.perf_counter()
    sigma_x, sigma_u = covariance_pair(model, geometry)
    sx_name = CONFIG["geometries"][geometry]["sx"]
    d, rank = CONFIG["models"][model]["d"], CONFIG["models"][model]["r"]
    n = CONFIG["n"]
    nmax, mmax = max(CONFIG["sir_n"]), max(CONFIG["calibration_sizes"])
    taus = np.asarray(CONFIG["tau"], dtype=float)
    seeds = [seed(model, sx_name, replication, stage) for stage in range(1, 8)]
    rng = [np.random.default_rng(value) for value in seeds]
    chol_x, chol_u = np.linalg.cholesky(sigma_x), np.linalg.cholesky(sigma_u)
    x = rng[0].normal(size=(nmax, P)) @ chol_x.T
    y = (signal(model, x @ loadings(model))
         + rng[1].normal(size=nmax) * np.sqrt(float(reference["noise_variance"])))
    u = rng[2].normal(size=(nmax, P)) @ chol_u.T
    labels = slice_by_cutpoints(y, reference["cutpoints"])
    target, identifiable = targets(model)

    # Clean-data benchmark and the observed sample W = X + U at n = 2000.
    clean, clean_reason = fit_sir(*sx.sir_moments(x[:n], labels[:n]), d)
    clean_losses = losses(clean, target, identifiable) if clean is not None else np.full(3, np.nan)
    w = x[:n] + u[:n]
    s, a = sx.sir_moments(w, labels[:n])

    # Independent calibration pairs W_j1, W_j2 sharing X_j; nested prefixes give m = 50, 250, 1000.
    cal_x = rng[6].normal(size=(mmax, P)) @ chol_x.T
    pairs = np.stack([cal_x + rng[3].normal(size=(mmax, P)) @ chol_u.T,
                      cal_x + rng[4].normal(size=(mmax, P)) @ chol_u.T], axis=1)
    supplied = [sigma_u] + [sx.error_covariance_from_replicates(pairs[:m])
                            for m in CONFIG["calibration_sizes"]]

    ni, nm, nt, nd = len(INPUTS), len(METHODS), len(taus), len(SIMEX_DEGREES)
    comparison = np.full((ni, nm, 3), np.nan)
    reasons = np.full((ni, nm), "", dtype="<U96")
    path_losses = np.full((ni, nt), np.nan)
    grid_losses = np.full((ni, nd, 3), np.nan)
    grid_reasons = np.full(ni, "", dtype="<U96")
    grid_naive_gap = np.full(ni, np.nan)
    clean_min_eigenvalue = np.empty(ni)
    indefinite = np.zeros(ni, dtype=bool)
    for ci, error_covariance in enumerate(supplied):
        fits = comparison_fits(s, a, error_covariance, d,
                               floor_fraction=CONFIG["regularization_floor_fraction"])
        values = np.linalg.eigvalsh((s - error_covariance + (s - error_covariance).T) / 2)
        clean_min_eigenvalue[ci] = values[0]
        indefinite[ci] = values[0] <= REL_TOL * np.max(np.abs(values))
        try:
            path = sx.simulation_path(w, labels[:n], d, error_covariance, taus,
                                      pseudo_samples, random_state=seeds[5])
        except (sx.FitError, np.linalg.LinAlgError, ValueError) as exc:
            for method in SIMEX_DEGREES:
                fits[method] = dict(status="failed", reason=f"simulation path: {exc}")
        else:
            path_losses[ci] = [sine_loss(retract(m, d), target) for m in path]
            for method, degree in SIMEX_DEGREES.items():
                try:
                    fit = sx.extrapolate_projectors(taus, path, degree, d)
                    fits[method] = dict(status="ok", projector=fit.projector)
                except (sx.FitError, np.linalg.LinAlgError) as exc:
                    fits[method] = dict(status="failed", reason=f"extrapolation: {exc}")
        for mi, method in enumerate(METHODS):
            fit = fits[method]
            if fit["status"] == "ok":
                comparison[ci, mi] = losses(fit["projector"], target, identifiable)
            else:
                reasons[ci, mi] = fit["reason"]
        # Deterministic grid: SIR of (S_W + tau Sigma_U, A_W), same weights and retraction.
        try:
            grid = sx.deterministic_path(s, a, error_covariance, taus, d)
        except (sx.FitError, np.linalg.LinAlgError) as exc:
            grid_reasons[ci] = str(exc)
        else:
            if fits["naive"]["status"] == "ok":
                grid_naive_gap[ci] = np.abs(grid[0] - fits["naive"]["projector"]).max()
            for j, degree in enumerate(SIMEX_DEGREES.values()):
                fit = sx.extrapolate_projectors(taus, grid, degree, d)
                grid_losses[ci, j] = losses(fit.projector, target, identifiable)

    # SIR experiment: W_rho = X + sqrt(rho) U on the sample-size and error-level grids.
    sir_n, rhos = CONFIG["sir_n"], CONFIG["rho"]
    sir_losses = np.full((len(sir_n), len(rhos), 3), np.nan)
    sir_sampling = np.full((len(sir_n), len(rhos)), np.nan)
    sir_reasons = np.full((len(sir_n), len(rhos)), "", dtype="<U96")
    contaminated = ([projector(np.linalg.solve(sigma_x + rho * sigma_u, sigma_x @ loadings(model)))
                     for rho in rhos] if rank == d else None)
    for i, size in enumerate(sir_n):
        for j, rho in enumerate(rhos):
            estimate, reason = fit_sir(*sx.sir_moments(x[:size] + np.sqrt(rho) * u[:size],
                                                        labels[:size]), d)
            if estimate is None:
                sir_reasons[i, j] = reason
                continue
            sir_losses[i, j] = losses(estimate, target, identifiable)
            if contaminated is not None:  # a rank-d contaminated target exists only if r = d
                sir_sampling[i, j] = sine_loss(estimate, contaminated[j])
    return dict(replication=np.array(replication), comparison_losses=comparison, fit_reasons=reasons,
                clean_losses=clean_losses, clean_reason=np.array(clean_reason, dtype="<U96"),
                path_losses=path_losses, grid_losses=grid_losses, grid_reasons=grid_reasons,
                grid_naive_gap=grid_naive_gap, clean_min_eigenvalue=clean_min_eigenvalue,
                indefinite_clean_covariance=indefinite, supplied_traces=np.trace(supplied, axis1=1, axis2=2),
                sir_losses=sir_losses, sir_sampling_losses=sir_sampling, sir_reasons=sir_reasons,
                slice_counts=np.bincount(labels[:n], minlength=CONFIG["slices"]),
                elapsed_seconds=np.array(time.perf_counter() - started))


# ---------------------------------------------------------------- blocks ---

def cell_dir(model, geometry):
    return OUTPUTS / "simulations" / "replications" / model / geometry


def block_path(model, geometry, start, stop):
    return output_dir("simulations", "replications", model, geometry) / f"r{start:04d}-{stop:04d}.npz"


def run_block(task):
    """Run replications [start, stop) of one cell and save them as one block file."""
    model, geometry, start, stop, pseudo_samples = task
    sx_name = CONFIG["geometries"][geometry]["sx"]
    reference = load_npz(reference_path(model, sx_name))
    results = [run_replication(model, geometry, rep, reference, pseudo_samples)
               for rep in range(start, stop)]
    block = {key: np.stack([r[key] for r in results]) for key in results[0]}
    settings = dict(model=model, geometry=geometry, pseudo_samples=pseudo_samples,
                    reference_n=int(reference["reference_n"]), n=CONFIG["n"], tau=CONFIG["tau"],
                    inputs=INPUTS, methods=METHODS, sir_n=CONFIG["sir_n"], rho=CONFIG["rho"])
    block["settings"] = np.array(json.dumps(settings))
    save_npz(block_path(model, geometry, start, stop), block)
    return model, geometry, start, stop, float(block["elapsed_seconds"].sum())


def load_cell(model, geometry):
    """Concatenate all block files of one cell, sorted by replication.

    Raises if blocks overlap, disagree on settings, or were built from a
    reference sample of a different size than the current reference file.
    """
    files = sorted(cell_dir(model, geometry).glob("r*-*.npz"))
    if not files:
        raise FileNotFoundError(f"no replication blocks for {model}/{geometry}; run 02_replicate.py")
    blocks = [load_npz(f) for f in files]
    settings = {str(b.pop("settings")) for b in blocks}
    if len(settings) != 1:
        raise ValueError(f"{model}/{geometry}: blocks were run with different settings: {settings}")
    settings = json.loads(settings.pop())
    reference = load_npz(reference_path(model, CONFIG["geometries"][geometry]["sx"]))
    if settings["reference_n"] != int(reference["reference_n"]):
        raise ValueError(f"{model}/{geometry}: blocks used reference_n={settings['reference_n']}, "
                         f"current reference has {int(reference['reference_n'])}; rerun 02_replicate.py")
    data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    order = np.argsort(data["replication"])
    data = {key: value[order] for key, value in data.items()}
    if len(np.unique(data["replication"])) != len(data["replication"]):
        raise ValueError(f"{model}/{geometry}: overlapping replication blocks in {cell_dir(model, geometry)}")
    data["settings"] = settings
    return data


def available_cells():
    return [(m, g) for m, g in MANUSCRIPT_CELLS if any(cell_dir(m, g).glob("r*-*.npz"))]


# --------------------------------------------------------------- summary ---

def summarize(values):
    """Mean and Monte Carlo standard error over finite values, with counts."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    k = len(finite)
    return dict(attempted=len(values), successful=k, failed=len(values) - k,
                mean=float(finite.mean()) if k else np.nan,
                mcse=float(finite.std(ddof=1) / np.sqrt(k)) if k > 1 else np.nan)

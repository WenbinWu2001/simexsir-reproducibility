"""Comparator SIR corrections and subspace losses used in the manuscript.

The proposed method itself comes from the ``simexsir`` package; this module
holds only the direct covariance corrections it is compared against.
"""

import numpy as np
import simexsir as sx

REL_TOL = 1e-12


def projector(basis):
    """Orthogonal projector onto the column span of a full-rank basis."""
    q, _ = np.linalg.qr(basis)
    return q @ q.T


def sine_loss(estimated, target):
    """Squared Frobenius sine distance between equal-rank orthogonal projectors."""
    return 0.5 * float(np.sum((estimated - target) ** 2))


def sine_distance(estimated, target):
    """Frobenius sine distance (unsquared) between equal-rank projectors."""
    return float(np.sqrt(sine_loss(estimated, target)))


def _fit(covariance, inverse_mean, dimension):
    try:
        basis, spectrum = sx.sir_from_moments(covariance, inverse_mean, dimension)
        return dict(status="ok", projector=basis @ basis.T, basis=basis, spectrum=spectrum)
    except (sx.FitError, np.linalg.LinAlgError) as exc:
        return dict(status="failed", reason=str(exc))


def comparison_fits(covariance, inverse_mean, error_covariance, dimension, floor_fraction=0.01):
    """Naive, plug-in, regularized plug-in, and adjusted-surrogate SIR.

    Parameters
    ----------
    covariance, inverse_mean : ndarray, shape (p, p)
        Observed predictor covariance and slice-mean covariance.
    error_covariance : ndarray, shape (p, p)
        Supplied measurement-error covariance (known or estimated).
    floor_fraction : float
        The regularized plug-in floors eigenvalues of
        ``covariance - error_covariance`` at this fraction of the largest
        eigenvalue of ``covariance``.

    Returns
    -------
    dict
        Keys ``naive``, ``plugin``, ``regularized``, ``adjusted``; each value
        has ``status`` and, when ``"ok"``, a ``projector``. The plug-in fit is
        undefined (``"failed"``) when the corrected covariance is not positive
        definite. Adjusted-surrogate directions stay in the adjusted predictor
        coordinates ``C Sigma_W^{-1} W`` with ``C = Sigma_W - Sigma_U``, where they estimate the clean
        subspace.
    """
    out = dict(naive=_fit(covariance, inverse_mean, dimension))
    clean = covariance - error_covariance
    clean = (clean + clean.T) / 2
    values, vectors = np.linalg.eigh(clean)
    floor = floor_fraction * np.linalg.eigvalsh(covariance)[-1]
    regularized = (vectors * np.maximum(values, floor)) @ vectors.T
    out["plugin"] = _fit(clean, inverse_mean, dimension)
    out["regularized"] = _fit(regularized, inverse_mean, dimension)
    scale = np.max(np.abs(values))
    if np.min(np.abs(values)) <= REL_TOL * scale:
        out["adjusted"] = dict(status="failed", reason="adjusted transform singular")
    else:
        transform = np.linalg.solve(covariance, clean.T).T
        out["adjusted"] = _fit(transform @ covariance @ transform.T,
                               transform @ inverse_mean @ transform.T, dimension)
    out["clean_covariance_min_eigenvalue"] = float(values[0])
    return out

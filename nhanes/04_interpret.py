"""Compare the fitted directions with the references and describe the SIMEXSIR score.

Goal
    Compute every summary behind the NHANES figures, tables, and text:
    reference agreement, full-correction directions, age regressions, and
    four score groups along the full-correction (tau = -1) SIMEXSIR direction.

Major steps
    1. Orient the six-window reference b_6 so that its score on the six-window
       mean predictors Wbar is positively correlated with chronological age;
       sign-align every other direction to b_6.
    2. Reference comparisons for k = 2, 3, 6: unsquared sine distance to b_k
       and RMSE of Wbar q - Wbar b_k for naive SIR, SIMEXSIR at tau_k = 1/k - 1,
       and the direct corrections with Delta_k = (1 - 1/k) Sigma_U.
    3. Six-window score agreement at tau = -5/6: RMSE, Pearson r, and the
       slope/intercept of comparison score on reference score (OLS).
    4. Age regressions (OLS, intercept, sex, height, BMI in every model):
       covariate baseline; plus Wbar; plus one score (naive, SIMEXSIR, plug-in,
       adjusted); plus a centered natural cubic spline of the SIMEXSIR score
       (patsy ``cr``, 4 df, quartile knots, observed boundaries); plus an
       additive spline of each column of Wbar. Partial R^2 = 1 - SSE/SSE_baseline.
    5. One-dimensional K-means (4 groups, 50 starts, seed 20261101, Lloyd) on
       the SIMEXSIR score, groups numbered by center; Euclidean Ward ordering
       within groups on Wbar / SD(Wbar).

Command (from the repository root)
    python nhanes/04_interpret.py

Defaults
    Reads ``prepared.npz`` and ``fits.npz`` from ``outputs/nhanes/intermediate``;
    writes ``interpretation.npz`` and CSV summaries there.

Cost (measured on a laptop, December 2026)
    About 1.5 s; peak memory 200 MB; disk 0.6 MB.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.cluster import KMeans

from repro.comparators import sine_distance

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist  # noqa: E402

METHODS = ("naive", "simex", "plugin", "adjusted")
SPLINE = "cr(s, knots=knots, lower_bound=lower, upper_bound=upper, constraints='center') - 1"


def outer(q):
    return np.outer(q, q)


def spline_basis(values):
    """Centered natural cubic spline, 4 non-intercept df, quartile knots, observed bounds."""
    env = {"s": values, "knots": np.quantile(values, [.25, .5, .75]),
           "lower": float(values.min()), "upper": float(values.max())}
    basis = np.asarray(dmatrix(SPLINE, env))
    assert basis.shape == (len(values), 4)
    return basis


def score_agreement(reference_score, values):
    """RMSE, Pearson r, and OLS line of a comparison score on the reference score."""
    delta = values - reference_score
    slope, intercept = np.polyfit(reference_score, values, 1)
    return dict(rmse=float(np.sqrt(np.mean(delta ** 2))), slope=slope, intercept=intercept,
                pearson_r=float(np.corrcoef(reference_score, values)[0, 1]))


def main():
    data = wrist.intermediate_dir()
    prepared = dict(np.load(data / "prepared.npz"))
    fits = dict(np.load(data / "fits.npz"))
    W, age, z = prepared["W"], prepared["age"], prepared["z"]
    n, _, p = W.shape
    W_mean = W.mean(axis=1)
    Z = np.column_stack([np.ones(n), z])

    # 1. Orientation: b_6 positively correlated with age; all others aligned to b_6.
    levels = fits["window_counts"].tolist()
    q_reference = fits["reference_directions"][levels.index(6)].copy()
    q_reference *= np.sign(np.corrcoef(W_mean @ q_reference, age)[0, 1])

    def align(q):
        return q if q @ q_reference >= 0 else -q

    references = {k: align(fits["reference_directions"][levels.index(k)]) for k in levels}
    targets = fits["target_taus"].tolist()
    simex = {k: align(fits["simex_directions"][targets.index(1 / k - 1)]) for k in wrist.REFERENCE_WINDOWS}
    full = {"naive": references[1], "simex": align(fits["simex_directions"][targets.index(-1.0)]),
            "plugin": align(fits["plugin_full"]), "adjusted": align(fits["adjusted_full"])}
    Q = np.column_stack([full[m] for m in METHODS])
    scores = {m: W_mean @ q for m, q in full.items()}
    score = scores["simex"]
    reference_score = W_mean @ q_reference
    assert np.corrcoef(score, age)[0, 1] > 0

    # 2. Reference comparisons at matched error levels.
    rows = []
    for i, k in enumerate(wrist.REFERENCE_WINDOWS):
        candidates = {"naive": references[1], "simex": simex[k],
                      "plugin": align(fits["plugin_partial"][i]),
                      "adjusted": align(fits["adjusted_partial"][i])}
        target = references[k]
        for method, q in candidates.items():
            assert q @ target > 0
            rows.append(dict(k=k, method=method, sine_distance=sine_distance(outer(q), outer(target)),
                             score_rmse=float(np.sqrt(np.mean((W_mean @ (q - target)) ** 2)))))
    reference_comparison = pd.DataFrame(rows)

    # 3. Six-window coefficients and score agreement at tau = -5/6.
    coefficients_k6 = pd.DataFrame({"predictor": wrist.FEATURES, "reference": q_reference,
                                    "naive": references[1], "simex": simex[6]})
    agreement = pd.DataFrame([dict(method=m, **score_agreement(reference_score, W_mean @ q))
                              for m, q in (("naive", references[1]), ("simex", simex[6]))])

    # 4. Age regressions.
    basis = spline_basis(score)
    designs = {"Covariate baseline": Z, "Full-predictor OLS": np.column_stack([Z, W_mean])}
    for method, name in (("simex", "SIMEXSIR-score OLS"), ("naive", "Naive-score OLS"),
                         ("plugin", "Plug-in-score OLS"), ("adjusted", "Adjusted-surrogate-score OLS")):
        designs[name] = np.column_stack([Z, scores[method]])
    designs["SIMEXSIR-score spline"] = np.column_stack([Z, basis])
    designs["Full-predictor spline"] = np.column_stack(
        [Z] + [spline_basis(W_mean[:, j]) for j in range(p)])
    sse = {}
    for name, design in designs.items():
        beta, _, rank, _ = np.linalg.lstsq(design, age, rcond=None)
        assert rank == design.shape[1], name
        sse[name] = float(np.sum((age - design @ beta) ** 2))
    total_ss = float(np.sum((age - age.mean()) ** 2))
    regression = pd.DataFrame([dict(model=name, parameters=designs[name].shape[1],
                                    r2=1 - sse[name] / total_ss,
                                    partial_r2=1 - sse[name] / sse["Covariate baseline"])
                               for name in designs])
    assert sse["SIMEXSIR-score spline"] <= sse["SIMEXSIR-score OLS"] + 1e-7
    assert sse["Full-predictor spline"] <= sse["Full-predictor OLS"] + 1e-7

    # Standardized score coefficients and predictor-score correlations.
    predictor_sd = W_mean.std(axis=0, ddof=1)
    W_display = W_mean / predictor_sd
    weights = pd.DataFrame({"predictor": wrist.FEATURES, "direction": full["simex"],
                            "standardized_coefficient": full["simex"] * predictor_sd,
                            "score_correlation": np.corrcoef(np.column_stack([W_mean, score]),
                                                             rowvar=False)[:p, -1]})

    # 5. Score groups and within-group Ward ordering.
    kmeans = KMeans(n_clusters=4, n_init=50, random_state=wrist.KMEANS_SEED, algorithm="lloyd")
    raw_groups = kmeans.fit_predict(score[:, None])
    assert kmeans.n_iter_ < kmeans.max_iter, "K-means reached its iteration limit."
    order = np.argsort(kmeans.cluster_centers_[:, 0])
    label_map = np.empty(4, dtype=int)
    label_map[order] = np.arange(1, 5)
    groups = label_map[raw_groups]
    centers = kmeans.cluster_centers_[order, 0]
    cuts = (centers[:-1] + centers[1:]) / 2
    np.testing.assert_array_equal(groups, np.searchsorted(cuts, score) + 1)
    strata = pd.DataFrame([dict(group=f"C{g}", n=int((groups == g).sum()),
                                percentage=100 * (groups == g).mean(),
                                median_age=np.median(age[groups == g]),
                                age_q25=np.quantile(age[groups == g], .25),
                                age_q75=np.quantile(age[groups == g], .75),
                                score_center=centers[g - 1]) for g in range(1, 5)])
    row_order = np.concatenate([
        np.flatnonzero(groups == g)[leaves_list(linkage(W_display[groups == g], method="ward"))]
        for g in range(1, 5)])
    profiles = pd.DataFrame([dict(group=f"C{g}", **dict(zip(wrist.FEATURES, W_display[groups == g].mean(axis=0))))
                             for g in range(1, 5)])

    # Agreement among the full corrections.
    pairs = pd.DataFrame([dict(first=a, second=b, sine_distance=sine_distance(outer(full[a]), outer(full[b])))
                          for a, b in (("simex", "plugin"), ("simex", "adjusted"), ("plugin", "adjusted"),
                                       ("naive", "simex"), ("naive", "plugin"), ("naive", "adjusted"))])

    np.savez_compressed(
        data / "interpretation.npz", methods=np.array(METHODS), directions=Q, q_reference=q_reference,
        W_mean=W_mean, age=age, predictor_sd=predictor_sd, reference_score=reference_score,
        simex_k6=simex[6], scores=np.column_stack([scores[m] for m in METHODS]),
        groups=groups, centers=centers, cuts=cuts, row_order=row_order,
        error_covariance=fits["error_covariance"], variance_ratio=fits["variance_ratio"])
    for name, table in [("reference_comparison", reference_comparison), ("coefficients_k6", coefficients_k6),
                        ("score_agreement_k6", agreement), ("regression_summary", regression),
                        ("standardized_coefficients", weights), ("score_strata", strata),
                        ("group_profiles", profiles), ("full_correction_distances", pairs)]:
        table.to_csv(data / f"{name}.csv", index=False)
    with pd.option_context("display.width", 140, "display.precision", 4):
        for title, table in [("Reference comparisons", reference_comparison),
                             ("Score agreement with b_6 at tau = -5/6", agreement),
                             ("Age regressions", regression), ("Score groups", strata),
                             ("Full-correction sine distances", pairs)]:
            print(f"\n{title}\n{table.to_string(index=False)}")
    print(f"\nwrote CSV summaries and interpretation.npz to {data}")


if __name__ == "__main__":
    main()

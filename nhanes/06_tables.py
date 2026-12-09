"""Write the NHANES manuscript tables and every number quoted in the NHANES text.

Goal
    Export ``tab:wrist-reference-comparisons``,
    ``tab:wrist-full-correction-directions``, and ``tab:wrist-score-strata``
    as CSV files, and list each number quoted in the NHANES text (main
    section and appendix) and each directional statement next to its
    reproduced value.

Major steps
    1. Reference comparisons: four methods x k = 2, 3, 6, unsquared sine
       distance and score RMSE.
    2. Full-correction directions: naive, SIMEXSIR (tau = -1), plug-in, and
       adjusted-surrogate unit coefficients, sign-aligned to b_6.
    3. Score groups: n, percentage, median age, and age quartiles.
    4. ``nhanes_text_numbers.csv``: each quantity quoted in the text, its
       location, and the reproduced value at the manuscript's precision.

Command (from the repository root)
    python nhanes/06_tables.py

Defaults
    Reads ``outputs/nhanes/intermediate``; writes the CSV files to
    ``outputs/nhanes/``.

Cost (measured on a laptop, December 2026)
    Under 1 s; peak memory 65 MB; disk 5 kB.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist  # noqa: E402

METHOD_NAMES = {"naive": "Naive SIR", "simex": "Quadratic SIMEXSIR",
                "plugin": "Plug-in SIR", "adjusted": "Adjusted-surrogate SIR"}


def main():
    data, out = wrist.intermediate_dir(), wrist.final_dir()
    a = dict(np.load(data / "interpretation.npz"))
    read = lambda name: pd.read_csv(data / f"{name}.csv")  # noqa: E731
    comparison, regression = read("reference_comparison"), read("regression_summary").set_index("model")
    strata, agreement = read("score_strata"), read("score_agreement_k6").set_index("method")
    pairs = read("full_correction_distances")

    # ------------------------------------------------------------- tables
    table = comparison.assign(method=comparison.method.map(METHOD_NAMES)).round(6)
    table.to_csv(out / "tab_wrist-reference-comparisons.csv", index=False)
    directions = pd.DataFrame(a["directions"], columns=[METHOD_NAMES[m] for m in a["methods"]])
    assert (a["q_reference"] @ a["directions"] > 0).all()
    directions.insert(0, "predictor", wrist.LABELS)
    directions.round(6).to_csv(out / "tab_wrist-full-correction-directions.csv", index=False)
    strata.drop(columns="score_center").round(6).to_csv(out / "tab_wrist-score-strata.csv", index=False)
    for name in ("reference-comparisons", "full-correction-directions", "score-strata"):
        frame = pd.read_csv(out / f"tab_wrist-{name}.csv")
        print(f"\ntab:wrist-{name}\n{frame.round(4).to_string(index=False)}")

    # ------------------------------------------------------ quoted numbers
    distance = comparison.pivot(index="k", columns="method", values="sine_distance")
    pair = {(r["first"], r["second"]): r["sine_distance"] for _, r in pairs.iterrows()}
    partial = regression.partial_r2
    medians = strata.set_index("group").median_age
    counts = strata.set_index("group").n
    numbers = [
        ("analysis sample size n", "main text; appendix A.1", f"{len(a['age'])}"),
        ("naive sine distance to b_6", "main text, Fig. (a)", f"{distance.loc[6, 'naive']:.3f}"),
        ("SIMEXSIR (tau=-5/6) sine distance to b_6", "main text, Fig. (a)", f"{distance.loc[6, 'simex']:.3f}"),
        ("partial R2, SIMEXSIR-score OLS", "main text; appendix A.4; Fig. (a)", f"{partial['SIMEXSIR-score OLS']:.3f}"),
        ("partial R2, full-predictor OLS", "main text; appendix A.4; Fig. (a)", f"{partial['Full-predictor OLS']:.3f}"),
        ("partial R2, naive-score OLS", "interpretation Fig. (a)", f"{partial['Naive-score OLS']:.3f}"),
        ("partial R2, plug-in-score OLS", "interpretation Fig. (a)", f"{partial['Plug-in-score OLS']:.3f}"),
        ("partial R2, adjusted-surrogate-score OLS", "interpretation Fig. (a)", f"{partial['Adjusted-surrogate-score OLS']:.3f}"),
        ("partial R2, SIMEXSIR-score spline", "appendix A.4; Fig. (a)", f"{partial['SIMEXSIR-score spline']:.3f}"),
        ("partial R2, additive full-predictor spline", "interpretation Fig. (a)", f"{partial['Full-predictor spline']:.3f}"),
        ("ratio of partial R2, score / full predictors (0.259/0.264)", "appendix A.4", f"{round(partial['SIMEXSIR-score OLS'], 3) / round(partial['Full-predictor OLS'], 3):.2f}"),
        ("tr(Sigma_U)/tr(Sigma_W)", "appendix A.1", f"{float(a['variance_ratio']):.4f}"),
        ("added variance on the grid, percent", "appendix A.1", ", ".join(f"{100 * float(a['variance_ratio']) * t:.0f}" for t in wrist.TAUS)),
        ("sine distance SIMEXSIR vs plug-in (tau=-1)", "appendix A.3", f"{pair[('simex', 'plugin')]:.3f}"),
        ("sine distance SIMEXSIR vs adjusted surrogate (tau=-1)", "appendix A.3", f"{pair[('simex', 'adjusted')]:.3f}"),
        ("sine distance plug-in vs adjusted surrogate", "appendix A.3", f"{pair[('plugin', 'adjusted')]:.4f}"),
        ("score RMSE to b_6 scores, naive", "correction Fig. (c)", f"{agreement.loc['naive', 'rmse']:.3f}"),
        ("score RMSE to b_6 scores, SIMEXSIR tau=-5/6", "correction Fig. (c)", f"{agreement.loc['simex', 'rmse']:.3f}"),
        ("score slope on b_6 scores, naive", "correction Fig. (c)", f"{agreement.loc['naive', 'slope']:.3f}"),
        ("score slope on b_6 scores, SIMEXSIR tau=-5/6", "correction Fig. (c)", f"{agreement.loc['simex', 'slope']:.3f}"),
        ("group sizes C1-C4", "interpretation Fig. (c,d); score-strata table", ", ".join(str(counts[f"C{g}"]) for g in range(1, 5))),
        ("median age C1-C4 (years)", "appendix A.4; score-strata table", ", ".join(f"{medians[f'C{g}']:.0f}" for g in range(1, 5))),
    ]
    numbers = pd.DataFrame(numbers, columns=["quantity", "location", "value"])
    numbers.to_csv(out / "nhanes_text_numbers.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 100):
        print(f"\nNumbers quoted in the text\n{numbers.to_string(index=False)}")
    print(f"\nCSV files in {out}")


if __name__ == "__main__":
    main()


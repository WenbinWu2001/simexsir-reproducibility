"""Shared definitions and window helpers for the NHANES wrist-accelerometry pipeline.

The scripts ``01_download.py`` to ``06_tables.py`` import this module; it
performs no work when executed directly.

Contents
--------
- Source files: the four NHANES components per survey cycle and their CDC URLs.
- Analysis settings shared by several scripts (slices, grid, seed, endpoints).
- ``read_xpt``, ``clock_hours``, ``window_features``: construct the eight
  predictors of one noon-to-noon window from the hourly monitor records.
- Locations of the intermediate files exchanged between scripts.

Arrays use participant, window, predictor order, i.e. shape ``(n, 6, 8)``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from repro.paths import output_dir, raw_dir

# ---------------------------------------------------------------- source data
CYCLES = {"2011-2012": "G", "2013-2014": "H"}
CYCLE_YEAR = {"G": 2011, "H": 2013}
COMPONENTS = ("PAXHD", "PAXHR", "DEMO", "BMX")
URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{suffix}.{ext}"


def source_files(raw):
    """Return ``{cycle: {component: path}}`` under a raw-data directory.

    The layout is ``<raw>/<cycle>/<COMPONENT>_<suffix>.xpt``, the same as the
    original copy, so ``--raw-dir`` can point to either location.
    """
    raw = Path(raw)
    return {cycle: {name: raw / cycle / f"{name}_{suffix}.xpt" for name in COMPONENTS}
            for cycle, suffix in CYCLES.items()}


def default_raw_dir():
    """``data/nhanes/raw`` in the reproducibility repository."""
    return raw_dir("nhanes")


# ---------------------------------------------------------- analysis settings
FEATURES = ["log_activity", "log_m10", "log_l5", "iv", "m10_midpoint",
            "sleep_midpoint", "sleep_minutes", "log1p_day_sleep"]
LABELS = ["Log activity", "Log M10", "Log L5", "IV", "M10 midpoint",
          "Sleep midpoint", "Sleep minutes", "Log1p daytime sleep"]
COVARIATES = ["RIAGENDR", "BMXHT", "BMXBMI"]
WINDOWS = 6
DIMENSION, SLICES, DRAWS, DEGREE = 1, 10, 100, 2
TAUS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
REFERENCE_WINDOWS = (2, 3, 6)
# 1/k - 1 for k = 2, 3, 6, then the clean endpoint -1.
TARGET_TAUS = np.r_[1 / np.array(REFERENCE_WINDOWS) - 1, -1.0]
SEED = [20261031, 1]
KMEANS_SEED = 20261101


def intermediate_dir():
    """``outputs/nhanes/intermediate``: arrays passed between scripts."""
    return output_dir("nhanes", "intermediate")


def final_dir():
    """``outputs/nhanes``: manuscript tables (CSV) and panels (PNG)."""
    return output_dir("nhanes")


# ------------------------------------------------------------ XPT and windows
def read_xpt(path, columns, text_columns=()):
    """Read selected SAS transport fields, decoding numeric codes.

    Byte strings are decoded; numeric fields are converted with missing codes
    kept as NaN. Magnitudes below 1e-70 are transport-decoded zeros.
    """
    frame = pd.read_sas(path, format="xport")[columns].copy()
    for col in columns:
        if frame[col].dtype == object:
            frame[col] = frame[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)
        if col not in text_columns:
            frame[col] = pd.to_numeric(frame[col].replace({"": np.nan, ".": np.nan}), errors="raise")
            frame[col] = frame[col].mask(frame[col].abs() < 1e-70, 0.0)
    frame["SEQN"] = frame.SEQN.astype(int)
    return frame


def clock_hours(hours, header):
    """Assign hourly records to absolute clock hours counted from day-one midnight.

    The record start is the monitor start time ``PAXFTIME`` plus the 80 Hz
    sample index ``PAXSSNHP``; each record is placed in the clock hour that
    contains its midpoint. Returns the augmented table and the number of
    records whose start is not on a whole clock hour.
    """
    if header.SEQN.duplicated().any():
        raise ValueError("Duplicate participant header.")

    def seconds(value):
        if not isinstance(value, str) or ":" not in value:
            return np.nan
        h, m, s = map(float, value.split(":"))
        return 3600 * h + 60 * m + s

    start = header.set_index("SEQN").PAXFTIME.map(seconds)
    result = hours.copy()
    elapsed = result.SEQN.map(start).to_numpy() + result.PAXSSNHP.to_numpy(float) / 80
    if not np.isfinite(elapsed).all():
        raise ValueError("Hour records have missing or unmatched start times.")
    offsets = np.mod(elapsed, 3600)
    result["clock_hour"] = np.floor((elapsed + result.PAXTMH.to_numpy() * 30) / 3600).astype(int)
    return result, int((np.minimum(offsets, 3600 - offsets) > 1e-5).sum())


def intradaily_variability(rates):
    """Mean squared adjacent-hour change divided by the variance of usable hours.

    Missing rates keep their clock slots; only pairs with both hours observed
    contribute. Returns NaN with no adjacent pair or zero variance.
    """
    finite = np.isfinite(rates)
    pairs = finite[:-1] & finite[1:]
    if not pairs.any() or np.var(rates[finite]) <= 0:
        return np.nan
    return float(np.mean(np.diff(rates)[pairs] ** 2) / np.var(rates[finite]))


def window_features(hours, start_hour):
    """Eight predictors for the 24-hour window starting at absolute hour ``start_hour``.

    ``start_hour`` is a noon (36, 60, ..., 156). The window is valid when it
    has 24 distinct complete hours, at least 1,200 wear minutes, at least
    1,200 quality-controlled minutes, and at least 120 sleep minutes between
    20:00 and the following noon, and all eight predictors are finite.
    Activity uses hours with at least 30 wear minutes and finite nonnegative
    MIMS; M10 and L5 are means over consecutive usable hours without
    wrapping, the earliest interval resolving ties.
    """
    frame = hours.loc[hours.clock_hour.between(start_hour, start_hour + 23)]
    result = dict(valid=False, reason="", **{name: np.nan for name in FEATURES})
    if (len(frame) != 24 or frame.clock_hour.duplicated().any()
            or not np.allclose(frame.PAXTMH, 60.0, atol=1e-8, rtol=0)):
        result["reason"] = "incomplete_24_hours"
        return result
    frame = frame.sort_values("clock_hour")
    wear = (frame.PAXWWMH + frame.PAXSWMH).to_numpy(float)
    sleep = frame.PAXSWMH.to_numpy(float)
    mims = frame.PAXMTSH.to_numpy(float)
    night = np.arange(24) >= 8  # 20:00 to the following noon
    if not np.isfinite(np.r_[wear, sleep, frame.PAXVMH]).all():
        result["reason"] = "missing_wear_or_qc"
        return result
    if wear.sum() < 1200 or frame.PAXVMH.sum() < 1200 or sleep[night].sum() < 120:
        result["reason"] = "wear_qc_or_sleep_threshold"
        return result
    usable = (wear >= 30) & np.isfinite(mims) & (mims >= 0)
    rates = np.full(24, np.nan)
    rates[usable] = mims[usable] / wear[usable]
    runs = {}
    for length, name in [(10, "m10"), (5, "l5")]:
        starts = [i for i in range(25 - length) if usable[i:i + length].all()]
        if not starts:
            result["reason"] = "no_consecutive_" + name
            return result
        means = np.array([rates[i:i + length].mean() for i in starts])
        which = np.argmax(means) if length == 10 else np.argmin(means)
        runs[name] = (float(means[which]), starts[which])
    activity = mims[usable].sum() / wear[usable].sum()
    if min(activity, runs["m10"][0], runs["l5"][0]) <= 0:
        result["reason"] = "nonpositive_log_rate"
        return result
    result.update(
        log_activity=float(np.log(activity)), log_m10=float(np.log(runs["m10"][0])),
        log_l5=float(np.log(runs["l5"][0])), iv=intradaily_variability(rates),
        m10_midpoint=float(12 + runs["m10"][1] + 5),
        sleep_midpoint=float(np.average(np.arange(12.5, 36)[night], weights=sleep[night])),
        sleep_minutes=float(sleep[night].sum()),
        log1p_day_sleep=float(np.log1p(sleep[~night].sum())))
    result["valid"] = bool(np.isfinite([result[x] for x in FEATURES]).all())
    result["reason"] = "ok" if result["valid"] else "noncomputable_feature"
    return result


# ------------------------------------------------------------ small utilities
def leading_direction(matrix):
    """Unit eigenvector of the largest algebraic eigenvalue of a symmetrized matrix."""
    return np.linalg.eigh((matrix + matrix.T) / 2)[1][:, -1]

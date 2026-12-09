"""Build the NHANES wrist analysis sample and its adjusted predictors.

Goal
    Construct six noon-to-noon windows with eight activity and sleep
    predictors for each eligible adult, then produce the predictors
    ``W`` (n x 6 x 8) and response ``y`` (age residual) used by every fit.

Major steps
    1. Join monitor header, demographics, and body measures by SEQN within
       each cycle. Keep monitor status PAXSTS = 1, non-dominant wrist
       PAXHAND = 1, age 20-79, no recorded pregnancy (RIDEXPRG != 1;
       missing status retained), and complete age, sex, height, and BMI.
    2. Place the hourly records (PAXHR) on an absolute clock, construct the
       six windows from noon of day 2 to noon of day 8, and keep
       participants whose six windows are all valid (``wrist.window_features``).
    3. Remove additive start-weekday and window-position effects
       (sum-to-zero contrasts, joint OLS over all 6n person-windows) and
       divide each predictor by its pooled SD (denominator 6n - 1).
    4. Regress age and the participant-mean predictors on (1, sex, height,
       BMI); subtract the common predictor fit from every window.

Command (from the repository root)
    python nhanes/02_prepare.py [--raw-dir DIR]

Defaults
    ``--raw-dir data/nhanes/raw``; writes
    ``outputs/nhanes/intermediate/prepared.npz`` and ``sample_flow.csv``.

Cost (measured on a laptop, December 2026)
    34-55 s (machine load), mostly reading PAXHR and constructing windows;
    peak memory 0.7 GB; disk 3.6 MB.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist  # noqa: E402

HOUR_COLUMNS = ["SEQN", "PAXDAYH", "PAXSSNHP", "PAXTMH", "PAXVMH", "PAXMTSH",
                "PAXWWMH", "PAXSWMH", "PAXNWMH", "PAXUMH"]


def eligible_people(files, flow):
    """Participant-level eligibility for one cycle, recording each exclusion."""
    header = wrist.read_xpt(files["PAXHD"], ["SEQN", "PAXSTS", "PAXHAND", "PAXFDAY", "PAXFTIME"],
                            ["PAXFTIME"])
    demo = wrist.read_xpt(files["DEMO"], ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG"])
    bmx = wrist.read_xpt(files["BMX"], ["SEQN", "BMXHT", "BMXBMI"])
    people = header.merge(demo, on="SEQN", how="left", validate="one_to_one").merge(
        bmx, on="SEQN", how="left", validate="one_to_one")
    rules = [("monitor_header", np.ones(len(people), bool)),
             ("PAXSTS_1", people.PAXSTS.eq(1)),
             ("non_dominant_wrist", people.PAXHAND.eq(1)),
             ("age_20_79", people.RIDAGEYR.between(20, 79)),
             ("not_pregnant", people.RIDEXPRG.ne(1)),
             ("complete_covariates",
              np.isfinite(people[["RIDAGEYR"] + wrist.COVARIATES]).all(axis=1))]
    keep = np.ones(len(people), bool)
    for name, condition in rules:
        before = int(keep.sum())
        keep &= np.asarray(condition)
        flow.append(dict(step=name, people=int(keep.sum()), excluded=before - int(keep.sum())))
    return header, people.loc[keep].copy()


def cycle_windows(files, header, people):
    """Six windows per eligible participant of one cycle."""
    hours = wrist.read_xpt(files["PAXHR"], HOUR_COLUMNS)
    wear_classes = hours[["PAXWWMH", "PAXSWMH", "PAXNWMH", "PAXUMH"]].sum(axis=1)
    if not np.allclose(wear_classes, hours.PAXVMH):
        raise ValueError("Wear classes do not partition valid minutes.")
    # Eligibility is applied first so that windows are built only where needed.
    hours, nonaligned = wrist.clock_hours(hours[hours.SEQN.isin(people.SEQN)], header)
    if not np.array_equal(hours.clock_hour // 24 + 1, hours.PAXDAYH):
        raise ValueError("Reconstructed clock days disagree with the recorded day codes.")
    print(f"  {nonaligned:,d} of {len(hours):,d} hour records do not start on a whole hour "
          f"(first, partial hour of a recording); records are placed by their midpoint")
    start_weekday = header.set_index("SEQN").PAXFDAY
    rows = []
    for seqn, person_hours in hours.groupby("SEQN", sort=True):
        for position in range(1, wrist.WINDOWS + 1):
            rows.append(dict(SEQN=seqn, position=position,
                             weekday=int((start_weekday.loc[seqn] - 1 + position) % 7 + 1),
                             **wrist.window_features(person_hours, 36 + 24 * (position - 1))))
    return pd.DataFrame(rows)


def adjust(raw_features, weekdays):
    """Remove weekday and window-position effects and scale by the pooled SD."""
    n, k, p = raw_features.shape
    weekday_indicators = np.eye(7)[weekdays.ravel() - 1]
    position_indicators = np.tile(np.eye(k), (n, 1))
    design = np.column_stack([np.ones(n * k),
                              weekday_indicators[:, :-1] - weekday_indicators[:, -1:],
                              position_indicators[:, :-1] - position_indicators[:, -1:]])
    effects, _, rank, _ = np.linalg.lstsq(design, raw_features.reshape(-1, p), rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Weekday/position design is rank deficient.")
    weekday_effects = np.vstack([effects[1:7], -effects[1:7].sum(axis=0)])
    position_effects = np.vstack([effects[7:], -effects[7:].sum(axis=0)])
    adjusted = raw_features - weekday_effects[weekdays - 1] - position_effects[None]
    scale = adjusted.reshape(-1, p).std(axis=0, ddof=1)
    return adjusted / scale, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="directory with 2011-2012/ and 2013-2014/ (default: data/nhanes/raw)")
    args = parser.parse_args()
    raw = args.raw_dir or wrist.default_raw_dir()
    out = wrist.intermediate_dir()

    people_frames, window_frames, flow = [], [], []
    for cycle, files in wrist.source_files(raw).items():
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing inputs (run nhanes/01_download.py): {missing}")
        print(f"{cycle}: reading tables and constructing windows", flush=True)
        cycle_flow = []
        header, people = eligible_people(files, cycle_flow)
        windows = cycle_windows(files, header, people)
        people_frames.append(people)
        window_frames.append(windows)
        flow.extend(dict(cycle=cycle, **row) for row in cycle_flow)
        valid = windows.groupby("SEQN").valid.all()
        flow.append(dict(cycle=cycle, step="six_valid_windows", people=int(valid.sum()),
                         excluded=int(len(people) - valid.sum())))

    windows = pd.concat(window_frames, ignore_index=True)
    valid = windows.groupby("SEQN").valid.all()
    sample = (pd.concat(people_frames).loc[lambda f: f.SEQN.isin(valid[valid].index)]
              .sort_values("SEQN").reset_index(drop=True))
    windows = windows[windows.SEQN.isin(sample.SEQN)].sort_values(["SEQN", "position"])
    n, k, p = len(sample), wrist.WINDOWS, len(wrist.FEATURES)
    raw_features = windows[wrist.FEATURES].to_numpy().reshape(n, k, p)
    weekdays = windows.weekday.to_numpy(int).reshape(n, k)
    ids = sample.SEQN.to_numpy()
    assert len(np.unique(ids)) == n and np.isfinite(raw_features).all()
    assert np.array_equal(windows.SEQN.to_numpy().reshape(n, k)[:, 0], ids)
    assert np.array_equal(windows.position.to_numpy().reshape(n, k), np.tile(np.arange(1, 7), (n, 1)))

    V, scale = adjust(raw_features, weekdays)
    z = sample[wrist.COVARIATES].to_numpy(float)
    Z = np.column_stack([np.ones(n), z])
    age = sample.RIDAGEYR.to_numpy(float)
    alpha = np.linalg.lstsq(Z, age, rcond=None)[0]
    gamma = np.linalg.lstsq(Z, V.mean(axis=1), rcond=None)[0]
    y = age - Z @ alpha
    W = V - (Z @ gamma)[:, None, :]  # the same covariate fit for every window

    np.savez_compressed(out / "prepared.npz", ids=ids, features=np.array(wrist.FEATURES),
                        covariates=np.array(wrist.COVARIATES), raw_features=raw_features,
                        weekdays=weekdays, age=age, z=z, W=W, y=y, scale=scale,
                        alpha=alpha, gamma=gamma)
    flow = pd.DataFrame(flow)
    flow.to_csv(out / "sample_flow.csv", index=False)
    print(flow.to_string(index=False))
    print(f"Analysis sample: n = {n:,} participants, {k} windows, {p} predictors "
          f"(manuscript: n = 5,554).")
    print(f"wrote {out / 'prepared.npz'}")


if __name__ == "__main__":
    main()

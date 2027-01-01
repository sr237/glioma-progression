"""Build a landmark cohort from the clinical workbook."""

from __future__ import annotations

import pandas as pd


def build_cohort(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return patients eligible at the configured MRI landmark and audit counts.

    Progression is eligible only when its recorded day is strictly after the
    landmark. Non-events are censored at their last recorded MRI day. Missing
    or non-binary progression labels are counted as unknown and excluded.
    """
    k = int(cfg["landmark_scan"])
    day_cols = cfg["mri_day_cols"]
    if k < 1 or k > len(day_cols):
        raise ValueError(f"landmark_scan must be between 1 and {len(day_cols)}")

    missing = [c for c in [cfg["event_col"], cfg["event_day_col"], *day_cols] if c not in df]
    if missing:
        raise KeyError(f"Missing configured clinical columns: {missing}")

    days = df[day_cols].apply(pd.to_numeric, errors="coerce")
    event = pd.to_numeric(df[cfg["event_col"]], errors="coerce")
    progression_day = pd.to_numeric(df[cfg["event_day_col"]], errors="coerce")
    landmark = days.iloc[:, k - 1]
    last_followup = days.max(axis=1)
    end_day = progression_day.where(event == 1, last_followup)

    label_known = event.isin([0, 1])
    valid_landmark = days.iloc[:, :k].notna().all(axis=1)
    progression_after_landmark = (event != 1) | (progression_day > landmark)
    followed_after_landmark = end_day > landmark
    eligible = label_known & valid_landmark & end_day.notna() & progression_after_landmark & followed_after_landmark

    cohort = df.loc[eligible].copy()
    cohort["event"] = event.loc[eligible].astype("int64")
    cohort["time"] = (end_day.loc[eligible] - landmark.loc[eligible]).astype("float64")
    cohort["scan_days"] = days.loc[eligible].iloc[:, :k].values.tolist()

    counts = {
        "source_patients": int(len(df)),
        "unknown_progression_labels": int((~label_known).sum()),
        "missing_landmark_or_prior_mri_day": int((label_known & ~valid_landmark).sum()),
        "progressed_on_or_before_landmark_or_missing_progression_day": int(
            (label_known & valid_landmark & (event == 1) & ~(progression_day > landmark)).sum()
        ),
        "no_followup_after_landmark": int(
            (label_known & valid_landmark & (event == 0) & ~followed_after_landmark).sum()
        ),
        "eligible_patients": int(eligible.sum()),
        "eligible_progression_events": int(cohort["event"].sum()),
        "eligible_censored": int((cohort["event"] == 0).sum()),
    }
    return cohort.reset_index(drop=True), counts

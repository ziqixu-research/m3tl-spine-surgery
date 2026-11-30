"""EMA x wearable coupling features (Section 3.3.4 of the paper).

For every answered EMA prompt we summarise the wearable signal in the 30 minutes
*before* and *after* the response (steps, sedentary minutes, mean heart rate).
Per patient, we then estimate within-person associations such as

* ``activity_predicts_pain``      - more steps before the prompt -> higher pain
* ``pain_predicts_activity``      - higher pain -> fewer steps afterwards
* ``sedentary_hr_predicts_catastrophizing``

These capture, for example, movement-evoked pain and kinesiophobia, which differ
greatly between patients.  As in :mod:`m3tl.features.ema`, associations are
estimated with per-patient correlations rather than the DSEM model used in the paper.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .ema import _slope

__all__ = ["window_activity", "ema_wearable_coupling"]


def window_activity(
    composites: pd.DataFrame,
    minutes: pd.DataFrame,
    window_min: int = 30,
    id_col: str = "patient_id",
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Wearable summaries in the ``window_min`` minutes before and after each prompt."""
    m = minutes[minutes["worn"] == 1].copy()
    m[time_col] = pd.to_datetime(m[time_col])
    out = composites.copy()
    cols = {k: np.full(len(out), np.nan) for k in
            ("steps_before", "steps_after", "sedentary_before", "hr_before", "sedentary_hr_before")}
    for pid, idx in out.groupby(id_col).groups.items():
        mp = m[m[id_col] == pid]
        if mp.empty:
            continue
        t = mp[time_col].to_numpy("datetime64[m]").astype(np.int64)
        steps = mp["steps"].to_numpy(float)
        hr = mp["heart_rate"].to_numpy(float)
        cs = np.concatenate([[0.0], np.cumsum(steps)])
        for i in idx:
            ts = np.datetime64(out.at[i, time_col], "m").astype(np.int64)
            lo, mid, hi = np.searchsorted(t, [ts - window_min, ts, ts + window_min + 1])
            if mid - lo >= window_min // 2:          # enough wear before the prompt
                cols["steps_before"][i] = cs[mid] - cs[lo]
                seg = steps[lo:mid]
                cols["sedentary_before"][i] = float((seg == 0).mean())
                cols["hr_before"][i] = np.nanmean(hr[lo:mid]) if np.isfinite(hr[lo:mid]).any() else np.nan
                sed = hr[lo:mid][seg == 0]
                cols["sedentary_hr_before"][i] = np.nanmean(sed) if np.isfinite(sed).any() else np.nan
            if hi - mid >= window_min // 2:
                cols["steps_after"][i] = cs[hi] - cs[mid]
    for k, v in cols.items():
        out[k] = v
    return out


def ema_wearable_coupling(
    composites: pd.DataFrame,
    minutes: pd.DataFrame,
    domains: Sequence[str] = ("pain", "disability", "depression", "catastrophizing"),
    window_min: int = 30,
    id_col: str = "patient_id",
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Per-patient associations between EMA domains and surrounding wearable activity."""
    w = window_activity(composites, minutes, window_min, id_col, time_col)
    rows = {}
    for pid, p in w.groupby(id_col):
        f = {}
        for d in domains:
            v = p[d].to_numpy(float)
            f[f"coupling_activity_predicts_{d}"] = _slope(p["steps_before"].to_numpy(float), v)
            f[f"coupling_{d}_predicts_activity"] = _slope(v, p["steps_after"].to_numpy(float))
            f[f"coupling_sedentary_hr_predicts_{d}"] = _slope(p["sedentary_hr_before"].to_numpy(float), v)
        rows[pid] = f
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = id_col
    return out

"""Two-level wearable feature pipeline (Section 3.3.3 of the paper).

Level 1 - :func:`daily_wearable_features`: from minute-level Fitbit-style data
(steps, heart rate, sleep state, wear flag), keep days with at least 8 hours of
wear and compute daily features describing activity intensity, heart-rate level
and night-time sleep.  Wear-time-dependent features are normalised by hours worn.

Level 2 - :func:`ssa_trend_features`: denoise each daily feature series with
Singular Spectrum Analysis (SSA), keep the first (trend) component, and summarise
it with its mean, variance and slope.

The pipeline follows Zhang et al., "Predicting post-operative complications with
wearables: a case study with patients undergoing pancreatic surgery", Proc. ACM
IMWUT 6(2), 2022.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["daily_wearable_features", "ssa_first_component", "ssa_trend_features"]


def daily_wearable_features(
    minutes: pd.DataFrame,
    id_col: str = "patient_id",
    time_col: str = "timestamp",
    min_wear_hours: float = 8.0,
) -> pd.DataFrame:
    """Daily features from minute-level data.

    ``minutes`` needs columns ``steps``, ``heart_rate`` (NaN when not measured),
    ``asleep`` (1 asleep / 0 awake / NaN outside the sleep period) and ``worn`` (0/1).
    Returns one row per patient-day with at least ``min_wear_hours`` of wear.
    """
    m = minutes.copy()
    m[time_col] = pd.to_datetime(m[time_col])
    m["day"] = m[time_col].dt.normalize()
    worn = m[m["worn"] == 1]
    g = worn.groupby([id_col, "day"])

    hours = g.size() / 60.0
    steps = worn["steps"]
    hr = worn["heart_rate"]
    daily = pd.DataFrame({
        "wear_hours": hours,
        "steps_per_hour": g["steps"].sum() / hours,
        "active40_min_per_hour": (steps >= 40).groupby([worn[id_col], worn["day"]]).sum() / hours,
        "active60_min_per_hour": (steps >= 60).groupby([worn[id_col], worn["day"]]).sum() / hours,
        "active100_min_per_hour": (steps >= 100).groupby([worn[id_col], worn["day"]]).sum() / hours,
        "max_steps_per_min": g["steps"].max(),
        "hr_mean": g["heart_rate"].mean(),
        "hr_inactive": hr.where(steps == 0).groupby([worn[id_col], worn["day"]]).mean(),
        "hr_std": g["heart_rate"].std(),
    })

    sleep = worn.dropna(subset=["asleep"])
    if len(sleep):
        sg = sleep.groupby([id_col, "day"])
        awake_onsets = sleep.groupby([id_col, "day"])["asleep"].apply(
            lambda s: int(((s.values[1:] == 0) & (s.values[:-1] == 1)).sum()))
        daily = daily.join(pd.DataFrame({
            "sleep_minutes": sg["asleep"].sum(),
            "awake_minutes": (sleep["asleep"] == 0).groupby([sleep[id_col], sleep["day"]]).sum(),
            "awake_count": awake_onsets,
        }))
    daily = daily[daily["wear_hours"] >= min_wear_hours]
    return daily.reset_index()


def ssa_first_component(x: np.ndarray, window: int | None = None) -> np.ndarray:
    """Reconstruct the leading SSA component of a 1-D series (NaNs linearly interpolated)."""
    x = pd.Series(np.asarray(x, dtype=float)).interpolate(limit_direction="both").to_numpy()
    n = len(x)
    if n < 3 or np.isnan(x).all():
        return x
    L = window or max(2, min(7, n // 2))
    K = n - L + 1
    traj = np.column_stack([x[i:i + L] for i in range(K)])           # L x K
    U, s, Vt = np.linalg.svd(traj, full_matrices=False)
    comp = s[0] * np.outer(U[:, 0], Vt[0])                            # rank-1 approx
    # diagonal averaging (Hankelisation)
    out = np.zeros(n)
    counts = np.zeros(n)
    for i in range(L):
        out[i:i + K] += comp[i]
        counts[i:i + K] += 1
    return out / counts


def ssa_trend_features(
    daily: pd.DataFrame,
    feature_cols: list[str] | None = None,
    id_col: str = "patient_id",
    min_days: int = 3,
) -> pd.DataFrame:
    """Mean, variance and slope of the SSA trend of each daily feature, per patient."""
    feature_cols = feature_cols or [c for c in daily.columns if c not in (id_col, "day", "wear_hours")]
    rows = {}
    for pid, d in daily.sort_values("day").groupby(id_col):
        f = {"fitbit_valid_days": len(d)}
        for c in feature_cols:
            if len(d) < min_days or d[c].isna().all():
                f.update({f"fitbit_{c}_mean": np.nan, f"fitbit_{c}_var": np.nan, f"fitbit_{c}_slope": np.nan})
                continue
            trend = ssa_first_component(d[c].to_numpy())
            t = np.arange(len(trend))
            f[f"fitbit_{c}_mean"] = trend.mean()
            f[f"fitbit_{c}_var"] = trend.var()
            f[f"fitbit_{c}_slope"] = np.polyfit(t, trend, 1)[0]
        rows[pid] = f
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = id_col
    return out

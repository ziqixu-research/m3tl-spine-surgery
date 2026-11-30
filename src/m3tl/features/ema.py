"""EMA feature extraction (Section 3.3.2 of the paper).

Raw EMA prompts are first averaged into *domain composites* (e.g. the three
catastrophizing items -> one catastrophizing score per prompt).  Two families of
per-patient features are then derived:

* :func:`ema_statistical_features` - distributional summaries of each domain:
  mean, median, min, max, 25th/75th percentiles, skewness, standard deviation and
  the root mean square of successive differences (RMSSD, within-person variability).
* :func:`ema_temporal_features` - person-specific dynamics: lag-1 autoregression,
  cross-lagged effects between domains, contemporaneous correlation and the
  within-day trend.

Note on temporal features
-------------------------
The paper estimates person-specific dynamics with multilevel Dynamic Structural
Equation Modeling (DSEM; Asparouhov et al., 2018), a Bayesian model fit in Mplus
that pools information across patients and handles missing prompts with a Kalman
filter.  This module provides a lightweight, dependency-free approximation that
fits ordinary least-squares lag-1 regressions separately for each patient on
consecutive prompts within the same day.  Estimates are noisier than DSEM for
patients with few prompts; swap in DSEM output if you have it.
"""

from __future__ import annotations

from itertools import permutations
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["domain_composites", "ema_statistical_features", "ema_temporal_features"]


def domain_composites(
    ema: pd.DataFrame,
    domains: Mapping[str, Sequence[str]],
    id_col: str = "patient_id",
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Average the items of each domain into one score per prompt."""
    out = ema[[id_col, time_col]].copy()
    out[time_col] = pd.to_datetime(out[time_col])
    for name, items in domains.items():
        out[name] = ema[list(items)].mean(axis=1)
    return out.sort_values([id_col, time_col]).reset_index(drop=True)


def _rmssd(x: pd.Series) -> float:
    d = np.diff(x.dropna().to_numpy())
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan


def ema_statistical_features(
    composites: pd.DataFrame,
    domains: Sequence[str],
    id_col: str = "patient_id",
) -> pd.DataFrame:
    """Per-patient distributional features for each EMA domain."""
    g = composites.groupby(id_col)
    parts = []
    for d in domains:
        s = g[d]
        parts.append(pd.DataFrame({
            f"ema_{d}_mean": s.mean(),
            f"ema_{d}_median": s.median(),
            f"ema_{d}_min": s.min(),
            f"ema_{d}_max": s.max(),
            f"ema_{d}_p25": s.quantile(0.25),
            f"ema_{d}_p75": s.quantile(0.75),
            f"ema_{d}_skew": s.skew(),
            f"ema_{d}_std": s.std(),
            f"ema_{d}_rmssd": s.apply(_rmssd),
        }))
    feats = pd.concat(parts, axis=1)
    feats["ema_n_prompts"] = g.size()
    return feats


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """OLS slope of standardised y on standardised x (= Pearson r), NaN if undefined."""
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 5 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def ema_temporal_features(
    composites: pd.DataFrame,
    domains: Sequence[str],
    id_col: str = "patient_id",
    time_col: str = "timestamp",
    cross_lagged: bool = True,
) -> pd.DataFrame:
    """Person-specific EMA dynamics (lightweight approximation of DSEM, see module docstring).

    Features per patient:

    * ``ema_ar_<d>``: domain ``d`` at prompt t predicting ``d`` at prompt t+1 (same day)
    * ``ema_<a>_predicts_<b>``: ``a`` at t predicting ``b`` at t+1 (cross-lagged)
    * ``ema_corr_<a>_<b>``: contemporaneous within-person correlation
    * ``ema_diurnal_<d>``: within-day trend of ``d`` (correlation with hour of day)
    """
    df = composites.copy()
    df["_day"] = df[time_col].dt.normalize()
    df["_hour"] = df[time_col].dt.hour + df[time_col].dt.minute / 60
    rows = {}
    for pid, p in df.groupby(id_col, sort=False):
        same_day = (p["_day"].values[1:] == p["_day"].values[:-1])
        f = {}
        for d in domains:
            v = p[d].to_numpy(float)
            f[f"ema_ar_{d}"] = _slope(v[:-1][same_day], v[1:][same_day])
            # remove each day's mean so the trend is within-day, not across the study
            centred = p[d] - p.groupby("_day")[d].transform("mean")
            f[f"ema_diurnal_{d}"] = _slope(p["_hour"].to_numpy(float), centred.to_numpy(float))
        for a, b in permutations(domains, 2):
            if cross_lagged:
                va, vb = p[a].to_numpy(float), p[b].to_numpy(float)
                f[f"ema_{a}_predicts_{b}"] = _slope(va[:-1][same_day], vb[1:][same_day])
            if a < b:
                f[f"ema_corr_{a}_{b}"] = _slope(p[a].to_numpy(float), p[b].to_numpy(float))
        rows[pid] = f
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = id_col
    return out

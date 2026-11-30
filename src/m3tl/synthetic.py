"""Synthetic pre-operative cohort with raw EMA prompts and minute-level wearable data.

The study data are protected health information and cannot be shared.  This
module generates a **fully synthetic** cohort with the same structure so the
whole pipeline (raw data -> features -> selection -> M3TL) runs end to end:

* static clinical data (PROMIS scores, catastrophizing, PHQ-9, surgery details);
* raw EMA: up to 5 prompts/day (08:00-20:00, every 3 h) for 1-3 weeks, 12 items in
  4 domains (pain, depression, disability, catastrophizing), ~85% completion;
* minute-level wearable data (steps, heart rate, sleep state, wear flag);
* three continuous outcomes on the paper's scales: ``delta_pinter``,
  ``delta_physfun`` (change in PROMIS pain interference / physical function) and
  ``qor`` (quality of recovery).

Outcomes depend on a few shared latent traits (pain burden, fitness, sleep
quality and a person-specific *movement-evoked pain* coefficient), so the tasks
are related, every modality carries some signal, and the EMA x wearable coupling
features are informative.  Numbers from synthetic data do not reproduce the paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["SyntheticSpineCohort", "make_synthetic_cohort", "EMA_DOMAINS", "OUTCOMES"]

EMA_DOMAINS = {
    "pain": ["pain_now", "pain_worst", "pain_bothersome"],
    "depression": ["depressed", "hopeless", "worthless"],
    "disability": ["interfere_activity", "interfere_enjoyment", "interfere_sleep"],
    "catastrophizing": ["cant_stop_thinking", "overwhelmed", "afraid_worse"],
}
OUTCOMES = ["delta_pinter", "delta_physfun", "qor"]
# mean / SD of each outcome in the paper's cohort (Table 1)
_OUTCOME_SCALE = {"delta_pinter": (-6.8, 8.56), "delta_physfun": (-1.2, 6.96), "qor": (120.25, 18.97)}


@dataclass
class SyntheticSpineCohort:
    clinical: pd.DataFrame       # one row per patient
    ema: pd.DataFrame            # raw prompts: patient_id, timestamp, 12 item columns
    minutes: pd.DataFrame        # patient_id, timestamp, steps, heart_rate, asleep, worn
    outcomes: pd.DataFrame       # delta_pinter, delta_physfun, qor


def _z(x):
    return (x - x.mean()) / x.std()


def make_synthetic_cohort(n_patients: int = 122, random_state: int = 0) -> SyntheticSpineCohort:
    rng = np.random.default_rng(random_state)
    ids = np.array([f"SYN{i:03d}" for i in range(n_patients)])

    pain = rng.normal(size=n_patients)                  # pain burden
    fit = rng.normal(size=n_patients)                   # fitness / activity
    sleep_q = rng.normal(size=n_patients)               # sleep quality
    mep = rng.normal(0.35, 0.3, size=n_patients)        # movement-evoked pain coefficient

    # ------------------------------------------------------------------ clinical
    clinical = pd.DataFrame({
        "promis_pain_interference": 67 + 3.0 * pain + rng.normal(0, 2.5, n_patients),
        "promis_physical_function": 34 - 2.0 * pain + 2.0 * fit + rng.normal(0, 2.5, n_patients),
        "promis_pain_intensity": 65 + 2.5 * pain + rng.normal(0, 2.5, n_patients),
        "promis_anxiety": 56 + 3.0 * pain + rng.normal(0, 5, n_patients),
        "pcs13": np.clip(17 + 7 * pain + rng.normal(0, 6, n_patients), 0, 52).round(),
        "phq9": np.clip(6 + 2.5 * pain + rng.normal(0, 3, n_patients), 0, 27).round(),
        "nrs_back_pain": np.clip(7 + 1.0 * pain + rng.normal(0, 1.2, n_patients), 0, 10).round(),
        "nrs_leg_pain": np.clip(6.5 + 1.0 * pain + rng.normal(0, 1.5, n_patients), 0, 10).round(),
        "age": np.clip(58 + rng.normal(0, 12, n_patients) - 3 * fit, 21, 85).round(),
        "levels_fused": rng.choice([0, 1, 2, 3, 4, 5], n_patients, p=[.07, .3, .25, .18, .12, .08]),
        "minimally_invasive": rng.binomial(1, 0.2, n_patients),
        "preop_opioid_use": rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 0.8 * pain)))),
        "elixhauser": np.round(rng.normal(1, 4, n_patients)),
        "modified_frailty_index": np.clip(rng.poisson(1.0 + 0.3 * np.maximum(-fit, 0)), 0, 4),
    }, index=pd.Index(ids, name="patient_id"))

    # ------------------------------------------------------ minute-level wearable
    n_days = rng.integers(7, 22, n_patients)
    starts = pd.Timestamp("2022-03-01") + pd.to_timedelta(rng.integers(0, 400, n_patients), "D")
    minute_frames = []
    for i in range(n_patients):
        T = n_days[i] * 1440
        t = starts[i] + pd.to_timedelta(np.arange(T), "min")
        mod = np.arange(T) % 1440
        day = np.arange(T) // 1440
        awake_period = (mod >= 7 * 60) & (mod < 23 * 60)
        # wear: most of the waking day on most days; sometimes the band is left off
        wear_hours = np.where(rng.random(n_days[i]) < 0.12, rng.uniform(2, 7, n_days[i]),
                              rng.uniform(10, 16, n_days[i]))
        worn = (awake_period & ((mod - 7 * 60) < wear_hours[day] * 60)) | (~awake_period & (rng.random(n_days[i]) < 0.7)[day])
        # activity bouts during the waking day
        p_active = 1 / (1 + np.exp(-(-2.2 + 0.6 * fit[i] - 0.3 * pain[i])))
        active = awake_period & (rng.random(T) < p_active)
        active = active | np.roll(active, 1) | np.roll(active, 2)          # short bouts
        steps = np.where(active, rng.poisson(55 + 25 * max(fit[i], -1.5), T), 0)
        hr = 68 - 3 * fit[i] + 0.12 * steps + rng.normal(0, 3, T)
        hr[~awake_period] -= 8
        asleep = np.where(awake_period, np.nan,
                          (rng.random(T) > 1 / (1 + np.exp(-(-2.5 - 0.8 * sleep_q[i] + 0.4 * pain[i])))).astype(float))
        minute_frames.append(pd.DataFrame({
            "patient_id": ids[i], "timestamp": t, "steps": steps.astype(float),
            "heart_rate": np.where(worn, hr, np.nan), "asleep": np.where(worn, asleep, np.nan),
            "worn": worn.astype(int),
        }))
    minutes = pd.concat(minute_frames, ignore_index=True)

    # --------------------------------------------------------------------- EMA
    items = [it for v in EMA_DOMAINS.values() for it in v]
    ema_rows = []
    for i in range(n_patients):
        m = minute_frames[i]
        steps_cum = np.concatenate([[0], np.cumsum(m["steps"].to_numpy() * m["worn"].to_numpy())])
        level = {"pain": 50 + 12 * pain[i], "depression": 25 + 9 * pain[i] - 3 * sleep_q[i],
                 "disability": 45 + 10 * pain[i] - 6 * fit[i], "catastrophizing": 30 + 11 * pain[i]}
        phi = rng.uniform(0.1, 0.6)                       # pain inertia
        prev_pain = 0.0
        for d in range(n_days[i]):
            for k, hour in enumerate((8, 11, 14, 17, 20)):
                if rng.random() > 0.85:
                    continue
                minute_idx = d * 1440 + hour * 60 + int(rng.integers(0, 30))
                act = (steps_cum[minute_idx] - steps_cum[max(minute_idx - 30, 0)]) / 400.0
                pain_dev = phi * prev_pain + mep[i] * 10 * (act - 0.5) + 2.0 * k + rng.normal(0, 9)
                prev_pain = pain_dev
                row = [ids[i], m["timestamp"].iloc[minute_idx]]
                for dom, its in EMA_DOMAINS.items():
                    base = level[dom] + (pain_dev if dom == "pain" else 0.4 * pain_dev)
                    row += list(np.clip(base + rng.normal(0, 8, len(its)), 0, 100).round())
                ema_rows.append(row)
    ema = pd.DataFrame(ema_rows, columns=["patient_id", "timestamp", *items])

    # ---------------------------------------------------------------- outcomes
    pint, pfun = _z(clinical["promis_pain_interference"].values), _z(clinical["promis_physical_function"].values)
    lat = {
        "delta_pinter": -0.50 * pint + 0.40 * _z(mep) + 0.25 * pain - 0.25 * fit,
        "delta_physfun": -0.45 * pfun + 0.35 * fit - 0.35 * _z(mep) - 0.20 * pain,
        "qor": -0.40 * pain + 0.35 * fit + 0.35 * sleep_q - 0.35 * _z(mep),
    }
    shared_noise = rng.normal(0, 0.45, n_patients)
    outcomes = pd.DataFrame(index=clinical.index)
    for k, v in lat.items():
        sign = -1 if k == "delta_pinter" else 1          # worse recovery -> more pain, less function
        raw = v + sign * 0.3 * shared_noise + rng.normal(0, 0.5, n_patients)
        mu, sd = _OUTCOME_SCALE[k]
        outcomes[k] = (mu + sd * _z(raw)).round(1)

    return SyntheticSpineCohort(clinical=clinical, ema=ema, minutes=minutes, outcomes=outcomes)

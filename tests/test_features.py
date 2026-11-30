import numpy as np
import pandas as pd

from m3tl import features as fx


def test_ssa_recovers_trend():
    t = np.arange(30.0)
    trend = 0.5 * t
    noisy = trend + np.random.default_rng(0).normal(0, 2, 30)
    rec = fx.ssa_first_component(noisy)
    assert np.abs(rec - trend).mean() < np.abs(noisy - trend).mean()


def test_ema_statistics_and_rmssd():
    ema = pd.DataFrame({
        "patient_id": ["a"] * 4,
        "timestamp": pd.date_range("2022-01-01 08:00", periods=4, freq="3h"),
        "q1": [10, 20, 10, 20], "q2": [10, 20, 10, 20],
    })
    comp = fx.domain_composites(ema, {"pain": ["q1", "q2"]})
    f = fx.ema_statistical_features(comp, ["pain"])
    assert f.loc["a", "ema_pain_mean"] == 15
    assert f.loc["a", "ema_pain_rmssd"] == 10      # successive differences are all +-10


def _minutes(pid, days, steps_fn, wear_hours=12):
    t = pd.date_range("2022-01-01", periods=days * 1440, freq="min")
    mod = np.arange(len(t)) % 1440
    worn = ((mod >= 7 * 60) & (mod < (7 + wear_hours) * 60)).astype(int)
    return pd.DataFrame({"patient_id": pid, "timestamp": t, "steps": steps_fn(len(t)),
                         "heart_rate": 70.0, "asleep": np.nan, "worn": worn})


def test_daily_features_drop_short_wear_days():
    rng = np.random.default_rng(0)
    m = pd.concat([_minutes("a", 3, lambda n: rng.poisson(5, n).astype(float), wear_hours=12),
                   _minutes("b", 3, lambda n: rng.poisson(5, n).astype(float), wear_hours=4)])
    daily = fx.daily_wearable_features(m)
    assert set(daily["patient_id"]) == {"a"}       # 4 h/day < 8 h threshold


def test_coupling_detects_movement_evoked_pain():
    rng = np.random.default_rng(1)
    m = _minutes("a", 10, lambda n: rng.poisson(rng.choice([0, 80], n)).astype(float))
    stamps = pd.Timestamp("2022-01-01") + pd.to_timedelta(
        [d * 1440 + h * 60 + 7 for d in range(10) for h in (9, 12, 15, 18)], "min")
    comp = pd.DataFrame({"patient_id": "a", "timestamp": stamps})
    w = fx.window_activity(comp.assign(pain=0.0), m)
    comp["pain"] = 0.02 * w["steps_before"].values + rng.normal(0, 3, len(comp))
    cp = fx.ema_wearable_coupling(comp, m, domains=["pain"])
    assert cp.loc["a", "coupling_activity_predicts_pain"] > 0.5

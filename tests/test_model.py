import numpy as np
import pandas as pd
import pytest
import torch

from m3tl import (M3TLPipeline, M3TLRegressor, MultiTaskSparseGroupLasso, build_features,
                  make_synthetic_cohort, regression_metrics)
from m3tl.model import AutomaticWeightedLoss


def test_automatic_weighted_loss_matches_formula():
    awl = AutomaticWeightedLoss(2)
    losses = torch.tensor([1.0, 4.0])
    # sigma = 1: 0.5 * loss + ln 2 per task
    assert awl(losses).item() == pytest.approx(0.5 * 5 + 2 * np.log(2), rel=1e-6)
    np.testing.assert_allclose(awl.weights.numpy(), [0.5, 0.5])


def test_group_lasso_selects_informative_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 12))
    Y = np.c_[X[:, 0] + X[:, 1], X[:, 0] - X[:, 6], X[:, 1]] + 0.1 * rng.normal(size=(150, 3))
    groups = np.repeat(["a", "b", "c"], 4)
    sel = MultiTaskSparseGroupLasso(groups, group_reg=0.05, l1_reg=0.05).fit(X, Y)
    assert {0, 1, 6} <= set(np.where(sel.support_)[0])
    assert sel.support_[8:].sum() == 0            # group "c" is pure noise


def test_regressor_learns_shared_structure():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6)).astype(np.float32)
    z = X[:, 0] - X[:, 1]
    Y = np.c_[z, 2 * z + 10, -z * 5] + 0.1 * rng.normal(size=(120, 3))
    m = M3TLRegressor(epochs=300, random_state=0).fit(X, Y)
    pred = m.predict(X)
    for t in range(3):
        assert regression_metrics(Y[:, t], pred[:, t])["R2"] > 0.8
    assert m.task_weights_.shape == (3,)
    assert m.input_gradients(X[:5]).shape == (5, 3, 6)


@pytest.fixture(scope="module")
def small_cohort():
    c = make_synthetic_cohort(n_patients=40, random_state=3)
    return build_features(c), c.outcomes


def test_build_features_has_four_modalities(small_cohort):
    F, Y = small_cohort
    assert list(F) == ["clinical", "ema", "wearable", "ema_x_wearable"]
    assert all(len(f) == len(Y) for f in F.values())


def test_pipeline_end_to_end(small_cohort):
    F, Y = small_cohort
    pipe = M3TLPipeline(epochs=50).fit(F, Y)
    pred = pipe.predict(F)
    assert pred.shape == Y.shape and not pred.isna().any().any()
    attr = pipe.attributions(F)
    assert set(attr) == set(Y.columns)
    imp = pipe.modality_importance(F)
    assert set(imp.columns) == set(Y.columns)
    assert len(pipe.selected_features_) == len(attr["qor"].columns)

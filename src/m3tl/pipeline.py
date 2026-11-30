"""End-to-end pipeline, leave-one-out evaluation and interpretation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

from .model import M3TLRegressor
from .selection import MultiTaskSparseGroupLasso

__all__ = ["M3TLPipeline", "loocv_predict", "regression_metrics", "LOOCVResult"]


class M3TLPipeline:
    """Impute -> scale -> multi-task sparse group lasso selection -> M3TL.

    Parameters
    ----------
    group_reg, l1_reg
        Feature-selection penalties (see :class:`~m3tl.selection.MultiTaskSparseGroupLasso`).
    knn_neighbors
        K for patient-level missing data (paper: KNN imputation with 3 neighbours).
    model_kwargs
        Passed to :class:`~m3tl.model.M3TLRegressor`.
    """

    def __init__(self, group_reg: float = 0.1, l1_reg: float = 0.05, knn_neighbors: int = 3,
                 **model_kwargs):
        self.group_reg = group_reg
        self.l1_reg = l1_reg
        self.knn_neighbors = knn_neighbors
        self.model_kwargs = model_kwargs

    @staticmethod
    def _stack(features: Mapping[str, pd.DataFrame]):
        X = pd.concat(features.values(), axis=1)
        groups = np.concatenate([[g] * f.shape[1] for g, f in features.items()])
        return X, groups

    def fit(self, features: Mapping[str, pd.DataFrame], Y: pd.DataFrame) -> "M3TLPipeline":
        X, groups = self._stack(features)
        self.feature_names_ = X.columns.tolist()
        self.groups_ = groups
        self.tasks_ = list(Y.columns)
        self.imputer_ = KNNImputer(n_neighbors=self.knn_neighbors, keep_empty_features=True)
        self.scaler_ = StandardScaler()
        Xt = self.scaler_.fit_transform(self.imputer_.fit_transform(X.values))

        self.selector_ = MultiTaskSparseGroupLasso(groups, self.group_reg, self.l1_reg).fit(Xt, Y.values)
        self.mask_ = self.selector_.support_
        if not self.mask_.any():
            raise RuntimeError("no features selected; lower group_reg / l1_reg")
        self.model_ = M3TLRegressor(**self.model_kwargs).fit(Xt[:, self.mask_], Y.values)
        return self

    def transform(self, features: Mapping[str, pd.DataFrame]) -> np.ndarray:
        X, _ = self._stack(features)
        Xt = self.scaler_.transform(self.imputer_.transform(X[self.feature_names_].values))
        return Xt[:, self.mask_]

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        index = next(iter(features.values())).index
        return pd.DataFrame(self.model_.predict(self.transform(features)), index=index, columns=self.tasks_)

    @property
    def selected_features_(self) -> pd.DataFrame:
        return pd.DataFrame({
            "feature": np.asarray(self.feature_names_)[self.mask_],
            "modality": self.groups_[self.mask_],
        })

    @property
    def task_weights_(self) -> pd.Series:
        return pd.Series(self.model_.task_weights_, index=self.tasks_, name="learned weight 0.5/sigma^2")

    def attributions(self, features: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Gradient x input attribution per patient and outcome (inputs are standardised,
        so each value is the contribution relative to an average patient)."""
        Xs = self.transform(features)
        grads = self.model_.input_gradients(Xs)              # (n, T, p)
        index = next(iter(features.values())).index
        names = np.asarray(self.feature_names_)[self.mask_]
        return {t: pd.DataFrame(grads[:, i, :] * Xs, index=index, columns=names)
                for i, t in enumerate(self.tasks_)}

    def modality_importance(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        """Mean |attribution| summed within each modality, per outcome."""
        mods = self.groups_[self.mask_]
        out = {}
        for t, a in self.attributions(features).items():
            out[t] = a.abs().mean().groupby(mods).sum()
        return pd.DataFrame(out)


def regression_metrics(y_true, y_pred, n_predictors: int = 1) -> dict:
    """MAE, RMSE, R^2 and adjusted R^2 (paper Section 5.1).

    Adjusted R^2 is ``1 - (1 - R^2)(n - 1)/(n - p - 1)``.  By default ``p = 1``
    (the model's prediction is the single regressor), which matches the original
    evaluation code used for the paper.  Pass the number of selected input
    features for the classical, more conservative definition.
    """
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    adj = 1 - (1 - r2) * (n - 1) / max(n - n_predictors - 1, 1)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2, "adjusted_R2": adj}


@dataclass
class LOOCVResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    selection_frequency: pd.Series
    task_weights: pd.DataFrame
    n_selected: list = field(default_factory=list)


def loocv_predict(features: Mapping[str, pd.DataFrame], Y: pd.DataFrame, **pipeline_kwargs) -> LOOCVResult:
    """Leave-one-out CV. Imputation, scaling and feature selection are refit in every fold."""
    index = Y.index
    preds = pd.DataFrame(index=index, columns=Y.columns, dtype=float)
    counts, weights, n_sel = None, [], []
    for tr, te in LeaveOneOut().split(index):
        sub = lambda idx: {k: v.iloc[idx] for k, v in features.items()}
        pipe = M3TLPipeline(**pipeline_kwargs).fit(sub(tr), Y.iloc[tr])
        preds.iloc[te] = pipe.predict(sub(te)).values
        sel = pd.Series(pipe.mask_.astype(int), index=pipe.feature_names_)
        counts = sel if counts is None else counts + sel
        weights.append(pipe.task_weights_)
        n_sel.append(int(pipe.mask_.sum()))
    metrics = pd.DataFrame({t: regression_metrics(Y[t], preds[t]) for t in Y.columns}).T
    return LOOCVResult(predictions=preds, metrics=metrics,
                       selection_frequency=(counts / len(index)).sort_values(ascending=False),
                       task_weights=pd.DataFrame(weights).reset_index(drop=True), n_selected=n_sel)

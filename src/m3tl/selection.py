"""Multi-modal, multi-task feature selection (Section 4.1, Eq. 1 of the paper).

A linear multi-task model ``Y ~ X B`` (``B`` is ``p x T``) is fit with a sparse
group lasso penalty in which the groups are the data modalities:

    min_B  L(B; X, Y)  +  lambda1 ||B||_1  +  lambda2 sum_g sqrt(d_g) ||B_g||_2

(Yuan & Lin, 2006).  Features whose row of ``B`` is non-zero for any outcome are
kept.  The optimisation uses the `group-lasso` library
(https://group-lasso.readthedocs.io, Yngve Mardal Moe), as in the original
implementation; this class is a thin wrapper that standardises inputs and
outcomes and exposes the selected features per modality.

The original study used ``group_reg=3, l1_reg=0.15`` on raw-scale outcomes.  Here
outcomes are standardised first, so the defaults (``group_reg=0.1, l1_reg=0.05``)
are on a different scale; tune them so a sensible number of features is kept
(the paper kept 46).
"""

from __future__ import annotations

import warnings
from typing import Mapping, Sequence

import numpy as np
from group_lasso import GroupLasso

__all__ = ["MultiTaskSparseGroupLasso"]


class MultiTaskSparseGroupLasso:
    """Sparse group lasso feature selection for several continuous outcomes.

    Parameters
    ----------
    groups
        Modality label for every column of ``X`` (e.g. ``"clinical"``, ``"ema"``).
    group_reg, l1_reg
        Group and L1 penalty strengths (``group_lasso.GroupLasso`` arguments).
    """

    def __init__(self, groups: Sequence[str], group_reg: float = 0.1, l1_reg: float = 0.05,
                 n_iter: int = 1000, tol: float = 1e-3, random_state: int | None = 0):
        self.groups = np.asarray(groups)
        self.group_reg = group_reg
        self.l1_reg = l1_reg
        self.n_iter = n_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "MultiTaskSparseGroupLasso":
        X = np.asarray(X, float)
        Y = np.asarray(Y, float).reshape(len(X), -1)
        if len(self.groups) != X.shape[1]:
            raise ValueError("need one group label per feature")
        labels = {g: i + 1 for i, g in enumerate(dict.fromkeys(self.groups))}
        self._group_ids = np.array([labels[g] for g in self.groups])

        Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        Ys = (Y - Y.mean(0)) / np.where(Y.std(0) > 0, Y.std(0), 1)
        self.model_ = GroupLasso(
            groups=self._group_ids, group_reg=self.group_reg, l1_reg=self.l1_reg,
            frobenius_lipschitz=True, scale_reg="inverse_group_size", subsampling_scheme=1,
            supress_warning=True, n_iter=self.n_iter, tol=self.tol, random_state=self.random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(Xs, Ys)
        self.coef_ = np.asarray(self.model_.coef_).reshape(X.shape[1], -1)
        self.support_ = np.any(self.coef_ != 0, axis=1)
        return self

    def selected(self, names: Sequence[str]) -> list[str]:
        return [n for n, keep in zip(names, self.support_) if keep]

    def selected_by_group(self, names: Sequence[str]) -> Mapping[str, list[str]]:
        names = np.asarray(names)
        return {g: names[(self.groups == g) & self.support_].tolist() for g in dict.fromkeys(self.groups)}

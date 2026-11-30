"""M3TL: Multi-Modal Multi-Task Learning (Section 4.2-4.3 of the paper).

Architecture (Fig. 3): one shared dense layer (hard parameter sharing, 30 units)
-> batch normalisation -> ReLU -> one linear head per outcome.

Loss (Eq. 8): each task's MSE is weighted by a *learned* noise parameter sigma_t,
following uncertainty weighting (Kendall, Gal & Cipolla, CVPR 2018), with the
positive regulariser ln(1 + sigma_t^2) of Liebel & Koerner (2018) so that weights
cannot collapse, plus an L2 penalty on every task head:

    L = sum_t  MSE_t / (2 sigma_t^2)  +  sum_t ln(1 + sigma_t^2)  +  l2 * sum_t ||w_t||^2

Implementation notes
--------------------
* The weighted loss matches ``AutomaticWeightedLoss``
  (https://github.com/Mikoto10032/AutomaticWeightedLoss, Apache-2.0), the PyTorch
  implementation of Liebel & Koerner used in the original study: sigma is a direct
  parameter initialised to 1 and has its own optimiser group (lr 1e-2, weight decay 1e-3).
* The multi-task set-up (shared trunk, one head per regression output, full-batch
  training) follows Yarin Gal's reference example,
  https://github.com/yaringal/multi-task-learning-example.
* Network: Adam with lr 1e-3, single full batch, 450 epochs, 30 hidden units (paper).
  The paper used weight decay 1e-2 on the real cohort and does not report the L2
  strength; the defaults here (weight decay 1e-1, L2 1.0) were chosen by 10-fold CV
  on the synthetic cohort.  Grid-search them (and ``hidden`` in {10, 20, 25, 30, 40},
  ``lr`` in {1e-1, 1e-2, 1e-3, 1e-4}, as in the paper) for your own data.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

__all__ = ["AutomaticWeightedLoss", "M3TLNet", "M3TLRegressor"]


class AutomaticWeightedLoss(nn.Module):
    """sum_t 0.5 / sigma_t^2 * loss_t + ln(1 + sigma_t^2), with learnable sigma_t (init 1)."""

    def __init__(self, n_tasks: int):
        super().__init__()
        self.sigma = nn.Parameter(torch.ones(n_tasks))

    def forward(self, losses: torch.Tensor) -> torch.Tensor:
        s2 = self.sigma ** 2
        return (0.5 / s2 * losses + torch.log1p(s2)).sum()

    @property
    def weights(self) -> torch.Tensor:
        return 0.5 / self.sigma.detach() ** 2


class M3TLNet(nn.Module):
    def __init__(self, n_features: int, n_tasks: int, hidden: int = 30):
        super().__init__()
        self.shared = nn.Linear(n_features, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.act = nn.ReLU()
        self.heads = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(n_tasks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn(self.shared(x)))
        return torch.cat([head(h) for head in self.heads], dim=1)

    def head_l2(self) -> torch.Tensor:
        return sum((h.weight ** 2).sum() for h in self.heads)


class M3TLRegressor:
    """Scikit-learn style wrapper: ``fit(X, Y)`` with ``Y`` of shape ``(n, T)``.

    Outcomes are standardised internally (and predictions mapped back) so tasks on
    very different scales start on equal footing before the learned weights adapt.
    """

    def __init__(self, hidden: int = 30, lr: float = 1e-3, weight_decay: float = 1e-1,
                 awl_lr: float = 1e-2, awl_weight_decay: float = 1e-3, l2: float = 1.0,
                 epochs: int = 450, random_state: int | None = 0, device: str = "cpu"):
        self.hidden = hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.awl_lr = awl_lr
        self.awl_weight_decay = awl_weight_decay
        self.l2 = l2
        self.epochs = epochs
        self.random_state = random_state
        self.device = device

    def fit(self, X, Y) -> "M3TLRegressor":
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
        X = np.asarray(X, np.float32)
        Y = np.asarray(Y, np.float32).reshape(len(X), -1)
        self.y_mean_, self.y_std_ = Y.mean(0), Y.std(0) + 1e-8
        x = torch.from_numpy(X).to(self.device)
        y = torch.from_numpy((Y - self.y_mean_) / self.y_std_).to(self.device)

        self.net_ = M3TLNet(X.shape[1], Y.shape[1], self.hidden).to(self.device)
        self.awl_ = AutomaticWeightedLoss(Y.shape[1]).to(self.device)
        opt = torch.optim.Adam([
            {"params": self.net_.parameters(), "lr": self.lr, "weight_decay": self.weight_decay},
            {"params": self.awl_.parameters(), "lr": self.awl_lr, "weight_decay": self.awl_weight_decay},
        ])
        self.loss_curve_ = []
        self.net_.train()
        for _ in range(self.epochs):                      # single full batch per epoch
            mse = ((self.net_(x) - y) ** 2).mean(0)
            loss = self.awl_(mse) + self.l2 * self.net_.head_l2()
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.loss_curve_.append(loss.item())
        return self

    @torch.no_grad()
    def predict(self, X) -> np.ndarray:
        self.net_.eval()
        out = self.net_(torch.from_numpy(np.asarray(X, np.float32)).to(self.device)).cpu().numpy()
        return out * self.y_std_ + self.y_mean_

    @property
    def task_weights_(self) -> np.ndarray:
        """Learned task weights 0.5 / sigma_t^2."""
        return self.awl_.weights.cpu().numpy()

    def input_gradients(self, X) -> np.ndarray:
        """d prediction / d input, shape ``(n, T, p)``, in original outcome units."""
        self.net_.eval()
        x = torch.from_numpy(np.asarray(X, np.float32)).to(self.device).requires_grad_(True)
        grads = []
        for t in range(len(self.net_.heads)):
            g, = torch.autograd.grad(self.net_(x)[:, t].sum(), x)
            grads.append(g.cpu().numpy() * self.y_std_[t])
        return np.stack(grads, axis=1)

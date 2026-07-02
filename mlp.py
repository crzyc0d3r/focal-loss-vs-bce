"""A tiny numpy MLP whose training loss is pluggable.

The network is fixed (2 -> hidden tanh -> 1 logit); what varies between
experiments is only the loss. Both losses expose an analytic dL/dz, so
backprop below is loss-agnostic: it just consumes the per-sample logit
gradient supplied by the loss module.
"""

from __future__ import annotations

from typing import Callable, List

import numpy as np

from losses import sigmoid

GradFn = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (p, y) -> dL/dz
LossFn = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (p, y) -> loss


class TinyMLP:
    def __init__(self, hidden: int = 24, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(scale=0.8, size=(2, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(scale=0.8, size=hidden)
        self.b2 = 0.0

    def forward(self, x: np.ndarray):
        h = np.tanh(x @ self.w1 + self.b1)
        z = h @ self.w2 + self.b2
        return h, z, sigmoid(z)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[2]

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(int)

    def fit(self, x: np.ndarray, y: np.ndarray, loss_fn: LossFn,
            grad_fn: GradFn, lr: float = 0.05, epochs: int = 600,
            verbose_every: int = 0) -> List[float]:
        n = len(x)
        history = []
        for epoch in range(epochs):
            h, _, p = self.forward(x)
            history.append(float(loss_fn(p, y).mean()))

            dz = grad_fn(p, y) / n                     # (n,)
            dw2 = h.T @ dz                             # (hidden,)
            db2 = dz.sum()
            dh = np.outer(dz, self.w2) * (1.0 - h ** 2)  # (n, hidden)
            dw1 = x.T @ dh                             # (2, hidden)
            db1 = dh.sum(axis=0)

            self.w2 -= lr * dw2
            self.b2 -= lr * db2
            self.w1 -= lr * dw1
            self.b1 -= lr * db1

            if verbose_every and (epoch + 1) % verbose_every == 0:
                print(f"  epoch {epoch + 1:4d}  mean loss {history[-1]:.4f}")
        return history

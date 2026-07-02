"""Synthetic imbalanced 2-D dataset.

Majority class: broad Gaussian blob around the origin.
Minority class: tighter blob sitting *inside* the majority's footprint,
so the classes overlap heavily. With a 90:10 ratio, a model trained with
plain BCE can score ~90% accuracy by always predicting the majority --
exactly the failure mode focal loss is designed to fix.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def make_imbalanced(n: int = 2000, minority_frac: float = 0.1,
                    seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_min = int(n * minority_frac)
    n_maj = n - n_min

    x_maj = rng.normal(loc=(0.0, 0.0), scale=1.4, size=(n_maj, 2))
    x_min = rng.normal(loc=(1.1, 1.1), scale=0.9, size=(n_min, 2))

    x = np.vstack([x_maj, x_min])
    y = np.concatenate([np.zeros(n_maj), np.ones(n_min)])

    order = rng.permutation(n)
    return x[order], y[order]


def train_test_split(x: np.ndarray, y: np.ndarray, test_frac: float = 0.3,
                     seed: int = 0):
    rng = np.random.default_rng(seed + 1)
    idx = rng.permutation(len(x))
    n_test = int(len(x) * test_frac)
    test, train = idx[:n_test], idx[n_test:]
    return x[train], x[test], y[train], y[test]

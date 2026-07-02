"""Binary cross-entropy and focal loss, with analytic logit gradients.

Notation (per sample, y in {0, 1}, p = sigmoid(z)):

    pt = p        if y == 1        (probability assigned to the true class)
         1 - p    if y == 0

    BCE   = -log(pt)
    Focal = -alpha_t * (1 - pt)^gamma * log(pt)

where alpha_t = alpha for the positive (minority) class and 1 - alpha for
the negative class. Two knobs, two effects:

* gamma  -- *down-weights easy examples*: when the model is already
  confident (pt near 1), the (1 - pt)^gamma factor crushes the loss, so
  gradient budget shifts to hard examples.
* alpha  -- *inverse class weighting*: scales the two classes so the rare
  class is not drowned out (set it near the majority-class frequency).

With gamma = 0 and alpha = 0.5, focal loss reduces to (0.5x) BCE.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-7


def sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _pt(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.clip(np.where(y == 1, p, 1.0 - p), EPS, 1.0 - EPS)


def bce_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Element-wise binary cross-entropy."""
    return -np.log(_pt(p, y))


def focal_loss(p: np.ndarray, y: np.ndarray,
               alpha: float = 0.5, gamma: float = 2.0) -> np.ndarray:
    """Element-wise focal loss (Lin et al., 2017)."""
    pt = _pt(p, y)
    at = np.where(y == 1, alpha, 1.0 - alpha)
    return -at * (1.0 - pt) ** gamma * np.log(pt)


def bce_grad_z(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """d(BCE)/dz -- the classic p - y."""
    return p - y


def focal_grad_z(p: np.ndarray, y: np.ndarray,
                 alpha: float = 0.5, gamma: float = 2.0) -> np.ndarray:
    """d(Focal)/dz, derived via pt.

    With s = +1 for y=1 and -1 for y=0 (sign of dpt/dz / (pt(1-pt))):

        dL/dz = s * alpha_t * [ gamma * pt * (1-pt)^gamma * log(pt)
                                - (1-pt)^(gamma+1) ]

    Sanity check: gamma=0, alpha_t=1 gives s * (pt - 1) = p - y.
    """
    pt = _pt(p, y)
    at = np.where(y == 1, alpha, 1.0 - alpha)
    s = np.where(y == 1, 1.0, -1.0)
    return s * at * (gamma * pt * (1.0 - pt) ** gamma * np.log(pt)
                     - (1.0 - pt) ** (gamma + 1.0))

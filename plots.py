"""Diagnostic figures: loss-shape curves and decision regions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from losses import bce_loss, focal_loss
from mlp import TinyMLP


def plot_loss_curves(alpha: float, gammas=(0.0, 1.0, 3.0, 5.0),
                     path: str = "plots/loss_curves.png") -> None:
    """Loss vs predicted probability for the positive class (y = 1)."""
    p = np.linspace(0.01, 0.99, 300)
    y = np.ones_like(p)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(p, bce_loss(p, y), "k--", lw=2, label="BCE")
    for g in gammas:
        ax.plot(p, focal_loss(p, y, alpha=alpha, gamma=g), lw=2,
                label=f"focal (gamma={g:g}, alpha={alpha:g})")
    ax.set_xlabel("predicted probability for the true class (pt)")
    ax.set_ylabel("loss")
    ax.set_title("Focal loss down-weights confident (easy) predictions")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_decision_regions(models: Dict[str, TinyMLP], x: np.ndarray,
                          y: np.ndarray,
                          path: str = "plots/decision_regions.png") -> None:
    pad = 0.7
    xs = np.linspace(x[:, 0].min() - pad, x[:, 0].max() + pad, 250)
    ys = np.linspace(x[:, 1].min() - pad, x[:, 1].max() + pad, 250)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])

    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 5.5),
                             sharex=True, sharey=True)
    for ax, (name, model) in zip(np.atleast_1d(axes), models.items()):
        zz = model.predict_proba(grid).reshape(gx.shape)
        ax.contourf(gx, gy, zz, levels=[0.0, 0.5, 1.0],
                    colors=["#cfe3ff", "#ffd7cf"], alpha=0.9)
        ax.contour(gx, gy, zz, levels=[0.5], colors="k", linewidths=1.2)
        maj, mnr = y == 0, y == 1
        ax.scatter(x[maj, 0], x[maj, 1], s=10, c="#2a6fdb",
                   alpha=0.5, label="majority (y=0)")
        ax.scatter(x[mnr, 0], x[mnr, 1], s=16, c="#d1495b",
                   alpha=0.85, label="minority (y=1)")
        ax.set_title(name)
        ax.legend(loc="lower left")
    fig.suptitle("Decision regions on the held-out test set")
    _save(fig, path)


def _save(fig, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"saved {out}")

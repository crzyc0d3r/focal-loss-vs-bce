"""Train the same tiny MLP twice -- once with BCE, once with focal loss --
on a 90:10 imbalanced dataset, and compare what each model actually learned.

Examples:
    python main.py
    python main.py --gamma 3 --alpha 0.9 --epochs 800
"""

from __future__ import annotations

import argparse
from functools import partial

import numpy as np

from data import make_imbalanced, train_test_split
from losses import bce_grad_z, bce_loss, focal_grad_z, focal_loss
from mlp import TinyMLP
from plots import plot_decision_regions, plot_loss_curves


def evaluate(name: str, model: TinyMLP, x: np.ndarray, y: np.ndarray) -> dict:
    pred = model.predict(x)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y)
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"name": name, "accuracy": acc, "minority_recall": recall,
            "minority_precision": precision, "minority_f1": f1,
            "confusion": (tn, fp, fn, tp)}


def main() -> None:
    parser = argparse.ArgumentParser(description="BCE vs focal loss under class imbalance")
    parser.add_argument("--n", type=int, default=2000, help="dataset size")
    parser.add_argument("--minority-frac", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.9,
                        help="positive-class weight (~ majority frequency)")
    parser.add_argument("--gamma", type=float, default=2.0,
                        help="focusing parameter")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    x, y = make_imbalanced(args.n, args.minority_frac, seed=args.seed)
    x_train, x_test, y_train, y_test = train_test_split(x, y, seed=args.seed)
    print(f"train: {len(x_train)} samples "
          f"({int(y_train.sum())} minority, {int((1 - y_train).sum())} majority)")

    print("\nTraining with BCE loss ...")
    bce_model = TinyMLP(hidden=args.hidden, seed=args.seed)
    bce_model.fit(x_train, y_train, bce_loss, bce_grad_z,
                  lr=args.lr, epochs=args.epochs, verbose_every=args.epochs // 3)

    print(f"\nTraining with focal loss (alpha={args.alpha}, gamma={args.gamma}) ...")
    f_loss = partial(focal_loss, alpha=args.alpha, gamma=args.gamma)
    f_grad = partial(focal_grad_z, alpha=args.alpha, gamma=args.gamma)
    focal_model = TinyMLP(hidden=args.hidden, seed=args.seed)
    focal_model.fit(x_train, y_train, f_loss, f_grad,
                    lr=args.lr, epochs=args.epochs, verbose_every=args.epochs // 3)

    rows = [evaluate("BCE", bce_model, x_test, y_test),
            evaluate("Focal", focal_model, x_test, y_test)]

    print(f"\n{'model':<8}{'accuracy':>10}{'recall':>10}{'precision':>11}{'F1':>8}"
          f"{'confusion (tn,fp,fn,tp)':>26}")
    for r in rows:
        print(f"{r['name']:<8}{r['accuracy']:>10.3f}{r['minority_recall']:>10.3f}"
              f"{r['minority_precision']:>11.3f}{r['minority_f1']:>8.3f}"
              f"{str(r['confusion']):>26}")

    print("\nNote: accuracy alone is misleading here -- always predicting the "
          "majority class already scores ~90%. Compare minority recall/F1.")

    plot_loss_curves(alpha=args.alpha)
    plot_decision_regions(
        {"BCE loss": bce_model,
         f"Focal loss (a={args.alpha:g}, g={args.gamma:g})": focal_model},
        x_test, y_test)


if __name__ == "__main__":
    main()

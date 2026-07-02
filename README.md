# focal-loss-vs-bce

A from-scratch (numpy-only) comparison of **binary cross-entropy** and
**focal loss** on an imbalanced classification task, including the analytic
gradients, a tiny MLP trained with each loss, and the decision-region plots
that make the difference visible.

## Why

Binary cross-entropy treats every sample the same: a prediction of `p = 0.8`
for a majority-class example contributes exactly as much loss as `p = 0.8`
for a rare minority-class example. On a 90:10 dataset that means ~90% of the
gradient signal comes from easy majority examples, and the cheapest way to
reduce loss is to predict the majority class everywhere. Accuracy looks great
(~90%); minority recall is near zero.

[Focal loss](https://arxiv.org/abs/1708.02002) fixes this with two changes:

1. **`(1 - pt)^gamma` focusing factor** — once the model is confident about an
   example (`pt` near 1), its loss is crushed toward zero, so easy examples
   stop dominating the gradient. Larger `gamma` = stronger down-weighting.
2. **`alpha` class weighting** — the positive (minority) class is scaled by
   `alpha` and the negative class by `1 - alpha`, i.e. inverse-frequency
   weighting, so the rare class is not drowned out. With `gamma = 0` and
   `alpha = 0.5`, focal loss reduces to (a scaled) BCE.

This repo trains the *same* tiny MLP twice — identical data, architecture,
initialization, and optimizer; only the loss differs — and reports accuracy,
minority recall/precision/F1, and confusion matrices, plus two figures:
the loss-shape curves for several `gamma` values and side-by-side decision
regions.

## Code map

| Path | What it does |
|---|---|
| `losses.py` | BCE and focal loss + analytic `dL/dz` logit gradients (derivation in docstrings) |
| `data.py` | Synthetic 90:10 dataset: minority blob overlapping the majority blob; train/test split |
| `mlp.py` | Tiny numpy MLP (2 → tanh hidden → logit) with loss-agnostic backprop |
| `plots.py` | Loss-vs-`pt` curves for several gammas; decision-region comparison |
| `main.py` | CLI: trains both models, prints the metric table, writes figures to `plots/` |

## How the pieces fit

```mermaid
flowchart LR
    D[data.py<br/>90:10 overlapping blobs] --> T1[TinyMLP + BCE]
    D --> T2[TinyMLP + focal loss]
    L[losses.py<br/>loss + dL/dz] --> T1
    L --> T2
    T1 --> E[metric table<br/>accuracy vs minority recall/F1]
    T2 --> E
    T1 --> P[plots.py<br/>decision regions + loss curves]
    T2 --> P
```

## Run it

```bash
pip install -r requirements.txt
python main.py                       # defaults: alpha=0.9, gamma=2, 600 epochs
python main.py --gamma 3 --alpha 0.9 --epochs 800
python main.py --gamma 0 --alpha 0.5 # sanity check: behaves like BCE
```

Typical output shape (exact numbers vary with the seed):

```
model    accuracy    recall  precision      F1   confusion (tn,fp,fn,tp)
BCE         0.90x     ~0.2x      high     low
Focal       0.8xx     ~0.7x    moderate  higher
```

The point the table makes: the BCE model buys its higher *accuracy* by
ignoring the minority class, while the focal model trades a little accuracy
for a large jump in minority recall/F1 — usually the trade you want when the
minority class is the one that matters (fraud, disease, defects).

Figures land in `plots/` (gitignored):

- `loss_curves.png` — how `gamma` reshapes the loss for confident predictions
- `decision_regions.png` — BCE's near-degenerate boundary vs focal's carved-out
  minority region

## Knobs

| Flag | Meaning | Default |
|---|---|---|
| `--alpha` | positive-class weight (set near the majority frequency) | 0.9 |
| `--gamma` | focusing strength; 0 disables down-weighting | 2.0 |
| `--minority-frac` | class imbalance of the synthetic data | 0.1 |
| `--epochs`, `--lr`, `--hidden`, `--seed` | usual training knobs | 600 / 0.5 / 24 / 0 |

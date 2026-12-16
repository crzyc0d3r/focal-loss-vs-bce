# Focal loss vs. binary cross-entropy

Compare **binary cross-entropy** (BCE) and **focal loss** on the same
imbalanced classification task. Inspect the NumPy gradients, compare
minority-class recall and plot the two decision regions.

## What changes in the loss?

Let $`p_t`$ be the probability assigned to the true class. BCE gives two
examples with the same $`p_t`$ the same loss, regardless of class. A model
that always predicts the majority class on a 90/10 split has 90% accuracy
and zero minority recall, so examine both metrics.

[Focal loss](https://arxiv.org/abs/1708.02002) adds a class weight and
a focusing factor.

```math
L_{\mathrm{BCE}}=-\log p_t,\qquad
L_{\mathrm{focal}}=-\alpha_t(1-p_t)^\gamma\log p_t
```

- Increasing $`\gamma`$ reduces the relative contribution of easy examples.
- The class weight $`\alpha_t`$ is $`\alpha`$ for positive examples and
  $`1-\alpha`$ for negative examples. With $`\gamma=0`$ and $`\alpha=0.5`$,
  focal loss is half the BCE loss.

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

![Focal loss vs. binary cross-entropy · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python main.py                       # defaults: alpha=0.9, gamma=2, 600 epochs
python main.py --gamma 3 --alpha 0.9 --epochs 800
python main.py --gamma 0 --alpha 0.5 # sanity check: loss equals half of BCE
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

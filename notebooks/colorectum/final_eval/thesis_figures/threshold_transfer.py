"""Figs. 'threshold_transfer_tile' and 'threshold_transfer_slide' from threshold_transfer.csv
(written by threshold_transfer_data.py), colorectum."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "notebooks/prostate/final_eval/thesis_figures"))
import thesis_style as ts
OUT = Path.home() / "diploma_thesis/figs/results/colorectum"

ts.apply()
d = pd.read_csv(Path(__file__).parent / "threshold_transfer.csv")
ARCH = {"vgg16": "VGG16", "resnet50": "ResNet50", "gvit": "ViT-B/16", "pgp": "PGP", "virchow2": "Virchow2"}


def name(k):
    a, s, *m = k.split("_", 2)
    if m:
        return f"{ARCH[a]}, {'mixed' if m[0] == 'hybrid_mil' else 'weak'} MIL"
    return f"{ARCH[a]}{', aug.' if s == 'stain' else ''}"


order = [f"{a}_{s}" for a in ARCH for s in ("nostain", "stain")] + \
        [f"{a}_nostain_{m}" for a in ("pgp", "virchow2") for m in ("hybrid_mil", "classic_mil")]
Y = {m: i for i, m in enumerate(order)}


def style(ax):
    ax.axhline(9.5, color=ts.MUTED, lw=0.6)
    ax.grid(axis="x", color=ts.MUTED, alpha=0.25, lw=0.5)
    for i in range(len(order)):
        ax.axhline(i, color=ts.MUTED, alpha=0.12, lw=0.5, zorder=0)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)


# tile level
fig, ax = plt.subplots(figsize=(ts.TEXT_WIDTH, 3.7), layout="constrained")
x = d[d.level == "tile"]
for e, st in (("in_house", dict(color=ts.BLUE, mfc=ts.BLUE, label="in-house")),
              ("external_none", dict(color=ts.ORANGE, mfc=ts.ORANGE, label="external")),
              ("external_4.2", dict(color=ts.ORANGE, mfc="white", label="external, stain norm."))):
    xe = x[x["eval"] == e]
    ax.plot(100 * xe.loss.to_numpy(), [Y[m] for m in xe.model], ls="none", marker="o", ms=4.5, mew=1.0, **st)
style(ax)
ax.set_xlim(-0.3, 100 * x.loss.max() + 0.4)
ax.set_yticks(range(len(order))); ax.set_yticklabels([name(m) for m in order]); ax.invert_yaxis()
fig.supxlabel("F1 loss at the transferred tile threshold (pp)", fontsize=ts.FS["label"])
fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False, handlelength=1.0,
           columnspacing=1.0)
ts.save(fig, "threshold_transfer_tile", out=OUT, previews=Path(__file__).parent / "previews")

# slide level, per aggregator
AGG = [("slide_max", "max", dict(color=ts.INK, marker="o")),
       ("slide_mpm", "mean-pool-max", dict(color="#1baf7a", marker="s")),
       ("slide_topk", "top-$k$", dict(color="#8a5cc2", marker="D")),
       ("slide_attention", "MIL attention", dict(color="#c98a1b", marker="^"))]
fig, axes = plt.subplots(1, 3, figsize=(ts.TEXT_WIDTH, 4.0), sharey=True, sharex=True, layout="constrained")
for ax, (e, t) in zip(axes, (("in_house", "In-house"), ("external_none", "External"), ("external_4.2", "Ext., norm."))):
    xe = d[d["eval"] == e]
    for lev, lab, st in AGG:
        z = xe[xe.level == lev]
        ax.plot(100 * z.loss.to_numpy(), [Y[m] for m in z.model], ls="none", ms=4.2, mew=0.9, mfc="none", label=lab, **st)
    style(ax)
    ax.set_title(t, fontweight="bold")
axes[0].set_xlim(-0.8, 100 * d[d.level.str.startswith("slide")].loss.max() + 1.2)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([name(m) for m in order]); axes[0].invert_yaxis()
fig.supxlabel("balanced-accuracy loss at the transferred slide threshold (pp)", fontsize=ts.FS["label"])
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False, handlelength=1.0,
           columnspacing=1.0)
ts.save(fig, "threshold_transfer_slide", out=OUT, previews=Path(__file__).parent / "previews")

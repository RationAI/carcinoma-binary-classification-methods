"""Fig. 'score_saturation_virchow2': slide scores of Virchow2 (no stain aug.) on the external test set,
linear and logit scale, max pooling vs. mixed / weak MIL. Needs the prediction cache of total_evaluation.ipynb."""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import thesis_style as ts
from matplotlib.ticker import PercentFormatter

os.chdir(Path(__file__).parent.parent)
nb = json.load(open("prediction_histograms.ipynb"))
g = {}
for i in (1, 2, 3, 4):
    exec("".join(nb["cells"][i]["source"]).replace("plt.show()", "plt.close(fig)"), g)
np, plt, load, logit, row_limits, logit_ticks = (g[k] for k in ("np", "plt", "load", "logit", "row_limits", "logit_ticks"))


def _plain(p):
    """Tick label without superscripts (they would render below footnote size): 0.001, 0.5, 0.999999."""
    if p == 0.5:
        return "0.5"
    k = int(round(-np.log10(p if p < 0.5 else 1 - p)))
    return f"{p:.{k}f}"


g["_tick_label"] = _plain  # used by logit_ticks
ts.apply()

MODELS = [("Max pooling", "virchow2_nostain", "max"), ("Mixed MIL", "virchow2_nostain_hybrid_mil", "attention"),
          ("Weak MIL", "virchow2_nostain_classic_mil", "attention")]
NEG, POS = g["NEGATIVE_COLOR"], g["POSITIVE_COLOR"]
fig, axes = plt.subplots(3, 2, figsize=(ts.TEXT_WIDTH, 3.7), layout="constrained", squeeze=False)  # full width, height as before at 0.8 width
for i, (label, key, agg) in enumerate(MODELS):
    d = load(key, "external_none")
    s = d["slides"][f"{agg}_score"].to_numpy(float)
    y = d["slides"]["target"].to_numpy(bool)
    thr = d["thresholds"][agg]
    ax = axes[i, 0]
    for cls, color, name in ((False, NEG, "Non-carcinoma"), (True, POS, "Carcinoma")):
        x = s[y == cls]
        w = np.full(len(x), 100 / len(x))
        ax.hist(x, bins=np.linspace(0, 1, 51), weights=w, color=color, alpha=0.22)
        ax.hist(x, bins=np.linspace(0, 1, 51), weights=w, histtype="step", color=color, lw=0.9, label=name)
    ax.axvline(thr, color=ts.INK, ls="--", lw=0.8, label="Threshold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100])
    ax = axes[i, 1]
    lo, hi = row_limits([s], thr)
    edges = np.linspace(lo, hi, 41)
    for cls, color in ((False, NEG), (True, POS)):
        z = np.clip(logit(s[y == cls]), lo, hi - 1e-9)
        w = np.full(len(z), 100 / len(z))
        ax.hist(z, bins=edges, weights=w, color=color, alpha=0.22)
        ax.hist(z, bins=edges, weights=w, histtype="step", color=color, lw=0.9)
    ax.axvline(logit(thr), color=ts.INK, ls="--", lw=0.8)
    ax.set_xlim(lo, hi); logit_ticks(ax, lo, hi)
    for a in axes[i]:
        a.grid(axis="y", color=ts.MUTED, alpha=0.25, lw=0.5)
        for sd in ("top", "right"):
            a.spines[sd].set_visible(False)
    # shared labels: the aggregator once per row (horizontal, left of the row), the scale once per column
    axes[i, 0].set_ylabel(label.replace(" ", "\n", 1) if label == "Max pooling" else label, rotation=0, ha="right",
                          va="center", fontweight="bold", labelpad=6)
axes[0, 0].set_title("Linear scale", fontweight="bold")
axes[0, 1].set_title("Logit scale", fontweight="bold")
for a in axes.flat:  # share of the slides of each class, in % (no rotated axis label)
    a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
for a in axes[-1]:
    a.set_xlabel("slide carcinoma probability")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, handlelength=1.5)
ts.save(fig, "score_saturation_virchow2")

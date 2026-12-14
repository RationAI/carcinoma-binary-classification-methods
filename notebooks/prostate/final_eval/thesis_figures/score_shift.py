"""Tile score histograms on the external test set (logit scale):
- stain_normalization_score_shift: ResNet50, ViT-B/16, Virchow2 trained with stain aug., without vs. with normalization
- stain_augmentation_score_shift(_all): models trained without vs. with stain aug., no normalization
Uses the helpers (and the MLflow access) of stain_normalization_histograms.ipynb."""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import thesis_style as ts

os.chdir(Path(__file__).parent.parent)
nb = json.load(open("stain_normalization_histograms.ipynb"))
g = {}
for i in (2, 3, 5, 6):
    exec("".join(nb["cells"][i]["source"]), g)
np, plt = g["np"], g["plt"]
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
ts.apply()
RUNS = {k: (r0, r1) for k, _, r0, r1 in g["COMPARE_MODELS"]}
EPS, EDGES, logit_axis = g["EPS"], g["LOGIT_EDGES"], g["logit_axis"]
GREY, ORANGE = ts.MUTED, ts.ORANGE


def pp(v):
    return f"{100 * v:+.1f} pp".replace("-", "−")


def panel(ax, scores, thresholds, positive, styles):
    """scores/thresholds: {name: array / float}; one threshold line per distinct threshold."""
    shares = []
    for name, p in scores.items():
        x = np.clip(p, EPS, 1 - EPS)
        w = np.full(len(x), 100 / len(x))
        ax.hist(x, bins=EDGES, weights=w, color=styles[name], alpha=0.22)
        ax.hist(x, bins=EDGES, weights=w, histtype="step", color=styles[name], lw=1.0, label=name)
        t = thresholds[name]
        shares.append((p >= t).mean() if positive else (p < t).mean())
    tvals = list(thresholds.values())
    if len(set(tvals)) == 1:
        ax.axvline(tvals[0], color=ts.INK, ls="--", lw=0.8)
    else:
        for name, t in thresholds.items():
            ax.axvline(t, color=styles[name], ls="--", lw=0.9)
    anchor = min(tvals) if positive else max(tvals)
    ax.annotate(f"{'sensitivity' if positive else 'specificity'}\n{pp(shares[1] - shares[0])}", xy=(anchor, 0.97),
                xycoords=("data", "axes fraction"), xytext=(-3 if positive else 3, 0), textcoords="offset points",
                ha="right" if positive else "left", va="top", fontsize=ts.FS["tick"], color=ts.INK)
    logit_axis(ax, [0.001, 0.1, 0.9, 0.999])
    ax.grid(axis="y", color=ts.MUTED, alpha=0.25, lw=0.5)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)


def figure(rows, names, name, row_h=1.3):  # full width, height as before at 0.85 width
    """rows: [(label, {name: (tiles DataFrame, threshold)})]"""
    styles = dict(zip(names, (GREY, ORANGE)))
    fig, axes = plt.subplots(len(rows), 2, figsize=(ts.TEXT_WIDTH, row_h * len(rows) + 0.55), layout="constrained",
                             squeeze=False)
    for i, (label, data) in enumerate(rows):
        for j, positive in enumerate((False, True)):
            sc = {n: (df.loc[df.target.astype(bool) == positive, "prediction"]).to_numpy() for n, (df, _) in data.items()}
            panel(axes[i, j], sc, {n: t for n, (_, t) in data.items()}, positive, styles)
        # shared labels: the encoder once per row (horizontal, left of the row), the class once per column
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontweight="bold", labelpad=6)
    axes[0, 0].set_title("Non-carcinoma tiles", fontweight="bold")
    axes[0, 1].set_title("Carcinoma tiles", fontweight="bold")
    for a in axes.flat:
        a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fig.supxlabel("carcinoma probability (logit scale)", fontsize=ts.FS["label"])
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], color=ts.INK, ls="--", lw=0.8)); l.append("threshold")
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, handlelength=1.3, columnspacing=1.0)
    ts.save(fig, name)


THREE = [("resnet50", "ResNet50"), ("gvit", "ViT-B/16"), ("virchow2", "Virchow2")]
ALL = [("vgg16", "VGG16"), ("resnet50", "ResNet50"), ("gvit", "ViT-B/16"), ("pgp", "PGP"), ("virchow2", "Virchow2")]
load = g["load_tile_predictions"]
EV = list(g["EVALS"].items())  # [(display, "external_none"), (display, "external_4.1")]

# stain normalization: same model, same threshold
names = ["no stain norm.", "stain norm."]
rows = []
for a, lab in THREE:
    key, data = f"{a}_stain", {}
    for n, (_, ev), rid in zip(names, EV, RUNS[f"{a}_stain"]):
        data[n] = load(key, ev, rid)
    rows.append((lab, data))
figure(rows, names, "stain_normalization_score_shift", row_h=0.8)

# stain augmentation: two models, each with its own threshold
names = ["trained without stain aug.", "trained with stain aug."]
cache = {}
for a, lab in ALL:
    cache[a] = (lab, {n: load(f"{a}_{s}", "external_none", RUNS[f"{a}_{s}"][0]) for n, s in zip(names, ("nostain", "stain"))})
figure([cache[a] for a, _ in THREE], names, "stain_augmentation_score_shift", row_h=0.8)
figure([cache[a] for a, _ in ALL], names, "stain_augmentation_score_shift_all")


# appendix: stain normalization for all architectures, trained without and with stain augmentation,
# plus a summary of how far normalization shifts the scores (median logit shift per class)
import pandas as pd
names = ["no stain norm.", "stain norm."]
summary = []
for stain, fname in (("nostain", "stain_normalization_score_shift_no_aug"), ("stain", "stain_normalization_score_shift_aug")):
    rows = []
    for a, lab in ALL:
        key, data = f"{a}_{stain}", {}
        for n, (_, ev), rid in zip(names, EV, RUNS[f"{a}_{stain}"]):
            data[n] = load(key, ev, rid)
        rows.append((lab, data))
        (d0, t), (d1, _) = data[names[0]], data[names[1]]
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        for cls, cname in ((False, "non-carcinoma"), (True, "carcinoma")):
            p0 = d0.loc[d0.target.astype(bool) == cls, "prediction"].to_numpy()
            p1 = d1.loc[d1.target.astype(bool) == cls, "prediction"].to_numpy()
            rate = (lambda p: (p >= t).mean()) if cls else (lambda p: (p < t).mean())
            summary.append({"stain_aug": stain == "stain", "model": lab, "class": cname,
                            "median_logit_shift": np.median(lg(p1)) - np.median(lg(p0)),
                            "rate_change_pp": 100 * (rate(p1) - rate(p0))})
    figure(rows, names, fname, row_h=1.3)
summary = pd.DataFrame(summary)
summary.to_csv(Path(__file__).parent / "stain_normalization_shift_summary.csv", index=False)
print(summary.round(2).to_string(index=False))
print(summary.groupby(["stain_aug", "class"])[["median_logit_shift", "rate_change_pp"]].mean().round(2))

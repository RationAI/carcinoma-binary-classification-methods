"""Shared style of the thesis figures: Latin Modern, \\textwidth wide, white background,
font sizes between footnote size (8 pt) and the text size (10 pt)."""
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

for _f in (Path.home() / ".local/share/fonts").glob("lmroman10-*.otf"):
    fm.fontManager.addfont(str(_f))

TEXT_WIDTH = 330.05 / 72.27  # \textwidth in inches
FS = {"tick": 8, "label": 9, "title": 9, "legend": 8, "note": 9}
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#898781"
THESIS_FIGS = Path.home() / "diploma_thesis" / "figs" / "results" / "prostate"


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Latin Modern Roman"], "mathtext.fontset": "cm",
        "font.size": FS["label"], "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
        "legend.fontsize": FS["legend"], "axes.titlesize": FS["title"], "axes.labelsize": FS["label"],
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.constrained_layout.h_pad": 0.04, "figure.constrained_layout.w_pad": 0.04,
    })


def save(fig, name, out=THESIS_FIGS, previews=Path(__file__).parent / "previews"):
    """PDF for the thesis (vector); PNG preview in `previews` (default: next to these scripts)."""
    out, previews = Path(out), Path(previews)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})  # no timestamp: re-runs give identical files
    previews.mkdir(parents=True, exist_ok=True)
    fig.savefig(previews / f"{name}.png", dpi=200)
    plt.close(fig)

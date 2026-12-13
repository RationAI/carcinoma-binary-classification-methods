"""Loss at the transferred thresholds for breast (as prostate/final_eval/thesis_figures/threshold_transfer_data.py).
Reads the prediction cache of ../total_evaluation.ipynb. BRACS: DCIS slides and DCIS tiles left out (the thesis
subset). Tile thresholds: the run's tl_threshold; slide thresholds: model_data.slide_{max,mpm,top_k}_threshold of the
tile-level models, model.sl_threshold of the MIL models (external: read from the SL run's config)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import precision_recall_curve, roc_curve

C = Path("/tmp/total_evaluation_breast_cache")
P = C / "predictions"
EVALS = ("in_house", "external_none", "external_4.2")


def cfg_of(run_id):
    return yaml.safe_load((C / run_id / "configs" / "config-resolved.yaml").read_text())


def jthr(y, s):
    f, t, th = roc_curve(y, s)
    return th[np.argmax(t - f)]


def f1thr(y, s):
    pr, rc, th = precision_recall_curve(y, s)
    f = 2 * pr * rc / (pr + rc + 1e-12)
    return th[np.argmax(f[:-1])]


def f1(y, s, t):
    p = s >= t
    tp = (p & y).sum()
    return 2 * tp / (2 * tp + (p & ~y).sum() + (~p & y).sum())


def rates(y, s, t):
    p = s >= t
    return (p & y).sum() / y.sum(), (~p & ~y).sum() / (~y).sum()


rows = []
for m in sorted(p.name for p in (P / "in_house").iterdir()):
    for e in EVALS:
        D = P / e / m
        meta = json.loads((D / "meta.json").read_text())
        t = pd.read_parquet(D / "tiles.parquet")
        s = pd.read_parquet(D / "slides.parquet")
        if e != "in_house":  # thesis subset: no DCIS
            t, s = t[~t.dcis], s[s.subtype != "DCIS"]
        sl_run = meta["run_ids"]["sl"] if e != "in_house" else meta["run_id"]
        cfg = cfg_of(sl_run)
        levels = [("tile", t.prediction.to_numpy(float), t.target.to_numpy(bool), meta["tl_threshold"])]
        y = s.target.to_numpy(bool)
        if "attention_score" in s:
            levels.append(("slide_attention", s.attention_score.to_numpy(float), y, float(cfg["model"]["sl_threshold"])))
        else:
            for a, k in (("max", "slide_max_threshold"), ("mpm", "slide_mpm_threshold"), ("topk", "slide_top_k_threshold")):
                levels.append((f"slide_{a}", s[f"{a}_score"].to_numpy(float), y, float(cfg["model_data"][k])))
        for lev, sc, yy, thr in levels:
            se, sp = rates(yy, sc, thr)
            if lev == "tile":
                to = f1thr(yy, sc)
                crit, ocrit = f1(yy, sc, thr), f1(yy, sc, to)
            else:
                to = jthr(yy, sc)
                so, po = rates(yy, sc, to)
                crit, ocrit = (se + sp) / 2, (so + po) / 2
            rows.append(dict(model=m, eval=e, level=lev, thr=thr, sens=se, spec=sp, crit=crit, oracle_thr=to,
                             oracle_crit=ocrit, prev=yy.mean()))
df = pd.DataFrame(rows)
df["loss"] = df.oracle_crit - df.crit
df.to_csv(Path(__file__).parent / "threshold_transfer.csv", index=False)
pd.set_option("display.width", 250)
for lev in ("tile", "slide_max", "slide_attention"):
    print("==", lev)
    print(df[df.level == lev].pivot_table(index="model", columns="eval", values=["loss", "thr", "oracle_thr"]).round(3).to_string())

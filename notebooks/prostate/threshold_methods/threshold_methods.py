"""Tile-threshold estimation methods for Virchow2 trained with stain augmentation (prostate).

Each method selects a tile threshold on the in-house validation set (MMCI TL Val, 80 annotated slides; all tiles,
label = positive slide and carcinoma_roi_percentage > 0.5, as in the datasets). The threshold is then applied to the
PANDA Radboud test set, and we measure its loss: the criterion at the Radboud-optimal threshold minus the criterion
at the transferred threshold (optimization methods), or the deviation from the target (target methods).
Validation predictions are recomputed from the stored Virchow2 embeddings with the checkpoint's linear head
(sigmoid(W e + b), as EmbeddingCarcinomaModel.predict_step); Radboud predictions come from the evaluation cache."""
import glob, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path(__file__).parent
VAL = "/mnt/projects/prostate_cancer/cancer/tiling_parquets_sharded/MMCI TL Val/Virchow2"
CKPT = "mlflow-artifacts:/65/d39c26e7dd474d3bbdd3932f6f8bf2fb/artifacts/checkpoints/epoch=0-step=27778/checkpoint.ckpt"
RADBOUD = "/tmp/total_evaluation_cache/predictions/external_none/virchow2_stain/tiles.parquet"
INHOUSE = "/tmp/total_evaluation_cache/predictions/in_house/virchow2_stain/tiles.parquet"
CONFIGURED = 0.8  # tile_threshold of configs/model/checkpoints/prostate/virchow2_stain.yaml
CACHE = OUT / "mmci_tl_val_virchow2_stain_tile_preds.parquet"


def val_predictions() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    import torch, mlflow
    for k in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        os.environ.pop(k, None)
    mlflow.set_tracking_uri("http://mlflow.rationai-mlflow:5000/")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from ml._mlflow_compat import apply_mlflow_compat_patch
    apply_mlflow_compat_patch()
    state = torch.load(mlflow.artifacts.download_artifacts(CKPT), map_location="cpu", weights_only=False)["state_dict"]
    W = state["decode_head.proj.weight"].double().numpy().ravel()
    b = state["decode_head.proj.bias"].double().item()
    slides = pq.read_table(f"{VAL}/slides/slides.parquet", columns=["id", "carcinoma"]).to_pandas()
    pos = set(slides.loc[slides.carcinoma, "id"])
    parts = []
    for f in sorted(glob.glob(f"{VAL}/tiles/*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=20_000, columns=["slide_id", "carcinoma_roi_percentage", "embedding"]):
            emb = batch.column("embedding")
            z = emb.values.to_numpy(zero_copy_only=False).reshape(len(emb), -1) @ W + b
            sid = batch.column("slide_id").to_pylist()
            roi = batch.column("carcinoma_roi_percentage").to_numpy(zero_copy_only=False)
            parts.append(pd.DataFrame({"prediction": 1 / (1 + np.exp(-z)),
                                       "target": [s in pos for s in sid] & (np.nan_to_num(roi) > 0.5)}))
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(CACHE)
    return df


def rates(y, s, t):
    p = s >= t
    tp, fp = (p & y).sum(), (p & ~y).sum()
    fn, tn = (~p & y).sum(), (~p & ~y).sum()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    prec = tp / max(tp + fp, 1)
    f = lambda beta: (1 + beta**2) * prec * sens / max(beta**2 * prec + sens, 1e-12)
    tp, fp, fn, tn = (float(v) for v in (tp, fp, fn, tn))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return {"sens": sens, "spec": spec, "prec": prec, "F1": f(1), "F2": f(2), "F0.5": f(0.5), "BA": (sens + spec) / 2,
            "MCC": mcc, "ROC dist": -np.hypot(1 - sens, 1 - spec), "pos rate": p.mean()}


def candidates(s, n=4000):
    """Candidate thresholds: quantiles of the scores (dense where the scores are)."""
    return np.unique(np.quantile(s, np.linspace(0, 1, n)))


def argbest(y, s, crit):
    c = candidates(s)
    vals = [rates(y, s, t)[crit] for t in c]
    return float(c[int(np.nanargmax(vals))])


def at_target(y, s, key, target):
    """Largest threshold reaching the target sensitivity, or smallest reaching the target specificity."""
    c = candidates(s)
    vals = np.array([rates(y, s, t)[key] for t in c])
    ok = c[vals >= target]
    return float(ok.max() if key == "sens" else ok.min())


def prevalence_matched(y, s):
    return float(np.quantile(s, 1 - y.mean()))


OPT = ["F1", "F2", "F0.5", "BA", "MCC", "ROC dist"]   # BA maximization = Youden's J
TARGETS = [("sens", 0.90), ("sens", 0.95), ("spec", 0.95), ("spec", 0.98)]

val = val_predictions()
flag = np.load(OUT / "val_positive_slide_flag.npy")  # tile belongs to a positive slide (same order as val)
rad = pd.read_parquet(RADBOUD, columns=["prediction", "target"])
inh = pd.read_parquet(INHOUSE, columns=["prediction", "target"])
yr, sr = rad.target.to_numpy(bool), rad.prediction.to_numpy(float)
yi, si = inh.target.to_numpy(bool), inh.prediction.to_numpy(float)
y_all, s_all = val.target.to_numpy(bool), val.prediction.to_numpy(float)
# "stratified" = the validation set as used during training: non-carcinoma tiles of positive slides are dropped
keep = ~(flag & ~y_all)
VARIANTS = {"all tiles": (y_all, s_all), "stratified (as in training)": (y_all[keep], s_all[keep])}
print(f"Radboud: {len(yr):,} tiles, {yr.mean():.1%} carcinoma")

rows = []
def row(variant, name, t, crit=None, target=None):
    r, i = rates(yr, sr, t), rates(yi, si, t)
    out = {"validation set": variant, "method": name, "threshold": t, "Radboud sens": r["sens"], "Radboud spec": r["spec"],
           "Radboud F1": r["F1"], "Radboud BA": r["BA"], "in-house F1": i["F1"], "in-house BA": i["BA"]}
    if crit:
        t_or = argbest(yr, sr, crit)
        out.update({"criterion": crit, "Radboud-optimal threshold": t_or,
                    "loss (criterion, pp)": 100 * (rates(yr, sr, t_or)[crit] - r[crit])})
    if target:
        key, tv = target
        out.update({"criterion": f"{key} = {tv:g}", "loss (criterion, pp)": 100 * abs(r[key] - tv)})
    rows.append(out)

for variant, (yv, sv) in VARIANTS.items():
    print(f"{variant}: {len(yv):,} tiles, {yv.mean():.1%} carcinoma")
    for crit in OPT:
        row(variant, f"max {crit}" + (" (Youden's J)" if crit == "BA" else ""), argbest(yv, sv, crit), crit=crit)
    for key, tv in TARGETS:
        row(variant, f"{key} = {tv:g}", at_target(yv, sv, key, tv), target=(key, tv))
    t = prevalence_matched(yv, sv)
    row(variant, "prevalence-matched", t)
    rows[-1].update({"criterion": "pos. rate = prevalence", "loss (criterion, pp)": 100 * abs(rates(yr, sr, t)["pos rate"] - yr.mean())})
for name, t in (("fixed 0.5", 0.5), (f"configured ({CONFIGURED})", CONFIGURED)):
    row("--", name, t)
res = pd.DataFrame(rows).set_index(["validation set", "method"])
res.to_csv(OUT / "threshold_methods_virchow2_stain.csv")
pd.set_option("display.width", 250)
print(res.drop(columns=["Radboud-optimal threshold"]).round(3).to_string())

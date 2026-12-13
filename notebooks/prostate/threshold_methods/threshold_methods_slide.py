"""Slide-threshold estimation methods (max pooling) for Virchow2 trained with stain augmentation (prostate).

Thresholds are selected on MMCI SL Group 1 (424 slides; slide scores from the logged max-pooling predictions of
the threshold-estimation run) with the same criteria as the tile-level analysis (threshold_methods.py) and applied
to PANDA Radboud test (slide max scores from the evaluation cache). Loss as in threshold_methods.py."""
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.argv = sys.argv[:1]
OUT = Path(__file__).parent
SL1_MAX = "mlflow-artifacts:/65/0356850470b4450bb24d426a7074f224/artifacts/tables/aggregated_predictions.json"
RADBOUD = "/tmp/total_evaluation_cache/predictions/external_none/virchow2_stain/slides.parquet"
CONFIGURED = 0.9993972778  # slide_max_threshold of configs/model/checkpoints/prostate/virchow2_stain.yaml

# reuse the criteria of the tile-level script without running it
src = open(OUT / "threshold_methods.py").read().split("OPT = ")[0]
g = {"__file__": str(OUT / "threshold_methods.py")}
exec(src, g)
rates, argbest, at_target, prevalence_matched = g["rates"], g["argbest"], g["at_target"], g["prevalence_matched"]
# slide scores are few: use all distinct scores as candidates
g["candidates"] = lambda s, n=None: np.unique(s)

for k in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
    os.environ.pop(k, None)
import mlflow
mlflow.set_tracking_uri("http://mlflow.rationai-mlflow:5000/")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ml._mlflow_compat import apply_mlflow_compat_patch
apply_mlflow_compat_patch()
sl1 = pd.read_json(mlflow.artifacts.download_artifacts(SL1_MAX), orient="split")
rad = pd.read_parquet(RADBOUD)
yv, sv = sl1.target.to_numpy(bool), sl1.prediction.to_numpy(float)
yr, sr = rad.target.to_numpy(bool), rad.max_score.to_numpy(float)
print(f"SL Group 1: {len(yv)} slides, {yv.mean():.1%} carcinoma | Radboud: {len(yr)} slides, {yr.mean():.1%} carcinoma")
print(f"J threshold on SL Group 1 {argbest(yv, sv, 'BA'):.10f} (configured {CONFIGURED})")

OPT = ["F1", "F2", "F0.5", "BA", "MCC", "ROC dist"]
TARGETS = [("sens", 0.90), ("sens", 0.95), ("spec", 0.95), ("spec", 0.98)]
rows = []
def row(name, t, crit=None, target=None):
    r = rates(yr, sr, t)
    out = {"method": name, "threshold": t, "Radboud sens": r["sens"], "Radboud spec": r["spec"], "Radboud BA": r["BA"]}
    if crit:
        t_or = argbest(yr, sr, crit)
        out.update({"criterion": crit, "loss (criterion, pp)": 100 * (rates(yr, sr, t_or)[crit] - r[crit])})
    if target:
        key, tv = target
        out.update({"criterion": f"{key} = {tv:g}", "loss (criterion, pp)": 100 * abs(r[key] - tv)})
    rows.append(out)
for crit in OPT:
    row(f"max {crit}" + (" (Youden's J)" if crit == "BA" else ""), argbest(yv, sv, crit), crit=crit)
for key, tv in TARGETS:
    row(f"{key} = {tv:g}", at_target(yv, sv, key, tv), target=(key, tv))
t = prevalence_matched(yv, sv)
row("prevalence-matched", t)
rows[-1].update({"criterion": "pos. rate = prevalence", "loss (criterion, pp)": 100 * abs(rates(yr, sr, t)["pos rate"] - yr.mean())})
res = pd.DataFrame(rows).set_index("method")
res.to_csv(OUT / "threshold_methods_slide_max_virchow2_stain.csv")
pd.set_option("display.width", 200)
print(res.round(4).to_string())

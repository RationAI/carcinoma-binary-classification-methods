"""Binary metrics of the heuristic aggregators on PANDA Radboud test at thresholds estimated (Youden's J) on
MMCI SL Group 1, plus the J threshold fitted on Radboud itself (oracle) for reference.
- virchow2: all aggregators of ../aggregators.ipynb (section 3 of the notebook, tile predictions recomputed from embeddings)
- vgg16: max, mean-pool-max (kernel 1-7) and smoothed top-k (kernel 1-5, k 2-4) - the only variants with logged
  SL Group 1 slide scores (threshold-estimation runs), since there are no VGG16 tile predictions on SL Group 1."""
import json, os, re, sys
from pathlib import Path
MODEL, OUT = sys.argv[1], Path(sys.argv[2])
os.chdir(Path(__file__).resolve().parent.parent)
nb = json.load(open("aggregators.ipynb")); src = lambda i: "".join(nb["cells"][i]["source"])
g = {"display": lambda *a, **k: None}
import yaml
RUN = {"virchow2": "cd6cc3da8c7d4db5811a9f651f5c3f16", "vgg16": "86268f9ec0a04e9181c1c20ac20a3da7"}[MODEL]
cfg = yaml.safe_load(open(f"/tmp/total_evaluation_cache/{RUN}/configs/config-resolved.yaml"))
def find(d, k):
    if isinstance(d, dict):
        if k in d: return d[k]
        for v in d.values():
            r = find(v, k)
            if r is not None: return r
mpm, topk = cfg["mean_pool_max_aggregator"], cfg["top_k_aggregator"]
thr = {"max": find(cfg, "max_threshold"), "mean_pool_max": find(cfg, "mean_pool_max_threshold"), "top_k": find(cfg, "top_k_threshold")}
exec(src(0).replace("cd6cc3da8c7d4db5811a9f651f5c3f16", RUN), g)
c2 = src(2).replace('RUN_ID = "cd6cc3da8c7d4db5811a9f651f5c3f16"', f'RUN_ID = "{RUN}"')
c2 = re.sub(r"MPM_KERNEL = .*", f"MPM_KERNEL = {mpm['kernel_size']}", c2)
c2 = re.sub(r"TOPK_KERNEL, TOPK_K = .*", f"TOPK_KERNEL, TOPK_K = {topk['kernel_size']}, {topk['k']}", c2)
c2 = re.sub(r"TILE_THRESHOLD = .*", f"TILE_THRESHOLD = {find(cfg, 'tile_threshold')}", c2)
c2 = re.sub(r"THRESHOLDS = \{.*\}", f"THRESHOLDS = {thr!r}", c2)
exec(c2, g)
for i in (4, 7): exec(src(i), g)
np, pd, torch = g["np"], g["pd"], g["torch"]
scores, y = g["scores"], g["labels"].reindex(g["scores"].index).to_numpy()
exec(src(20).split("# consistency with the checkpoint config")[0], g)  # j_threshold, f1_threshold, binary_metrics
j_threshold, binary_metrics = g["j_threshold"], g["binary_metrics"]

if MODEL == "virchow2":
    for i in (14, 15, 17, 18): exec(src(i), g)
    sl1, y1 = g["sl1_scores"], g["y_sl1"]
    rad = scores
else:
    # SL Group 1: logged slide scores of the threshold-estimation runs (local MLflow)
    for k in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"): os.environ.pop(k, None)
    import mlflow; mlflow.set_tracking_uri("http://mlflow.rationai-mlflow:5000/")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from ml._mlflow_compat import apply_mlflow_compat_patch; apply_mlflow_compat_patch()
    U = {"max": "a7495ce0ac2b4fb99d0cc55e912a970c", "mpm": "b7a34bdffb2b4f729b5c8ce98d9921ce", "topk": "2bf6522353e34344aed0222c346f7230"}
    t = {k: pd.read_json(mlflow.artifacts.download_artifacts(f"mlflow-artifacts:/65/{r}/artifacts/tables/aggregated_predictions.json"),
                         orient="split").set_index("slide_name") for k, r in U.items()}
    sl1 = pd.DataFrame({"max": t["max"].prediction})
    for ks in range(1, 8): sl1[f"mean_pool_max(ks={ks})"] = t["mpm"][f"pred_kernel_size={ks}"]
    for ks in range(1, 6):
        for k in (2, 3, 4): sl1[f"smoothed_top_k(ks={ks},k={k})"] = t["topk"][f"pred_kernel_size={ks}_k={k}"]
    y1 = t["max"].target.reindex(sl1.index).to_numpy().astype(int)
    # the same variants on Radboud, from the run's tile predictions
    pooled, heatmaps = g["pooled"], g["heatmaps"]
    rad = pd.DataFrame({"max": scores["max"]})
    for ks in range(1, 8): rad[f"mean_pool_max(ks={ks})"] = pd.Series({s: pooled(h, ks).max().item() for s, h in heatmaps.items()})
    for ks in range(1, 6):
        for k in (2, 3, 4):
            rad[f"smoothed_top_k(ks={ks},k={k})"] = pd.Series({s: torch.topk(pooled(h, ks), min(k, pooled(h, ks).numel())).values.mean().item()
                                                               for s, h in heatmaps.items()})
    rad = rad.reindex(scores.index)
rows = []
for name in rad.columns:
    if name not in sl1.columns: continue
    src_s, tgt = sl1[name].to_numpy(float), rad[name].to_numpy(float)
    t_j, t_or = j_threshold(y1, src_s), j_threshold(y, tgt)
    m, mo, m1 = binary_metrics(y, tgt, t_j), binary_metrics(y, tgt, t_or), binary_metrics(y1, src_s, t_j)
    rows.append({"aggregator": name, "J threshold (SL1)": t_j, "bal.acc SL1": m1["balanced_acc"],
                 "sensitivity Radboud": m["sensitivity"], "specificity Radboud": m["specificity"],
                 "bal.acc Radboud": m["balanced_acc"], "bal.acc Radboud @oracle": mo["balanced_acc"],
                 "transfer loss": mo["balanced_acc"] - m["balanced_acc"]})
res = pd.DataFrame(rows).set_index("aggregator")
res.to_csv(OUT)
print(res.round(3).to_string())

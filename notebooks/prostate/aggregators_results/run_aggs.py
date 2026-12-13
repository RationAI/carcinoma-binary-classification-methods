"""Re-run cells 0-9 of notebooks/prostate/aggregators.ipynb for one external run (settings from its config)."""
import json, os, sys, re, yaml
from pathlib import Path
RUN, OUT = sys.argv[1], Path(sys.argv[2])
os.chdir(Path(__file__).resolve().parents[3] / "notebooks/prostate")
nb = json.load(open("aggregators.ipynb"))
src = lambda i: ''.join(nb["cells"][i]["source"])
cfg = yaml.safe_load(open(f"/tmp/total_evaluation_cache/{RUN}/configs/config-resolved.yaml"))
mpm, topk = cfg["mean_pool_max_aggregator"], cfg["top_k_aggregator"]
cb = cfg["callbacks"]["multi_aggregator_eval_callback"] if "callbacks" in cfg and "multi_aggregator_eval_callback" in cfg["callbacks"] else None
def find(d, k):
    if isinstance(d, dict):
        if k in d: return d[k]
        for v in d.values():
            r = find(v, k)
            if r is not None: return r
thr = {"max": find(cfg, "max_threshold"), "mean_pool_max": find(cfg, "mean_pool_max_threshold"), "top_k": find(cfg, "top_k_threshold")}
tile_thr = find(cfg, "tile_threshold")
g = {"display": lambda *a, **k: None}
c0 = src(0).replace("cd6cc3da8c7d4db5811a9f651f5c3f16", RUN)
exec(c0, g)
c2 = src(2).replace('RUN_ID = "cd6cc3da8c7d4db5811a9f651f5c3f16"', f'RUN_ID = "{RUN}"')
c2 = re.sub(r"EXTENT, STRIDE = .*", f"EXTENT, STRIDE = {mpm['extent_tile']}, {mpm['stride_tile']}", c2)
c2 = re.sub(r"MPM_KERNEL = .*", f"MPM_KERNEL = {mpm['kernel_size']}", c2)
c2 = re.sub(r"TOPK_KERNEL, TOPK_K = .*", f"TOPK_KERNEL, TOPK_K = {topk['kernel_size']}, {topk['k']}", c2)
c2 = re.sub(r"TILE_THRESHOLD = .*", f"TILE_THRESHOLD = {tile_thr}", c2)
c2 = re.sub(r"THRESHOLDS = \{.*\}", f"THRESHOLDS = {thr!r}", c2)
exec(c2, g)
for i in (4, 5, 7):
    r = eval(compile(src(i), f"cell{i}", "exec"), g) if False else exec(src(i), g)
# replication check (cell 5 builds a DataFrame as last expression)
import pandas as pd
chk = []
for name in ("max", "mean_pool_max", "top_k"):
    ref = g["logged"][name].prediction.reindex(g["replicated"].index)
    chk.append((name, float((g["replicated"][name] - ref).abs().max())))
print("replication max |diff|:", chk, "| settings:", mpm["kernel_size"], topk["kernel_size"], topk["k"], thr, tile_thr)
exec(src(9).rsplit("results.style", 1)[0], g)
g["results"].to_csv(OUT)
print(g["results"].head(45).to_string())

"""How many tiles does each slide-level aggregator use? Prostate, in-house (MMCI TL Test, 87 slides) and external
(PANDA Radboud, 978 slides, without stain normalization; only with ONLY_IN_HOUSE=0, since it streams 40 GB).

Heuristics (exact, per slide): N_eff = exp(entropy) of the weights with which the tiles enter the slide score
(and the support size, the number of tiles with nonzero weight).
  - max pooling: the single highest-scoring tile;
  - mean-pool-max / top-k: the heatmap has 112 px cells (pseudo-tiles), each the mean of the up to four 224 px tiles
    covering it; the score is the maximum (mean of the k highest) of a KxK average over cells, so the tiles used are
    all tiles covering a cell of the selected window(s).
  Models: Virchow2 trained without stain augmentation (the backbone of the MIL models) and VGG16 (no augmentation),
  with the kernel sizes and k of their test runs.
MIL (Virchow2, weak = classic, mixed = hybrid): attention a_i = softmax over the slide, slide logit = sum_i a_i s_i
(s_i: per-tile logit), recomputed from the checkpoints on the stored embeddings (Radboud: streamed from MLflow).
  - N_eff = exp(entropy of a), the effective number of attended tiles;
  - N_90 (attention): fewest tiles holding 90% of the attention;
  - N_90 (contribution): the same for |a_i s_i| / sum_j |a_j s_j|.
Output: tile_usage_per_slide.csv, tile_usage_summary.csv (median and IQR per test set, aggregator and slide class).
"""
import glob, json, shutil, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = Path(__file__).parent
nb = json.load(open(Path(__file__).resolve().parents[3] / "notebooks/breast/final_eval/total_evaluation.ipynb"))
exec("".join(nb["cells"][2]["source"]))  # MLflow clients of both servers (credentials are set there, not printed)
import mlflow, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ml._mlflow_compat import apply_mlflow_compat_patch
apply_mlflow_compat_patch()

CACHE = Path("/tmp/total_evaluation_cache/predictions")
CELL = 112
import os
ONLY_IN_HOUSE = os.environ.get("ONLY_IN_HOUSE", "1") == "1"  # Radboud streams 40 GB of embeddings; off by default
TEST_SETS = {
    "in-house": {"server": "in_house", "cache": "in_house",
                 "emb": "/mnt/projects/prostate_cancer/cancer/tiling_parquets_sharded/MMCI TL Test/Virchow2"},
    "external": {"server": "external", "cache": "external_none",
                 "emb_uri": ("a63457454feb49ecb362af00ad5e2320", "PANDA - Radboud test")},
}
HEURISTIC_RUNS = {  # model -> (in-house run, external run, MPM kernel, top-k kernel, k); settings from the runs' configs
    "Virchow2": ("1697d85001c54d56a6c6f748f3fcc22f", "7cb0c24d51284fea845116c007fabfe9", 2, 2, 3),
    "VGG16": ("713c10fb200d4032a3f10b840c3be0e6", "a4521738008e4c54919de53d487c64a1", 7, 5, 4),
}
MIL_CKPTS = {
    "Virchow2, mixed MIL": "mlflow-artifacts:/65/5e0c1d4699ca49c4938baf3c65e7f61c/artifacts/checkpoints/epoch=6-step=1176/checkpoint.ckpt",
    "Virchow2, weak MIL": "mlflow-artifacts:/65/8613d45c98664f63b5cdd7e40e190986/artifacts/checkpoints/epoch=5-step=950/checkpoint.ckpt",
}
MIL_CACHE_KEY = {"Virchow2, mixed MIL": "virchow2_nostain_hybrid_mil", "Virchow2, weak MIL": "virchow2_nostain_classic_mil"}


def heuristic_usage(t: pd.DataFrame, kmpm: int, ktop: int, k: int) -> dict:
    """t: tiles of one slide with x, y, prediction. (N_eff, support size) of each heuristic's slide score."""
    cx, cy = (t.x.to_numpy() // CELL).astype(int), (t.y.to_numpy() // CELL).astype(int)
    W, H = cx.max() + 2, cy.max() + 2
    s, c = np.zeros((H, W)), np.zeros((H, W))
    for dy in (0, 1):
        for dx in (0, 1):
            np.add.at(s, (cy + dy, cx + dx), t.prediction.to_numpy())
            np.add.at(c, (cy + dy, cx + dx), 1)
    heat = np.where(c > 0, s / np.maximum(c, 1), 0.0)

    def windows(K):
        if H < K or W < K:
            return None
        cs = np.pad(heat, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return (cs[K:, K:] - cs[:-K, K:] - cs[K:, :-K] + cs[:-K, :-K]) / (K * K)

    def weights(windows_ij, K):
        """Weight of every tile in the score of the selected window(s): the window score is the mean of its K*K
        cells, each cell the mean of the n_c tiles covering it, so a tile gets 1 / (K^2 n_c) per covered cell;
        with several windows (top-k), the weights are averaged over the windows."""
        w = np.zeros(len(t))
        for i, j in windows_ij:
            for ci in range(i, i + K):
                for cj in range(j, j + K):
                    m = (cy <= ci) & (cy + 1 >= ci) & (cx <= cj) & (cx + 1 >= cj)  # tiles covering cell (ci, cj)
                    if m.any():
                        w[m] += 1.0 / (K * K * m.sum())
        return w / len(windows_ij)

    def n_eff(w):
        w = w[w > 0] / w.sum()
        return float(np.exp(-(w * np.log(w)).sum()))

    def both(windows_ij, K):
        w = weights(windows_ij, K)
        return n_eff(w), int((w > 0).sum())

    out = {"Max": (1.0, 1)}
    p = windows(kmpm)
    out["Mean-pool-max"] = both([np.unravel_index(np.argmax(p), p.shape)], kmpm) if p is not None else (np.nan, len(t))
    p = windows(ktop)
    out["Top-k"] = (both([np.unravel_index(i, p.shape) for i in np.argsort(p.ravel())[::-1][:k]], ktop)
                    if p is not None else (np.nan, len(t)))
    return out


def run_table(server: str, run_id: str) -> pd.DataFrame:
    d = tempfile.mkdtemp()
    p = CLIENTS[server].download_artifacts(run_id, "tables/carcinoma_prediction_table.json", d)
    j = json.load(open(p))
    shutil.rmtree(d, ignore_errors=True)
    return pd.DataFrame(j["data"], columns=j["columns"])


mlflow.set_tracking_uri(TRACKING_URIS["in_house"])
heads = {}
for name, uri in MIL_CKPTS.items():
    sd = torch.load(mlflow.artifacts.download_artifacts(uri), map_location="cpu", weights_only=False)["state_dict"]
    heads[name] = {k: v.double().numpy() for k, v in sd.items() if k.startswith(("attention.", "classifier."))}


def mil_scores(tile_file: str) -> list[pd.DataFrame]:
    out = []
    for b in pq.ParquetFile(tile_file).iter_batches(batch_size=20000, columns=["slide_id", "embedding"]):
        e = b.column("embedding")
        X = e.values.to_numpy(zero_copy_only=False).reshape(len(e), -1)
        sid = np.array(b.column("slide_id").to_pylist())
        for name, w in heads.items():
            h = np.tanh(X @ w["attention.0.weight"].T + w["attention.0.bias"])
            raw = (h @ w["attention.2.weight"].T + w["attention.2.bias"]).ravel()
            s = (X @ w["classifier.weight"].T + w["classifier.bias"]).ravel()
            out.append(pd.DataFrame({"model": name, "slide_id": sid, "raw": raw, "s": s}))
    return out


def n_cover(w, q=0.9):
    w = np.sort(w)[::-1] / w.sum()
    return int(np.searchsorted(np.cumsum(w), q) + 1)


rows = []
for ts, cfg in TEST_SETS.items():
    if ONLY_IN_HOUSE and ts != "in-house":
        continue
    labels = pd.read_parquet(CACHE / cfg["cache"] / "virchow2_stain" / "slides.parquet").set_index("slide").target
    # heuristics
    for model, (rin, rex, kmpm, ktop, k) in HEURISTIC_RUNS.items():
        t = run_table(cfg["server"], rin if ts == "in-house" else rex)
        assert {"slide", "x", "y", "prediction"} <= set(t.columns), t.columns
        for slide, g in t.groupby("slide"):
            u = heuristic_usage(g, kmpm, ktop, k)
            for agg in ("Max", "Mean-pool-max", "Top-k"):
                rows.append({"test_set": ts, "model": model, "aggregator": agg, "slide": slide,
                             "positive": bool(labels[slide]), "tiles_in_slide": len(g), "tiles_used": u[agg][0],
                             "support": u[agg][1]})
        print(ts, model, "heuristics done", flush=True)
    # MIL: per-tile raw attention and logits
    parts = []
    if "emb" in cfg:
        slides_meta = pq.read_table(f"{cfg['emb']}/slides/slides.parquet").to_pandas()
        for f in sorted(glob.glob(f"{cfg['emb']}/tiles/*.parquet")):
            parts += mil_scores(f)
    else:
        rid, root = cfg["emb_uri"]
        c = CLIENTS["external"]
        tmp = Path(tempfile.mkdtemp(dir="/tmp"))
        slides_meta = pd.read_parquet(c.download_artifacts(rid, f"{root}/slides/slides.parquet", str(tmp)))
        files = [a.path for a in c.list_artifacts(rid, f"{root}/tiles")]
        print(f"{ts}: streaming {len(files)} embedding shards", flush=True)

        def one(path):
            d = tmp / Path(path).stem
            d.mkdir()
            local = c.download_artifacts(rid, path, str(d))
            res = mil_scores(local)
            shutil.rmtree(d, ignore_errors=True)
            return res

        with ThreadPoolExecutor(12) as ex:
            for n, res in enumerate(ex.map(one, files)):
                parts += res
                if n % 2000 == 0:
                    print(f"  {n}/{len(files)}", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    id2name = dict(zip(slides_meta.id, slides_meta.path.map(lambda p: Path(p).stem)))
    d = pd.concat(parts)
    for name in heads:
        logged = pd.read_parquet(CACHE / cfg["cache"] / MIL_CACHE_KEY[name] / "slides.parquet").set_index("slide").attention_score
        dev = []
        for sid, g in d[d.model == name].groupby("slide_id"):
            slide = id2name[sid]
            a = np.exp(g.raw.to_numpy() - g.raw.max()); a /= a.sum()
            s = g.s.to_numpy()
            if slide in logged.index:
                dev.append(abs(1 / (1 + np.exp(-(a * s).sum())) - logged[slide]))
            ent = -(a * np.log(np.clip(a, 1e-300, None))).sum()
            base = {"test_set": ts, "model": name, "slide": slide, "positive": bool(labels.get(slide, False)),
                    "tiles_in_slide": len(g)}
            rows.append({**base, "aggregator": "MIL attention (N_eff)", "tiles_used": float(np.exp(ent))})
            rows.append({**base, "aggregator": "MIL attention (N_90)", "tiles_used": n_cover(a)})
            rows.append({**base, "aggregator": "MIL contribution (N_90)", "tiles_used": n_cover(np.abs(a * s))})
        print(f"{ts} {name}: {len(dev)} slides, max |recomputed - logged| slide score {max(dev):.2e}", flush=True)

df = pd.DataFrame(rows)
df["fraction"] = df.tiles_used / df.tiles_in_slide
df.to_csv(OUT / "tile_usage_per_slide.csv", index=False)
q = lambda x: f"{np.median(x):.0f} ({np.percentile(x, 25):.0f}–{np.percentile(x, 75):.0f})"
summary = (df.groupby(["test_set", "model", "aggregator", "positive"])
           .agg(tiles=("tiles_used", q), pct=("fraction", lambda x: f"{100 * np.median(x):.2f}"), n=("slide", "size"))
           .unstack("positive"))
summary.columns = [f"{a} ({'pos.' if p else 'neg.'})" for a, p in summary.columns]
summary.to_csv(OUT / "tile_usage_summary.csv")
pd.set_option("display.width", 250)
print(summary.to_string())
print(df.drop_duplicates(["test_set", "slide"]).groupby("test_set").tiles_in_slide.median())

import json, yaml, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve
C=Path("/tmp/total_evaluation_cache"); P=C/"predictions"
def find(d,k):
    if isinstance(d,dict):
        if k in d: return d[k]
        for v in d.values():
            r=find(v,k)
            if r is not None: return r
def jthr(y,s):
    f,t,th=roc_curve(y,s); i=np.argmax(t-f); return th[i]
def f1thr(y,s):
    pr,rc,th=precision_recall_curve(y,s); f=2*pr*rc/(pr+rc+1e-12); return th[np.argmax(f[:-1])]
def f1(y,s,t):
    p=s>=t; tp=(p&y).sum(); return 2*tp/(2*tp+(p&~y).sum()+(~p&y).sum())
def rates(y,s,t):
    p=s>=t; return (p&y).sum()/y.sum(), (~p&~y).sum()/(~y).sum()
lg=lambda p: np.log(np.clip(p,1e-12,1-1e-12)/(1-np.clip(p,1e-12,1-1e-12)))
rows=[]
for m in sorted(p.name for p in (P/"in_house").iterdir()):
    for e in ("in_house","external_none","external_4.1"):
        D=P/e/m; meta=json.loads((D/"meta.json").read_text())
        t=pd.read_parquet(D/"tiles.parquet"); s=pd.read_parquet(D/"slides.parquet")
        cfg=yaml.safe_load((C/meta["run_id"]/"configs"/"config-resolved.yaml").read_text())
        levels=[("tile",t.prediction.to_numpy(float),t.target.to_numpy(bool),meta["tl_threshold"])]
        if "attention_score" in s: levels.append(("slide_attention",s.attention_score.to_numpy(float),s.target.to_numpy(bool),meta["sl_threshold"]))
        else:
            for a,k in (("max","max_threshold"),("mpm","mean_pool_max_threshold"),("topk","top_k_threshold")):
                levels.append((f"slide_{a}",s[f"{a}_score"].to_numpy(float),s.target.to_numpy(bool),float(find(cfg,k))))
        for lev,sc,y,thr in levels:
            se,sp=rates(y,sc,thr)
            if lev=="tile":
                to=f1thr(y,sc); crit=f1(y,sc,thr); ocrit=f1(y,sc,to)
            else:
                to=jthr(y,sc); so,po=rates(y,sc,to); crit=(se+sp)/2; ocrit=(so+po)/2
            so,po=rates(y,sc,to)
            rows.append(dict(model=m,eval=e,level=lev,thr=thr,sens=se,spec=sp,crit=crit,oracle_thr=to,oracle_crit=ocrit,
                             oracle_sens=so,oracle_spec=po,logit_shift=lg(to)-lg(thr),prev=y.mean()))
df=pd.DataFrame(rows); df["loss"]=df.oracle_crit-df.crit
df.to_csv(Path(__file__).parent/"threshold_transfer.csv",index=False)
pd.set_option("display.width",250)
for lev in ("tile","slide_max","slide_attention"):
    d=df[df.level==lev].pivot_table(index="model",columns="eval",values=["crit","loss","logit_shift"]).round(3)
    print("==",lev); print(d.to_string())

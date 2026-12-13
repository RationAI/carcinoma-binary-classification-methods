"""Do the conclusions depend on the BRACS label subset?

Compares the contrasts (figures/contrasts.csv) and interaction tests (figures/interactions.csv) of the default subset
(no_dcis: DCIS slides and DCIS tiles left out, the definition in the thesis) with the other subsets
(figures_subsets/<subset>/), written by total_evaluation.ipynb run with BRACS_SUBSET=<subset>.
A conclusion = (direction, significant at Holm-adjusted p < 0.05). The in-house view does not depend on the subset.

Usage: python subset_sensitivity.py  ->  prints the summary, writes figures_subsets/sensitivity_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SUBSETS = {"no_dcis": HERE / "figures", "all": HERE / "figures_subsets/all", "no_pb": HERE / "figures_subsets/no_pb",
           "no_dcis_pb": HERE / "figures_subsets/no_dcis_pb"}
REF = "no_dcis"


def verdict(diff, p):
    return np.where(p < 0.05, np.where(diff > 0, "+", "-"), "ns")


def compare(file, keys, diff_col, p_col):
    frames = {}
    for name, d in SUBSETS.items():
        if (d / file).exists():
            df = pd.read_csv(d / file)
            frames[name] = df.assign(verdict=verdict(df[diff_col], df[p_col])).set_index(keys)
    ref = frames[REF]
    ref = ref[ref.index.get_level_values("view") != "in_house"]
    out = pd.DataFrame({f"{REF}_diff": ref[diff_col], f"{REF}": ref.verdict})
    for name, df in frames.items():
        if name != REF:
            df = df.reindex(ref.index)
            out[f"{name}_diff"], out[name] = df[diff_col], df.verdict
    return out, [n for n in frames if n != REF]


def summary(out, others, label):
    print(f"\n=== {label}: {len(out)} tests (external and overall views)")
    for name in others:
        changed = out[out[name] != out[REF]]
        flipped = changed[changed[name].isin(["+", "-"]) & changed[REF].isin(["+", "-"])]
        print(f"{name:>11}: {len(changed)} conclusions differ from {REF} "
              f"({len(flipped)} reverse direction, {len(changed) - len(flipped)} gain / lose significance)")


contrasts, others = compare("contrasts.csv", ["view", "factor", "metric", "contrast"], "diff_pp", "p_holm")
summary(contrasts, others, "Contrasts")
interactions, _ = compare("interactions.csv", ["group", "view", "metric", "contrast"], "d_int_pp", "p_holm")
summary(interactions, others, "Interactions")

out_dir = HERE / "figures_subsets"
out_dir.mkdir(exist_ok=True)
contrasts.to_csv(out_dir / "sensitivity_contrasts.csv")
interactions.to_csv(out_dir / "sensitivity_interactions.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_colwidth", 60)
for label, df in (("contrasts", contrasts), ("interactions", interactions)):
    changed = df[(df[others] != df[[REF] * len(others)].values).any(axis=1)]
    print(f"\n--- {label} whose conclusion changes with the subset ({len(changed)}):")
    print(changed.round(2).to_string())

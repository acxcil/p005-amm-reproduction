"""Fragile-feature overlap across classifiers on EMBER (DREBIN version is in drebin_pipeline.py).
Reads the AMM rankings (17 manipulable features) saved by ember_pipeline.py.
Usage: python overlap_ember.py --res results_ember
"""
import argparse, os, itertools
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results_ember"); a = ap.parse_args()
r = pd.read_csv(os.path.join(a.res, "2_amm_ranking.csv"))
models = list(r.model.unique())

print("AMM ranking of the 17 manipulable features per model (top 10):")
print(r[r["rank"] <= 10].pivot(index="rank", columns="model", values="feature").to_string(), "\n")

rows = []
for k in [3, 5, 10]:
    top = {m: set(r[(r.model == m) & (r["rank"] <= k)].feature) for m in models}
    for m1, m2 in itertools.combinations(models, 2):
        rows.append(dict(k=k, pair=f"{m1}-{m2}",
                         jaccard=len(top[m1] & top[m2]) / len(top[m1] | top[m2])))
    common = set.intersection(*top.values())
    rows.append(dict(k=k, pair="all three", jaccard=len(common) / k,
                     shared=", ".join(sorted(common))))
out = pd.DataFrame(rows).fillna("")
print(out.round(3).to_string(index=False))
out.to_csv(os.path.join(a.res, "3_overlap.csv"), index=False)
print("\nsaved", os.path.join(a.res, "3_overlap.csv"))

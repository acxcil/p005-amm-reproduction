"""Side-by-side comparison of several EMBER runs (sensitivity check).
Usage: python compare_ember.py results_ember results_ember_shap2000 results_ember_small_lgbm
"""
import os, sys
import pandas as pd

rows = []
for d in sys.argv[1:]:
    perf = pd.read_csv(os.path.join(d, "1_clean_performance.csv")).set_index("model")
    ev = pd.read_csv(os.path.join(d, "4_evasion.csv"))
    ev = ev[(ev.source == "LGBM") & (ev.method == "AMM")]
    for tgt in ["LGBM", "RF", "SVM", "DNN"]:
        e = ev[ev.target == tgt].set_index("k").detection_rate
        rows.append(dict(run=os.path.basename(d.rstrip("/\\")), target=tgt,
                         clean_acc=perf.loc[tgt, "accuracy"],
                         **{f"det_k{k}": e.get(k) for k in [5, 10, 17]}))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("AMM patch generated from LightGBM SHAP; detection rate of patched malware (lower = stronger attack)\n")
print(df.round(3).to_string(index=False))
avg = df[df.target.isin(["LGBM", "SVM", "RF"])].groupby("run").det_k17.mean()
print("\nAverage detection over LGBM/SVM/RF at k=17 (paper reports 35.59%):")
print((avg * 100).round(1).astype(str) + "%")
df.to_csv("ember_sensitivity.csv", index=False)
print("\nsaved ember_sensitivity.csv")

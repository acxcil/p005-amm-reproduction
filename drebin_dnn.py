"""
DREBIN: the paper's 4th detector, a feed-forward DNN (3 hidden layers).
The DNN is a black-box TARGET only (as in the paper): patches are built from
LightGBM SHAP and transferred to it.

 1. trains the DNN on the DREBIN training set, reports clean accuracy
 2. applies the AUTHORS' 75-feature AMM patch (same as artifact_check.py)
 3. applies patches built from OUR LightGBM (AMM / mean|SHAP| / random),
    same rankings as drebin_pipeline.py, and measures detection on the DNN

Usage: python drebin_dnn.py --amm-dir AMM --out results
"""
import argparse, lzma, os, pickle, sys, time
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ap = argparse.ArgumentParser()
ap.add_argument("--amm-dir", required=True)
ap.add_argument("--out", default="results")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drebin_pipeline import (load_data, train_models, rankings, evasion_curve,
                             apply_patch, log, SEED, K_LIST)

x_tr, x_te, y_tr, y_te, names = load_data(args.amm_dir)

# ---- 1. DNN: 3 hidden layers (paper: feed-forward DNN; layer sizes are our choice)
log("training DNN (3 hidden layers: 256-128-64)")
dnn = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=30, early_stopping=True,
                    random_state=SEED).fit(x_tr, y_tr)
p = dnn.predict(x_te)
perf = dict(model="DNN", accuracy=accuracy_score(y_te, p), precision=precision_score(y_te, p),
            recall=recall_score(y_te, p), f1=f1_score(y_te, p))
log(f"DNN trained in {dnn.n_iter_} epochs")
print(pd.DataFrame([perf]).round(4).to_string(index=False))

mal = x_te[(y_te == 1) & (p == 1)]
clean_det = p[y_te == 1].mean()

# ---- 2. authors' patch
with lzma.open(os.path.join(args.amm_dir, "dataset", "shap_samples_train.xz")) as f:
    x_s, y_s, shap_list = pickle.loads(f.read())
sys.path.insert(0, args.amm_dir)
from amm_generator import AmmGenerator
patch_named = AmmGenerator().AMM_feature_selection(x_s, np.asarray(shap_list[1]), names,
                                                    trigger_size=75)
idx = {n: i for i, n in enumerate(names)}
patch = {idx[k]: float(v) for k, v in patch_named.items()}
art = dict(model="DNN", clean_detection=clean_det, n_detected=mal.shape[0],
           **{f"after_AMM_{s}": dnn.predict(apply_patch(mal, patch, s == "add-only")).mean()
              for s in ["unconstrained", "add-only"]})
print("\nAuthors' 75-feature AMM patch, transferred from their LightGBM to our DNN:")
print(pd.DataFrame([art]).round(3).to_string(index=False))

# ---- 3. patches from our own LightGBM (same as drebin_pipeline.py)
log("training our LightGBM + SHAP (as in drebin_pipeline.py)")
lgbm = train_models(x_tr, y_tr, args.amm_dir)["LGBM"]
Xs = x_tr[np.random.default_rng(SEED).permutation(x_tr.shape[0])[:1000]]
S = lgbm.shap(Xs)
ranks = rankings(Xs, S, np.random.default_rng(SEED))


class _DNN:            # minimal wrapper so evasion_curve can call .predict
    predict = staticmethod(lambda X: dnn.predict(X).astype(int))


rows = []
for method, r in ranks.items():
    for setting, (order, vals) in r.items():
        for row in evasion_curve(_DNN, mal, order, vals, setting == "add-only", K_LIST):
            rows.append(dict(source="LGBM", target="DNN", method=method, setting=setting, **row))
ev = pd.DataFrame(rows)
print("\nPatches from our LightGBM, detection rate on the DNN (lower = stronger attack):")
print(ev.pivot_table(index=["setting", "method"], columns="k",
                     values="detection_rate").round(3).to_string())

pd.DataFrame([perf]).to_csv(os.path.join(args.out, "7_dnn_clean_performance.csv"), index=False)
pd.DataFrame([art]).to_csv(os.path.join(args.out, "7_dnn_artifact_evasion.csv"), index=False)
ev.to_csv(os.path.join(args.out, "7_dnn_evasion.csv"), index=False)
log("done")

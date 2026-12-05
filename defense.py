"""
Defense experiment (paper Sec. 6.5, "improved detectors"):
retrain LGBM without the top-N AMM ("fragile") features and check
  - clean accuracy / detection rate on seed malware (cost of the defense)
  - detection of malware patched with the ORIGINAL AMM patch (non-adaptive attacker)
  - detection after a NEW AMM patch computed on the retrained model (adaptive attacker)

Usage: python defense.py --amm-dir path/to/amm --out results
"""
import argparse, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from scipy import sparse
from sklearn.metrics import accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--amm-dir", required=True)
ap.add_argument("--out", default="results")
ap.add_argument("--n-shap", type=int, default=1000)
args = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drebin_pipeline import load_data, apply_patch, amm_scores, patch_values, SEED

x_tr, x_te, y_tr, y_te, names = load_data(args.amm_dir)
Xs = x_tr[np.random.default_rng(SEED).permutation(x_tr.shape[0])[:args.n_shap]]
params = dict(objective="binary", learning_rate=0.1, num_leaves=31, verbose=-1, seed=SEED)


def train(drop):
    keep = np.ones(x_tr.shape[1], np.float32); keep[list(drop)] = 0
    D = sparse.diags(keep)
    m = lgb.train(params, lgb.Dataset(x_tr @ D, y_tr), num_boost_round=200)
    return m, D


def amm_patch(model, D, k=75):
    S = model.predict(Xs @ D, pred_contrib=True)
    S = (S.toarray() if sparse.issparse(S) else S)[:, :-1]
    order = np.argsort(-amm_scores(Xs, S))
    vals = patch_values(Xs, S, order[:k * 20])
    add = [j for j in order[:k * 20] if vals[j] == 1.0][:k]   # add-only
    return {j: 1.0 for j in add}, order


pred = lambda m, D, X: (m.predict(X @ D) > .5).astype(int)
base, D0 = train([])
base_patch, base_order = amm_patch(base, D0)

rows = []
for n_drop in [0, 75, 150, 300, 600]:
    drop = base_order[:n_drop]
    m, D = train(drop)
    p = pred(m, D, x_te)
    mal = x_te[(y_te == 1) & (p == 1)]
    new_patch, _ = amm_patch(m, D)
    rows.append(dict(
        n_fragile_features_removed=n_drop,
        accuracy=accuracy_score(y_te, p),
        seed_malware_detection=p[y_te == 1].mean(),
        false_positive_rate=p[y_te == 0].mean(),
        det_after_original_patch=pred(m, D, apply_patch(mal, base_patch, True)).mean(),
        det_after_adaptive_patch=pred(m, D, apply_patch(mal, new_patch, True)).mean(),
    ))
    print(rows[-1], flush=True)
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))
res.to_csv(os.path.join(args.out, "6_defense.csv"), index=False)

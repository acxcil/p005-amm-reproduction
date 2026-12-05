"""
Faithful check with the authors' own files:
 - their pretrained LGBM (dataset/drebin_lgbm.txt)
 - their precomputed SHAP matrix (dataset/shap_samples_train.xz, 2000 samples)
 - their AmmGenerator.AMM_feature_selection(trigger_size=75)
Then patch detected test malware and measure detection on their LGBM and on
our own RF / SVM (transferability, as in Fig. 8 of the paper).

Usage: python artifact_check.py --amm-dir path/to/amm --out results
"""
import argparse, json, lzma, os, pickle, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

ap = argparse.ArgumentParser()
ap.add_argument("--amm-dir", required=True)
ap.add_argument("--out", default="results")
args = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drebin_pipeline import load_data, apply_patch, SEED

x_tr, x_te, y_tr, y_te, names = load_data(args.amm_dir)
with lzma.open(os.path.join(args.amm_dir, "dataset", "shap_samples_train.xz")) as f:
    x_s, y_s, shap_list = pickle.loads(f.read())
S = np.asarray(shap_list[1])

# authors' AMM implementation, imported from their repo
sys.path.insert(0, args.amm_dir)
from amm_generator import AmmGenerator
patch_named = AmmGenerator().AMM_feature_selection(x_s, S, names, trigger_size=75)
idx = {n: i for i, n in enumerate(names)}
patch = {idx[k]: float(v) for k, v in patch_named.items()}
n_add = sum(v == 1.0 for v in patch.values())
print(f"AMM patch: {len(patch)} features, {n_add} with value 1 (addable), "
      f"{len(patch) - n_add} with value 0 (would require removal)")
pd.DataFrame([(names[j], v) for j, v in patch.items()], columns=["feature", "value"]) \
  .to_csv(os.path.join(args.out, "5_artifact_amm_patch.csv"), index=False)

models = {
    "LGBM-artifact": lgb.Booster(model_file=os.path.join(args.amm_dir, "dataset", "drebin_lgbm.txt")),
    "RF": RandomForestClassifier(100, n_jobs=-1, random_state=SEED).fit(x_tr, y_tr),
    "SVM": LinearSVC(random_state=SEED).fit(x_tr, y_tr),
}
pred = lambda m, X: ((m.predict(X) > .5) if isinstance(m, lgb.Booster) else m.predict(X)).astype(int)

rows = []
for name, m in models.items():
    p = pred(m, x_te)
    mal = x_te[(y_te == 1) & (p == 1)]
    row = dict(model=name, clean_detection=p[y_te == 1].mean(), n_detected=mal.shape[0])
    for setting, add_only in [("unconstrained", False), ("add-only", True)]:
        row[f"after_AMM_{setting}"] = pred(m, apply_patch(mal, patch, add_only)).mean()
    rows.append(row)
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))
res.to_csv(os.path.join(args.out, "5_artifact_evasion.csv"), index=False)

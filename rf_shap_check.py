"""Check the RF SHAP choice on DREBIN: exact TreeSHAP vs approximate (Saabas).
 1. trains the same RF as drebin_pipeline.py (100 trees, seed 0)
 2. times both methods on a few samples
 3. ADDITIVITY CHECK: SHAP values + base value must equal the model's prediction.
    If they don't, the SHAP values are invalid.
 4. compares the top features of both methods
Usage: python rf_shap_check.py --amm-dir AMM --n 5
"""
import argparse, os, sys, time
import numpy as np, shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--amm-dir", required=True)
ap.add_argument("--n", type=int, default=5, help="samples for the exact computation")
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drebin_pipeline import load_data, SEED

x_tr, x_te, y_tr, y_te, names = load_data(a.amm_dir)
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED).fit(x_tr, y_tr)
X = x_tr[np.random.default_rng(SEED).permutation(x_tr.shape[0])[:a.n]].toarray()
expl = shap.TreeExplainer(rf)

def pos(sv):  # SHAP for the malware class
    sv = sv[1] if isinstance(sv, list) else sv
    return sv[..., 1] if sv.ndim == 3 else sv

t = time.time(); approx = pos(expl.shap_values(X, approximate=True, check_additivity=False))
t_apx = time.time() - t
print(f"approximate: {t_apx:.1f}s for {a.n} samples", flush=True)
t = time.time(); exact = pos(expl.shap_values(X, check_additivity=False))
t_ex = time.time() - t
print(f"exact:       {t_ex:.1f}s for {a.n} samples "
      f"-> ~{t_ex / a.n * 300 / 60:.0f} min for the 300 samples the pipeline uses")

p = rf.predict_proba(X)[:, 1]
base = np.ravel(expl.expected_value)[-1]
print("\nadditivity check (must match the prediction):")
print("  model prediction     :", np.round(p, 3))
print("  exact  SHAP sum+base :", np.array2string(exact.sum(1) + base, precision=3))
print("  approx SHAP sum+base :", np.round(approx.sum(1) + base, 3))
for i in range(min(2, a.n)):
    print(f"  sample {i} top-3 exact : {[names[j][-40:] for j in np.argsort(-np.abs(exact[i]))[:3]]}")
    print(f"  sample {i} top-3 approx: {[names[j][-40:] for j in np.argsort(-np.abs(approx[i]))[:3]]}")
print()
imp_e, imp_a = np.abs(exact).mean(0), np.abs(approx).mean(0)
used = (imp_e > 0) | (imp_a > 0)
rho = spearmanr(imp_e[used], imp_a[used]).correlation
for k in [10, 50]:
    te, ta = set(np.argsort(-imp_e)[:k]), set(np.argsort(-imp_a)[:k])
    print(f"top-{k} features in common (exact vs approximate): {len(te & ta)}/{k}")
print(f"rank correlation of feature importance (Spearman, {used.sum()} used features): {rho:.3f}")

"""
P005 reproduction - DREBIN part.
Paper: "Mate! Are You Really Aware? An Explainability-Guided Testing Framework
for Robustness of Malware Detectors" (Sun et al., ESEC/FSE 2023)

Steps
 1. Load the DREBIN feature dataset shipped with the AMM artifact.
 2. Train LightGBM, Random Forest, Linear SVM from scratch (+ check the
    artifact's pretrained LightGBM).
 3. Compute SHAP values for each model.
 4. Rank features with AMM (paper) and with mean |SHAP| (baseline).
 5. Feature-space evasion: patch detected malware with the top-k features
    of each ranking and measure the detection rate.  Random ranking = control.
    Two settings: "unconstrained" (set feature to AMM's chosen value) and
    "add-only" (only 0->1 changes, which is what an Android app can do
    without breaking functionality).
 6. Transferability: patches computed on one model, tested on the others.

Usage:  python drebin_pipeline.py --amm-dir path/to/amm --out results
"""
import argparse, json, lzma, os, pickle, sys, time, warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")
SEED = 0
K_LIST = [1, 5, 10, 20, 30, 50, 75]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data
def load_data(amm_dir):
    with lzma.open(os.path.join(amm_dir, "dataset", "data.xz"), "rb") as f:
        x_tr, x_te, y_tr, y_te, names = pickle.loads(f.read())
    x_tr = sparse.csr_matrix(x_tr, dtype=np.float32)
    x_te = sparse.csr_matrix(x_te, dtype=np.float32)
    return x_tr, x_te, y_tr.astype(int), y_te.astype(int), list(names)


# ---------------------------------------------------------------- models
class Model:
    """Uniform wrapper: predict(X) -> 0/1, shap(X) -> (n, d) SHAP matrix."""

    def __init__(self, name, clf):
        self.name, self.clf = name, clf

    def predict(self, X):
        if isinstance(self.clf, lgb.Booster):
            return (self.clf.predict(X) > 0.5).astype(int)
        return self.clf.predict(X).astype(int)

    def shap(self, X, X_background=None):
        if isinstance(self.clf, lgb.Booster):
            # exact TreeSHAP, native in LightGBM, works on sparse input
            c = self.clf.predict(X, pred_contrib=True)
            c = c.toarray() if sparse.issparse(c) else c
            return c[:, :-1]  # drop bias column
        if isinstance(self.clf, LinearSVC):
            # exact SHAP for a linear model with independent features:
            # phi_j = w_j * (x_j - E[x_j])
            mu = np.asarray(X_background.mean(axis=0)).ravel()
            w = self.clf.coef_.ravel()
            return (X.toarray() - mu) * w
        if isinstance(self.clf, RandomForestClassifier):
            import shap
            # exact TreeSHAP on 77k dense features is very slow on a laptop;
            # approximate=True (Saabas attribution) is orders of magnitude faster
            expl = shap.TreeExplainer(self.clf)
            sv = expl.shap_values(X.toarray(), approximate=True, check_additivity=False)
            sv = sv[1] if isinstance(sv, list) else sv
            return sv[..., 1] if sv.ndim == 3 else sv
        raise ValueError(self.name)


def train_models(x_tr, y_tr, amm_dir):
    models = {}
    log("training LightGBM")
    models["LGBM"] = Model("LGBM", lgb.train(
        dict(objective="binary", learning_rate=0.1, num_leaves=31,
             verbose=-1, seed=SEED, num_threads=os.cpu_count()),
        lgb.Dataset(x_tr, y_tr), num_boost_round=200))
    log("training Random Forest")
    models["RF"] = Model("RF", RandomForestClassifier(
        n_estimators=100, n_jobs=-1, random_state=SEED).fit(x_tr, y_tr))
    log("training Linear SVM")
    models["SVM"] = Model("SVM", LinearSVC(C=1.0, random_state=SEED).fit(x_tr, y_tr))
    pre = os.path.join(amm_dir, "dataset", "drebin_lgbm.txt")
    if os.path.exists(pre):
        models["LGBM-artifact"] = Model("LGBM-artifact", lgb.Booster(model_file=pre))
    return models


def evaluate(models, x_te, y_te):
    rows = []
    for m in models.values():
        p = m.predict(x_te)
        rows.append(dict(model=m.name, accuracy=accuracy_score(y_te, p),
                         precision=precision_score(y_te, p), recall=recall_score(y_te, p),
                         f1=f1_score(y_te, p)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rankings
def amm_scores(X, S):
    """AMM exactly as in the artifact's amm_generator.py:
    score_j = (max S_j - min S_j) * fraction of samples with S_ij > mean(S_j)."""
    rng = S.max(axis=0) - S.min(axis=0)
    frac = (S > S.mean(axis=0)).mean(axis=0)
    return rng * frac


def patch_values(X, S, idx):
    """Value AMM assigns to feature j: x value at the sample with the most
    negative (most benign) SHAP value for j."""
    Xd = X if not sparse.issparse(X) else None
    out = {}
    for j in idx:
        r = int(np.argmin(S[:, j]))
        out[j] = float(X[r, j]) if Xd is None else float(Xd[r, j])
    return out


def amm_greedy(X, S, n_select, add_only):
    """AMM with the greedy step described in the paper (Sec. 4) but absent
    from the artifact code: after picking (f, v), drop samples that already
    have x_f == v and recompute AMM on the remaining samples."""
    X = X.toarray() if sparse.issparse(X) else X
    alive = np.ones(X.shape[0], dtype=bool)
    used, order, vals = set(), [], {}
    while len(order) < n_select and alive.sum() > 1:
        sc = amm_scores(X[alive], S[alive])
        for j in np.argsort(-sc):
            if j in used:
                continue
            used.add(j)
            r = np.flatnonzero(alive)[np.argmin(S[alive, j])]
            v = float(X[r, j])
            if add_only and v != 1.0:
                continue
            order.append(j); vals[j] = v
            alive &= X[:, j] != v
            break
        else:
            break
    return np.array(order), vals


def rankings(X, S, rng, n_greedy=75):
    """method -> {setting -> (ordered feature indices, {j: value})}"""
    d = S.shape[1]
    out = {}
    for name, order in [("AMM", np.argsort(-amm_scores(X, S))),
                        ("mean|SHAP|", np.argsort(-np.abs(S).mean(axis=0))),
                        ("random", rng.permutation(d))]:
        top = order[:n_greedy * 20]
        vals = patch_values(X, S, top)
        out[name] = {
            "unconstrained": (top, vals),
            "add-only": (np.array([j for j in top if vals[j] == 1.0]), vals),
        }
    out["AMM-greedy"] = {s: amm_greedy(X, S, n_greedy, s == "add-only")
                         for s in ["unconstrained", "add-only"]}
    return out


# ---------------------------------------------------------------- attack
def apply_patch(X, patch, add_only):
    """Set column j of every row to v (vectorised sparse ops)."""
    if add_only:
        patch = {j: v for j, v in patch.items() if v == 1.0}
    if not patch:
        return X
    n, d = X.shape
    cols = np.fromiter(patch.keys(), dtype=int)
    vals = np.fromiter(patch.values(), dtype=np.float32)
    keep = np.ones(d, dtype=np.float32)
    keep[cols] = 0.0
    Xz = X @ sparse.diags(keep)                       # zero the patched columns
    nz = vals != 0
    fill = sparse.csr_matrix(
        (np.tile(vals[nz], n), (np.repeat(np.arange(n), nz.sum()), np.tile(cols[nz], n))),
        shape=(n, d), dtype=np.float32)
    return (Xz + fill).tocsr()


def evasion_curve(target, X_mal, order, vals, add_only, k_list):
    """Detection rate on originally-detected malware after patching top-k."""
    rows = []
    for k in k_list:
        patch = {j: vals[j] for j in order[:k]}
        p = target.predict(apply_patch(X_mal, patch, add_only))
        rows.append(dict(k=k, n_features=len(patch), detection_rate=p.mean()))
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amm-dir", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-shap", type=int, default=1000,
                    help="training samples used to compute SHAP / AMM")
    ap.add_argument("--n-shap-rf", type=int, default=300,
                    help="RF TreeSHAP is slow on 77k dense features; use fewer")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(SEED)

    x_tr, x_te, y_tr, y_te, names = load_data(args.amm_dir)
    log(f"train {x_tr.shape}, test {x_te.shape}, malware share train={y_tr.mean():.2f}")

    models = train_models(x_tr, y_tr, args.amm_dir)
    perf = evaluate(models, x_te, y_te)
    print(perf.to_string(index=False))
    perf.to_csv(os.path.join(args.out, "1_clean_performance.csv"), index=False)

    # SHAP on a fixed random subset of the training set
    idx_all = rng.permutation(x_tr.shape[0])
    shap_res, ranks = {}, {}
    for name in ["LGBM", "RF", "SVM"]:
        n = args.n_shap_rf if name == "RF" else args.n_shap
        Xs = x_tr[idx_all[:n]]
        log(f"SHAP for {name} on {n} samples")
        S = models[name].shap(Xs, X_background=x_tr)
        shap_res[name] = (Xs, S)
        ranks[name] = rankings(Xs, S, np.random.default_rng(SEED))

    # top features table
    top = []
    for name, r in ranks.items():
        for method in ["AMM", "mean|SHAP|"]:
            order, vals = r[method]["unconstrained"]
            for pos, j in enumerate(order[:20]):
                top.append(dict(model=name, method=method, rank=pos + 1,
                                feature=names[j], value=vals[j]))
    pd.DataFrame(top).to_csv(os.path.join(args.out, "2_top_features.csv"), index=False)

    # overlap of top-k AMM sets across models ("fragile features")
    ov = []
    for k in [10, 50, 100]:
        sets = {n: set(r["AMM"]["unconstrained"][0][:k]) for n, r in ranks.items()}
        ms = list(sets)
        for i in range(len(ms)):
            for jx in range(i + 1, len(ms)):
                a, b = sets[ms[i]], sets[ms[jx]]
                ov.append(dict(k=k, pair=f"{ms[i]}-{ms[jx]}",
                               jaccard=len(a & b) / len(a | b)))
        a = sets[ms[0]] & sets[ms[1]] & sets[ms[2]]
        ov.append(dict(k=k, pair="all three", jaccard=len(a) / k))
        for n in ms:
            s1 = set(ranks[n]["AMM"]["unconstrained"][0][:k])
            s2 = set(ranks[n]["mean|SHAP|"]["unconstrained"][0][:k])
            ov.append(dict(k=k, pair=f"{n}: AMM vs mean|SHAP|",
                           jaccard=len(s1 & s2) / len(s1 | s2)))
    ov = pd.DataFrame(ov)
    print(ov.to_string(index=False))
    ov.to_csv(os.path.join(args.out, "3_overlap.csv"), index=False)

    # evasion: white-box (ranking from the same model) + transfer
    rows = []
    for src in ["LGBM", "RF", "SVM"]:
        Xs, S = shap_res[src]
        for tgt in ["LGBM", "RF", "SVM"]:
            m = models[tgt]
            mal = x_te[(y_te == 1) & (m.predict(x_te) == 1)]
            for method, r in ranks[src].items():
                for setting, (order, vals) in r.items():
                    for row in evasion_curve(m, mal, order, vals,
                                             setting == "add-only", K_LIST):
                        rows.append(dict(source=src, target=tgt, method=method,
                                         setting=setting, **row))
            log(f"evasion done: {src} -> {tgt}")
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(args.out, "4_evasion.csv"), index=False)
    piv = ev[ev.source == ev.target].pivot_table(
        index=["target", "setting", "method"], columns="k", values="detection_rate")
    print(piv.round(3).to_string())
    log("done")


if __name__ == "__main__":
    main()

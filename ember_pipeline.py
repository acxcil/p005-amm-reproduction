"""
P005 reproduction - EMBER 2017 v2 part (replaces SOREL-20M from the paper).

Paper setup (Sec. 6.4): 10k benign + 10k malicious training samples, 2381-dim
EMBER features, LGBM as white-box model, SVM / RF / DNN as black-box targets,
17 manipulable features taken from Severi et al. (USENIX Sec 2021).

Step A (once, ~10-30 min):  vectorise a random subsample of the raw jsonl files
    python ember_pipeline.py prepare --ember-dir C:/data/ember_2017_2 --out ember_sub.npz
Step B:  train, SHAP, AMM, evasion
    python ember_pipeline.py run --data ember_sub.npz --out results_ember

Needs:  pip install lightgbm shap scikit-learn pandas lief
        pip install git+https://github.com/elastic/ember.git
(the lief-version warning printed by ember can be ignored: we only vectorise
 the pre-extracted raw features, we never parse PE files.)
"""
import argparse, json, os, sys, time, warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")
SEED = 0

# ---- EMBER v2 feature names (first 2351 = Severi et al.'s v1 layout, then 30 data dirs)
def ember_feature_names():
    n = []
    n += [f"ByteHistogram{i}" for i in range(256)]
    n += [f"ByteEntropyHistogram{i}" for i in range(256)]
    n += ["numstrings", "avlength"] + [f"printabledist{i}" for i in range(96)]
    n += ["printables", "string_entropy", "paths_count", "urls_count", "registry_count", "MZ_count"]
    n += ["size", "vsize", "has_debug", "exports", "imports", "has_relocations",
          "has_resources", "has_signature", "has_tls", "symbols"]
    n += ["timestamp"]
    for h in ["machine", "characteristics", "subsystem", "dll_characteristics", "magic"]:
        n += [f"{h}_hash{i}" for i in range(10)]
    n += ["major_image_version", "minor_image_version", "major_linker_version",
          "minor_linker_version", "major_operating_system_version",
          "minor_operating_system_version", "major_subsystem_version",
          "minor_subsystem_version", "sizeof_code", "sizeof_headers", "sizeof_heap_commit"]
    n += ["num_sections", "num_zero_size_sections", "num_unnamed_sections",
          "num_read_and_execute_sections", "num_write_sections"]
    for h in ["section_size", "section_entropy", "section_vsize",
              "section_entry_name", "section_characteristics"]:
        n += [f"{h}_hash{i}" for i in range(50)]
    n += [f"import_libs_hash{i}" for i in range(256)]
    n += [f"import_funcs_hash{i}" for i in range(1024)]
    n += [f"export_libs_hash{i}" for i in range(128)]
    n += [f"datadir{i}_{k}" for i in range(15) for k in ["size", "vaddr"]]
    assert len(n) == 2381, len(n)
    return n


# 17 manipulable features = Severi et al. non-hashed features minus their
# `infeasible_features` list (mw_backdoor/constants.py)
MANIPULABLE = [
    "paths_count", "urls_count", "registry_count", "MZ_count", "size", "timestamp",
    "major_image_version", "minor_image_version", "major_linker_version",
    "minor_linker_version", "major_operating_system_version",
    "minor_operating_system_version", "minor_subsystem_version",
    "num_zero_size_sections", "num_unnamed_sections",
    "num_read_and_execute_sections", "num_write_sections",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- prepare
def prepare(args):
    from ember.features import PEFeatureExtractor
    ext = PEFeatureExtractor(feature_version=2)
    rng = np.random.default_rng(SEED)

    def sample(files, n_per_class):
        # reservoir sampling per class, streaming (does not load 1M rows in RAM)
        res = {0: [], 1: []}
        seen = {0: 0, 1: 0}
        for fp in files:
            log("reading", fp)
            with open(fp, "r", encoding="utf-8") as f:
                for n_line, line in enumerate(f, 1):
                    if n_line % 100000 == 0:
                        log(f"  {n_line} lines read, labeled so far (benign, malware): {seen}")
                    lab = json.loads(line).get("label", -1)
                    if lab not in (0, 1):      # -1 = unlabeled
                        continue
                    seen[lab] += 1
                    r = res[lab]
                    if len(r) < n_per_class:
                        r.append(line)
                    else:
                        k = rng.integers(0, seen[lab])
                        if k < n_per_class:
                            r[k] = line
        X, y = [], []
        for lab in (0, 1):
            for line in res[lab]:
                X.append(ext.process_raw_features(json.loads(line)))
                y.append(lab)
        return np.array(X, dtype=np.float32), np.array(y)

    d = args.ember_dir
    train_files = [os.path.join(d, f"train_features_{i}.jsonl") for i in range(6)]
    train_files = [f for f in train_files if os.path.exists(f)]
    x_tr, y_tr = sample(train_files, args.n_train // 2)
    x_te, y_te = sample([os.path.join(d, "test_features.jsonl")], args.n_test // 2)
    np.savez_compressed(args.out, x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te)
    log("saved", args.out, x_tr.shape, x_te.shape)


# ---------------------------------------------------------------- run
def shap_of(name, clf, X, X_bg):
    if name == "LGBM":
        return clf.predict(X, pred_contrib=True)[:, :-1]
    if name == "SVM":   # exact linear SHAP on the standardised input
        sc, svm = clf.named_steps["standardscaler"], clf.named_steps["linearsvc"]
        Z, Zbg = sc.transform(X), sc.transform(X_bg)
        return (Z - Zbg.mean(0)) * svm.coef_.ravel()
    if name == "RF":
        import shap
        sv = shap.TreeExplainer(clf).shap_values(X, approximate=True, check_additivity=False)
        sv = sv[1] if isinstance(sv, list) else sv
        return sv[..., 1] if sv.ndim == 3 else sv
    raise ValueError(name)


def predict(name, clf, X):
    if name == "LGBM":
        return (clf.predict(X) > 0.5).astype(int)
    return clf.predict(X).astype(int)


def amm_scores(S):
    return (S.max(0) - S.min(0)) * (S > S.mean(0)).mean(0)


def amm_greedy(X, S, cand, n_select):
    alive = np.ones(len(X), bool); used, order, vals = set(), [], {}
    while len(order) < n_select and alive.sum() > 1:
        sc = amm_scores(S[alive][:, cand])
        j = next((cand[i] for i in np.argsort(-sc) if cand[i] not in used), None)
        if j is None:
            break
        used.add(j)
        r = np.flatnonzero(alive)[np.argmin(S[alive, j])]
        vals[j] = X[r, j]; order.append(j)
        alive &= X[:, j] != vals[j]
    return np.array(order), vals


def run(args):
    d = np.load(args.data)
    x_tr, y_tr, x_te, y_te = d["x_tr"], d["y_tr"], d["x_te"], d["y_te"]
    names = ember_feature_names()
    cand = np.array([names.index(f) for f in MANIPULABLE])
    log("train", x_tr.shape, "test", x_te.shape)

    log(f"training LightGBM (num_leaves={args.lgbm_leaves}, rounds={args.lgbm_rounds})")
    models = {"LGBM": lgb.train(dict(objective="binary", verbose=-1, seed=SEED,
                                     num_leaves=args.lgbm_leaves),
                                lgb.Dataset(x_tr, y_tr), num_boost_round=args.lgbm_rounds)}
    # RF / SVM / DNN do not change between runs: train once, cache, reuse
    import joblib
    if os.path.exists(args.model_cache):
        log("loading cached RF / SVM / DNN from", args.model_cache)
        models.update(joblib.load(args.model_cache))
    else:
        log("training RF"); rf = RandomForestClassifier(200, n_jobs=-1, random_state=SEED).fit(x_tr, y_tr)
        log("training SVM"); svm = make_pipeline(StandardScaler(), LinearSVC(
            C=0.1, max_iter=5000, random_state=SEED)).fit(x_tr, y_tr)
        # paper: feed-forward DNN, 3 hidden layers
        log("training DNN"); dnn = make_pipeline(StandardScaler(), MLPClassifier(
            (512, 256, 128), max_iter=50, early_stopping=True, random_state=SEED)).fit(x_tr, y_tr)
        models.update({"RF": rf, "SVM": svm, "DNN": dnn})
        joblib.dump({"RF": rf, "SVM": svm, "DNN": dnn}, args.model_cache)
        log("saved RF / SVM / DNN to", args.model_cache)
    rows = []
    for n, m in models.items():
        p = predict(n, m, x_te)
        rows.append(dict(model=n, accuracy=accuracy_score(y_te, p),
                         precision=precision_score(y_te, p), recall=recall_score(y_te, p),
                         f1=f1_score(y_te, p)))
    perf = pd.DataFrame(rows); print(perf.to_string(index=False))
    os.makedirs(args.out, exist_ok=True)
    perf.to_csv(os.path.join(args.out, "1_clean_performance.csv"), index=False)

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(x_tr))[:args.n_shap]
    Xs = x_tr[idx]
    rows, top = [], []
    for src in ["LGBM", "RF", "SVM"]:
        log("SHAP", src)
        S = shap_of(src, models[src], Xs, x_tr)
        order_amm = cand[np.argsort(-amm_scores(S[:, cand]))]
        order_shap = cand[np.argsort(-np.abs(S[:, cand]).mean(0))]
        order_rand = rng.permutation(cand)
        val = {j: Xs[np.argmin(S[:, j]), j] for j in cand}
        g_order, g_val = amm_greedy(Xs, S, cand, len(cand))
        methods = {"AMM": (order_amm, val), "AMM-greedy": (g_order, g_val),
                   "mean|SHAP|": (order_shap, val), "random": (order_rand, val)}
        for i, j in enumerate(order_amm):
            top.append(dict(model=src, rank=i + 1, feature=names[j], value=val[j]))
        for tgt, m in models.items():
            mal = x_te[(y_te == 1) & (predict(tgt, m, x_te) == 1)]
            for meth, (order, v) in methods.items():
                for k in [1, 3, 5, 10, 17]:
                    Xp = mal.copy()
                    for j in order[:k]:
                        Xp[:, j] = v[j]
                    rows.append(dict(source=src, target=tgt, method=meth, k=k,
                                     detection_rate=predict(tgt, m, Xp).mean()))
    pd.DataFrame(top).to_csv(os.path.join(args.out, "2_amm_ranking.csv"), index=False)
    ev = pd.DataFrame(rows)
    ev.to_csv(os.path.join(args.out, "4_evasion.csv"), index=False)
    print(ev[ev.source == "LGBM"].pivot_table(index=["target", "method"], columns="k",
                                               values="detection_rate").round(3).to_string())
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("prepare")
    a.add_argument("--ember-dir", required=True)
    a.add_argument("--out", default="ember_sub.npz")
    a.add_argument("--n-train", type=int, default=20000)
    a.add_argument("--n-test", type=int, default=10000)
    b = sp.add_parser("run")
    b.add_argument("--data", default="ember_sub.npz")
    b.add_argument("--out", default="results_ember")
    b.add_argument("--n-shap", type=int, default=1000,
                   help="training samples used for SHAP / AMM (authors' DREBIN file uses 2000)")
    b.add_argument("--lgbm-leaves", type=int, default=31)
    b.add_argument("--lgbm-rounds", type=int, default=300)
    b.add_argument("--model-cache", default="models_ember.joblib",
                   help="RF/SVM/DNN are trained once and reused from this file")
    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else run(args)

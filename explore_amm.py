import lzma, pickle, sys, numpy as np
sys.path.insert(0, "AMM")
from amm_generator import AmmGenerator

# data + the authors' precomputed SHAP values (2000 training apps)
x_tr, x_te, y_tr, y_te, names = pickle.loads(lzma.open("AMM/dataset/data.xz").read())
x_s, y_s, shap_list = pickle.loads(lzma.open("AMM/dataset/shap_samples_train.xz").read())
S = np.asarray(shap_list[1])   # SHAP values for the "malware" class
print("SHAP table:", S.shape)

patch = AmmGenerator().AMM_feature_selection(x_s, S, list(names), trigger_size=75)

print("\nTop 10 AMM features (value to set):")
for i, (f, v) in enumerate(list(patch.items())[:10], 1):
    print(f"{i:2d}. {f}  ->  {int(v)}")

vals = np.array(list(patch.values()))
print(f"\nOf 75 features: {(vals == 1).sum()} ADD (0->1), {(vals == 0).sum()} REMOVE (->0)")
"""Slide-ready figures from the CSVs in results/ (+ ember_sensitivity.csv if present).
Usage: python plots.py --res results --ember ember_sensitivity.csv"""
import argparse, os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--res", default="results")
ap.add_argument("--ember", default="ember_sensitivity.csv"); a = ap.parse_args()
INK, INK2 = "#191919", "#666666"
COL = {"AMM": "#257de0", "AMM-greedy": "#6a4ce2", "mean|SHAP|": "#f47230", "random": "#9c9c9c"}
MK = {"AMM": "o", "AMM-greedy": "s", "mean|SHAP|": "^", "random": "D"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

# 1. evasion curve, white-box LGBM, add-only
ev = pd.read_csv(os.path.join(a.res, "4_evasion.csv"))
d = ev[(ev.source == "LGBM") & (ev.target == "LGBM") & (ev.setting == "add-only")]
fig, ax = plt.subplots(figsize=(7, 4.2))
for m, g in d.groupby("method"):
    g = g.sort_values("k")
    ax.plot(g.k, g.detection_rate * 100, color=COL[m], lw=2, marker=MK[m], ms=8,
            markeredgecolor="white", markeredgewidth=1.5, label=m)
    ax.annotate(m, (g.k.iloc[-1], g.detection_rate.iloc[-1] * 100), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK, fontsize=10)
ax.set_xlabel("Number of features added (k)"); ax.set_ylabel("Detection rate of patched malware (%)")
ax.set_ylim(0, 102); ax.set_xlim(0, 88); ax.grid(axis="y", color="#e5e5e5", lw=0.8)
ax.set_title("DREBIN · LightGBM · add-only feature-space evasion", loc="left", color=INK)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.92))
fig.tight_layout(); fig.savefig(os.path.join(a.res, "fig_evasion_curve.png"), dpi=200)

# 2. artifact patch: clean vs after-AMM detection per detector
r = pd.read_csv(os.path.join(a.res, "5_artifact_evasion.csv"))
dnn_file = os.path.join(a.res, "7_dnn_artifact_evasion.csv")   # from drebin_dnn.py
if os.path.exists(dnn_file):
    r = pd.concat([r, pd.read_csv(dnn_file)], ignore_index=True)
labels = {"LGBM-artifact": "LightGBM (authors')", "RF": "Random Forest", "SVM": "Linear SVM", "DNN": "DNN"}
fig, ax = plt.subplots(figsize=(7.5 if len(r) > 3 else 7, 4.2)); w = 0.36; x = range(len(r))
for off, col, name, c in [(-w / 2 - 0.01, "clean_detection", "Original malware", "#257de0"),
                          (w / 2 + 0.01, "after_AMM_add-only", "After AMM patch (75 features, add-only)", "#f47230")]:
    bars = ax.bar([i + off for i in x], r[col] * 100, w, color=c, label=name)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%",
                ha="center", color=INK, fontsize=10)
ax.set_xticks(list(x)); ax.set_xticklabels([labels[m] for m in r.model])
ax.set_ylabel("Detection rate (%)"); ax.set_ylim(0, 112)
ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
ax.set_title("DREBIN · authors' AMM patch, transferred from LightGBM", loc="left", color=INK)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(a.res, "fig_transfer.png"), dpi=200)
print("saved figures")

# 3. EMBER sensitivity check (only if compare_ember.py has been run)
if a.ember and os.path.exists(a.ember):
    s = pd.read_csv(a.ember)
    runs = [("results_ember", "Default LGBM, SHAP on 1,000", "#257de0"),
            ("results_ember_shap2000", "Default LGBM, SHAP on 2,000", "#f47230"),
            ("results_ember_small_lgbm", "Small LGBM, SHAP on 2,000", "#00b894")]
    tg = ["LGBM", "RF", "SVM", "DNN"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4)); w = 0.26
    for i, (run, label, c) in enumerate(runs):
        d = s[s.run == run].set_index("target").reindex(tg)
        xs = [j + (i - 1) * (w + 0.02) for j in range(len(tg))]
        bars = ax.bar(xs, d.det_k17 * 100, w, color=c, label=label)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}",
                    ha="center", color=INK, fontsize=9)
    ax.axhline(35.59, color=INK2, lw=1.2, ls="--",
               label="Paper: 35.59% (avg LGBM/SVM/RF, SOREL)")
    ax.set_xticks(range(len(tg)))
    ax.set_xticklabels(["LightGBM\n(white-box)", "Random Forest", "Linear SVM", "DNN"])
    ax.set_ylabel("Detection after AMM patch (%)"); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    ax.set_title("EMBER · 17 manipulable features (k=17) · 3 configurations", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(a.res, "fig_ember_sensitivity.png"), dpi=200)
    print("saved EMBER figure")

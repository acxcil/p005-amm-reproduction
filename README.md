# P005 reproduction: *Mate! Are You Really Aware?* (Sun et al., ESEC/FSE 2023)

**What the paper does:** it ranks malware-detector features by **AMM (Accrued Malicious Magnitude)**, a score built from SHAP values. It then adds the top-ranked features to malware so the malware evades detection, and checks whether the evasion transfers to other detectors.

**Course target (from the sheet):**
- Train detectors on DREBIN and EMBER 2017.
- Reproduce the SHAP and AMM feature rankings.
- Test whether AMM-ranked features are especially effective for evasion.
- Analyse how much fragile features overlap across models and datasets.
- Test whether removing fragile features improves robustness.

No APK or PE malware files are used: both datasets contain pre-extracted features only.

## Files

| File | What it does | Runtime on a laptop |
|---|---|---|
| `drebin_pipeline.py` | Trains LGBM, RF and SVM from scratch. Computes SHAP, the AMM / AMM-greedy / mean\|SHAP\| / random rankings, the evasion curves, transfer between models, and fragile-feature overlap. | ~2–5 min |
| `artifact_check.py` | Faithful run using the **authors'** LGBM, their precomputed SHAP matrix and their own `AmmGenerator` code. Applies their 75-feature patch to LGBM, RF and SVM. | ~1 min |
| `drebin_dnn.py` | The paper's 4th DREBIN detector: a feed-forward DNN (3 hidden layers, 256-128-64). Black-box target, as in the paper: tested with the authors' patch and with patches built from our LGBM. | ~5 min |
| `defense.py` | Retrains LGBM without the top-N AMM features. Tests a non-adaptive attacker and an adaptive one. | ~3 min |
| `ember_pipeline.py` | EMBER part. `prepare` samples 20k train / 10k test from the raw files. `run` does the same analysis on the 17 manipulable PE features, plus a DNN. | prepare ~3 min (once); first run ~12 min, later runs ~2 min (RF/SVM/DNN cached) |
| `compare_ember.py` | Puts several EMBER runs side by side (sensitivity check) and saves `ember_sensitivity.csv`. | seconds |
| `overlap_ember.py` | Fragile-feature overlap across classifiers on EMBER. | seconds |
| `rf_shap_check.py` | Checks exact vs approximate SHAP for Random Forest (additivity test). | ~1 min |
| `explore_amm.py` | Prints the authors' top-10 AMM features and how many are add vs remove. | seconds |
| `fix_ember.py` | One-line patch so the 2019 `ember` library works with current scikit-learn. | seconds |
| `plots.py` | Slide figures from `results/*.csv` and `ember_sensitivity.csv`. | seconds |
| `results/` | DREBIN outputs (CSV + figures). | |
| `results_ember*/` | EMBER outputs for the 3 configurations. | |

## Setup (Windows 11)

Native Windows works. WSL2 also works.

```powershell
git clone https://github.com/Immor278/AMM
```

**Windows fix (required):** Git converts the model file to CRLF line endings, and LightGBM then fails with `Model format error, expect a tree here`. Fix it once:

```powershell
python -c "p='AMM/dataset/drebin_lgbm.txt'; d=open(p,'rb').read(); open(p,'wb').write(d.replace(b'\r\n', b'\n'))"
git -C AMM config core.autocrlf false
```

(`dataset/be8374….txt` is a small text file of DREBIN features for one example app, used by the authors' demo notebook. It is not an APK and is harmless.)

```powershell
python -m venv venv; venv\Scripts\activate
pip install -r requirements.txt
python explore_amm.py
python drebin_pipeline.py --amm-dir AMM --out results
python artifact_check.py  --amm-dir AMM --out results
python drebin_dnn.py      --amm-dir AMM --out results
python defense.py         --amm-dir AMM --out results
python rf_shap_check.py   --amm-dir AMM --n 3
```

**Environment:** HP ProBook 440 G6, Intel Core i5-8265U (4 cores / 8 threads), 16 GB RAM, no GPU, Windows 11 Pro (25H2). Python 3.15.2, lightgbm 4.7.0, shap 0.54.1, scikit-learn 1.9.1. All experiments run on CPU; runtimes in the Files table refer to this laptop.

**EMBER steps:**
1. Download `https://ember.elastic.co/ember_dataset_2017_2.tar.bz2` (~1.6 GB) and extract it with `tar -xjf ember_dataset_2017_2.tar.bz2` (~11 GB).
2. Run:

```powershell
pip install lief git+https://github.com/elastic/ember.git
python fix_ember.py
python ember_pipeline.py prepare --ember-dir ember_2017_2 --out ember_sub.npz
python ember_pipeline.py run --data ember_sub.npz --out results_ember
python ember_pipeline.py run --data ember_sub.npz --out results_ember_shap2000 --n-shap 2000
python ember_pipeline.py run --data ember_sub.npz --out results_ember_small_lgbm --n-shap 2000 --lgbm-leaves 8 --lgbm-rounds 50
python compare_ember.py results_ember results_ember_shap2000 results_ember_small_lgbm
python overlap_ember.py --res results_ember
python plots.py --res results --ember ember_sensitivity.csv
```

The "lief version" warning is harmless, because we only vectorise pre-extracted raw features.

## Results: DREBIN

**Clean accuracy (test set, 3,303 apps):**
- LGBM 96.6%
- RF 96.3%
- Linear SVM 96.8%
- DNN (3 hidden layers, 256-128-64) 96.3%
- Authors' pretrained LGBM 96.37%, which **matches their notebook exactly**.

**Authors' 75-feature AMM patch** (`artifact_check.py` + `drebin_dnn.py`, add-only), detection rate on correctly detected malware:

| Detector | Before | After | Reduction | Paper (Sec. 6.2) |
|---|---|---|---|---|
| LGBM (white-box) | 95.3% | 21.6% | 77% | n/a |
| Random Forest | 95.1% | 48.6% | 49% | **50.37%** (Drebin-RF) |
| Linear SVM | 96.5% | 0.0% | 100% | **98.97%**, "all bypassed" |
| DNN | 96.0% | 1.4% | 98.5% | not reported separately|
| Average (4 detectors) | | | 81.2% | **74.11%** |

→ The headline finding **reproduces**: RF is the hardest to fool, while SVM and DNN are almost completely bypassed. Our 4-detector average (81.2%) is higher than the paper's (74.11%), so our DNN is likely more fragile than the paper's. The paper doesn't report its DNN's architecture beyond "3 hidden layers".

**Is AMM better than plain SHAP ranking?** LGBM, add-only, k = 75 features, detection after patch:

| Ranking | Detection after patch |
|---|---|
| AMM | 8.6% |
| AMM-greedy | 14.0% |
| mean\|SHAP\| | 21.2% |
| random | 96.8% |

AMM wins most clearly at small k: at k = 10 it gives 28.9% vs 72.0% for mean\|SHAP\|. The same holds when the patch is transferred to the DNN (k = 10, add-only: AMM 47.4%, mean\|SHAP\| 83.2%, random 95.9%). This matches the paper's claim that high-AMM features evade better than high-importance features. See `fig_evasion_curve.png`.

**Fragile-feature overlap:** the Jaccard overlap of the top-50 AMM sets is LGBM–SVM 0.18, LGBM–RF 0.10 and RF–SVM 0.03.

**Defense (remove top-N AMM features, retrain LGBM):**

| Removed | Accuracy | Seed detection | Original patch | Adaptive patch |
|---|---|---|---|---|
| 0 | 96.6% | 95.7% | 8.6% | 8.6% |
| 75 | 96.6% | 95.5% | **84.5%** | 9.1% |
| 150 | 94.1% | 91.4% | 100% | 2.5% |
| 300 | 88.0% | 78.9% | 100% | 22.8% |

- Removing 75 fragile features costs almost no accuracy and blocks the **original** patch. The paper reports a 7.34% seed-detection cost for a >55% gain, so the direction is the same.
- **New finding not in the paper:** an **adaptive** attacker who recomputes AMM on the retrained model still evades. So this defense only works against a non-adaptive attacker.

## Results: EMBER 2017

**Setup:** 10k + 10k training / 5k + 5k test, sampled at random with `prepare`, which takes ~3 min.

**Windows-specific fix:** recent scikit-learn breaks `ember`. Run `fix_ember.py` once; it passes the entry-section name as a list of characters, which is exactly what old scikit-learn did.

**Clean accuracy:** LGBM 98.4%, RF 97.7%, DNN 97.1%, SVM 95.2%. The paper reports none for its Windows models.

**AMM patch from LightGBM SHAP, 17 manipulable features (k = 17).** Detection of patched malware:

| Configuration | LGBM | RF | SVM | DNN | Avg LGBM/SVM/RF |
|---|---|---|---|---|---|
| Default LGBM, SHAP on 1,000 | 92.4% | 98.5% | 60.8% | 76.2% | 83.9% |
| Default LGBM, SHAP on 2,000 (as in the authors' files) | 92.3% | 98.4% | 74.0% | 81.9% | 88.2% |
| Small LGBM (8 leaves, 50 trees), SHAP on 2,000 | 85.1% | 98.6% | 43.2% | 91.8% | 75.6% |
| **Paper (SOREL-20M)** | | | | | **35.59%** |

**What the three configurations show:**
- **SHAP sample size** doesn't change the tree models. It does change transfer to SVM and DNN, because the paper's value rule copies each value from one extreme sample.
- **A simpler LGBM is more fragile,** but even then the average stays far above 35.59%.
- **At k = 17,** AMM, mean|SHAP| and random are identical by construction, since every method then uses all 17 features.

**Likely causes of the gap**:
1. EMBER 2017 instead of SOREL-20M (course instruction).
2. The paper edits real binaries (pefile/LIEF, e.g. adding empty sections), which changes many correlated features at once. We change only the 17 features, in feature space.
3. The paper gives no hyperparameters, no clean accuracy, and no value rule for numeric features.

**Consistent with DREBIN:** linear SVM is the most vulnerable detector and RF the most robust.

**Fragile-feature overlap on EMBER** (`overlap_ember.py`, Jaccard of top-k AMM features):

| k | LGBM–RF | LGBM–SVM | RF–SVM | Shared by all three |
|---|---|---|---|---|
| 5 | 0.67 | 0.11 | 0.25 | major_image_version |
| 10 | 0.67 | 0.43 | 0.33 | major_image_version, num_write_sections, size, timestamp, urls_count |

## Across datasets

- **DREBIN:** LGBM's fragile features overlap most with SVM's, and the LGBM patch transfers best to SVM. Overlap **predicts** transfer.
- **EMBER:** LGBM's fragile features overlap most with RF's, yet the patch barely affects RF and works best on SVM. Overlap **does not predict** transfer.
- **On both datasets,** the model type matters more than overlap: linear SVM is the most vulnerable and RF the most robust.
- **The DNN behaves differently across datasets:** almost fully bypassed on DREBIN (1.4% still detected), but fairly robust on EMBER (76–92% still detected).


## Discrepancies to report

1. **Greedy step:** Sec. 4 describes removing already-covered samples after each pick. The released `amm_generator.py` doesn't do this. My `AMM-greedy` implements it. On 1,000 SHAP samples it runs out of samples before reaching 75 features (only 18 in the unconstrained case), and it evades slightly worse than plain AMM.
2. **Add-only:** the paper says Android features may only change 0→1, but the artifact's own 75-feature patch contains **8 features set to 0**, including removing `INTERNET` and `SEND_SMS`. I report both settings. For the authors' patch the difference is tiny on LGBM (21.5% vs 21.6%).
3. **RF SHAP is approximate.** For Random Forest we use `shap.TreeExplainer(..., approximate=True)`. Exact TreeSHAP (shap 0.54.1) produced invalid values on this 76,889-feature Random Forest: the SHAP values + base value summed to ~10^117 instead of the model's prediction (0–1), violating SHAP's additivity property. The approximate values are additive (they sum exactly to the prediction) and rank plausible features first (SEND_SMS, READ_SMS, READ_PHONE_STATE). See `rf_shap_check.py`. SHAP values for LightGBM and SVM are exact.
4. **EMBER replaces SOREL-20M** (course instruction). The 17 manipulable features are Severi et al.'s non-hashed features minus their `infeasible_features` list, which gives exactly 17. That matches the paper's count.
5. The paper reports no hyperparameters, so I used library defaults with a fixed seed (one seed per experiment). For the DNNs the paper gives only the number of hidden layers (3); the layer sizes are my choice.
6. **Overlap metric:** the paper measures overlap as cosine similarity of the top 1,024 AMM features; we use Jaccard overlap of the top-k (10/50/100 on DREBIN, 3/5/10 on EMBER).
7. **Out of scope (course rules: DREBIN + EMBER features only, no APK/PE files):** MaMaDroid detectors, the 60 VirusTotal engines, real APK repackaging, and the SAGE-based baseline detector of Sec. 6.5.
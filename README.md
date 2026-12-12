# Fake Job Posting Detection & Scam Early Warning System

AI-powered MVP for flagging fraudulent job postings, trained on **EMSCAD** (17,880 postings; 15,716 after removing exact duplicates). It gives a risk score with three tiers, explains the score with the words and metadata that drove it, compares several learning algorithms under a leakage-free evaluation (LO 5), and audits false positives on SME-style postings plus robustness to scammer manipulation (LO 6).

---

## Project Structure

```text
.
├── DataSet.csv                     # EMSCAD dataset (download separately, see below)
├── app.py                          # 2-tab Streamlit MVP
├── src/
│   ├── core.py                     # Shared feature building, split, thresholds, metrics, explanation
│   ├── eda.py                      # HTML cleaning, feature engineering, duplicate removal
│   ├── train_classical.py          # Group CV, model comparison, thresholds, served model, fairness audit
│   ├── tune_logreg.py              # Tunes Logistic Regression C with group CV (train set only)
│   ├── protocol_ablation.py        # Old vs new evaluation protocol on the same model
│   ├── robustness_check.py         # Metadata-evasion test + illustrative language probe
│   └── train_distilbert.py         # Optional DistilBERT fine-tuning (GPU), same protocol
├── models/
│   ├── served_model.joblib         # Logistic Regression pipeline used by the app
│   ├── distilbert/                 # Optional, git-ignored
│   └── metadata.json               # Served model, risk thresholds, split info
├── outputs/
│   ├── data_summary.json           # Rows, duplicates removed, fraud rate, number of groups
│   ├── model_comparison.csv        # CV PR-AUC (mean ± std) + test metrics per model
│   ├── logreg_tuning.csv           # C grid search results
│   ├── protocol_ablation.csv       # How much duplicates / employer overlap inflated old scores
│   ├── tier_tradeoff.csv           # Caution-threshold options (out-of-fold)
│   ├── tier_distribution_test.csv  # Share of legit / scam postings per tier on the test set
│   ├── fairness_report.csv         # False Positive Rate by subgroup with 95% CI
│   ├── robustness_report.csv       # Evasion rate when scammers fake metadata
│   ├── language_probe.csv          # Hand-written Indonesian examples (illustrative only)
│   ├── top_logreg_features.csv     # Top global red / green flag features
│   └── confusion_matrix.png        # Served model at the High-Risk threshold
├── requirements.txt                # Runtime (app)
└── requirements-train.txt          # Training extras (seaborn, LightGBM)
```

---

## How to Run

### 1. Set Up the Environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-train.txt   # or requirements.txt to only run the app
```

### 2. Get the Dataset (required for training)
Download **Recruitment Scam / EMSCAD** from Kaggle (CC0): <https://www.kaggle.com/datasets/amruthjithrajvr/recruitment-scam> and put `DataSet.csv` in the project root. The CSV is git-ignored.

### 3. Train and Evaluate
Run from the project root, in order:

```bash
python src/eda.py                 # clean + remove duplicates -> outputs/jobs_clean.csv
python src/tune_logreg.py         # optional: reproduce the C search (~3 min)
python src/train_classical.py     # group CV, thresholds, served model, fairness (~3 min)
python src/protocol_ablation.py   # optional: old vs new protocol
python src/robustness_check.py    # metadata-evasion test + language probe
```

LightGBM is included automatically when `lightgbm` is installed (it is in `requirements-train.txt`).

#### DistilBERT (optional, GPU recommended)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build for your GPU
pip install transformers
python src/train_distilbert.py              # fine-tune + add a row to model_comparison.csv
python src/train_distilbert.py --eval-only  # rescore a saved model
```
It uses the same group split; its thresholds come from a group-aware 10% validation slice of the train set.

### 4. Launch the App
```bash
streamlit run app.py
```

---

## Evaluation Protocol

EMSCAD contains many repeated postings: **2,164 exact duplicates** (159 of them scams), and the same employer or copy-pasted scam text appears many times. With a plain random split, the model is rewarded for memorising specific companies (e.g. "aptitude staffing" appears in 61 postings, all scams). So:

1. **Exact duplicates removed** (`eda.py`).
2. **Group-aware 80/20 split**: postings are grouped by company profile, or by description when there is no profile. No group appears in both train and test.
3. **5-fold group cross-validation on the train set** to compare models and to choose each model's decision threshold from out-of-fold predictions.

`outputs/protocol_ablation.csv` shows the effect on the same Logistic Regression:

| Protocol | PR-AUC | ROC-AUC | Fraud F1 @ 0.5 |
|---|---|---|---|
| With duplicates, random split (old) | 0.950 | 0.995 | 0.860 |
| Duplicates removed, random split | 0.886 | 0.989 | 0.785 |
| Duplicates removed, group split (current) | 0.663 | 0.932 | 0.613 |

The current numbers are lower but closer to what the model will do on postings from employers it has never seen.

## Results (test set: 3,144 postings, 142 scams)

| Model | CV PR-AUC (mean ± std) | Threshold | Precision | Recall | F1 | Balanced Acc. | PR-AUC |
|---|---|---|---|---|---|---|---|
| **Logistic Regression (served)** | 0.682 ± 0.107 | 0.711 | 0.752 | 0.578 | 0.653 | 0.784 | 0.663 |
| LightGBM | 0.678 ± 0.080 | 0.172 | 0.698 | 0.585 | 0.636 | 0.786 | 0.673 |
| Random Forest | 0.624 ± 0.100 | 0.445 | 0.667 | 0.423 | 0.517 | 0.706 | 0.636 |
| Multinomial NB | 0.540 ± 0.145 | 0.046 | 0.158 | 0.662 | 0.254 | 0.747 | 0.411 |
| DistilBERT | — | 0.984 | 0.907 | 0.345 | 0.500 | 0.672 | 0.652 |

DistilBERT's thresholds come from a 10% group-aware validation slice of the train set rather than 5-fold CV. Accuracy is not used to pick models because ~95% of postings are legitimate.

### Why Logistic Regression is served
- Best cross-validated PR-AUC among the models evaluated here.
- Its per-word contributions **are** its reasoning, so the red/green flags in the app always explain the score shown. (The first version scored with LightGBM but explained with Logistic Regression, so explanations could contradict the score.)
- `C = 8` is served even though `C = 16` has a slightly higher CV mean (0.688 vs 0.682 in `outputs/logreg_tuning.csv`): the 0.006 gap is far smaller than the fold-to-fold standard deviation (~0.11), so it is CV noise. We keep the more regularized `C = 8` rather than chase it.

### Risk tiers
The score is a model score, not a calibrated probability, so tiers come from data:
- **High Risk** (score ≥ 0.711): the max-F1 threshold on out-of-fold predictions.
- **Caution** (score ≥ 0.058): the level that still catches 85% of scams out-of-fold.
- **Low Risk**: below that.

The 85% target is a trade-off (`outputs/tier_tradeoff.csv`). On the test set it means 28% of legitimate postings get "Caution" while 6% of scams end up "Low Risk". For an early-warning tool, a missed scam is judged more costly than an extra caution label.

## AI Ethics (LO 6)

**False positives on SME-style postings** (`outputs/fairness_report.csv`, High-Risk threshold):

| Subgroup (legitimate postings) | n | FPR | 95% CI |
|---|---|---|---|
| All | 3,002 | 0.9% | 0.6%–1.3% |
| No company logo | 443 | 5.9% | 4.0%–8.5% |
| SME-style proxy (short + no logo + no salary) | 31 | 6.5% | 1.8%–20.7% |

Postings without a logo are flagged about 6x more often than average. The SME-style group is too small for a precise estimate, and "SME-style" is a proxy: EMSCAD has no company-size label.

**Robustness to scammer manipulation** (`outputs/robustness_report.csv`): of 82 test-set scams flagged High Risk, adding a logo, screening questions and a generic one-line company profile moved **76%** below High Risk. Most moved to Caution; about 5% reached Low Risk. Metadata is cheap to fake, so the app warns users not to trust a Low score alone.

**Governance:** the model is an early-warning triage signal for applicants and CDC moderators, never an automated ban. The app stores nothing and calls no external API.

## Limitations

- **Language and time shift:** EMSCAD is English, mostly US, from 2012–2014. Indonesian postings and newer scam types (task scams on Telegram/WhatsApp, fake cheques) are largely unseen. `outputs/language_probe.csv` shows hand-written Indonesian examples (illustrative, not real data): an Indonesian scam is only caught through its metadata and drops to Low Risk once a logo and profile are added.
- **Memorised names:** the model still gives weight to company names seen in training (e.g. "accion", "aptitude staffing"), which do not generalise.
- **Small subgroups:** fairness estimates for SME-style postings have wide confidence intervals.

Future work: collect and label real Indonesian postings, add a multilingual model (e.g. IndoBERT), and calibrate scores.

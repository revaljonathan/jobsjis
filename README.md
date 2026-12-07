# Fake Job Posting Detection & Scam Early Warning System

AI-powered MVP for detecting fraudulent job postings (trained on **EMSCAD**, 17,880 postings) with word/phrase explainability, metadata impact analysis, 5-model imbalanced-data evaluation (LO 5), and SME false-positive bias auditing (LO 6).

---

## Project Structure

```text
.
├── DataSet.csv                         # EMSCAD dataset (17,880 rows, 18 columns; download separately, see below)
├── src/
│   ├── eda.py                          # HTML cleaning, boolean mapping, feature engineering
│   ├── train_classical.py              # Train & evaluate 4 TF-IDF + Metadata models
│   └── train_distilbert.py             # Fine-tune DistilBERT on GPU & update evaluation
├── models/
│   ├── best_classical.joblib           # Best TF-IDF + Metadata pipeline
│   ├── explainer_logreg.joblib         # Logistic Regression explainer for red/green flag n-grams
│   ├── distilbert/                     # Fine-tuned DistilBERT model & tokenizer
│   └── metadata.json                   # Active best model & feature metadata
├── outputs/
│   ├── jobs_clean.csv                  # Cleaned dataset
│   ├── model_comparison.csv            # 5-model metrics (Precision, Recall, F1, Accuracy, Balanced Accuracy, PR-AUC, ROC-AUC)
│   ├── fairness_report.csv             # SME False Positive Rate bias audit
│   ├── top_logreg_features.csv         # Top global red-flag & green-flag features (Logistic Regression)
│   └── confusion_matrix.png            # Best model confusion matrix
├── tests/
│   └── test_evaluate_predictions.py    # Metric unit tests (python -m unittest)
├── app.py                              # 2-tab Streamlit MVP dashboard
├── requirements.txt                    # runtime (app + classical inference)
└── requirements-train.txt              # classical training extras
```

---

## How to Run

### 1. Set Up the Environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**
```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

Then pick **one** dependency set:

```bash
pip install -r requirements.txt        # run the app only
# or
pip install -r requirements-train.txt  # app + classical model training
```

> `requirements.txt` is intentionally lightweight and excludes PyTorch, Transformers, and other training-only packages, so CPU-only laptops never download multi-GB CUDA wheels. DistilBERT dependencies are installed separately (see Step 3). If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once (or use Command Prompt). All other commands in this guide are identical on Windows.

### 2. Get the Dataset (required for training)
The 57 MB dataset is **not committed to this repo** (it is listed in `.gitignore`). Download the **Recruitment Scam / EMSCAD** dataset from Kaggle:

- Web: <https://www.kaggle.com/datasets/amruthjithrajvr/recruitment-scam> (CC0: Public Domain)
- CLI (requires `pip install kaggle` and a Kaggle API token): `kaggle datasets download -d amruthjithrajvr/recruitment-scam -p . --unzip`

Place the resulting `DataSet.csv` in the project root, next to `app.py`. The download link is also stored in `dataset_source.txt`.

### 3. (Optional) Train Your Own Models
If you only want to run the app, skip this step, the smaller trained classical models and evaluation reports are already committed. To retrain the classical models, install the training dependencies once:

```bash
pip install -r requirements-train.txt
```

Then run these from the project root in order:

```bash
python src/eda.py              # clean DataSet.csv -> outputs/jobs_clean.csv
python src/train_classical.py  # train TF-IDF + metadata models -> models/, outputs/
```

#### DistilBERT (optional, GPU recommended)
DistilBERT is deliberately not in either requirements file, because the correct PyTorch wheel depends on the machine's hardware. Install it only if you want to fine-tune or run DistilBERT:

```bash
# CPU-only (no multi-GB CUDA download)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
```

For an NVIDIA GPU, use the exact install command for your CUDA version from <https://pytorch.org/get-started/locally/> (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu126`), then `pip install transformers`. Finally, run:

```bash
python src/train_distilbert.py           # fine-tune DistilBERT and update the comparison table
python src/train_distilbert.py --eval-only  # rescore the saved model without retraining
```

`train_distilbert.py` downloads `distilbert-base-uncased`, needs an NVIDIA GPU with CUDA to be practical (on Windows or Linux), and takes much longer than the classical models. Its output directory (`models/distilbert/`, ~260 MB) is git-ignored; when it is absent the app falls back to the best classical model.

### 4. Launch Streamlit MVP
```bash
streamlit run app.py
```
Open the URL printed in your terminal (default: `http://localhost:8501`).

### 5. MVP Features
1. **Tab 1, Job Posting Detection & Explainability:** Paste job text or load presets (*Normal Job*, *Scam Job*, *Short SME Job*), toggle metadata flags, view Fraud Probability & Risk Tier (*Low Risk / Caution / High Risk*), inspect Red/Green Flag phrases and Metadata Influence, and review the Applicant Safety Checklist.
2. **Tab 2, Model Performance & AI Ethics (LO 5 & LO 6):** Compare 5 algorithms (Logistic Regression, Multinomial NB, Random Forest, LightGBM, DistilBERT GPU) on Precision, Recall, F1, Accuracy, Balanced Accuracy, PR-AUC, and ROC-AUC, inspect the Confusion Matrix, and review the SME False Positive Bias Audit and Human-in-the-Loop governance policy. Accuracy is inflated by the ~95% legitimate class, so Balanced Accuracy is the honest overall summary.

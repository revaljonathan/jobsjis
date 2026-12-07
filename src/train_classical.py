"""Train and evaluate 4 TF-IDF + Metadata models for Fake Job Posting Detection."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_COLS = [
    "telecommuting",
    "has_company_logo",
    "has_salary",
    "has_questions",
    "has_company_profile",
    "is_short_posting",
]
CAT_COLS = ["employment_type", "required_experience", "required_education", "industry", "function"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    max_features=15000,
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                ),
                "combined_text",
            ),
            ("num", MinMaxScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ],
        sparse_threshold=0.3,
    )


def evaluate_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Model": name,
        "Fraud_Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Fraud_Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "Fraud_F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def compute_sme_fairness_audit(df_test: pd.DataFrame, y_prob: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """Audit False Positive Rate on genuine SME-style postings (LO 6)."""
    y_true = df_test["fraudulent"].values
    y_pred = (y_prob >= threshold).astype(int)

    subgroups = {
        "All Legitimate Postings": (y_true == 0),
        "Short Postings (<500 chars)": (y_true == 0) & (df_test["is_short_posting"].values == 1),
        "No Company Logo": (y_true == 0) & (df_test["has_company_logo"].values == 0),
        "No Salary Listed": (y_true == 0) & (df_test["has_salary"].values == 0),
        "Typical SME (Short + No Logo + No Salary)": (
            (y_true == 0)
            & (df_test["is_short_posting"].values == 1)
            & (df_test["has_company_logo"].values == 0)
            & (df_test["has_salary"].values == 0)
        ),
    }

    rows = []
    for label, mask in subgroups.items():
        total_legit = int(mask.sum())
        false_positives = int((y_pred[mask] == 1).sum()) if total_legit > 0 else 0
        fpr = round(false_positives / total_legit, 4) if total_legit > 0 else 0.0
        rows.append(
            {
                "Subgroup": label,
                "Legitimate_Count": total_legit,
                "False_Positives": false_positives,
                "False_Positive_Rate": fpr,
            }
        )
    return pd.DataFrame(rows)


def save_confusion_matrix(y_true: np.ndarray, y_prob: np.ndarray, model_name: str, out_path: Path) -> None:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate (0)", "Fraudulent (1)"],
        yticklabels=["Legitimate (0)", "Fraudulent (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(OUTPUTS_DIR / "jobs_clean.csv").fillna("")
    for col in NUM_COLS + ["fraudulent"]:
        df[col] = df[col].astype(int)
    for col in CAT_COLS:
        df[col] = df[col].astype(str)

    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["fraudulent"], random_state=42
    )
    y_train = train_df["fraudulent"].values
    y_test = test_df["fraudulent"].values

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", C=2.0, random_state=42
        ),
        "Multinomial NB": MultinomialNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.08,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        ),
    }

    results = []
    fitted_pipes = {}
    test_probs = {}

    for name, clf in models.items():
        print(f"Training {name}...")
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
        pipe.fit(train_df, y_train)
        prob = pipe.predict_proba(test_df)[:, 1]
        metrics = evaluate_predictions(name, y_test, prob)
        print(f"  -> {metrics}")
        results.append(metrics)
        fitted_pipes[name] = pipe
        test_probs[name] = prob

    comp_df = pd.DataFrame(results).sort_values("Fraud_F1", ascending=False).reset_index(drop=True)
    comp_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    best_name = comp_df.iloc[0]["Model"]
    best_pipe = fitted_pipes[best_name]
    joblib.dump(best_pipe, MODELS_DIR / "best_classical.joblib")
    joblib.dump(fitted_pipes["Logistic Regression"], MODELS_DIR / "explainer_logreg.joblib")
    print(f"Best classical model: {best_name}")

    # Extract global top red-flag and green-flag features from Logistic Regression
    lr_pipe = fitted_pipes["Logistic Regression"]
    pre = lr_pipe.named_steps["preprocessor"]
    lr_clf = lr_pipe.named_steps["classifier"]
    feat_names = pre.get_feature_names_out()
    coefs = lr_clf.coef_[0]
    feat_df = pd.DataFrame({"Feature": feat_names, "Weight": coefs})
    feat_df["Clean_Feature"] = (
        feat_df["Feature"]
        .str.replace("text__", "", regex=False)
        .str.replace("num__", "meta: ", regex=False)
        .str.replace("cat__", "cat: ", regex=False)
    )
    top_red = feat_df.sort_values("Weight", ascending=False).head(20).assign(Direction="Red Flag (Scam)")
    top_green = feat_df.sort_values("Weight", ascending=True).head(20).assign(Direction="Green Flag (Legit)")
    pd.concat([top_red, top_green], ignore_index=True)[
        ["Clean_Feature", "Weight", "Direction"]
    ].to_csv(OUTPUTS_DIR / "top_logreg_features.csv", index=False)

    # Save initial confusion matrix & SME fairness report (may be updated by DistilBERT)
    save_confusion_matrix(y_test, test_probs[best_name], best_name, OUTPUTS_DIR / "confusion_matrix.png")
    fairness_df = compute_sme_fairness_audit(test_df, test_probs[best_name])
    fairness_df.to_csv(OUTPUTS_DIR / "fairness_report.csv", index=False)

    metadata = {
        "best_model": best_name,
        "best_classical_model": best_name,
        "distilbert_available": False,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "test_size": int(len(test_df)),
        "fraud_rate": round(float(df["fraudulent"].mean()), 4),
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Saved classical models, comparison, and fairness audit.")


if __name__ == "__main__":
    main()

import hashlib
import math
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_STATE = 42
CAUTION_RECALL = 0.85
TEXT_FIELDS = ["title", "company_profile", "description", "requirements"]
META_FLAGS = ["telecommuting", "has_company_logo", "has_salary", "has_questions"]
NUM_COLS = META_FLAGS + ["has_company_profile", "is_short_posting"]
SHORT_POSTING_CHARS = 500

CAT_COLS = ["employment_type", "required_experience", "required_education"]

CAT_OPTIONS = {
    "employment_type": ["Unknown", "Full-time", "Part-time", "Contract", "Temporary", "Other"],
    "required_experience": [
        "Unknown",
        "Internship",
        "Entry level",
        "Associate",
        "Mid-Senior level",
        "Director",
        "Executive",
        "Not Applicable",
    ],
    "required_education": [
        "Unknown",
        "Unspecified",
        "Some High School Coursework",
        "High School or equivalent",
        "Vocational",
        "Certification",
        "Some College Coursework Completed",
        "Associate Degree",
        "Bachelor's Degree",
        "Master's Degree",
        "Doctorate",
        "Professional",
    ],
}

_WS_RE = re.compile(r"\s+")


def normalize_text(val) -> str:
    """Lowercase and collapse whitespace; used for duplicate detection and grouping."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return _WS_RE.sub(" ", str(val)).strip().lower()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived model features. Used by BOTH training and the app."""
    df = df.copy()
    for col in TEXT_FIELDS:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()
    for col in META_FLAGS:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in CAT_COLS:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    df["has_company_profile"] = (df["company_profile"].str.len() > 0).astype(int)
    df["combined_text"] = (
        df["title"] + " \n " + df["company_profile"] + " \n " + df["description"] + " \n " + df["requirements"]
    ).str.strip()
    df["is_short_posting"] = (df["combined_text"].str.len() < SHORT_POSTING_CHARS).astype(int)
    return df


def format_job_input(df: pd.DataFrame) -> list[str]:
    """DistilBERT input: metadata flags + job text in one sequence (training and app share this)."""
    texts = []
    for row in df.itertuples(index=False):
        meta = (
            f"[LOGO={row.has_company_logo} WFH={row.telecommuting} "
            f"SALARY={row.has_salary} QUESTIONS={row.has_questions}]"
        )
        body = (
            f"Title: {row.title} | Company: {row.company_profile} | "
            f"Description: {row.description} | Requirements: {row.requirements}"
        )
        texts.append(f"{meta} {body}")
    return texts


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove postings whose normalised combined text is identical (keeps the first)."""
    key = df["combined_text"].map(normalize_text)
    mask = key.duplicated(keep="first")
    return df.loc[~mask].reset_index(drop=True), int(mask.sum())


def make_groups(df: pd.DataFrame) -> np.ndarray:
    """Group postings so near-identical ones never sit on both sides of a split.

    Postings with a company profile are grouped by that profile (same employer).
    Postings without one (where most scams are) are grouped by their description,
    so the same scam copy-pasted under different titles stays together.
    """
    profile = df["company_profile"].map(normalize_text)
    desc = df["description"].map(normalize_text)
    key = np.where(profile != "", "P:" + profile, "D:" + desc)
    return np.array([hashlib.md5(k.encode("utf-8")).hexdigest() for k in key])


def group_train_test_split(df: pd.DataFrame, n_splits: int = 5, random_state: int = RANDOM_STATE):
    """Stratified, group-aware ~80/20 split. Returns (train_df, test_df)."""
    groups = make_groups(df)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(df, df["fraudulent"].values, groups))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def evaluate_predictions(name: str, y_true, y_prob, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Model": name,
        "Threshold": round(float(threshold), 4),
        "Fraud_Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Fraud_Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "Fraud_F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Balanced_Accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def threshold_max_f1(y_true, y_prob) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def threshold_for_recall(y_true, y_prob, target_recall: float) -> float:
    _, recall, thresholds = precision_recall_curve(y_true, y_prob)
    ok = np.where(recall[:-1] >= target_recall)[0]
    if len(ok) == 0:
        return float(thresholds[0])
    return float(thresholds[ok[-1]])


def choose_risk_thresholds(y_true, y_prob, caution_recall: float = CAUTION_RECALL) -> dict:
    high = threshold_max_f1(y_true, y_prob)
    caution = min(threshold_for_recall(y_true, y_prob, caution_recall), high)
    return {"caution": round(caution, 4), "high": round(high, 4), "caution_target_recall": caution_recall}


def get_risk_tier(score: float, thresholds: dict) -> str:
    if score >= thresholds["high"]:
        return "High Risk"
    if score >= thresholds["caution"]:
        return "Caution"
    return "Low Risk"


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (stable for small n)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sme_fairness_audit(df_test: pd.DataFrame, y_prob, threshold: float) -> pd.DataFrame:
    y_true = df_test["fraudulent"].values
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    legit = y_true == 0
    short = df_test["is_short_posting"].values == 1
    no_logo = df_test["has_company_logo"].values == 0
    no_salary = df_test["has_salary"].values == 0
    subgroups = {
        "All Legitimate Postings": legit,
        "Short Postings (<500 chars)": legit & short,
        "No Company Logo": legit & no_logo,
        "No Salary Listed": legit & no_salary,
        "SME-style proxy (Short + No Logo + No Salary)": legit & short & no_logo & no_salary,
    }
    rows = []
    for label, mask in subgroups.items():
        n = int(mask.sum())
        fp = int((y_pred[mask] == 1).sum()) if n else 0
        lo, hi = wilson_interval(fp, n)
        rows.append(
            {
                "Subgroup": label,
                "Legitimate_Count": n,
                "False_Positives": fp,
                "False_Positive_Rate": round(fp / n, 4) if n else 0.0,
                "FPR_95CI_Low": round(lo, 4),
                "FPR_95CI_High": round(hi, 4),
            }
        )
    return pd.DataFrame(rows)


def explain_linear_text(pipe, df_row: pd.DataFrame, min_abs: float = 0.05, top_k: int = 8):
    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    tfidf = pre.named_transformers_["text"]
    vec = tfidf.transform(df_row["combined_text"]).toarray()[0]
    vocab = tfidf.get_feature_names_out()
    coefs = clf.coef_[0][: len(vocab)]
    idx = np.where(vec > 0)[0]
    if len(idx) == 0:
        empty = pd.DataFrame(columns=["Phrase", "Contribution"])
        return empty, empty
    flags = pd.DataFrame({"Phrase": vocab[idx], "Contribution": vec[idx] * coefs[idx]})
    red = flags[flags["Contribution"] >= min_abs].sort_values("Contribution", ascending=False).head(top_k)
    green = flags[flags["Contribution"] <= -min_abs].sort_values("Contribution").head(top_k)
    return red.reset_index(drop=True), green.reset_index(drop=True)

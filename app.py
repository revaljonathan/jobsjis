import hmac
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.core import (  # noqa: E402
    CAT_COLS,
    CAT_OPTIONS,
    CAUTION_RECALL,
    build_features,
    explain_linear_text,
    format_job_input,
    get_risk_tier,
)

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DISTILBERT_LABEL = "DistilBERT"
TIER_ICONS = {"High Risk": "🔴", "Caution": "🟠", "Low Risk": "🟢"}
CAT_LABELS = {
    "employment_type": "Employment type",
    "required_experience": "Required experience",
    "required_education": "Required education",
}

st.set_page_config(page_title="Fake Job Posting Detection & Scam Early Warning", layout="wide")

PRESETS = {
    "Normal Job": {
        "title": "Junior Data Analyst",
        "company_profile": (
            "PT Nusantara Analytics is a mid-sized fintech and retail analytics firm "
            "headquartered in Jakarta with 120 employees, serving banking and e-commerce clients."
        ),
        "description": (
            "We are looking for a Junior Data Analyst to join our Business Intelligence team. "
            "You will build SQL queries, maintain weekly Looker/Tableau dashboards, and collaborate "
            "with product managers to track customer retention metrics."
        ),
        "requirements": (
            "Bachelor's degree in Statistics, Computer Science, or related field. "
            "1+ year experience with SQL and Python (pandas). Strong communication skills."
        ),
        "has_company_logo": True,
        "telecommuting": False,
        "has_salary": True,
        "has_questions": True,
        "employment_type": "Full-time",
        "required_experience": "Entry level",
        "required_education": "Bachelor's Degree",
    },
    "Scam Job": {
        "title": "Urgent!! Data Entry Clerk - Earn $3,500/Week Working From Home",
        "company_profile": "",
        "description": (
            "Immediate start! No experience needed! Work from home 1-2 hours a day doing simple "
            "copy-paste data entry and earn $800-$3,500 weekly guaranteed! Send your full name, "
            "ID card photo, and bank account details to our HR recruiter on Telegram or Gmail "
            "to receive your starter equipment check and pay a small $45 refundable admin fee."
        ),
        "requirements": "Must have smartphone or laptop, internet connection, and bank account. Start today!",
        "has_company_logo": False,
        "telecommuting": True,
        "has_salary": True,
        "has_questions": False,
        "employment_type": "Part-time",
        "required_experience": "Unknown",
        "required_education": "Unknown",
    },
    "Short SME Job": {
        "title": "Admin & Social Media Staff",
        "company_profile": "Kopi Lokal Roastery - specialty coffee shop & online store in Bandung.",
        "description": (
            "Looking for a friendly admin & social media staff to manage daily Shopee/Tokopedia "
            "orders, reply to customer chats, and post Instagram Reels 3x a week."
        ),
        "requirements": "SMA/SMK or D3, familiar with Instagram & Excel, honest and willing to learn.",
        "has_company_logo": False,
        "telecommuting": False,
        "has_salary": False,
        "has_questions": False,
        "employment_type": "Full-time",
        "required_experience": "Entry level",
        "required_education": "High School or equivalent",
    },
}
INPUT_KEYS = list(PRESETS["Normal Job"].keys())


@st.cache_resource
def load_artifacts():
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    served = joblib.load(MODELS_DIR / "served_model.joblib")

    distilbert_bundle = None
    distilbert_dir = MODELS_DIR / "distilbert"
    if metadata.get("distilbert_available") and distilbert_dir.exists():
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            pass
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained(distilbert_dir)
            model = AutoModelForSequenceClassification.from_pretrained(distilbert_dir).to(device)
            model.eval()
            distilbert_bundle = (model, tokenizer, device)
    return metadata, served, distilbert_bundle


def predict_scores(df: pd.DataFrame, served, distilbert_bundle, model_name: str) -> np.ndarray:
    if model_name != DISTILBERT_LABEL or distilbert_bundle is None:
        return served.predict_proba(df)[:, 1]

    import torch

    model, tokenizer, device = distilbert_bundle
    texts = format_job_input(df)
    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tokenizer(
                texts[i : i + 32], truncation=True, padding=True, max_length=256, return_tensors="pt"
            ).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(**enc).logits
            scores.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(scores)


def compute_metadata_influence(base_row: dict, base_score: float, served, distilbert_bundle, model_name: str):
    """How much flipping each metadata toggle (one at a time) changes the risk score."""
    toggles = [
        ("has_company_logo", "Has Company Logo"),
        ("telecommuting", "WFH / Remote"),
        ("has_salary", "Salary Listed"),
        ("has_questions", "Screening Questions"),
    ]
    rows = []
    for col, label in toggles:
        flipped = dict(base_row)
        flipped[col] = 1 - int(base_row[col])
        flipped_score = float(predict_scores(build_features(pd.DataFrame([flipped])), served, distilbert_bundle, model_name)[0])
        rows.append(
            {
                "Metadata": label,
                "Current Value": "Yes (1)" if int(base_row[col]) == 1 else "No (0)",
                "Risk Impact (pts)": round((base_score - flipped_score) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def apply_preset(preset_name: str) -> None:
    for key, value in PRESETS[preset_name].items():
        st.session_state[key] = value


SENSITIVE_SESSION_KEYS = ("authenticated", "has_run_once", *INPUT_KEYS)


class AuthRateLimiter:
    """In-memory cooldown limiter for failed password attempts (one per client)."""

    def __init__(self, max_attempts: int = 5, lockout_seconds: float = 60.0):
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._failures = 0
        self._locked_until = 0.0
        self._lock = threading.Lock()

    def _clear_expired_lockout(self, now: float) -> None:
        if self._locked_until > 0.0 and now >= self._locked_until:
            self._failures = 0
            self._locked_until = 0.0

    def remaining_lockout_seconds(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        with self._lock:
            self._clear_expired_lockout(current)
            return max(0.0, self._locked_until - current)

    def record_failure(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        with self._lock:
            self._clear_expired_lockout(current)
            self._failures += 1
            if self._failures >= self.max_attempts:
                self._locked_until = current + self.lockout_seconds
            return max(0.0, self._locked_until - current)

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._locked_until = 0.0


@st.cache_resource
def _limiter_registry() -> tuple[dict, threading.Lock]:
    return {}, threading.Lock()


def get_auth_rate_limiter() -> AuthRateLimiter:
    """One limiter per client IP, so one person's wrong guesses don't lock out everyone.

    Falls back to a shared limiter on Streamlit versions without st.context.ip_address.
    """
    try:
        client_key = st.context.ip_address or "shared"
    except AttributeError:
        client_key = "shared"
    registry, lock = _limiter_registry()
    with lock:
        return registry.setdefault(client_key, AuthRateLimiter())


def verify_password(entered: str, expected: str) -> bool:
    """Constant-time comparison for app password verification."""
    if not entered or not expected:
        return False
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))


def get_configured_password() -> str | None:
    """Read the app password from APP_PASSWORD env var or .streamlit/secrets.toml."""
    env_pw = os.environ.get("APP_PASSWORD")
    if env_pw:
        return env_pw
    try:
        secret_pw = st.secrets.get("app_password")
    except (FileNotFoundError, KeyError, st.errors.StreamlitSecretNotFoundError):
        return None
    return str(secret_pw) if secret_pw else None


def logout_user() -> None:
    for key in SENSITIVE_SESSION_KEYS:
        st.session_state.pop(key, None)


def require_authentication() -> None:
    """Optional password gate, active only when a password is configured."""
    configured_pw = get_configured_password()
    if not configured_pw or st.session_state.get("authenticated", False):
        return

    st.title("Authentication Required")
    limiter = get_auth_rate_limiter()
    remaining = limiter.remaining_lockout_seconds()
    if remaining > 0:
        st.error(f"Too many failed attempts. Please wait {math.ceil(remaining)}s and try again.")
        st.stop()

    with st.form("login_form"):
        entered_pw = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Unlock", type="primary")

    if submitted:
        if verify_password(entered_pw, configured_pw):
            limiter.record_success()
            st.session_state["authenticated"] = True
            st.session_state.pop("login_password", None)
            st.rerun()
        else:
            lockout = limiter.record_failure()
            st.error(f"Incorrect password. Locked out for {math.ceil(lockout)}s." if lockout > 0 else "Incorrect password.")
    st.stop()


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def render_detection_tab(metadata, served, distilbert_bundle, model_name: str, thresholds: dict) -> None:
    st.subheader("Load Example Preset or Paste Job Posting")
    pcol1, pcol2, pcol3, _ = st.columns([1, 1, 1, 3])
    if pcol1.button("🟢 Normal Job", width="stretch"):
        apply_preset("Normal Job")
    if pcol2.button("🔴 Scam Job", width="stretch"):
        apply_preset("Scam Job")
    if pcol3.button("Short SME Job", width="stretch"):
        apply_preset("Short SME Job")
    if "title" not in st.session_state:
        apply_preset("Normal Job")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.text_input("Job Title", key="title")
        st.text_area("Company Profile", key="company_profile", height=90)
        st.text_area("Job Description", key="description", height=130)
        st.text_area("Requirements", key="requirements", height=90)
    with col_right:
        st.markdown("**Posting Metadata**")
        st.checkbox("Has company logo?", key="has_company_logo")
        st.checkbox("WFH / Remote (telecommuting)?", key="telecommuting")
        st.checkbox("Salary listed?", key="has_salary")
        st.checkbox("Screening questions included?", key="has_questions")
        for col in CAT_COLS:
            st.selectbox(CAT_LABELS[col], CAT_OPTIONS[col], key=col)
        st.caption("Leave a field on *Unknown* if the posting doesn't say.")
        analyze_btn = st.button("Analyze Job Posting", type="primary", width="stretch")

    if not (analyze_btn or st.session_state.get("has_run_once", False)):
        return
    st.session_state["has_run_once"] = True

    row = {key: st.session_state[key] for key in INPUT_KEYS}
    for flag in ["has_company_logo", "telecommuting", "has_salary", "has_questions"]:
        row[flag] = int(row[flag])
    input_df = build_features(pd.DataFrame([row]))
    score = float(predict_scores(input_df, served, distilbert_bundle, model_name)[0])
    tier = get_risk_tier(score, thresholds)

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Risk Score", f"{score * 100:.1f} / 100")
    m2.metric("Risk Tier", f"{TIER_ICONS[tier]} {tier}")
    m3.metric("Text Length", f"{len(input_df['combined_text'].iloc[0])} chars")
    st.caption(
        "The risk score is a model score, not a calibrated probability. Tiers come from thresholds "
        "chosen on cross-validation data (see Tab 2)."
    )

    if tier == "High Risk":
        st.error("**High Risk:** Strong scam indicators detected. Verify carefully before applying.")
    elif tier == "Caution":
        st.warning("**Caution:** Some risk signals or missing company details (common in both scams and small SMEs).")
    else:
        st.success(
            "**Low Risk:** No strong scam signals detected, but this is not a guarantee. "
            "Always verify the company and recruiter before applying."
        )

    red_flags, green_flags = explain_linear_text(served, input_df)
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.markdown("#### Red Flag Words & Phrases")
        if red_flags.empty:
            st.caption("No strong red-flag words or phrases in the text.")
        else:
            st.dataframe(red_flags.round(4), width="stretch", hide_index=True)
    with exp_col2:
        st.markdown("#### Green Flag Words & Phrases")
        if green_flags.empty:
            st.caption("No strong green-flag words or phrases in the text.")
        else:
            st.dataframe(green_flags.round(4), width="stretch", hide_index=True)
    if model_name == DISTILBERT_LABEL:
        st.warning(
            "These phrases come from the Logistic Regression model, **not** from DistilBERT, "
            "so they may not match the DistilBERT score above."
        )
    else:
        st.caption(
            "Contribution = word weight in the served Logistic Regression model x how strongly the word "
            "appears in this posting. These are the model's actual text reasons for the score."
        )

    st.markdown("#### Metadata Influence on Risk Score")
    st.dataframe(
        compute_metadata_influence(row, score, served, distilbert_bundle, model_name), width="stretch", hide_index=True
    )
    st.caption("Positive points mean the current setting raises the risk score compared with its opposite.")

    st.markdown("#### Applicant Safety & Verification Checklist")
    st.markdown(
        "- **Verify HR Email & Domain:** Official recruiters rarely use free `@gmail.com` / `@yahoo.com` or Telegram-only interviews.\n"
        "- **Never Pay Upfront Fees:** Legitimate employers never ask for admin, training, uniform, or refundable equipment fees.\n"
        "- **Protect Sensitive IDs:** Do **not** send photos of your **KTP / ID card, KK (Family Card), or bank PIN/OTP** before an official signed contract.\n"
        "- **Cross-Check Company Presence:** Search the company's official website, LinkedIn page, and physical office address (especially for short SME postings without a logo)."
    )


def render_performance_tab(metadata) -> None:
    st.subheader("LO 5: Model Performance (Imbalanced Fraud Detection)")
    st.markdown(
        f"Exact duplicates removed, then a **group-aware split** (no employer or copy-pasted scam appears in both "
        f"train and test). Models compared by **{metadata.get('cv_folds', 5)}-fold group cross-validation** on the "
        f"train set; each model's threshold is picked out-of-fold; the test set "
        f"({metadata.get('test_size')} postings, {metadata.get('test_fraud')} scams) is used once."
    )
    comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    st.dataframe(comp_df, width="stretch", hide_index=True)
    st.caption(
        "Accuracy is inflated by the ~95% legitimate class, so compare PR-AUC, Fraud Recall and Fraud F1. "
        "The app serves Logistic Regression so its explanations are the model's real reasoning."
    )

    ablation = read_csv_if_exists(OUTPUTS_DIR / "protocol_ablation.csv")
    if ablation is not None:
        st.markdown("#### Why the numbers are lower than a naive random split")
        st.dataframe(ablation, width="stretch", hide_index=True)
        st.caption(
            "Same Logistic Regression, different evaluation protocols. Duplicates and repeated employers "
            "let a random split reward memorisation of specific companies."
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Confusion Matrix (Served Model, High-Risk Threshold)")
        cm_path = OUTPUTS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
    with c2:
        st.markdown("#### Top Global Red & Green Flag Features")
        st.dataframe(pd.read_csv(OUTPUTS_DIR / "top_logreg_features.csv"), width="stretch", hide_index=True, height=340)

    st.divider()
    st.subheader("LO 6: AI Ethics, SME False Positive Audit, Robustness & Governance")
    fairness_df = pd.read_csv(OUTPUTS_DIR / "fairness_report.csv")
    fcol1, fcol2 = st.columns([1.2, 1])
    with fcol1:
        st.markdown("**False Positive Rate on legitimate postings, with 95% confidence interval**")
        st.dataframe(fairness_df, width="stretch", hide_index=True)
        st.caption(
            "\"SME-style\" is a proxy (short + no logo + no salary): EMSCAD has no real company-size label. "
            "Small subgroups give wide intervals, so read the CI, not just the point estimate."
        )
    with fcol2:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        fpr = fairness_df["False_Positive_Rate"] * 100
        err = np.vstack(
            [fpr - fairness_df["FPR_95CI_Low"] * 100, fairness_df["FPR_95CI_High"] * 100 - fpr]
        ).clip(min=0)
        ax.barh(fairness_df["Subgroup"], fpr, xerr=err, color="#f8b17f", ecolor="#d3dae6", capsize=3)
        ax.set_xlabel("False Positive Rate (%) with 95% CI", color="#b2bbca")
        ax.set_title("False Positive Rate by Subgroup", color="#d3dae6")
        ax.tick_params(colors="#b2bbca")
        for spine in ax.spines.values():
            spine.set_color("#414650")
        ax.invert_yaxis()
        fig.tight_layout()
        st.pyplot(fig, width="stretch")

    robustness = read_csv_if_exists(OUTPUTS_DIR / "robustness_report.csv")
    if robustness is not None:
        st.markdown("#### Robustness: can a scammer evade the model by faking metadata?")
        st.dataframe(robustness, width="stretch", hide_index=True)
        st.caption(
            "Real test-set scams flagged High Risk, re-scored after a cheap edit (adding a logo, screening "
            "questions, and/or a generic company profile). Evasion rate = share that drops below High Risk."
        )

    st.info(
        "**Known limitations:** trained on English US postings from 2012-2014 (EMSCAD). Indonesian-language "
        "postings and newer scam types (task scams on Telegram/WhatsApp, fake cheque scams) are largely outside "
        "what the model has seen. Metadata such as a logo is easy for scammers to fake.\n\n"
        "**Human-in-the-Loop & Fairness Policy:** genuine SMEs and startups often post short descriptions without "
        "a logo or salary, which raises false-positive risk. This AI is an **early-warning triage signal** for "
        "applicants and CDC moderators, **never** an automated ban.\n\n"
        "**Input Privacy:** the app stores nothing and calls no external API; pasted text is processed only "
        "by the server running this app (your own machine when run locally)."
    )


def main():
    require_authentication()

    st.title("Fake Job Posting Detection & Scam Early Warning")
    st.caption(
        "AI-powered job scam screening for job seekers and campus Career Development Centers (CDCs), "
        "trained on EMSCAD (17,880 postings, 15,716 after removing duplicates)."
    )

    metadata, served, distilbert_bundle = load_artifacts()
    served_name = metadata.get("served_model", "Logistic Regression")
    model_options = [served_name] + ([DISTILBERT_LABEL] if distilbert_bundle is not None else [])
    model_name = st.sidebar.selectbox("Active Inference Model", model_options)
    all_thresholds = metadata["risk_thresholds"]
    thresholds = all_thresholds.get(model_name, all_thresholds[served_name])

    st.sidebar.info(
        "**Risk Tiers** (risk score):\n"
        f"- 🟢 **Low Risk:** < {thresholds['caution'] * 100:.1f}\n"
        f"- 🟠 **Caution:** {thresholds['caution'] * 100:.1f} - {thresholds['high'] * 100:.1f}\n"
        f"- 🔴 **High Risk:** ≥ {thresholds['high'] * 100:.1f}\n\n"
        f"High Risk = best precision/recall balance (max F1) on cross-validation. "
        f"Caution = level that still catches {thresholds.get('caution_target_recall', CAUTION_RECALL):.0%} of scams."
    )
    if st.session_state.get("authenticated", False):
        st.sidebar.divider()
        if st.sidebar.button("Log out", width="stretch"):
            logout_user()
            st.rerun()

    tab1, tab2 = st.tabs(["Tab 1: Job Posting Detection & Explainability", "Tab 2: Model Performance & AI Ethics"])
    with tab1:
        render_detection_tab(metadata, served, distilbert_bundle, model_name, thresholds)
    with tab2:
        render_performance_tab(metadata)


if __name__ == "__main__":
    main()

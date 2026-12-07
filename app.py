import hmac
import json
import math
import os
import threading
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Fake Job Posting Detection & Scam Early Warning",
    layout="wide",
)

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
    },
}


@st.cache_resource
def load_artifacts():
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    best_classical = joblib.load(MODELS_DIR / "best_classical.joblib")
    explainer_logreg = joblib.load(MODELS_DIR / "explainer_logreg.joblib")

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

    return metadata, best_classical, explainer_logreg, distilbert_bundle


def prepare_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in ["title", "company_profile", "description", "requirements"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    for col in ["telecommuting", "has_company_logo", "has_salary", "has_questions"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].astype(int)

    for col in ["employment_type", "required_experience", "required_education", "industry", "function"]:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str)

    df["has_company_profile"] = (df["company_profile"].str.strip().str.len() > 0).astype(int)
    df["combined_text"] = (
        df["title"]
        + " \n "
        + df["company_profile"]
        + " \n "
        + df["description"]
        + " \n "
        + df["requirements"]
    ).str.strip()
    df["is_short_posting"] = (df["combined_text"].str.len() < 500).astype(int)
    return df


def predict_fraud_probs(
    df: pd.DataFrame, metadata, best_classical, distilbert_bundle, selected_model: str | None = None
) -> np.ndarray:
    target_model = selected_model or metadata.get("best_model", "")
    use_distilbert = (
        target_model == "DistilBERT (GPU)" and distilbert_bundle is not None
    )
    if not use_distilbert:
        return best_classical.predict_proba(df)[:, 1]

    import torch

    model, tokenizer, device = distilbert_bundle
    texts = [
        (
            f"[LOGO={r.has_company_logo} WFH={r.telecommuting} "
            f"SALARY={r.has_salary} QUESTIONS={r.has_questions}] "
            f"Title: {r.title} | Company: {r.company_profile} | "
            f"Description: {r.description} | Requirements: {r.requirements}"
        )
        for r in df.itertuples(index=False)
    ]
    probs = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(**enc).logits
                batch_p = torch.softmax(logits, dim=-1)[:, 1]
            probs.append(batch_p.cpu().numpy())
    return np.concatenate(probs)


def get_risk_tier(prob: float) -> tuple[str, str]:
    if prob >= 0.60:
        return "High Risk", "🔴"
    if prob >= 0.30:
        return "Caution", "🟠"
    return "Low Risk", "🟢"


def explain_text_flags(df_row: pd.DataFrame, explainer_logreg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top Red Flag and Green Flag words/phrases present in the posting."""
    pre = explainer_logreg.named_steps["preprocessor"]
    clf = explainer_logreg.named_steps["classifier"]
    tfidf = pre.named_transformers_["text"]
    tfidf_vec = tfidf.transform(df_row["combined_text"]).toarray()[0]
    vocab_names = tfidf.get_feature_names_out()
    text_coefs = clf.coef_[0][: len(vocab_names)]

    nonzero_idx = np.where(tfidf_vec > 0)[0]
    if len(nonzero_idx) == 0:
        empty = pd.DataFrame(columns=["Phrase", "Contribution"])
        return empty, empty

    contribs = tfidf_vec[nonzero_idx] * text_coefs[nonzero_idx]
    df_flags = pd.DataFrame({"Phrase": vocab_names[nonzero_idx], "Contribution": contribs})
    red_flags = (
        df_flags[df_flags["Contribution"] >= 0.05]
        .sort_values("Contribution", ascending=False)
        .head(8)
    )
    green_flags = (
        df_flags[df_flags["Contribution"] <= -0.05]
        .sort_values("Contribution", ascending=True)
        .head(8)
    )
    return red_flags, green_flags


def compute_metadata_influence(
    base_row: dict,
    base_prob: float,
    metadata,
    best_classical,
    distilbert_bundle,
    selected_model: str | None = None,
) -> pd.DataFrame:
    """Measure how flipping each metadata toggle changes the predicted fraud probability."""
    toggles = [
        ("has_company_logo", "Has Company Logo"),
        ("telecommuting", "WFH / Remote"),
        ("has_salary", "Salary Listed"),
        ("has_questions", "Screening Questions"),
    ]
    rows = []
    for col, label in toggles:
        cur_val = int(base_row[col])
        flipped = dict(base_row)
        flipped[col] = 1 - cur_val
        flipped_df = prepare_dataframe([flipped])
        flipped_prob = float(
            predict_fraud_probs(flipped_df, metadata, best_classical, distilbert_bundle, selected_model)[0]
        )
        delta_if_current = (base_prob - flipped_prob) * 100.0
        rows.append(
            {
                "Metadata": label,
                "Current Value": "Yes (1)" if cur_val == 1 else "No (0)",
                "Risk Impact (%)": round(delta_if_current, 2),
            }
        )
    return pd.DataFrame(rows)


def apply_preset(preset_name: str) -> None:
    p = PRESETS[preset_name]
    st.session_state["title"] = p["title"]
    st.session_state["company_profile"] = p["company_profile"]
    st.session_state["description"] = p["description"]
    st.session_state["requirements"] = p["requirements"]
    st.session_state["has_company_logo"] = p["has_company_logo"]
    st.session_state["telecommuting"] = p["telecommuting"]
    st.session_state["has_salary"] = p["has_salary"]
    st.session_state["has_questions"] = p["has_questions"]


SENSITIVE_SESSION_KEYS = (
    "authenticated",
    "has_run_once",
    "title",
    "company_profile",
    "description",
    "requirements",
    "has_company_logo",
    "telecommuting",
    "has_salary",
    "has_questions",
)


class AuthRateLimiter:
    """In-memory cooldown limiter for failed password attempts."""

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
def get_auth_rate_limiter() -> AuthRateLimiter:
    return AuthRateLimiter()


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
    """Clear auth state and pasted job inputs from the browser session."""
    for key in SENSITIVE_SESSION_KEYS:
        st.session_state.pop(key, None)


def require_authentication() -> None:
    """Gate access before models load when an app password is configured."""
    configured_pw = get_configured_password()
    if not configured_pw:
        return

    if st.session_state.get("authenticated", False):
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
            if lockout > 0:
                st.error(f"Incorrect password. Locked out for {math.ceil(lockout)}s.")
            else:
                st.error("Incorrect password.")

    st.stop()


def main():
    require_authentication()

    st.title("Fake Job Posting Detection & Scam Early Warning")
    st.caption(
        "AI-powered job scam screening for job seekers and campus Career Development Centers (CDCs), "
        "trained on EMSCAD (17,880 postings)."
    )

    metadata, best_classical, explainer_logreg, distilbert_bundle = load_artifacts()
    best_classical_name = metadata.get("best_classical_model", "LightGBM")
    model_options = [best_classical_name]
    if distilbert_bundle is not None:
        model_options.append("DistilBERT (GPU)")
    default_idx = model_options.index(metadata.get("best_model")) if metadata.get("best_model") in model_options else 0
    selected_model = st.sidebar.selectbox("Active Inference Model", model_options, index=default_idx)
    st.sidebar.info(
        "**Risk Tiers:**\n"
        "- 🟢 **Low Risk:** < 30%\n"
        "- 🟠 **Caution:** 30% – 59%\n"
        "- 🔴 **High Risk:** ≥ 60%"
    )
    if st.session_state.get("authenticated", False):
        st.sidebar.divider()
        if st.sidebar.button("Log out", width="stretch"):
            logout_user()
            st.rerun()

    tab1, tab2 = st.tabs(
        [
            "Tab 1: Job Posting Detection & Explainability",
            "Tab 2: Model Performance & AI Ethics",
        ]
    )

    with tab1:
        st.subheader("Load Example Preset or Paste Job Posting")
        pcol1, pcol2, pcol3, _ = st.columns([1, 1, 1, 3])
        if pcol1.button("🟢 Normal Job", use_container_width=True):
            apply_preset("Normal Job")
        if pcol2.button("🔴 Scam Job", use_container_width=True):
            apply_preset("Scam Job")
        if pcol3.button("Short SME Job", use_container_width=True):
            apply_preset("Short SME Job")

        if "title" not in st.session_state:
            apply_preset("Normal Job")

        col_left, col_right = st.columns([2, 1])
        with col_left:
            title = st.text_input("Job Title", key="title")
            company_profile = st.text_area("Company Profile", key="company_profile", height=90)
            description = st.text_area("Job Description", key="description", height=130)
            requirements = st.text_area("Requirements", key="requirements", height=90)

        with col_right:
            st.markdown("**Posting Metadata**")
            has_logo = st.checkbox("Has company logo?", key="has_company_logo")
            is_wfh = st.checkbox("WFH / Remote (telecommuting)?", key="telecommuting")
            has_salary = st.checkbox("Salary listed?", key="has_salary")
            has_questions = st.checkbox("Screening questions included?", key="has_questions")
            analyze_btn = st.button("Analyze Job Posting", type="primary", use_container_width=True)

        if analyze_btn or st.session_state.get("has_run_once", False):
            st.session_state["has_run_once"] = True
            row_dict = {
                "title": title,
                "company_profile": company_profile,
                "description": description,
                "requirements": requirements,
                "has_company_logo": int(has_logo),
                "telecommuting": int(is_wfh),
                "has_salary": int(has_salary),
                "has_questions": int(has_questions),
            }
            input_df = prepare_dataframe([row_dict])
            prob = float(
                predict_fraud_probs(input_df, metadata, best_classical, distilbert_bundle, selected_model)[0]
            )
            tier, icon = get_risk_tier(prob)

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Fraud Probability", f"{prob * 100:.1f}%")
            m2.metric("Risk Tier", f"{icon} {tier}")
            m3.metric("Text Length", f"{len(input_df['combined_text'].iloc[0])} chars")

            if tier == "High Risk":
                st.error("**High Risk Warning:** Strong scam indicators detected. Verify carefully before applying.")
            elif tier == "Caution":
                st.warning("🟠 **Caution:** Some risk signals or missing company details (common in both scams and small SMEs).")
            else:
                st.success(
                    "**Low Risk:** No strong scam signals detected, but this is not a guarantee, "
                    "always verify the company and recruiter before applying."
                )

            exp_col1, exp_col2 = st.columns(2)
            red_flags, green_flags = explain_text_flags(input_df, explainer_logreg)
            with exp_col1:
                st.markdown("#### Red Flag Words & Phrases")
                if red_flags.empty:
                    st.caption("No strong red-flag n-grams detected in text.")
                else:
                    red_disp = red_flags.copy()
                    red_disp["Contribution"] = red_disp["Contribution"].round(4)
                    st.dataframe(red_disp.reset_index(drop=True), use_container_width=True, hide_index=True)

            with exp_col2:
                st.markdown("#### Green Flag Words & Phrases")
                if green_flags.empty:
                    st.caption("No strong green-flag n-grams detected in text.")
                else:
                    green_disp = green_flags.copy()
                    green_disp["Contribution"] = green_disp["Contribution"].round(4)
                    st.dataframe(green_disp.reset_index(drop=True), use_container_width=True, hide_index=True)
            st.caption("N-gram contributions from the Logistic Regression explainer; values close to 0 are weak signals.")

            st.markdown("#### Metadata Influence on Risk Score")
            meta_inf = compute_metadata_influence(
                row_dict, prob, metadata, best_classical, distilbert_bundle, selected_model
            )
            st.dataframe(meta_inf, use_container_width=True, hide_index=True)
            st.caption("Positive `Risk Impact (%)` means the current metadata setting increases predicted scam risk compared to its opposite.")

            # Safety Advice Checklist
            st.markdown("#### Applicant Safety & Verification Checklist")
            st.markdown(
                "- **Verify HR Email & Domain:** Official recruiters rarely use free `@gmail.com` / `@yahoo.com` or Telegram-only interviews.\n"
                "- **Never Pay Upfront Fees:** Legitimate employers never ask for admin, training, uniform, or refundable equipment fees.\n"
                "- **Protect Sensitive IDs:** Do **not** send photos of your **KTP / ID card, KK (Family Card), or bank PIN/OTP** before an official signed contract.\n"
                "- **Cross-Check Company Presence:** Search the company's official website, LinkedIn page, and physical office address (especially for short SME postings without a logo)."
            )

    with tab2:
        st.subheader("LO 5: Model Performance Comparison (Imbalanced Fraud Detection)")
        comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.caption(
            "Accuracy is inflated by the ~95% legitimate class, so prioritize Fraud Recall, Fraud F1, and PR-AUC. "
            "Balanced Accuracy averages recall across both classes and is the honest summary of overall performance."
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Confusion Matrix (Best Model)")
            cm_path = OUTPUTS_DIR / "confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), use_container_width=True)
        with c2:
            st.markdown("#### Top Global Red & Green Flag Features (Logistic Regression)")
            top_feat_df = pd.read_csv(OUTPUTS_DIR / "top_logreg_features.csv")
            st.dataframe(top_feat_df, use_container_width=True, hide_index=True, height=340)

        st.divider()
        st.subheader("LO 6: AI Ethics, SME False Positive Bias Audit & Governance")
        fairness_df = pd.read_csv(OUTPUTS_DIR / "fairness_report.csv")
        fcol1, fcol2 = st.columns([1.2, 1])
        with fcol1:
            st.markdown("**False Positive Rate (FPR) on Genuine SME-Style Postings**")
            st.dataframe(fairness_df, use_container_width=True, hide_index=True)
        with fcol2:
            fig, ax = plt.subplots(figsize=(5.5, 3.2))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            ax.barh(fairness_df["Subgroup"], fairness_df["False_Positive_Rate"] * 100, color="#f8b17f")
            ax.set_xlabel("False Positive Rate (%)", color="#b2bbca")
            ax.set_title("SME False Positive Rate by Subgroup", color="#d3dae6")
            ax.tick_params(colors="#b2bbca")
            for spine in ax.spines.values():
                spine.set_color("#414650")
            ax.invert_yaxis()
            fig.tight_layout()
            st.pyplot(fig)

        st.info(
            "**Human-in-the-Loop & Fairness Policy:** Genuine SMEs and startups frequently post brief descriptions "
            "without a company logo or salary range, which can elevate false-positive risk. Therefore, this AI acts "
            "strictly as an **early-warning triage signal** for human CDC moderators and applicants, **never** as an "
            "automated ban.\n\n"
            "**Input Privacy:** Pasted job postings are processed locally in-session and are not "
            "stored or transmitted to external third-party servers."
        )


if __name__ == "__main__":
    main()

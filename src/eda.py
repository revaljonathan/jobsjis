"""EDA and preprocessing for EMSCAD Fake Job Posting Detection."""

import html
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "DataSet.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education", "industry", "function"]
BOOL_COLS = ["telecommuting", "has_company_logo", "has_questions", "fraudulent"]


def clean_html_text(val) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace."""
    if pd.isna(val):
        return ""
    text = html.unescape(str(val))
    text = HTML_TAG_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def map_bool(series: pd.Series) -> pd.Series:
    """Map 't'/'f' (or 1/0) to integer 1/0."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"t": 1, "true": 1, "1": 1, "f": 0, "false": 0, "0": 0})
        .fillna(0)
        .astype(int)
    )


def main() -> None:
    print(f"Loading {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    print(f"Raw shape: {df.shape}")

    for col in TEXT_COLS:
        df[col] = df[col].apply(clean_html_text)

    for col in CAT_COLS:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"

    for col in BOOL_COLS:
        df[col] = map_bool(df[col])

    df["has_salary"] = df["salary_range"].notna() & (df["salary_range"].astype(str).str.strip() != "")
    df["has_salary"] = df["has_salary"].astype(int)

    df["has_company_profile"] = (df["company_profile"].str.len() > 0).astype(int)
    df["profile_len"] = df["company_profile"].str.len()
    df["combined_text"] = (
        df["title"]
        + " \n "
        + df["company_profile"]
        + " \n "
        + df["description"]
        + " \n "
        + df["requirements"]
    ).str.strip()
    df["text_len"] = df["combined_text"].str.len()
    df["is_short_posting"] = (df["text_len"] < 500).astype(int)

    clean_path = OUTPUTS_DIR / "jobs_clean.csv"
    df.to_csv(clean_path, index=False)
    print(f"Saved cleaned dataset to {clean_path} (shape: {df.shape})")
    print("Fraudulent distribution:", df["fraudulent"].value_counts().to_dict())


if __name__ == "__main__":
    main()

import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.core import CAT_COLS, build_features, drop_exact_duplicates, make_groups  # noqa: E402

DATA_PATH = BASE_DIR / "DataSet.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
RAW_CAT_COLS = CAT_COLS + ["industry", "function"]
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
    raw_rows = len(df)
    print(f"Raw shape: {df.shape}")

    for col in TEXT_COLS:
        df[col] = df[col].apply(clean_html_text)
    for col in RAW_CAT_COLS:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    for col in BOOL_COLS:
        df[col] = map_bool(df[col])
    df["has_salary"] = (df["salary_range"].fillna("").astype(str).str.strip() != "").astype(int)

    df = build_features(df)
    df, n_dupes = drop_exact_duplicates(df)
    groups = make_groups(df)

    clean_path = OUTPUTS_DIR / "jobs_clean.csv"
    df.to_csv(clean_path, index=False)

    summary = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": n_dupes,
        "rows_after_dedup": len(df),
        "fraud_rows_after_dedup": int(df["fraudulent"].sum()),
        "fraud_rate_after_dedup": round(float(df["fraudulent"].mean()), 4),
        "posting_groups": int(len(set(groups))),
    }
    (OUTPUTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved cleaned dataset to {clean_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

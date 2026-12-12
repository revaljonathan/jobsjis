import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

import eda  # noqa: E402
from src.core import RANDOM_STATE, build_features, group_train_test_split  # noqa: E402
from train_classical import OUTPUTS_DIR, SERVED_MODEL, build_models, build_preprocessor, load_clean  # noqa: E402


def load_raw_with_duplicates() -> pd.DataFrame:
    df = pd.read_csv(eda.DATA_PATH)
    for col in eda.TEXT_COLS:
        df[col] = df[col].apply(eda.clean_html_text)
    for col in eda.RAW_CAT_COLS:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    for col in eda.BOOL_COLS:
        df[col] = eda.map_bool(df[col])
    df["has_salary"] = (df["salary_range"].fillna("").astype(str).str.strip() != "").astype(int)
    return build_features(df)


def score(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    clf = clone(build_models()[SERVED_MODEL])
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
    pipe.fit(train_df, train_df["fraudulent"].values)
    prob = pipe.predict_proba(test_df)[:, 1]
    y = test_df["fraudulent"].values
    return {
        "Test_Rows": len(test_df),
        "Test_Scams": int(y.sum()),
        "PR_AUC": round(float(average_precision_score(y, prob)), 4),
        "ROC_AUC": round(float(roc_auc_score(y, prob)), 4),
        "Fraud_F1_at_0.5": round(float(f1_score(y, prob >= 0.5)), 4),
    }


def main() -> None:
    raw = load_raw_with_duplicates()
    clean = load_clean()
    rows = []

    tr, te = train_test_split(raw, test_size=0.2, stratify=raw["fraudulent"], random_state=RANDOM_STATE)
    rows.append({"Protocol": "1. With duplicates, random split (old)", **score(tr, te)})
    tr, te = train_test_split(clean, test_size=0.2, stratify=clean["fraudulent"], random_state=RANDOM_STATE)
    rows.append({"Protocol": "2. Duplicates removed, random split", **score(tr, te)})
    tr, te = group_train_test_split(clean)
    rows.append({"Protocol": "3. Duplicates removed, group split (current)", **score(tr, te)})

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS_DIR / "protocol_ablation.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

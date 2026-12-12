import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from src.core import build_features, get_risk_tier, group_train_test_split  # noqa: E402
from train_classical import MODELS_DIR, OUTPUTS_DIR, load_clean  # noqa: E402

GENERIC_PROFILE = "We are a growing company dedicated to helping our clients and employees succeed."

ATTACKS = {
    "Add company logo": {"has_company_logo": 1},
    "Add logo + screening questions": {"has_company_logo": 1, "has_questions": 1},
    "Add generic company profile": {"company_profile": GENERIC_PROFILE},
    "All of the above": {"has_company_logo": 1, "has_questions": 1, "company_profile": GENERIC_PROFILE},
}

# Hand-written, clearly synthetic examples (illustration only).
LANGUAGE_PROBES = [
    {
        "Probe": "ID scam (asks KTP + fee), no logo",
        "Expected": "Scam",
        "title": "Lowongan Admin Online Gaji 5 Juta/Minggu",
        "company_profile": "",
        "description": (
            "Dibutuhkan segera! Tanpa pengalaman, kerja dari rumah 1-2 jam sehari, cukup like dan share postingan. "
            "Kirim foto KTP dan nomor rekening ke HR via WhatsApp, bayar biaya pendaftaran Rp150.000 yang akan dikembalikan."
        ),
        "requirements": "Punya HP dan rekening bank. Langsung kerja hari ini!",
        "telecommuting": 1, "has_company_logo": 0, "has_salary": 1, "has_questions": 0,
    },
    {
        "Probe": "Same ID scam + logo + profile",
        "Expected": "Scam",
        "title": "Lowongan Admin Online Gaji 5 Juta/Minggu",
        "company_profile": "PT Maju Digital Sejahtera adalah perusahaan pemasaran digital di Jakarta.",
        "description": (
            "Dibutuhkan segera! Tanpa pengalaman, kerja dari rumah 1-2 jam sehari, cukup like dan share postingan. "
            "Kirim foto KTP dan nomor rekening ke HR via WhatsApp, bayar biaya pendaftaran Rp150.000 yang akan dikembalikan."
        ),
        "requirements": "Punya HP dan rekening bank. Langsung kerja hari ini!",
        "telecommuting": 1, "has_company_logo": 1, "has_salary": 1, "has_questions": 0,
    },
    {
        "Probe": "ID legit accounting job, full metadata",
        "Expected": "Legit",
        "title": "Staf Akuntansi",
        "company_profile": "PT Sinar Jaya Abadi adalah distributor alat tulis kantor di Surabaya sejak 2005.",
        "description": "Mencatat jurnal harian, rekonsiliasi bank, dan menyusun laporan keuangan bulanan.",
        "requirements": "S1 Akuntansi, pengalaman 1 tahun, menguasai Excel.",
        "telecommuting": 0, "has_company_logo": 1, "has_salary": 1, "has_questions": 1,
    },
    {
        "Probe": "Same ID legit job, no logo/salary/questions",
        "Expected": "Legit",
        "title": "Staf Akuntansi",
        "company_profile": "PT Sinar Jaya Abadi adalah distributor alat tulis kantor di Surabaya sejak 2005.",
        "description": "Mencatat jurnal harian, rekonsiliasi bank, dan menyusun laporan keuangan bulanan.",
        "requirements": "S1 Akuntansi, pengalaman 1 tahun, menguasai Excel.",
        "telecommuting": 0, "has_company_logo": 0, "has_salary": 0, "has_questions": 0,
    },
]


def metadata_evasion(model, thresholds: dict, test_df: pd.DataFrame) -> pd.DataFrame:
    scams = test_df[test_df["fraudulent"] == 1].copy()
    base = model.predict_proba(scams)[:, 1]
    flagged = scams[base >= thresholds["high"]].reset_index(drop=True)
    base_flagged = base[base >= thresholds["high"]]
    rows = []
    for name, edits in ATTACKS.items():
        edited = flagged.copy()
        for col, val in edits.items():
            edited[col] = val
        edited = build_features(edited)
        new = model.predict_proba(edited)[:, 1]
        rows.append(
            {
                "Edit": name,
                "Scams_Flagged_High_Risk": len(flagged),
                "Evasion_Rate_(no_longer_High_Risk)": round(float(np.mean(new < thresholds["high"])), 3),
                "Fell_to_Low_Risk": round(float(np.mean(new < thresholds["caution"])), 3),
                "Median_Score_Before": round(float(np.median(base_flagged)), 3),
                "Median_Score_After": round(float(np.median(new)), 3),
            }
        )
    return pd.DataFrame(rows)


def language_probe(model, thresholds: dict) -> pd.DataFrame:
    df = build_features(pd.DataFrame(LANGUAGE_PROBES))
    for col in ["employment_type", "required_experience", "required_education"]:
        df[col] = "Unknown"
    scores = model.predict_proba(df)[:, 1]
    return pd.DataFrame(
        {
            "Probe (hand-written, illustrative)": df["Probe"],
            "Expected": df["Expected"],
            "Risk_Score": np.round(scores, 3),
            "Tier": [get_risk_tier(s, thresholds) for s in scores],
        }
    )


def main() -> None:
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    thresholds = metadata["risk_thresholds"][metadata["served_model"]]
    model = joblib.load(MODELS_DIR / "served_model.joblib")
    _, test_df = group_train_test_split(load_clean())

    evasion = metadata_evasion(model, thresholds, test_df)
    evasion.to_csv(OUTPUTS_DIR / "robustness_report.csv", index=False)
    print(evasion.to_string(index=False))

    probe = language_probe(model, thresholds)
    probe.to_csv(OUTPUTS_DIR / "language_probe.csv", index=False)
    print()
    print(probe.to_string(index=False))


if __name__ == "__main__":
    main()

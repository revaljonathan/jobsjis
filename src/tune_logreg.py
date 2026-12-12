import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from src.core import RANDOM_STATE, group_train_test_split  # noqa: E402
from train_classical import OUTPUTS_DIR, load_clean, out_of_fold_probs  # noqa: E402

C_GRID = [1.0, 2.0, 4.0, 8.0, 16.0]


def main() -> None:
    train_df, _ = group_train_test_split(load_clean())
    rows = []
    for c in C_GRID:
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=c, random_state=RANDOM_STATE)
        _, fold_scores = out_of_fold_probs(clf, train_df)
        rows.append(
            {
                "C": c,
                "CV_PR_AUC_Mean": round(float(np.mean(fold_scores)), 4),
                "CV_PR_AUC_Std": round(float(np.std(fold_scores)), 4),
            }
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUTPUTS_DIR / "logreg_tuning.csv", index=False)
    print("Saved outputs/logreg_tuning.csv")


if __name__ == "__main__":
    main()

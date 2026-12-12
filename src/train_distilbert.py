import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.core import (  # noqa: E402
    CAUTION_RECALL,
    RANDOM_STATE,
    choose_risk_thresholds,
    evaluate_predictions,
    format_job_input,
    group_train_test_split,
    make_groups,
)

OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
DISTILBERT_DIR = MODELS_DIR / "distilbert"
MODEL_LABEL = "DistilBERT"

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 32
EPOCHS = 3
LR = 2e-5


class JobPostingDataset(Dataset):
    def __init__(self, encodings: dict, labels: np.ndarray):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def make_loader(tokenizer, df: pd.DataFrame, shuffle: bool, batch_size: int) -> DataLoader:
    enc = tokenizer(format_job_input(df), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    return DataLoader(JobPostingDataset(enc, df["fraudulent"].values), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_probs(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(
                input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)
            ).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def resolve_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    return device


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (fit_df, val_df, test_df). val_df is a group-aware ~10% slice of train."""
    df = pd.read_csv(OUTPUTS_DIR / "jobs_clean.csv", keep_default_na=False)
    for col in ["telecommuting", "has_company_logo", "has_salary", "has_questions", "is_short_posting", "fraudulent"]:
        df[col] = df[col].astype(int)
    train_df, test_df = group_train_test_split(df)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    fit_idx, val_idx = next(sgkf.split(train_df, train_df["fraudulent"].values, make_groups(train_df)))
    return train_df.iloc[fit_idx].reset_index(drop=True), train_df.iloc[val_idx].reset_index(drop=True), test_df


def record_metrics(metrics: dict, thresholds: dict) -> None:
    comp_path = OUTPUTS_DIR / "model_comparison.csv"
    comp_df = pd.read_csv(comp_path)
    comp_df = comp_df[comp_df["Model"] != MODEL_LABEL]
    row = {"Model": MODEL_LABEL, "CV_PR_AUC_Mean": np.nan, "CV_PR_AUC_Std": np.nan, **metrics}
    comp_df = pd.concat([comp_df, pd.DataFrame([row])], ignore_index=True)
    comp_df.to_csv(comp_path, index=False)

    metadata_path = MODELS_DIR / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["distilbert_available"] = True
    metadata.setdefault("risk_thresholds", {})[MODEL_LABEL] = thresholds
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print("Updated model_comparison.csv and metadata.json (DistilBERT row + thresholds).")


def score(model, tokenizer, device, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    val_prob = predict_probs(model, make_loader(tokenizer, val_df, False, BATCH_SIZE * 2), device)
    thresholds = choose_risk_thresholds(val_df["fraudulent"].values, val_prob, caution_recall=CAUTION_RECALL)
    test_prob = predict_probs(model, make_loader(tokenizer, test_df, False, BATCH_SIZE * 2), device)
    metrics = evaluate_predictions(MODEL_LABEL, test_df["fraudulent"].values, test_prob, thresholds["high"])
    print(f"Thresholds (from validation): {thresholds}")
    print(f"DistilBERT test metrics: {metrics}")
    record_metrics(metrics, thresholds)


def evaluate_saved_model() -> None:
    if not DISTILBERT_DIR.exists():
        raise SystemExit(f"No saved model at {DISTILBERT_DIR}. Run training first.")
    device = resolve_device()
    _, val_df, test_df = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR).to(device)
    score(model, tokenizer, device, val_df, test_df)


def main() -> None:
    device = resolve_device()
    fit_df, val_df, test_df = load_splits()
    print(f"Fit {len(fit_df)} | Val {len(val_df)} | Test {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = make_loader(tokenizer, fit_df, True, BATCH_SIZE)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)

    # Weight the fraud class by the inverse class ratio of the fit set (instead of a hand-picked 8).
    pos_rate = float(fit_df["fraudulent"].mean())
    class_weights = torch.tensor([1.0, (1 - pos_rate) / pos_rate], dtype=torch.float, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(
                    input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)
                ).logits
                loss = criterion(logits.float(), batch["labels"].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/{EPOCHS} - Avg Loss: {total_loss / len(train_loader):.4f}")

    DISTILBERT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DISTILBERT_DIR)
    tokenizer.save_pretrained(DISTILBERT_DIR)
    score(model, tokenizer, device, val_df, test_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DistilBERT or score the saved model.")
    parser.add_argument("--eval-only", action="store_true", help="Score models/distilbert/ without retraining.")
    args = parser.parse_args()
    evaluate_saved_model() if args.eval_only else main()

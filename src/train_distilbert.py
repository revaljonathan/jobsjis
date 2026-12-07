"""Fine-tune DistilBERT on GPU for Fake Job Posting Detection and update model comparison."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from train_classical import (
    compute_sme_fairness_audit,
    evaluate_predictions,
    save_confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
DISTILBERT_DIR = MODELS_DIR / "distilbert"

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 32
EPOCHS = 3
LR = 2e-5


def format_job_input(df: pd.DataFrame) -> list[str]:
    """Combine metadata flags and job text into a single sequence for DistilBERT."""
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


@torch.no_grad()
def predict_probs(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            batch_probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
        probs.append(batch_probs.cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    df = pd.read_csv(OUTPUTS_DIR / "jobs_clean.csv").fillna("")
    for col in ["telecommuting", "has_company_logo", "has_salary", "has_questions", "is_short_posting", "fraudulent"]:
        df[col] = df[col].astype(int)

    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["fraudulent"], random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_texts = format_job_input(train_df)
    test_texts = format_job_input(test_df)

    train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    test_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")

    train_ds = JobPostingDataset(train_enc, train_df["fraudulent"].values)
    test_ds = JobPostingDataset(test_enc, test_df["fraudulent"].values)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE * 2, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)

    # Capped class weights to balance recall and precision on imbalanced fraud data
    class_weights = torch.tensor([1.0, 8.0], dtype=torch.float, device=device)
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
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}/{EPOCHS} — Avg Loss: {total_loss / len(train_loader):.4f}")

    y_test = test_df["fraudulent"].values
    y_prob = predict_probs(model, test_loader, device)
    metrics = evaluate_predictions("DistilBERT (GPU)", y_test, y_prob)
    print(f"DistilBERT Test Metrics: {metrics}")

    DISTILBERT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DISTILBERT_DIR)
    tokenizer.save_pretrained(DISTILBERT_DIR)

    comp_path = OUTPUTS_DIR / "model_comparison.csv"
    comp_df = pd.read_csv(comp_path)
    comp_df = comp_df[comp_df["Model"] != "DistilBERT (GPU)"]
    comp_df = pd.concat([comp_df, pd.DataFrame([metrics])], ignore_index=True)
    comp_df = comp_df.sort_values("Fraud_F1", ascending=False).reset_index(drop=True)
    comp_df.to_csv(comp_path, index=False)

    metadata_path = MODELS_DIR / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["distilbert_available"] = True
    best_model = comp_df.iloc[0]["Model"]
    metadata["best_model"] = best_model
    metadata_path.write_text(json.dumps(metadata, indent=2))

    if best_model == "DistilBERT (GPU)":
        save_confusion_matrix(y_test, y_prob, "DistilBERT (GPU)", OUTPUTS_DIR / "confusion_matrix.png")
        fairness_df = compute_sme_fairness_audit(test_df, y_prob)
        fairness_df.to_csv(OUTPUTS_DIR / "fairness_report.csv", index=False)
        print("Updated confusion_matrix.png and fairness_report.csv for DistilBERT (GPU).")


if __name__ == "__main__":
    main()

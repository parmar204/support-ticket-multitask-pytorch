import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.config import (
    BACKBONE_MODEL_NAME,
    HF_DATASET_NAME,
    LABEL_MAPPINGS_PATH,
    MAX_SEQ_LENGTH,
    MIN_SAMPLES_PER_QUEUE,
    MODELS_DIR,
    PROCESSED_SPLITS_DIR,
    RANDOM_STATE,
    TARGET_LANGUAGE,
)


def prepare_ticket_splits(
    save_dir: Path = PROCESSED_SPLITS_DIR,
    mappings_path: Path = LABEL_MAPPINGS_PATH,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Downloads, cleans, and splits customer support tickets into train/val/test CSVs
    with integer-encoded Department (queue) and Urgency (priority) labels.
    """
    train_path = save_dir / "train.csv"
    val_path = save_dir / "val.csv"
    test_path = save_dir / "test.csv"

    if (
        not force_rebuild
        and train_path.exists()
        and val_path.exists()
        and test_path.exists()
        and mappings_path.exists()
    ):
        print("Loading cached train/val/test splits and label mappings...")
        mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
        return (
            pd.read_csv(train_path),
            pd.read_csv(val_path),
            pd.read_csv(test_path),
            mappings,
        )

    print(f"Downloading '{HF_DATASET_NAME}' from Hugging Face...")
    raw_ds = load_dataset(HF_DATASET_NAME, split="train")
    df = raw_ds.to_pandas()

    # 1. Filter to target language & drop missing targets
    if "language" in df.columns:
        df = df[df["language"] == TARGET_LANGUAGE].copy()

    df = df.dropna(subset=["body", "queue", "priority"]).copy()

    # 2. Combine subject + body cleanly
    subject_clean = df["subject"].fillna("").astype(str).str.strip()
    body_clean = df["body"].fillna("").astype(str).str.strip()
    df["ticket_text"] = (subject_clean + " | " + body_clean).str.strip(" |")
    df = df[df["ticket_text"].str.len() >= 15].copy()

    # 3. Clean label strings & filter rare department queues
    df["department"] = df["queue"].astype(str).str.strip()
    df["urgency"] = df["priority"].astype(str).str.strip().str.lower()

    queue_counts = df["department"].value_counts()
    valid_queues = queue_counts[queue_counts >= MIN_SAMPLES_PER_QUEUE].index
    df = df[df["department"].isin(valid_queues)].copy()

    # 4. Build deterministic label encoders
    dept_classes = sorted(df["department"].unique().tolist())
    # Order urgency semantically if standard low/medium/high labels exist
    preferred_urgency_order = ["low", "medium", "high", "critical"]
    found_urgencies = df["urgency"].unique().tolist()
    urgency_classes = [u for u in preferred_urgency_order if u in found_urgencies] + sorted(
        [u for u in found_urgencies if u not in preferred_urgency_order]
    )

    dept_to_id = {label: idx for idx, label in enumerate(dept_classes)}
    id_to_dept = {str(idx): label for idx, label in enumerate(dept_classes)}
    urgency_to_id = {label: idx for idx, label in enumerate(urgency_classes)}
    id_to_urgency = {str(idx): label for idx, label in enumerate(urgency_classes)}

    df["dept_label"] = df["department"].map(dept_to_id)
    df["urgency_label"] = df["urgency"].map(urgency_to_id)
    df["strat_key"] = df["department"] + "__" + df["urgency"]

    # Drop any combined stratum with < 4 rows so stratified 70/15/15 split never fails
    strat_counts = df["strat_key"].value_counts()
    df = df[df["strat_key"].isin(strat_counts[strat_counts >= 4].index)].copy()

    keep_cols = ["ticket_text", "department", "urgency", "dept_label", "urgency_label"]

    # 5. Stratified 70% Train / 15% Val / 15% Test split
    train_df, temp_df = train_test_split(
        df[keep_cols + ["strat_key"]],
        test_size=0.30,
        stratify=df["strat_key"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["strat_key"],
        random_state=RANDOM_STATE,
    )

    train_df = train_df[keep_cols].reset_index(drop=True)
    val_df = val_df[keep_cols].reset_index(drop=True)
    test_df = test_df[keep_cols].reset_index(drop=True)

    mappings = {
        "dept_to_id": dept_to_id,
        "id_to_dept": id_to_dept,
        "urgency_to_id": urgency_to_id,
        "id_to_urgency": id_to_urgency,
        "num_departments": len(dept_classes),
        "num_urgencies": len(urgency_classes),
    }

    save_dir.mkdir(parents=True, exist_ok=True)
    mappings_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    mappings_path.write_text(json.dumps(mappings, indent=2), encoding="utf-8")

    print(
        f"Saved splits -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}"
    )
    print(f"Departments ({len(dept_classes)}): {dept_classes}")
    print(f"Urgency Levels ({len(urgency_classes)}): {urgency_classes}")

    return train_df, val_df, test_df, mappings


class SupportTicketDataset(Dataset):
    """
    Custom PyTorch Dataset for Multi-Task Ticket Classification (Department + Urgency).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: AutoTokenizer,
        max_len: int = MAX_SEQ_LENGTH,
    ):
        self.texts = df["ticket_text"].astype(str).tolist()
        self.dept_labels = df["dept_label"].astype(int).tolist()
        self.urgency_labels = df["urgency_label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "dept_label": torch.tensor(self.dept_labels[idx], dtype=torch.long),
            "urgency_label": torch.tensor(self.urgency_labels[idx], dtype=torch.long),
        }


if __name__ == "__main__":
    # Lightweight CPU test: prepares splits and verifies 1 tokenized sample (no GPU needed)
    train_df, val_df, test_df, label_maps = prepare_ticket_splits(force_rebuild=True)
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_MODEL_NAME)
    sample_ds = SupportTicketDataset(train_df.head(5), tokenizer)
    sample_item = sample_ds[0]

    print("\nSample Tensor Shapes:")
    for k, v in sample_item.items():
        print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}")
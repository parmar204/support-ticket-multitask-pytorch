import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.config import (
    BACKBONE_MODEL_NAME,
    BATCH_SIZE,
    BEST_MODEL_PATH,
    EPOCHS,
    LEARNING_RATE,
    MODELS_DIR,
    RANDOM_STATE,
    URGENCY_LOSS_WEIGHT,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from src.dataset import SupportTicketDataset, prepare_ticket_splits
from src.model import MultiTaskSupportTicketClassifier


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Sets random seeds across Python, NumPy, and PyTorch for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_balanced_weights(labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    """Computes inverse-frequency class weights normalized around 1.0."""
    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    dept_criterion: nn.Module,
    urgency_criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Runs validation pass and returns loss + per-task Macro-F1 scores."""
    model.eval()
    total_loss = 0.0
    all_dept_preds: List[int] = []
    all_dept_targets: List[int] = []
    all_urg_preds: List[int] = []
    all_urg_targets: List[int] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        dept_labels = batch["dept_label"].to(device, non_blocking=True)
        urgency_labels = batch["urgency_label"].to(device, non_blocking=True)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss_dept = dept_criterion(outputs["dept_logits"], dept_labels)
        loss_urg = urgency_criterion(outputs["urgency_logits"], urgency_labels)
        loss = loss_dept + URGENCY_LOSS_WEIGHT * loss_urg

        total_loss += loss.item() * input_ids.size(0)

        all_dept_preds.extend(outputs["dept_logits"].argmax(dim=-1).cpu().tolist())
        all_dept_targets.extend(dept_labels.cpu().tolist())
        all_urg_preds.extend(outputs["urgency_logits"].argmax(dim=-1).cpu().tolist())
        all_urg_targets.extend(urgency_labels.cpu().tolist())

    avg_loss = total_loss / max(len(dataloader.dataset), 1)
    dept_macro_f1 = f1_score(all_dept_targets, all_dept_preds, average="macro", zero_division=0)
    urg_macro_f1 = f1_score(all_urg_targets, all_urg_preds, average="macro", zero_division=0)
    joint_macro_f1 = 0.5 * (dept_macro_f1 + urg_macro_f1)

    return {
        "loss": round(float(avg_loss), 4),
        "dept_macro_f1": round(float(dept_macro_f1), 4),
        "urgency_macro_f1": round(float(urg_macro_f1), 4),
        "joint_macro_f1": round(float(joint_macro_f1), 4),
    }


def train_multitask_model(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    checkpoint_path: Path = BEST_MODEL_PATH,
) -> Dict:
    """
    Full custom PyTorch training loop with class-weighted loss, AMP mixed precision (fp16),
    gradient clipping, linear warmup schedule, and best joint Macro-F1 checkpointing.
    """
    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Training on device: {device} | Mixed Precision (fp16): {use_amp}")

    # 1. Load splits & label mappings
    train_df, val_df, _, mappings = prepare_ticket_splits(force_rebuild=False)
    num_departments = mappings["num_departments"]
    num_urgencies = mappings["num_urgencies"]

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_MODEL_NAME)
    train_dataset = SupportTicketDataset(train_df, tokenizer)
    val_dataset = SupportTicketDataset(val_df, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=use_amp,
    )

    # 2. Initialize custom Multi-Task PyTorch model
    model = MultiTaskSupportTicketClassifier(
        num_departments=num_departments,
        num_urgencies=num_urgencies,
        model_name=BACKBONE_MODEL_NAME,
    ).to(device)

    # 3. Class-weighted CrossEntropyLoss for imbalanced queues & priorities
    dept_weights = compute_balanced_weights(train_df["dept_label"].values, num_departments, device)
    urg_weights = compute_balanced_weights(train_df["urgency_label"].values, num_urgencies, device)

    dept_criterion = nn.CrossEntropyLoss(weight=dept_weights)
    urgency_criterion = nn.CrossEntropyLoss(weight=urg_weights)

    # 4. AdamW optimizer + Linear warmup scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_joint_f1 = -1.0
    history: List[Dict] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nStarting training for {epochs} epochs ({len(train_df):,} train | {len(val_df):,} val)...\n")

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            dept_labels = batch["dept_label"].to(device, non_blocking=True)
            urgency_labels = batch["urgency_label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss_dept = dept_criterion(outputs["dept_logits"], dept_labels)
                loss_urg = urgency_criterion(outputs["urgency_logits"], urgency_labels)
                loss = loss_dept + URGENCY_LOSS_WEIGHT * loss_urg

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item() * input_ids.size(0)

            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | "
                    f"Batch Loss: {loss.item():.4f}"
                )

        train_loss = round(running_loss / max(len(train_dataset), 1), 4)
        val_metrics = evaluate_epoch(model, val_loader, dept_criterion, urgency_criterion, device)
        elapsed = round(time.perf_counter() - epoch_start, 1)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_dept_macro_f1": val_metrics["dept_macro_f1"],
            "val_urgency_macro_f1": val_metrics["urgency_macro_f1"],
            "val_joint_macro_f1": val_metrics["joint_macro_f1"],
            "epoch_time_sec": elapsed,
        }
        history.append(epoch_record)

        print(
            f"\n--> Epoch {epoch}/{epochs} Summary ({elapsed}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Dept Macro-F1: {val_metrics['dept_macro_f1']:.4f} | "
            f"Urgency Macro-F1: {val_metrics['urgency_macro_f1']:.4f} | "
            f"Joint F1: {val_metrics['joint_macro_f1']:.4f}"
        )

        # Save best model weights based on Joint Validation Macro-F1
        if val_metrics["joint_macro_f1"] > best_joint_f1:
            best_joint_f1 = val_metrics["joint_macro_f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone_name": BACKBONE_MODEL_NAME,
                    "num_departments": num_departments,
                    "num_urgencies": num_urgencies,
                    "best_epoch": epoch,
                    "best_val_joint_macro_f1": best_joint_f1,
                },
                checkpoint_path,
            )
            print(f"    [Checkpoint Saved] New best Joint Macro-F1: {best_joint_f1:.4f} -> '{checkpoint_path}'\n")

    history_path = MODELS_DIR / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete! Best Joint Macro-F1: {best_joint_f1:.4f}")
    print(f"Saved training history to '{history_path}'.")

    return {"best_joint_macro_f1": best_joint_f1, "history": history}


if __name__ == "__main__":
    train_multitask_model()
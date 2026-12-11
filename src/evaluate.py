import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.config import (
    BACKBONE_MODEL_NAME,
    BATCH_SIZE,
    BEST_MODEL_PATH,
    LABEL_MAPPINGS_PATH,
    MAX_SEQ_LENGTH,
    MODELS_DIR,
)
from src.dataset import SupportTicketDataset, prepare_ticket_splits
from src.model import MultiTaskSupportTicketClassifier


def load_trained_predictor(
    checkpoint_path: Path = BEST_MODEL_PATH,
    mappings_path: Path = LABEL_MAPPINGS_PATH,
    device: Optional[torch.device] = None,
) -> Tuple[MultiTaskSupportTicketClassifier, AutoTokenizer, Dict[str, Any], torch.device]:
    """
    Loads the saved Multi-Task DistilBERT checkpoint onto GPU or CPU safely.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. Run `python -m src.train` on Colab first."
        )
    if not mappings_path.exists():
        raise FileNotFoundError(
            f"Label mappings not found at '{mappings_path}'. Run `python -m src.dataset` first."
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    backbone_name = checkpoint.get("backbone_name", BACKBONE_MODEL_NAME)
    num_departments = int(checkpoint.get("num_departments", mappings["num_departments"]))
    num_urgencies = int(checkpoint.get("num_urgencies", mappings["num_urgencies"]))

    model = MultiTaskSupportTicketClassifier(
        num_departments=num_departments,
        num_urgencies=num_urgencies,
        model_name=backbone_name,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    return model, tokenizer, mappings, device


@torch.no_grad()
def predict_single_ticket(
    ticket_text: str,
    model: MultiTaskSupportTicketClassifier,
    tokenizer: AutoTokenizer,
    mappings: Dict[str, Any],
    device: torch.device,
    top_k_depts: int = 3,
) -> Dict[str, Any]:
    """
    Runs low-latency inference on a single support ticket and returns predicted
    department queue, urgency level, confidence distributions, and latency.
    """
    if not ticket_text or not ticket_text.strip():
        raise ValueError("Ticket text cannot be empty.")

    start_time = time.perf_counter()

    encoding = tokenizer(
        ticket_text.strip(),
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding="max_length",
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    dept_probs = F.softmax(outputs["dept_logits"], dim=-1).squeeze(0).cpu().numpy()
    urg_probs = F.softmax(outputs["urgency_logits"], dim=-1).squeeze(0).cpu().numpy()

    id_to_dept = mappings["id_to_dept"]
    id_to_urgency = mappings["id_to_urgency"]

    best_dept_idx = int(np.argmax(dept_probs))
    best_urg_idx = int(np.argmax(urg_probs))

    top_dept_indices = np.argsort(dept_probs)[::-1][:top_k_depts]
    top_departments = [
        {
            "department": id_to_dept[str(i)],
            "confidence": round(float(dept_probs[i]), 4),
        }
        for i in top_dept_indices
    ]

    urgency_distribution = {
        id_to_urgency[str(i)]: round(float(urg_probs[i]), 4)
        for i in range(len(urg_probs))
    }

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "predicted_department": id_to_dept[str(best_dept_idx)],
        "department_confidence": round(float(dept_probs[best_dept_idx]), 4),
        "top_departments": top_departments,
        "predicted_urgency": id_to_urgency[str(best_urg_idx)],
        "urgency_confidence": round(float(urg_probs[best_urg_idx]), 4),
        "urgency_distribution": urgency_distribution,
        "latency_ms": latency_ms,
        "device": device.type,
    }


@torch.no_grad()
def evaluate_on_test_set(
    checkpoint_path: Path = BEST_MODEL_PATH,
    mappings_path: Path = LABEL_MAPPINGS_PATH,
    save_report_path: Optional[Path] = MODELS_DIR / "test_eval_report.json",
) -> Dict[str, Any]:
    """
    Evaluates the best checkpoint on the held-out 15% test split and saves
    accuracy, Macro-F1, weighted-F1, per-class metrics, and confusion matrices.
    """
    model, tokenizer, mappings, device = load_trained_predictor(checkpoint_path, mappings_path)
    _, _, test_df, _ = prepare_ticket_splits(force_rebuild=False)

    test_dataset = SupportTicketDataset(test_df, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False)

    dept_preds: List[int] = []
    dept_targets: List[int] = []
    urg_preds: List[int] = []
    urg_targets: List[int] = []

    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        dept_preds.extend(outputs["dept_logits"].argmax(dim=-1).cpu().tolist())
        dept_targets.extend(batch["dept_label"].tolist())
        urg_preds.extend(outputs["urgency_logits"].argmax(dim=-1).cpu().tolist())
        urg_targets.extend(batch["urgency_label"].tolist())

    dept_names = [mappings["id_to_dept"][str(i)] for i in range(mappings["num_departments"])]
    urg_names = [mappings["id_to_urgency"][str(i)] for i in range(mappings["num_urgencies"])]

    dept_acc = round(float(accuracy_score(dept_targets, dept_preds)), 4)
    dept_macro_f1 = round(float(f1_score(dept_targets, dept_preds, average="macro", zero_division=0)), 4)
    dept_weighted_f1 = round(float(f1_score(dept_targets, dept_preds, average="weighted", zero_division=0)), 4)

    urg_acc = round(float(accuracy_score(urg_targets, urg_preds)), 4)
    urg_macro_f1 = round(float(f1_score(urg_targets, urg_preds, average="macro", zero_division=0)), 4)
    urg_weighted_f1 = round(float(f1_score(urg_targets, urg_preds, average="weighted", zero_division=0)), 4)

    joint_macro_f1 = round(0.5 * (dept_macro_f1 + urg_macro_f1), 4)

    report = {
        "test_samples": int(len(test_df)),
        "evaluated_on_device": device.type,
        "summary_metrics": {
            "department_accuracy": dept_acc,
            "department_macro_f1": dept_macro_f1,
            "department_weighted_f1": dept_weighted_f1,
            "urgency_accuracy": urg_acc,
            "urgency_macro_f1": urg_macro_f1,
            "urgency_weighted_f1": urg_weighted_f1,
            "joint_macro_f1": joint_macro_f1,
        },
        "department_classification_report": classification_report(
            dept_targets, dept_preds, target_names=dept_names, output_dict=True, zero_division=0
        ),
        "urgency_classification_report": classification_report(
            urg_targets, urg_preds, target_names=urg_names, output_dict=True, zero_division=0
        ),
        "urgency_confusion_matrix": {
            "labels": urg_names,
            "matrix": confusion_matrix(urg_targets, urg_preds).tolist(),
        },
    }

    print("\n" + "=" * 60)
    print("HELD-OUT TEST SET EVALUATION (MULTI-TASK DISTILBERT)")
    print("=" * 60)
    print(f"Test Samples          : {len(test_df):,}")
    print(f"Department Accuracy   : {dept_acc:.4f} | Macro-F1: {dept_macro_f1:.4f} | Weighted-F1: {dept_weighted_f1:.4f}")
    print(f"Urgency Accuracy      : {urg_acc:.4f} | Macro-F1: {urg_macro_f1:.4f} | Weighted-F1: {urg_weighted_f1:.4f}")
    print(f"Joint Macro-F1        : {joint_macro_f1:.4f}")
    print("\n--- Urgency Classification Report ---")
    print(classification_report(urg_targets, urg_preds, target_names=urg_names, zero_division=0))
    print("--- Department Classification Report ---")
    print(classification_report(dept_targets, dept_preds, target_names=dept_names, zero_division=0))

    if save_report_path:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved held-out test report to '{save_report_path}'.")

    return report


if __name__ == "__main__":
    evaluate_on_test_set()
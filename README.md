# Multi-Task PyTorch Transformer for Support Ticket Routing

A custom **PyTorch** multi-task NLP system that fine-tunes a shared **`distilbert-base-uncased`** encoder with dual classification heads to simultaneously predict **Department Queue (10 classes)** and **Ticket Urgency (3 classes: Low, Medium, High)** from customer support tickets.

---

## Key Engineering Highlights

- **Custom `nn.Module` Multi-Task Architecture (`src/model.py`):** Concatenates `[CLS]` token embeddings with attention-masked mean pooling (`1,536`-dim representation) before projecting into two task-specific MLP heads (`dept_classifier` and `urgency_classifier`)—serving both tasks with a single 67M-parameter encoder.
- **Imbalance-Aware Custom PyTorch Training Loop (`src/train.py`):** Written in native PyTorch (without high-level `Trainer` wrappers) using inverse-frequency `CrossEntropyLoss` class weights, `AdamW` with linear warmup, gradient norm clipping (`1.0`), and `torch.amp` mixed precision (`fp16`) on a Google Colab T4 GPU.
- **Joint Macro-F1 Checkpointing:** Tracks validation Macro-F1 across both tasks (`0.5 * (dept_macro_f1 + urgency_macro_f1)`) and persists the best checkpoint (`best_multitask_distilbert.pt`).
- **Human-in-the-Loop CPU Triage App (`app.py`):** Loads GPU-trained weights onto CPU for millisecond inference, surfacing Top-3 candidate department queues, urgency probabilities, and SLA escalation rules.

---

## System Architecture

```text
Support Ticket (Subject + Body)
              │
              ▼
   DistilBERT Tokenizer (max_len=192)
              │
              ▼
   Shared DistilBERT-base-uncased Encoder
              │
      ┌───────┴───────┐
      ▼               ▼
   [CLS] Token   Attention-Masked Mean Pool
      └───────┬───────┘
              ▼
   Linear(1536 → 768) + LayerNorm + GELU + Dropout
       ┌──────┴──────┐
       ▼             ▼
 Dept Head (10)  Urgency Head (3)
 (Weighted CE)   (Weighted CE)
```

---

## Held-Out Test Set Benchmark (`4,239` Unseen Tickets)

Trained on Google Colab (T4 GPU, `fp16`) and evaluated on a stratified 15% held-out test split (`src/evaluate.py`):

| Task | Accuracy | Macro-F1 | Weighted-F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Department Routing (10 Classes)** | `40.55%` | **0.4315** | `0.3983` | `4.3x` lift over 10-class uniform baseline; `0.75` F1 on Billing, `0.58` F1 on Outages |
| **Urgency Prediction (3 Classes)** | `52.51%` | **0.5184** | `0.5244` | `0.60` F1 on High-Urgency tickets (`1,636` test samples) |
| **Joint Multi-Task Average** | — | **0.4749** | — | Checkpoint selection metric |

### Per-Class Highlights
- **Top-Performing Queues:** `Billing and Payments` (`0.75` F1), `Service Outages and Maintenance` (`0.58` F1, `79%` recall), and `Human Resources` (`0.56` F1).
- **Error Analysis:** Over 74% of tickets belong to four semantically overlapping support queues (`Technical Support`, `Product Support`, `IT Support`, `Customer Service`), motivating the **Top-3 Queue Probability** ranking in `app.py`.

---

## Project Structure

```text
support-ticket-multitask-pytorch/
├── data/
│   └── processed/            # Stratified train / val / test CSV splits
├── models/
│   ├── label_mappings.json         # Department & urgency class ID mappings
│   ├── training_history.json       # Epoch-by-epoch GPU training & val Macro-F1 log
│   └── test_eval_report.json       # Full held-out classification reports & confusion matrix
├── src/
│   ├── config.py             # Hyperparameters, sequence length, and file paths
│   ├── dataset.py            # Hugging Face dataset loader & PyTorch Dataset class
│   ├── model.py              # Custom nn.Module Multi-Task DistilBERT architecture
│   ├── train.py              # Custom PyTorch loop with class weights & fp16 AMP
│   └── evaluate.py           # Held-out test evaluation & CPU/GPU predictor
├── app.py                    # Streamlit triage dashboard
└── requirements.txt          # Python dependencies
```

---

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/parmar204/support-ticket-multitask-pytorch.git](https://github.com/parmar204/support-ticket-multitask-pytorch.git)
   cd support-ticket-multitask-pytorch
   ```

2. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Train on GPU (Google Colab) or Evaluate:**
   ```bash
   python -m src.train
   python -m src.evaluate
   ```

4. **Launch the Streamlit Triage App:**
   *(Place `best_multitask_distilbert.pt` inside `models/` or set `MODEL_URL` in environment variables.)*
   ```bash
   streamlit run app.py
   ```
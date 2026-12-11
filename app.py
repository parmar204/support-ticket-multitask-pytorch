import json
import os
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
import torch

from src.config import (
    BACKBONE_MODEL_NAME,
    BEST_MODEL_PATH,
    LABEL_MAPPINGS_PATH,
    MODELS_DIR,
)
from src.evaluate import load_trained_predictor, predict_single_ticket

st.set_page_config(
    page_title="Multi-Task Support Ticket Routing Engine (PyTorch)",
    page_icon="🎫",
    layout="wide",
)

SAMPLE_TICKETS = {
    "Select a sample ticket...": "",
    "Critical Production Outage (High Urgency)": (
        "Production API gateway returning 503 errors | Our primary payment webhook integration "
        "has been down for 45 minutes across all EU nodes. Customer checkouts are failing completely "
        "and we need immediate engineering escalation."
    ),
    "Duplicate Invoice Charge (Billing)": (
        "Charged twice for monthly enterprise subscription | Hello team, I noticed two identical "
        "charges of $499.00 on our corporate card for invoice #INV-8841. Please review and issue "
        "a refund for the duplicate transaction."
    ),
    "Defective Hardware Return (Returns & Exchanges)": (
        "Requesting replacement for damaged docking station | The USB-C docking station delivered "
        "yesterday has a cracked HDMI port out of the box. How do I generate a prepaid return label "
        "for an exchange?"
    ),
    "Pricing Tier Inquiry (General / Pre-Sales)": (
        "Questions about annual volume discounts | Hi, we are evaluating migrating 120 seats next "
        "quarter and wanted to check if your annual billing plan includes SSO and dedicated onboarding."
    ),
}


def ensure_checkpoint_available() -> Optional[Path]:
    """
    Checks for local best_multitask_distilbert.pt; if absent, optionally downloads
    from MODEL_URL env var or Streamlit secrets.
    """
    if BEST_MODEL_PATH.exists():
        return BEST_MODEL_PATH

    model_url = os.getenv("MODEL_URL")
    if not model_url:
        try:
            model_url = st.secrets.get("MODEL_URL")
        except Exception:
            model_url = None

    if model_url:
        BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with st.spinner("Downloading trained PyTorch checkpoint..."):
            urllib.request.urlretrieve(model_url, BEST_MODEL_PATH)
        return BEST_MODEL_PATH

    return None


@st.cache_resource
def get_inference_engine():
    """Loads the trained Multi-Task DistilBERT model once on CPU/GPU."""
    ckpt_path = ensure_checkpoint_available()
    if ckpt_path is None:
        return None, None, None, None
    return load_trained_predictor(
        checkpoint_path=ckpt_path,
        mappings_path=LABEL_MAPPINGS_PATH,
    )


def get_sla_recommendation(urgency: str, dept_conf: float) -> str:
    """Maps predicted urgency and confidence to an operational triage rule."""
    if urgency == "high":
        return "SLA Target: < 1 Hour — Auto-page on-call lead and prioritize queue."
    if urgency == "medium":
        return "SLA Target: < 4 Hours — Route to standard specialist queue."
    if dept_conf < 0.35:
        return "Low Confidence Routing — Flag for Tier-1 human triage review."
    return "SLA Target: < 24 Hours — Standard asynchronous support queue."


model, tokenizer, mappings, device = get_inference_engine()

# Load saved evaluation & training reports if present
eval_report_path = MODELS_DIR / "test_eval_report.json"
history_path = MODELS_DIR / "training_history.json"
eval_report = json.loads(eval_report_path.read_text(encoding="utf-8")) if eval_report_path.exists() else None
train_history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else None

# --- HEADER & KPI RIBBON ---
st.title("Multi-Task PyTorch Support Ticket Router")
st.caption(
    f"Shared `{BACKBONE_MODEL_NAME}` Encoder (`[CLS]` + Mean Pooling) with Dual Department (10-Class) & Urgency (3-Class) Heads"
)

if eval_report:
    sm = eval_report["summary_metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Held-Out Test Tickets", f"{eval_report['test_samples']:,}")
    k2.metric("Department Macro-F1", f"{sm['department_macro_f1']:.4f}", delta=f"Acc: {sm['department_accuracy']*100:.1f}%")
    k3.metric("Urgency Macro-F1", f"{sm['urgency_macro_f1']:.4f}", delta=f"Acc: {sm['urgency_accuracy']*100:.1f}%")
    k4.metric("Joint Macro-F1", f"{sm['joint_macro_f1']:.4f}")

st.divider()

tab_live, tab_metrics = st.tabs(
    [
        "1. Live Multi-Task Ticket Triage",
        "2. Held-Out Test Benchmark & Training History",
    ]
)

# ==============================================================================
# TAB 1: LIVE INFERENCE DEMO
# ==============================================================================
with tab_live:
    if model is None:
        st.warning(
            "Model checkpoint `models/best_multitask_distilbert.pt` was not found locally. "
            "Copy `best_multitask_distilbert.pt` from your Google Drive backup into `models/` "
            "or set `MODEL_URL` in environment variables / Streamlit Secrets."
        )
    else:
        st.subheader("Real-Time Department & Urgency Prediction")

        preset_choice = st.selectbox("Load Sample Support Ticket:", options=list(SAMPLE_TICKETS.keys()))
        default_text = SAMPLE_TICKETS[preset_choice]

        ticket_input = st.text_area(
            "Support Ticket Subject & Body",
            value=default_text,
            height=140,
            placeholder="Paste a customer support ticket (subject + message body)...",
        )

        if st.button("Route Ticket", type="primary"):
            if not ticket_input.strip():
                st.warning("Enter a ticket description first.")
            else:
                result = predict_single_ticket(
                    ticket_text=ticket_input,
                    model=model,
                    tokenizer=tokenizer,
                    mappings=mappings,
                    device=device,
                    top_k_depts=3,
                )

                st.divider()
                c1, c2, c3 = st.columns([1.2, 1, 1])

                with c1:
                    st.metric(
                        "Primary Department Route",
                        result["predicted_department"],
                        delta=f"Confidence: {result['department_confidence']*100:.1f}%",
                    )
                with c2:
                    st.metric(
                        "Predicted Urgency",
                        result["predicted_urgency"].upper(),
                        delta=f"Confidence: {result['urgency_confidence']*100:.1f}%",
                    )
                with c3:
                    st.metric(
                        "Inference Latency",
                        f"{result['latency_ms']} ms",
                        delta=f"Device: {result['device'].upper()}",
                    )

                st.info(
                    get_sla_recommendation(
                        result["predicted_urgency"],
                        result["department_confidence"],
                    )
                )

                col_d, col_u = st.columns(2)
                with col_d:
                    st.markdown("**Top-3 Candidate Department Queues:**")
                    dept_df = pd.DataFrame(result["top_departments"])
                    dept_df["confidence_pct"] = (dept_df["confidence"] * 100).round(2)
                    st.dataframe(
                        dept_df[["department", "confidence_pct"]].rename(
                            columns={"department": "Queue", "confidence_pct": "Probability (%)"}
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                with col_u:
                    st.markdown("**Urgency Probability Distribution:**")
                    urg_df = pd.DataFrame(
                        [
                            {"Urgency": k.capitalize(), "Probability (%)": round(v * 100, 2)}
                            for k, v in result["urgency_distribution"].items()
                        ]
                    )
                    st.dataframe(urg_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: EVALUATION REPORT & TRAINING CURVE
# ==============================================================================
with tab_metrics:
    if not eval_report:
        st.info("Run `python -m src.evaluate` to populate held-out test metrics.")
    else:
        col_rep1, col_rep2 = st.columns(2)

        with col_rep1:
            st.markdown("**Per-Class Department Report (Held-Out Test Set):**")
            dept_rep = eval_report["department_classification_report"]
            dept_rows = [
                {
                    "Department": label,
                    "Precision": round(vals["precision"], 3),
                    "Recall": round(vals["recall"], 3),
                    "F1-Score": round(vals["f1-score"], 3),
                    "Support": int(vals["support"]),
                }
                for label, vals in dept_rep.items()
                if isinstance(vals, dict) and label not in {"macro avg", "weighted avg"}
            ]
            st.dataframe(
                pd.DataFrame(dept_rows).sort_values(by="F1-Score", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

        with col_rep2:
            st.markdown("**Per-Class Urgency Report (Held-Out Test Set):**")
            urg_rep = eval_report["urgency_classification_report"]
            urg_rows = [
                {
                    "Urgency": label.capitalize(),
                    "Precision": round(vals["precision"], 3),
                    "Recall": round(vals["recall"], 3),
                    "F1-Score": round(vals["f1-score"], 3),
                    "Support": int(vals["support"]),
                }
                for label, vals in urg_rep.items()
                if isinstance(vals, dict) and label not in {"macro avg", "weighted avg"}
            ]
            st.dataframe(pd.DataFrame(urg_rows), use_container_width=True, hide_index=True)

            if train_history:
                st.markdown("**Colab T4 GPU Training Progression:**")
                hist_df = pd.DataFrame(train_history)
                st.dataframe(hist_df, use_container_width=True, hide_index=True)
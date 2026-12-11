from typing import Dict
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from src.config import BACKBONE_MODEL_NAME, DROPOUT_RATE

class MultiTaskSupportTicketClassifier(nn.Module):
    """
    Custom PyTorch Multi-Task Transformer built on DistilBERT.
    Shares a pretrained Transformer encoder and branches into two task-specific heads:
      1. Department Queue Classification (10 classes)
      2. Ticket Urgency / Priority Classification (3 classes: low, medium, high)
    """

    def __init__(
            self,
            num_departments: int,
            num_urgencies: int,
            model_name: str = BACKBONE_MODEL_NAME,
            dropout_rate: float = DROPOUT_RATE
    ):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config = self.config)
        hidden_size = self.config.hidden_size

        # Shared feature projection combining [CLS] + attention-masked mean pooling
        pooled_dim = hidden_size * 2
        self.shared_projection = nn.Sequential(
            nn.Linear(pooled_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

        # Task 1 Head: Department Routing (10 classes)
        self.dept_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, num_departments),
        )

        # Task 2 Head: Urgency / Priority Prediction (3 classes)
        self.urgency_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 4, num_urgencies),
        )

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Computes attention-masked mean pooling across non-padding tokens."""
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden_size)

        cls_token = sequence_output[:, 0, :]
        mean_pooled = self._mean_pool(sequence_output, attention_mask)

        combined = torch.cat([cls_token, mean_pooled], dim=1)
        shared_repr = self.shared_projection(combined)

        dept_logits = self.dept_classifier(shared_repr)
        urgency_logits = self.urgency_classifier(shared_repr)

        return {
            "dept_logits": dept_logits,
            "urgency_logits": urgency_logits,
        }

if __name__ == "__main__":
    # Lightweight forward-pass shape check (2 dummy samples, no GPU training needed)
    model = MultiTaskSupportTicketClassifier(num_departments=10, num_urgencies=3)
    dummy_ids = torch.randint(0, 1000, (2, 32))
    dummy_mask = torch.ones((2, 32), dtype=torch.long)

    with torch.no_grad():
        out = model(dummy_ids, dummy_mask)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model initialized cleanly | Total parameters: {total_params:,}")
    print(f"dept_logits shape   : {tuple(out['dept_logits'].shape)}")
    print(f"urgency_logits shape: {tuple(out['urgency_logits'].shape)}")
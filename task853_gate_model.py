import torch
import torch.nn as nn


class Task853NoRegretGateModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.backbone = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.gate_head = nn.Linear(self.hidden_dim, 1)
        self.adv_head = nn.Linear(self.hidden_dim, 1)

    def forward(self, x):
        if x.dim() != 2:
            raise ValueError("Task853NoRegretGateModel expects [batch, input_dim] input")
        h = self.backbone(x)
        return {
            "features": h,
            "gate_logits": self.gate_head(h).squeeze(-1),
            "adv_pred": self.adv_head(h).squeeze(-1),
        }

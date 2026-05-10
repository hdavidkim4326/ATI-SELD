import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Task851SelectorModel(nn.Module):
    def __init__(self, input_dim, action_dim, action_values_deg, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        action_values_deg = [float(v) for v in action_values_deg]
        action_values_rad = [math.radians(v) for v in action_values_deg]
        self.register_buffer("action_values_rad", torch.tensor(action_values_rad, dtype=torch.float32))
        self.register_buffer("action_values_sin", torch.sin(self.action_values_rad))
        self.register_buffer("action_values_cos", torch.cos(self.action_values_rad))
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
        self.head = nn.Linear(self.hidden_dim, self.action_dim)

    def forward(self, x):
        if x.dim() != 2:
            raise ValueError("Task851SelectorModel expects [batch, input_dim] input")
        h = self.backbone(x)
        logits = self.head(h)
        return {
            "selector_logits": logits,
            "features": h,
        }

    def expected_yaw_components(self, logits, temperature=1.0):
        temp = max(float(temperature), 1e-6)
        prob = F.softmax(logits / temp, dim=-1)
        exp_sin = torch.sum(prob * self.action_values_sin.view(1, -1), dim=-1)
        exp_cos = torch.sum(prob * self.action_values_cos.view(1, -1), dim=-1)
        return {
            "prob": prob,
            "exp_sin": exp_sin,
            "exp_cos": exp_cos,
        }

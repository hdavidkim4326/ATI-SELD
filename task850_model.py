import math

import torch
import torch.nn as nn


class Task850Model(nn.Module):
    def __init__(self, input_dim, action_dim, action_values_deg, hidden_dim=128, num_layers=1, dropout=0.1):
        super().__init__()
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        action_values_deg = [float(v) for v in action_values_deg]
        self.register_buffer('action_values_rad', torch.tensor([math.radians(v) for v in action_values_deg], dtype=torch.float32))
        self.register_buffer('action_values_sin', torch.sin(self.action_values_rad))
        self.register_buffer('action_values_cos', torch.cos(self.action_values_rad))
        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.shared_norm = nn.LayerNorm(self.hidden_dim)
        self.selector_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(self.hidden_dim + 4, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def build_gate_input(self, shared_features, selector_logits):
        selector_prob = torch.softmax(selector_logits, dim=-1)
        proposal_sin = torch.sum(selector_prob * self.action_values_sin.view(1, 1, -1), dim=-1, keepdim=True)
        proposal_cos = torch.sum(selector_prob * self.action_values_cos.view(1, 1, -1), dim=-1, keepdim=True)
        top2_prob = torch.topk(selector_prob, k=min(2, selector_prob.shape[-1]), dim=-1).values
        top1_prob = top2_prob[..., :1]
        if top2_prob.shape[-1] > 1:
            margin = top2_prob[..., :1] - top2_prob[..., 1:2]
        else:
            margin = top1_prob
        gate_extra = torch.cat([proposal_sin, proposal_cos, top1_prob, margin], dim=-1)
        return torch.cat([shared_features, gate_extra], dim=-1), {
            'selector_top1_prob': top1_prob.squeeze(-1),
            'selector_margin': margin.squeeze(-1),
            'proposal_sin': proposal_sin.squeeze(-1),
            'proposal_cos': proposal_cos.squeeze(-1),
        }

    def forward(self, x, hidden=None):
        z = self.input_proj(x)
        out, hidden = self.gru(z, hidden)
        out = self.shared_norm(out)
        selector_logits = self.selector_head(out)
        gate_input, gate_aux = self.build_gate_input(out, selector_logits)
        gate_logits = self.gate_head(gate_input).squeeze(-1)
        return {
            'gate_logits': gate_logits,
            'selector_logits': selector_logits,
            'hidden': hidden,
            'features': out,
            'gate_aux': gate_aux,
        }

    def forward_step(self, x, hidden=None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out = self.forward(x, hidden=hidden)
        out['gate_logits'] = out['gate_logits'][:, -1]
        out['selector_logits'] = out['selector_logits'][:, -1]
        out['features'] = out['features'][:, -1]
        out['gate_aux'] = {key: val[:, -1] for key, val in out['gate_aux'].items()}
        return out

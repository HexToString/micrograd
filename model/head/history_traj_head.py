import torch
from torch import nn

from plannn3.model.network import LayerNorm, RMSNorm  


class HistTrajHead(torch.nn.Module):
    def __init__(
        self,
        input_dim=1024,
        output_dim=10,
        use_rmsnorm=False,
        use_bias=False,
    ):
        super().__init__()
        self.ln = LayerNorm(input_dim, bias=use_bias) if not use_rmsnorm else RMSNorm(input_dim)
        self.head = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, hidden_states):
        hidden_state = hidden_states[:, -1:] # ego state last token
        hidden_state = self.ln(hidden_state)
        speed_gap_logits = self.head(hidden_state) # B, 1, 10
        pred_ids = torch.argmax(speed_gap_logits, dim=-1) # B, 1
        
        output = {
            "logits": speed_gap_logits,
            "pred_ids": pred_ids,
        }
        return output

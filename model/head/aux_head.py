import torch
from torch import nn

from plannn3.model.network import LayerNorm, RMSNorm  


class AuxHead(torch.nn.Module):
    def __init__(
        self,
        vocab_size,
        input_dim=1024,
        use_rmsnorm=False,
        use_bias=False,
    ):
        super().__init__()
        self.ln = LayerNorm(input_dim, bias=use_bias) if not use_rmsnorm else RMSNorm(input_dim)
        self.aux_head = nn.Linear(input_dim, vocab_size, bias=False)

    def forward(self, hidden_states):
        hidden_states = hidden_states[:, -1:]
        hidden_states = self.ln(hidden_states)
        logits = self.aux_head(hidden_states).float()
        pred = torch.argmax(logits, dim=-1) # B, N
        pred_probs = nn.functional.softmax(logits, dim=-1) # B, N, 2048
        
        output = {
            "logits": logits,
            "pred": pred,
            "pred_probs": pred_probs,
        }
        return output